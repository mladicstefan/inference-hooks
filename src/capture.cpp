// Record i is the state after token i, so its top 20 predict token i + 1.
// Do not mix continued (-n) and replayed text in one dataset. In the last layer of Qwen3.5-0.8B
// their activations differ by about 5%.
#include "hooks.h"
#include "llama-cpp.h"
#include <omp.h>
#include <algorithm>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <print>
#include <set>
#include <utility>

namespace fs = std::filesystem;

static constexpr auto USAGE =
    R"(usage: capture model.gguf ids.txt out.cap TENSOR[,TENSOR...] [-ub N] [-b N] [-ngl N]
               [-n GEN] [-temp T] [-seed S] [-every N] [-moe MIB] [-v]
       capture model.gguf a.txt,b.txt a.cap,b.cap ... runs several texts at once, or with -each
               one after the other, which gives the same numbers as one run per text
       capture model.gguf old.state out.cap TENSOR[,TENSOR...] -at TOKEN [-n GEN] ...
TENSOR `all` saves what diff.py needs, an unknown one prints the names the model has.
-every N makes out.state, from which the third form goes back to any token. It replays
the old tokens from there, or with -n drops them and generates new ones.
-moe MIB keeps the experts in RAM and the last used ones in so much memory of the GPU. It is for
models that do not fit on the GPU, together with a large -ub.)";

struct Text {
    std::string cap;
    std::vector<llama_token> toks;
    size_t prompt = 0, pos = 0;
    int gen = 0; // tokens left to generate
    std::ofstream out;
    bool repeating = false;
};

struct Args {
    std::string model, ids, out, names;
    int ub = 512, nb = 0, ngl = -1, gen = 0, seed = 0, every = 0, moe = 0;
    size_t at = 0;
    float temp = 0;
    bool verbose = false, each = false;
};

static Args parse_args(std::span<char *> args) {
    if (args.size() < 5)
        die(USAGE);
    Args a{.model = args[1], .ids = args[2], .out = args[3], .names = args[4]};
    for (size_t i = 5; i < args.size(); i++) {
        const std::string o = args[i];
        const auto read = [&](auto & x) {
            if (++i >= args.size())
                die("missing value for " + o);
            parse_number(args[i], x, o);
        };
        if (o == "-ub")
            read(a.ub);
        else if (o == "-b")
            read(a.nb);
        else if (o == "-ngl")
            read(a.ngl);
        else if (o == "-n")
            read(a.gen);
        else if (o == "-temp")
            read(a.temp);
        else if (o == "-seed")
            read(a.seed);
        else if (o == "-every")
            read(a.every);
        else if (o == "-at")
            read(a.at);
        else if (o == "-moe")
            read(a.moe);
        else if (o == "-each")
            a.each = true;
        else if (o == "-v")
            a.verbose = true;
        else
            die("unknown option " + o);
    }
    a.nb = std::max(a.nb, a.ub);
    return a;
}

static std::vector<Text> read_texts(const Args & a, bool restoring) {
    const auto ids = split(a.ids), caps = split(a.out);
    if (ids.size() != caps.size() || std::set(caps.begin(), caps.end()).size() != ids.size())
        die("give every text its own output file");
    if (ids.size() > 1 && (a.every || a.at))
        die("-every and -at take one text"); // the batches could not be repeated exactly
    if (!a.each && std::cmp_greater(ids.size(), a.ub))
        die("-ub must be at least the number of texts");
    std::vector<Text> texts(ids.size());
    for (size_t i = 0; i < ids.size(); i++) {
        Text & t = texts[i];
        t.cap = caps[i];
        t.toks = read_tokens(restoring ? a.ids + "/tokens" : ids[i]);
        t.prompt = t.toks.size();
        t.gen = a.gen;
    }
    return texts;
}

// Takes over the settings of the run that made the checkpoints.
static void continue_run(Args & a, Text & t) {
    const Run run = read_run(a.ids);
    const std::string name = fs::path(a.model).filename();
    if (run.model != name)
        die(std::format("{} belongs to {}, not to {}", a.ids, run.model, name));
    if (a.at < 1 || a.at > t.toks.size())
        die(std::format("-at must be between 1 and {}", t.toks.size()));
    if (a.gen)
        t.toks.resize(a.at);
    t.prompt = std::min(run.prompt, t.toks.size());
    // other batches would give slightly different numbers
    a.nb = run.nb;
    a.ub = run.ub;
}

static llama_model_ptr load_model(const Args & a) {
    if (!a.verbose)
        llama_log_set(
            [](ggml_log_level l, const char * s, void *) {
                if (l == GGML_LOG_LEVEL_ERROR || l == GGML_LOG_LEVEL_WARN)
                    std::print(stderr, "{}", s);
            },
            nullptr);
    llama_backend_init();
    auto p = llama_model_default_params();
    p.n_gpu_layers = a.ngl;
    static const llama_model_tensor_buft_override experts[] = {
        {R"(\.ffn_(up|down|gate|gate_up)_(ch|)exps)", ggml_backend_cpu_buffer_type()},
        {nullptr, nullptr}};
    if (a.moe) {
        p.tensor_buft_overrides = experts;
        p.load_mode = LLAMA_LOAD_MODE_NONE; // memory that the GPU can read directly
    }
    llama_model_ptr model(llama_model_load_from_file(a.model.c_str(), p));
    if (!model)
        die("cannot load the model");
    return model;
}

static llama_context_ptr make_context(llama_model * model, const Args & a, Cap & c, size_t texts,
                                      size_t n_ctx) {
    auto p = llama_context_default_params();
    p.n_ctx = n_ctx;
    p.n_seq_max = texts;
    // one shared memory, else llama.cpp splits a batch after some of the texts have ended
    p.kv_unified = texts > 1;
    p.n_batch = a.nb;
    p.n_ubatch = a.ub;
    // must equal the thread count of our own OpenMP loops
    p.n_threads = p.n_threads_batch = omp_get_max_threads();
    p.moe_cache_size = static_cast<size_t>(a.moe) << 20;
    p.cb_eval = on_eval;
    p.cb_eval_user_data = &c;
    llama_context_ptr ctx(llama_init_from_model(model, p));
    if (!ctx)
        die("cannot create the context");
    return ctx;
}

// Which texts give tokens to the next batch, and how many each. The prompts in batches, then one
// token at a time, as when the tokens were generated. The texts of a batch give the same number of
// tokens and fill at most one -ub, so that the rows of a tensor come text after text.
static std::pair<std::vector<int>, size_t> next_batch(std::span<const Text> texts, const Args & a) {
    std::vector<int> prompts, answers;
    for (int i = 0; const Text & t : texts) {
        if (t.pos < t.prompt)
            prompts.push_back(i);
        else if (t.pos < t.toks.size())
            answers.push_back(i);
        i++;
    }
    if (prompts.empty())
        return {answers, 1};
    size_t n = (texts.size() == 1 ? a.nb : a.ub) / prompts.size();
    for (int i : prompts)
        n = std::min(n, texts[i].prompt - texts[i].pos);
    return {prompts, n};
}

static void add_tokens(llama_batch_ext * batch, int seq, llama_pos pos,
                       std::span<const llama_token> toks) {
    for (llama_token t : toks) {
        const int at = llama_batch_ext_add_token(batch, seq, t);
        if (at < 0 || !llama_batch_ext_set_pos(batch, at, &pos) ||
            !llama_batch_ext_set_output_logits(batch, at, true))
            // without logits for every token llama.cpp crops the last layer
            die("cannot fill the batch");
        pos++;
    }
}

// a new sampler for every token, so that a restored run draws the same tokens
static llama_token sample(llama_context * ctx, int i, float temp, int seed) {
    const llama_sampler_ptr smpl(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    llama_sampler_chain_add(smpl.get(), llama_sampler_init_temp(temp));
    llama_sampler_chain_add(smpl.get(), llama_sampler_init_dist(seed));
    return llama_sampler_sample(smpl.get(), ctx, i);
}

static void append_token(Text & t, llama_token next) {
    t.toks.push_back(next);
    const auto at = earlier_copy(t.toks, t.prompt);
    if (at && !t.repeating) {
        std::println("WARNING: {}, answer token {}: the last {} tokens repeat those from token {}",
                     t.cap, t.toks.size() - t.prompt, REPEAT, *at - t.prompt);
        std::fflush(stdout);
    }
    t.repeating = at.has_value();
}

static volatile std::sig_atomic_t stop = 0;

static void run(llama_model * model, const Args & a, std::span<Text> texts, size_t old) {
    const bool restoring = fs::is_directory(a.ids);
    Text & only = texts[0]; // for what takes one text
    const std::string dir = fs::path(a.out).replace_extension(".state");
    Cap c;
    parse_names(c, a.names);
    c.ub = a.ub;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int V = llama_vocab_n_tokens(vocab);
    size_t room = 0;
    for (const Text & text : texts) {
        for (llama_token t : text.toks)
            if (t >= V)
                die(std::format("token id {} is outside the vocabulary", t));
        room += text.toks.size() + a.gen;
    }

    // a restored state needs its old size
    const auto ctx = make_context(model, a, c, texts.size(), std::max(old, room));
    if (restoring)
        only.pos = restore(ctx.get(), a.ids, a.at);
    if (a.every)
        save_run(dir, {only.prompt, a.nb, a.ub, a.model});

    for (Text & t : texts) {
        t.out.open(t.cap, std::ios::binary);
        if (!t.out)
            die("cannot open " + t.cap);
    }
    const llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
    const int64_t t0 = ggml_time_us();
    int64_t t_dec = 0;
    while (!stop) {
        const auto [now, n] = next_batch(texts, a);
        if (now.empty())
            break;
        c.texts = now.size();
        c.n = n * now.size();
        for (Tap & t : c.taps)
            t.n = 0;
        llama_batch_ext_clear(batch.get());
        std::vector<llama_token> toks;
        for (int i : now) {
            const auto part = std::span(texts[i].toks).subspan(texts[i].pos, n);
            add_tokens(batch.get(), i, texts[i].pos, part);
            toks.append_range(part);
        }

        const int64_t t1 = ggml_time_us();
        if (const int e = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()))
            die(std::format("decode failed: {}", e));
        llama_synchronize(ctx.get());
        t_dec += ggml_time_us() - t1;

        const bool first = c.first;
        check_taps(c);
        if (first)
            for (Text & t : texts)
                write_header(t.out, c, a.at);
        const auto heads = make_heads(ctx.get(), toks, V);
        for (size_t k = 0; k < now.size(); k++) {
            Text & t = texts[now[k]];
            const size_t skip = std::clamp(a.at, t.pos, t.pos + n) - t.pos;
            write_rows(t.out, c, heads, k * n + skip, (k + 1) * n);
            t.pos += n;
            if (a.every && t.pos / a.every > (t.pos - n) / a.every)
                save_part(ctx.get(), dir, t.pos);
            if (t.pos < t.toks.size() || t.gen-- <= 0)
                continue;
            const size_t last = (k + 1) * n - 1;
            const llama_token next = a.temp > 0 ? sample(ctx.get(), last, a.temp, a.seed + t.pos)
                                                : heads[last].top_id[0];
            if (!llama_vocab_is_eog(vocab, next))
                append_token(t, next);
        }
    }
    size_t total = 0;
    for (Text & t : texts) {
        t.out.close();
        if (!t.out)
            die("write failed (disk full?)");
        total += t.pos;
    }
    only.toks.resize(only.pos);
    if (a.every)
        save_full(ctx.get(), dir, only.toks);

    if (a.each)
        std::print("{}: ", only.cap);
    std::println("{} tokens, vocab={} ub={} | decode {:.3f} s, total {:.3f} s", total, V, a.ub,
                 t_dec / 1e6, (ggml_time_us() - t0) / 1e6);
    for (const Tap & t : c.taps)
        std::println("{}: {} values per token", t.name, t.width);
    if (c.n_inf)
        std::println("WARNING: {} values overflowed float16 (|x| > 65504)", c.n_inf);
    std::fflush(stdout);
}

int main(int argc, char ** argv) {
    Args a = parse_args({argv, static_cast<size_t>(argc)});
    const bool restoring = fs::is_directory(a.ids);
    std::vector<Text> texts = read_texts(a, restoring);
    const size_t old = texts[0].toks.size();
    if (restoring)
        continue_run(a, texts[0]);
    else if (a.at)
        die("-at needs a folder made with -every");
    const auto model = load_model(a);
    std::signal(SIGINT, [](int) { stop = 1; }); // Ctrl-C still saves the run
    if (!a.each)
        return run(model.get(), a, texts, old), 0;
    for (size_t i = 0; i < texts.size() && !stop; i++)
        run(model.get(), a, std::span(texts).subspan(i, 1), 0);
}
