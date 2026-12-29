// Record i is the state after token i, so its top 20 predict token i + 1.
// Do not mix continued (-n) and replayed text in one dataset. In the last layer of Qwen3.5-0.8B their
// activations differ by about 5%.
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

static constexpr int K = 20, MAGIC = 0x50414351;
static constexpr int REPEAT = 40;

#define INLINE [[gnu::always_inline]] static inline

[[noreturn, gnu::cold]] static void die(const std::string & s) {
    fprintf(stderr, "error: %s\n", s.c_str());
    exit(1);
}

struct Head {
    int32_t token, top_id[K];
    float top_lp[K];
};

struct Tap {
    std::string name;
    int width = 0;
    int n = 0;
    std::vector<ggml_fp16_t> rows;
};

struct Cap {
    std::vector<Tap> taps;
    std::vector<std::string> seen;
    std::vector<uint8_t> raw;
    int n = 0, ub = 0;
    long n_inf = 0;
};

static void append(Cap & c, Tap & tap, const ggml_tensor * t) {
    c.raw.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, c.raw.data(), 0, c.raw.size());
    const int64_t w = t->ne[0], rows = ggml_nrows(t);
    const size_t first = tap.rows.size();
    tap.rows.resize(first + rows * w);
    long n_inf = 0;
#pragma omp parallel for reduction(+ : n_inf)
    for (int64_t i = 0; i < rows; i++) {
        const int64_t i1 = i % t->ne[1], i2 = i / t->ne[1] % t->ne[2], i3 = i / t->ne[1] / t->ne[2];
        const uint8_t * x = c.raw.data() + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
        ggml_fp16_t * h = &tap.rows[first + i * w];
        if (t->type == GGML_TYPE_F32) {
            ggml_fp32_to_fp16_row((const float *)x, h, w);
        } else {
            std::vector<float> f(w);
            if (t->type == GGML_TYPE_I32)
                // exact up to 2048, enough for expert ids
                std::copy_n((const int32_t *)x, w, f.data());
            else
                ggml_get_type_traits(t->type)->to_float(x, f.data(), w);
            ggml_fp32_to_fp16_row(f.data(), h, w);
        }
        for (int64_t j = 0; j < w; j++)
            n_inf += (h[j] & 0x7c00) == 0x7c00;
    }
    c.n_inf += n_inf;
}

static bool on_eval(ggml_tensor * t, bool ask, void * ud) {
    Cap & c = *(Cap *)ud;
    const auto tap = std::find_if(c.taps.begin(), c.taps.end(),
                                  [&](const Tap & x) { return x.name == t->name; });
    if (ask) {
        if (!c.taps[0].width)
            c.seen.push_back(t->name);
        return tap != c.taps.end();
    }
    const int n = std::min(c.ub, c.n - tap->n);
    if (n <= 0)
        die("the model has two tensors named " + tap->name);
    if (n > 1 && t->ne[ggml_n_dims(t) - 1] != n)
        die(tap->name + " does not have one row per token");
    if (t->nb[0] != ggml_type_size(t->type))
        die(tap->name + " is transposed");
    append(c, *tap, t);
    tap->n += n;
    return true;
}

INLINE void top_k(const float * x, int V, int32_t * id, float * top) {
    int n = 0;
    for (int v = 0; v < V; v++) {
        if (n == K && x[v] <= top[K - 1])
            continue;
        int j = n < K ? n++ : K - 1;
        for (; j > 0 && top[j - 1] < x[v]; j--) {
            top[j] = top[j - 1];
            id[j] = id[j - 1];
        }
        top[j] = x[v];
        id[j] = v;
    }
}

INLINE void log_softmax(const float * x, int V, float * top) {
    const float m = top[0];
    double s = 0;
    for (int v = 0; v < V; v++)
        s += std::exp(x[v] - m);
    for (int j = 0; j < K; j++)
        top[j] -= m + std::log(s);
}

struct Args {
    const char *model, *ids, *out, *names;
    int ub = 512, nb = 0, ngl = -1, gen = 0, seed = 0;
    float temp = 0;
    bool verbose = false;
};

static Args parse_args(int argc, char ** argv) {
    if (argc < 5)
        die("usage: capture model.gguf ids.txt out.cap TENSOR[,TENSOR...] [-ub N] [-b N] [-ngl N] "
            "[-n GEN] [-temp T] [-seed S] [-v]\n"
            "an unknown TENSOR prints the names the model has");
    Args a;
    a.model = argv[1];
    a.ids = argv[2];
    a.out = argv[3];
    a.names = argv[4];
    for (int i = 5; i < argc; i++) {
        const std::string o = argv[i];
        auto val = [&] {
            if (++i >= argc)
                die("missing value for " + o);
            return argv[i];
        };
        if (o == "-ub")
            a.ub = atoi(val());
        else if (o == "-b")
            a.nb = atoi(val());
        else if (o == "-ngl")
            a.ngl = atoi(val());
        else if (o == "-n")
            a.gen = atoi(val());
        else if (o == "-temp")
            a.temp = atof(val());
        else if (o == "-seed")
            a.seed = atoi(val());
        else if (o == "-v")
            a.verbose = true;
        else
            die("unknown option " + o);
    }
    a.nb = std::max(a.nb, a.ub);
    return a;
}

static std::vector<llama_token> read_tokens(const char * path) {
    std::ifstream in(path);
    const std::string txt((std::istreambuf_iterator<char>(in)), {});
    std::vector<llama_token> toks;
    for (const char * p = txt.c_str(); *p;) {
        if (*p >= '0' && *p <= '9')
            toks.push_back(strtol(p, (char **)&p, 10));
        else
            p++;
    }
    if (toks.empty())
        die("no token ids in " + std::string(path));
    return toks;
}

static std::vector<Tap> parse_names(const char * p) {
    std::vector<Tap> taps;
    std::stringstream in(p);
    for (std::string s; std::getline(in, s, ',');) {
        const bool repeated =
            std::any_of(taps.begin(), taps.end(), [&](const Tap & t) { return t.name == s; });
        if (s.empty() || s.size() >= GGML_MAX_NAME || repeated)
            die("bad tensor list");
        taps.emplace_back().name = s;
    }
    if (taps.empty())
        die("no tensor names");
    return taps;
}

static llama_sampler * make_sampler(float temp, int seed) {
    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (temp > 0)
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
    llama_sampler_chain_add(smpl,
                            temp > 0 ? llama_sampler_init_dist(seed) : llama_sampler_init_greedy());
    return smpl;
}

static long earlier_copy(const std::vector<llama_token> & toks, size_t answer) {
    if (toks.size() <= answer + REPEAT)
        return -1;
    const auto it =
        std::search(toks.begin() + answer, toks.end() - 1, toks.end() - REPEAT, toks.end());
    return it == toks.end() - 1 ? -1 : it - toks.begin();
}

static void fill_batch(llama_batch_ext * batch, const std::vector<llama_token> & toks, size_t pos,
                       int n) {
    llama_batch_ext_clear(batch);
    for (int i = 0; i < n; i++) {
        const llama_pos p = pos + i;
        if (llama_batch_ext_add_token(batch, 0, toks[p]) != i ||
            !llama_batch_ext_set_pos(batch, i, &p) ||
            !llama_batch_ext_set_output_logits(batch, i, true))
            // without logits for every token llama.cpp crops the last layer
            die("cannot fill the batch");
    }
}

static void check_taps(Cap & c) {
    for (Tap & t : c.taps) {
        if (!t.n) {
            for (const std::string & s : c.seen)
                fprintf(stderr, "%s\n", s.c_str());
            die("no tensor named " + t.name + ", the names above exist");
        }
        const int w = t.rows.size() / c.n;
        if (t.n != c.n || t.rows.size() % c.n || (t.width && t.width != w))
            die(t.name + " does not have one row per token");
        t.width = w;
    }
}

static void write_header(FILE * out, const Cap & c) {
    const int32_t h[4] = {MAGIC, 2, K, (int)c.taps.size()};
    fwrite(h, sizeof h, 1, out);
    for (const Tap & t : c.taps) {
        char name[GGML_MAX_NAME] = {};
        t.name.copy(name, sizeof name - 1);
        fwrite(name, sizeof name, 1, out);
        fwrite(&t.width, sizeof t.width, 1, out);
    }
}

static std::vector<Head> make_heads(llama_context * ctx, const llama_token * toks, int n, int V) {
    std::vector<const float *> lg(n);
    for (int i = 0; i < n; i++)
        if (!(lg[i] = llama_get_logits_ith(ctx, i)))
            die("missing logits");
    std::vector<Head> heads(n);
#pragma omp parallel for
    for (int i = 0; i < n; i++) {
        heads[i].token = toks[i];
        top_k(lg[i], V, heads[i].top_id, heads[i].top_lp);
        log_softmax(lg[i], V, heads[i].top_lp);
    }
    return heads;
}

int main(int argc, char ** argv) {
    Args a = parse_args(argc, argv);
    std::vector<llama_token> toks = read_tokens(a.ids);
    Cap c;
    c.taps = parse_names(a.names);
    c.ub = a.ub;

    if (!a.verbose)
        llama_log_set(
            [](ggml_log_level l, const char * s, void *) {
                if (l == GGML_LOG_LEVEL_ERROR || l == GGML_LOG_LEVEL_WARN)
                    fputs(s, stderr);
            },
            nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = a.ngl;
    llama_model * model = llama_model_load_from_file(a.model, mp);
    if (!model)
        die("cannot load the model");
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int V = llama_vocab_n_tokens(vocab);
    for (llama_token t : toks)
        if (t >= V)
            die("token id " + std::to_string(t) + " is outside the vocabulary");

    auto cp = llama_context_default_params();
    cp.n_ctx = toks.size() + a.gen;
    cp.n_batch = a.nb;
    cp.n_ubatch = a.ub;
    // must equal the thread count of our own OpenMP loops
    cp.n_threads = cp.n_threads_batch = omp_get_max_threads();
    cp.cb_eval = on_eval;
    cp.cb_eval_user_data = &c;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx)
        die("cannot create the context");

    llama_sampler * smpl = make_sampler(a.temp, a.seed);
    FILE * out = fopen(a.out, "wb");
    if (!out)
        die("cannot open the output file");
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    const int64_t t0 = ggml_time_us();
    int64_t t_dec = 0;
    const size_t answer = toks.size();
    bool repeating = false;
    for (size_t pos = 0; pos < toks.size();) {
        const int n = std::min<size_t>(a.nb, toks.size() - pos);
        c.n = n;
        for (Tap & t : c.taps) {
            t.n = 0;
            t.rows.clear();
        }
        fill_batch(batch, toks, pos, n);

        const int64_t t1 = ggml_time_us();
        if (int e = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch))
            die("decode failed: " + std::to_string(e));
        llama_synchronize(ctx);
        t_dec += ggml_time_us() - t1;

        check_taps(c);
        if (pos == 0)
            write_header(out, c);
        const std::vector<Head> heads = make_heads(ctx, toks.data() + pos, n, V);
        for (int i = 0; i < n; i++) {
            fwrite(&heads[i], sizeof(Head), 1, out);
            for (const Tap & t : c.taps)
                fwrite(&t.rows[(size_t)i * t.width], sizeof(ggml_fp16_t), t.width, out);
        }
        if (ferror(out))
            die("write failed (disk full?)");
        pos += n;
        if (pos == toks.size() && a.gen-- > 0) {
            const llama_token t = llama_sampler_sample(smpl, ctx, -1);
            if (llama_vocab_is_eog(vocab, t))
                break;
            toks.push_back(t);
            const long at = earlier_copy(toks, answer);
            if (at >= 0 && !repeating) {
                printf(
                    "WARNING: answer token %zu: the last %d tokens repeat those from token %ld\n",
                    toks.size() - answer, REPEAT, at - (long)answer);
                fflush(stdout);
            }
            repeating = at >= 0;
        }
    }
    if (fclose(out))
        die("write failed (disk full?)");

    printf("%zu tokens, vocab=%d ub=%d | decode %.3f s, total %.3f s\n", toks.size(), V, a.ub,
           t_dec / 1e6, (ggml_time_us() - t0) / 1e6);
    for (const Tap & t : c.taps)
        printf("%s: %d values per token\n", t.name.c_str(), t.width);
    if (c.n_inf)
        printf("WARNING: %ld values overflowed float16 (|x| > 65504)\n", c.n_inf);
    return 0;
}
