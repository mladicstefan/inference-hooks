// Checkpoints. The memory of a model has two parts. Attention only ever adds rows, so the rows
// saved at the end of a run also hold the state after every earlier token. Linear attention
// overwrites its memory at every token (66 MB in Qwen4 35B), so that part is saved every N tokens,
// and the tokens after it are decoded again. This is how llama-server goes back in a prompt.
//
//   run      prompt length, batch sizes and model
//   tokens   all token ids
//   N.part   what is overwritten, after N tokens
//   full     everything, after the last token
#include "hooks.h"
#include <filesystem>
#include <fstream>
#include <iterator>

namespace fs = std::filesystem;

static void write(const std::string & path, std::string_view data) {
    std::ofstream out(path, std::ios::binary);
    if (!out.write(data.data(), data.size()).flush())
        die("cannot write " + path + " (disk full?)");
}

void save_run(const std::string & dir, const Run & r) {
    // checkpoints of an older run would restore the wrong state
    if (fs::exists(dir))
        die(dir + " exists, delete it or choose another output file");
    fs::create_directory(dir);
    write(dir + "/run",
          std::format("{} {} {} {}", r.prompt, r.nb, r.ub, fs::path(r.model).filename().string()));
}

Run read_run(const std::string & dir) {
    Run r;
    std::ifstream in(dir + "/run");
    if (!(in >> r.prompt >> r.nb >> r.ub).ignore() || !std::getline(in, r.model))
        die("no checkpoints in " + dir);
    return r;
}

void save_part(llama_context * ctx, const std::string & dir, size_t n) {
    const auto flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    std::string data(llama_state_seq_get_size_ext(ctx, 0, flags), 0);
    if (!llama_state_seq_get_data_ext(ctx, reinterpret_cast<uint8_t *>(data.data()), data.size(), 0,
                                      flags))
        die("cannot read the state of the model");
    write(std::format("{}/{}.part", dir, n), data);
}

void save_full(llama_context * ctx, const std::string & dir, std::span<const llama_token> toks) {
    std::string ids;
    for (llama_token t : toks)
        ids += std::format("{}\n", t);
    write(dir + "/tokens", ids);
    if (!llama_state_seq_save_file(ctx, (dir + "/full").c_str(), 0, nullptr, 0))
        die("cannot save the state of the model (disk full?)");
}

// Puts back the last checkpoint before token `at` and returns its place. At least one token is left
// to decode, because the state has no logits.
size_t restore(llama_context * ctx, const std::string & dir, size_t at) {
    size_t from = 0;
    for (const auto & f : fs::directory_iterator(dir))
        if (f.path().extension() == ".part")
            if (const size_t n = std::stoul(f.path().stem()); n < at)
                from = std::max(from, n);
    if (!from)
        return 0;
    llama_token none;
    size_t n;
    if (!llama_state_seq_load_file(ctx, (dir + "/full").c_str(), 0, &none, 0, &n))
        die("cannot load " + dir + "/full");
    std::ifstream in(std::format("{}/{}.part", dir, from), std::ios::binary);
    const std::string part(std::istreambuf_iterator<char>(in), {});
    if (!llama_state_seq_set_data_ext(ctx, reinterpret_cast<const uint8_t *>(part.data()),
                                      part.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ||
        !llama_memory_seq_rm(llama_get_memory(ctx), 0, from, -1))
        die(std::format("cannot go back to token {}", from));
    return from;
}
