// Shared by the files of capture:
//   tokens.cpp  reads token ids and finds repeated text
//   taps.cpp    copies tensors out of the running model
//   output.cpp  writes the .cap file
//   state.cpp   saves the model's memory and puts it back
#pragma once
#include "ggml-cpp.h"
#include "ggml.h"
#include "llama.h"
#include <array>
#include <charconv>
#include <cstdint>
#include <format>
#include <future>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

constexpr int K = 20;      // likeliest next tokens saved per token
constexpr int REPEAT = 40; // tokens that must repeat before we warn
constexpr int SKETCH = 64; // sums per sketch, a power of two

[[noreturn, gnu::cold]] void die(const std::string & s);

// `source` is the option or file that the text comes from
template <class T> void parse_number(std::string_view s, T & x, const std::string & source) {
    const char * const end = s.data() + s.size();
    const auto [stopped, error] = std::from_chars(s.data(), end, x);
    if (error != std::errc{} || stopped != end)
        die(std::format("{}: bad number '{}'", source, s));
}

// tokens.cpp
std::vector<std::string> split(const std::string & s);
std::vector<llama_token> read_tokens(const std::string & path);
std::optional<size_t> earlier_copy(std::span<const llama_token> toks, size_t answer);

// taps.cpp
struct Tap {
    std::string name;
    bool sketch = false;
    int width = 0; // values per token
    int n = 0;     // tokens copied from the current batch
    std::vector<char> rows;
    size_t bytes() const { return width * (sketch ? sizeof(float) : sizeof(ggml_fp16_t)); }
};

struct Cap {
    std::vector<Tap> taps;
    bool all = false;  // also tap every tensor in ALL, see taps.cpp
    bool first = true; // the first batch, which finds out what the model has
    std::vector<std::string> seen;
    // a second thread converts the large tensors while the GPU computes on: it reads raw[1], and
    // the next tensor is copied to raw[0]
    std::array<ggml_backend_buffer_ptr, 2> raw;
    std::future<long> job;
    int n = 0, ub = 0;
    int texts = 1; // in the current batch, one after the other, each with the same number of tokens
    long n_inf = 0;
};

void parse_names(Cap & c, const std::string & names);
void sketch(std::span<const float> x, std::span<float> out);
bool on_eval(ggml_tensor * t, bool ask, void * cap);
void check_taps(Cap & c);

// output.cpp
struct Head {
    int32_t token;
    std::array<int32_t, K> top_id;
    std::array<float, K> top_lp;
};

void write_header(std::ostream & out, const Cap & c, int first);
std::vector<Head> make_heads(llama_context * ctx, std::span<const llama_token> toks, int V);
void write_rows(std::ostream & out, const Cap & c, std::span<const Head> heads, size_t from,
                size_t to);

// state.cpp
struct Run {
    size_t prompt = 0; // tokens decoded in batches, the later ones were decoded one at a time
    int nb = 0, ub = 0;
    std::string model;
};

void save_run(const std::string & dir, const Run & run);
Run read_run(const std::string & dir);
void save_part(llama_context * ctx, const std::string & dir, size_t n);
void save_full(llama_context * ctx, const std::string & dir, std::span<const llama_token> toks);
size_t restore(llama_context * ctx, const std::string & dir, size_t at);
