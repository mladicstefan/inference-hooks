// A .cap file, version 3: five int32 {MAGIC, 3, K, taps, first token}, then name[64], width and
// sketch per tap, then one record per token: Head, and the values of each tap (float32 for a
// sketch, else float16). read.py turns it into Parquet.
#include "hooks.h"
#include <cmath>

static constexpr int32_t MAGIC = 0x50414351;

static void top_k(std::span<const float> x, Head & h) {
    auto & [token, id, top] = h;
    int n = 0;
    for (size_t v = 0; v < x.size(); v++) {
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

static void log_softmax(std::span<const float> x, std::span<float> top) {
    const float m = top[0];
    double s = 0;
    for (float v : x)
        s += std::exp(v - m);
    for (float & t : top)
        t -= m + std::log(s);
}

template <class T> static void put(std::ostream & out, const T & x) {
    out.write(reinterpret_cast<const char *>(&x), sizeof x);
}

void write_header(std::ostream & out, const Cap & c, int first) {
    put(out, std::array<int32_t, 5>{MAGIC, 3, K, static_cast<int32_t>(c.taps.size()), first});
    for (const Tap & t : c.taps) {
        std::array<char, GGML_MAX_NAME> name{};
        t.name.copy(name.data(), name.size() - 1);
        put(out, name);
        put(out, std::array<int32_t, 2>{t.width, t.sketch});
    }
}

std::vector<Head> make_heads(llama_context * ctx, std::span<const llama_token> toks, int V) {
    const int n = toks.size();
    std::vector<const float *> lg(n);
    for (int i = 0; i < n; i++)
        if (!(lg[i] = llama_get_logits_ith(ctx, i)))
            die("missing logits");
    std::vector<Head> heads(n);
#pragma omp parallel for if (n > 1)
    for (int i = 0; i < n; i++) {
        const std::span x(lg[i], V);
        heads[i].token = toks[i];
        top_k(x, heads[i]);
        log_softmax(x, heads[i].top_lp);
    }
    return heads;
}

void write_rows(std::ostream & out, const Cap & c, std::span<const Head> heads, size_t from,
                size_t to) {
    for (size_t i = from; i < to; i++) {
        put(out, heads[i]);
        for (const Tap & t : c.taps)
            out.write(&t.rows[i * t.bytes()], t.bytes());
    }
    // die() ends the program without closing the file, so nothing may wait in its buffer
    if (!out.flush())
        die("write failed (disk full?)");
}
