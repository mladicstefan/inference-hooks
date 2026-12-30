#include "hooks.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <print>

// What `all` saves, by tensor name without the layer number. True saves a sketch.
static const std::map<std::string_view, bool> ALL = {
    {"inp_embd", true},
    {"hc_init", true}, // the residual stream before layer 0
    {"ffn_inp", true},
    {"hc_combine", true}, // after the attention of a layer
    {"l_out", true},
    {"l_last", true},           // after the FFN of a layer
    {"gate", false},            // linear attention: log of the share of its memory each head keeps
    {"beta_sigmoid", false},    // linear attention: how strongly each head writes
    {"ffn_moe_topk", false},    // the experts each token is sent to
    {"ffn_moe_weights", false}, // and their weights
    {"result_norm", false},     // the last hidden state, which gives every logit
};

void parse_names(Cap & c, const std::string & names) {
    for (const std::string & s : split(names)) {
        const bool repeated = std::ranges::contains(c.taps, s, &Tap::name);
        if (s.empty() || s.size() >= GGML_MAX_NAME || repeated || (s == "all" && c.all))
            die("bad tensor list");
        if (s == "all")
            c.all = true;
        else
            c.taps.emplace_back().name = s;
    }
    if (c.taps.empty() && !c.all)
        die("no tensor names");
}

// A count sketch: every value is added to one of 64 sums, with a random sign. The choice depends
// only on the value's place, so sketch(a) - sketch(b) = sketch(a - b), also between two files.
// Lengths and dot products of sketches are right on average, a squared length is off by about 18%.
// out[0] is the exact length.
void sketch(std::span<const float> x, std::span<float> out) {
    std::ranges::fill(out, 0.0f);
    double sum = 0;
    for (size_t j = 0; j < x.size(); j++) {
        uint64_t h = (j + 1) * 0x9E3779B97F4A7C15; // splitmix64
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9;
        h = (h ^ (h >> 27)) * 0x94D049BB133111EB;
        h ^= h >> 31;
        out[1 + h % SKETCH] += h >> 63 ? -x[j] : x[j];
        sum += double{x[j]} * x[j];
    }
    out[0] = std::sqrt(sum);
}

static void append(Cap & c, Tap & tap, const ggml_tensor * t, int n) {
    c.raw.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, c.raw.data(), 0, c.raw.size());
    const int64_t w = t->ne[0], per = ggml_nrows(t) / n; // rows per token
    tap.width = tap.sketch ? 1 + SKETCH : per * w;
    const size_t first = tap.rows.size();
    tap.rows.resize(first + n * tap.bytes());
    long n_inf = 0;
#pragma omp parallel for reduction(+ : n_inf)
    for (int64_t i = 0; i < n; i++) {
        std::vector<float> f(per * w);
        for (int64_t r = 0; r < per; r++) {
            const int64_t row = i * per + r;
            const int64_t i1 = row % t->ne[1], i2 = row / t->ne[1] % t->ne[2],
                          i3 = row / t->ne[1] / t->ne[2];
            const uint8_t * x = c.raw.data() + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
            float * to = &f[r * w];
            if (t->type == GGML_TYPE_F32)
                std::copy_n(reinterpret_cast<const float *>(x), w, to);
            else if (t->type == GGML_TYPE_I32)
                // exact in float16 up to 2048, enough for expert ids
                std::copy_n(reinterpret_cast<const int32_t *>(x), w, to);
            else
                ggml_get_type_traits(t->type)->to_float(x, to, w);
        }
        char * out = &tap.rows[first + i * tap.bytes()];
        if (tap.sketch) {
            sketch(f, {reinterpret_cast<float *>(out), 1 + SKETCH});
        } else {
            const std::span half(reinterpret_cast<ggml_fp16_t *>(out), f.size());
            ggml_fp32_to_fp16_row(f.data(), half.data(), half.size());
            n_inf +=
                std::ranges::count_if(half, [](ggml_fp16_t h) { return (h & 0x7c00) == 0x7c00; });
        }
    }
    c.n_inf += n_inf;
}

// "l_out-12" -> "l_out"
static std::string_view without_layer(std::string_view s) {
    const size_t dash = s.rfind('-');
    const bool layer = dash != s.npos && dash + 1 < s.size() &&
                       s.find_first_not_of("0123456789", dash + 1) == s.npos;
    return layer ? s.substr(0, dash) : s;
}

bool on_eval(ggml_tensor * t, bool ask, void * cap) {
    Cap & c = *static_cast<Cap *>(cap);
    const auto tap = std::ranges::find(c.taps, std::string_view(t->name), &Tap::name);
    if (ask) {
        if (c.first) {
            c.seen.push_back(t->name);
            const auto known = ALL.find(without_layer(t->name));
            if (c.all && tap == c.taps.end() && known != ALL.end()) {
                c.taps.emplace_back().name = t->name;
                c.taps.back().sketch = known->second;
                return true;
            }
        }
        return tap != c.taps.end();
    }
    const int n = std::min(c.ub, c.n - tap->n);
    if (n <= 0)
        die("the model has two tensors named " + tap->name);
    const std::span ne(t->ne, ggml_n_dims(t));
    // with several texts linear attention has [.., tokens, texts]
    const bool by_text = ne.size() > 1 && ne.back() == c.texts && ne[ne.size() - 2] * c.texts == n;
    if ((n > 1 && ne.back() != n && !by_text) || ggml_nrows(t) % n)
        die(tap->name + " does not have one row per token");
    if (t->nb[0] != ggml_type_size(t->type))
        die(tap->name + " is transposed");
    append(c, *tap, t, n);
    tap->n += n;
    return true;
}

void check_taps(Cap & c) {
    if (c.taps.empty())
        die("the model has none of the tensors that `all` saves");
    for (const Tap & t : c.taps) {
        if (!t.n) {
            for (const std::string & s : c.seen)
                std::println(stderr, "{}", s);
            die("no tensor named " + t.name + ", the names above exist");
        }
        if (t.n != c.n || t.rows.size() != c.n * t.bytes())
            die(t.name + " does not have one row per token");
    }
    c.first = false;
}
