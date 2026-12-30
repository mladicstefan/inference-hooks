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

// The place and the sign of a value depend only on j, so one vector instruction handles the values
// j of N tokens. Each token's additions keep their order, so N does not change the result.
template <size_t N> static void sketch_tokens(const float * x, size_t w, float * out) {
    std::array<std::array<float, N>, SKETCH> sums{};
    std::array<double, N> squares{};
    for (size_t j = 0; j < w; j++) {
        uint64_t h = (j + 1) * 0x9E3779B97F4A7C15; // splitmix64
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9;
        h = (h ^ (h >> 27)) * 0x94D049BB133111EB;
        h ^= h >> 31;
        const float sign = 1 - 2 * static_cast<float>(h >> 63);
        std::array<float, N> v;
        for (size_t i = 0; i < N; i++)
            v[i] = x[i * w + j];
        auto & sum = sums[h % SKETCH];
        for (size_t i = 0; i < N; i++)
            sum[i] += sign * v[i];
        for (size_t i = 0; i < N; i++)
            squares[i] += double{v[i]} * v[i];
    }
    for (size_t i = 0; i < N; i++) {
        *out++ = std::sqrt(squares[i]);
        for (const auto & sum : sums)
            *out++ = sum[i];
    }
}

// A count sketch: every value is added to one of 64 sums, with a random sign. The choice depends
// only on the value's place, so sketch(a) - sketch(b) = sketch(a - b), also between two files.
// Lengths and dot products of sketches are right on average, a squared length is off by about 18%.
// Every token gets its exact length, then the 64 sums.
void sketch(std::span<const float> x, std::span<float> out) {
    constexpr size_t GROUP = 8;
    const size_t n = out.size() / (1 + SKETCH), w = x.size() / n;
    size_t i = 0;
    for (; i + GROUP <= n; i += GROUP)
        sketch_tokens<GROUP>(&x[i * w], w, &out[i * (1 + SKETCH)]);
    for (; i < n; i++)
        sketch_tokens<1>(&x[i * w], w, &out[i * (1 + SKETCH)]);
}

// Memory from the GPU's own backend makes this copy much faster.
static const uint8_t * copy_to_host(ggml_backend_buffer_ptr & to, const ggml_tensor * t) {
    const size_t size = ggml_nbytes(t);
    if (!to || ggml_backend_buffer_get_size(to.get()) < size) {
        const auto from = t->view_src ? t->view_src->buffer : t->buffer;
        const auto device = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(from));
        const auto fast = device ? ggml_backend_dev_host_buffer_type(device) : nullptr;
        to.reset(
            ggml_backend_buft_alloc_buffer(fast ? fast : ggml_backend_cpu_buffer_type(), size));
        if (!to)
            die("out of memory");
    }
    auto * const data = static_cast<uint8_t *>(ggml_backend_buffer_get_base(to.get()));
    ggml_backend_tensor_get(t, data, 0, size);
    return data;
}

// Writes the rows of a copied tensor to `out` and returns how many values overflowed float16.
static long convert(const ggml_tensor & t, const uint8_t * data, bool as_sketch,
                    std::span<char> out) {
    std::span x(reinterpret_cast<const float *>(data), ggml_nelements(&t));
    std::vector<float> f;
    if (t.type != GGML_TYPE_F32 || !ggml_is_contiguous(&t)) {
        f.resize(x.size());
        const int64_t w = t.ne[0];
        for (int64_t row = 0; row < ggml_nrows(&t); row++) {
            const int64_t i1 = row % t.ne[1], i2 = row / t.ne[1] % t.ne[2],
                          i3 = row / t.ne[1] / t.ne[2];
            const uint8_t * from = data + i1 * t.nb[1] + i2 * t.nb[2] + i3 * t.nb[3];
            float * to = &f[row * w];
            if (t.type == GGML_TYPE_F32)
                std::copy_n(reinterpret_cast<const float *>(from), w, to);
            else if (t.type == GGML_TYPE_I32)
                // exact in float16 up to 2048, enough for expert ids
                std::copy_n(reinterpret_cast<const int32_t *>(from), w, to);
            else
                ggml_get_type_traits(t.type)->to_float(from, to, w);
        }
        x = f;
    }
    if (as_sketch) {
        sketch(x, {reinterpret_cast<float *>(out.data()), out.size() / sizeof(float)});
        return 0;
    }
    const std::span half(reinterpret_cast<ggml_fp16_t *>(out.data()), x.size());
    ggml_fp32_to_fp16_row(x.data(), half.data(), half.size());
    return std::ranges::count_if(half, [](ggml_fp16_t h) { return (h & 0x7c00) == 0x7c00; });
}

static void finish_job(Cap & c) {
    if (c.job.valid())
        c.n_inf += c.job.get();
}

static void append(Cap & c, Tap & tap, const ggml_tensor * t, int n) {
    const int width = tap.sketch ? 1 + SKETCH : ggml_nelements(t) / n;
    if (tap.width && tap.width != width)
        die(tap.name + " does not have one row per token");
    tap.width = width;
    // room for the whole batch at once, so that the rows stay in place while a job writes them
    tap.rows.resize(c.n * tap.bytes());
    const auto out = std::span(tap.rows).subspan(tap.n * tap.bytes(), n * tap.bytes());
    // a copy of *t, because the next pass of a split batch reuses the graph while the job runs
    const auto work = [t = *t, data = copy_to_host(c.raw[0], t), as_sketch = tap.sketch, out] {
        return convert(t, data, as_sketch, out);
    };
    if (ggml_nelements(t) < 1 << 16) { // less work than starting a thread
        c.n_inf += work();
        return;
    }
    finish_job(c);
    c.job = std::async(std::launch::async, work);
    std::swap(c.raw[0], c.raw[1]);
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
    finish_job(c);
    if (c.taps.empty())
        die("the model has none of the tensors that `all` saves");
    for (const Tap & t : c.taps) {
        if (!t.n) {
            for (const std::string & s : c.seen)
                std::println(stderr, "{}", s);
            die("no tensor named " + t.name + ", the names above exist");
        }
        if (t.n != c.n)
            die(t.name + " does not have one row per token");
    }
    c.first = false;
}
