// needs no model, run with ctest --test-dir build
#include "hooks.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <print>
#include <random>
#include <ranges>
#include <sys/wait.h>
#include <unistd.h>

static int failed = 0;
static void expect(bool ok, const std::string & what) {
    std::println("{} {}", ok ? "ok  " : "FAIL", what);
    failed += !ok;
}

static bool dies(std::invocable auto f) {
    std::fflush(stdout);
    if (!fork()) {
        std::freopen("/dev/null", "w", stderr);
        f();
        _exit(0);
    }
    int st;
    wait(&st);
    return WIFEXITED(st) && WEXITSTATUS(st) == 1;
}

// what the first tap saved
static std::vector<float> values(const Cap & c) {
    const Tap & t = c.taps[0];
    std::vector<float> out(t.width * c.n);
    ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(t.rows.data()), out.data(),
                          out.size());
    return out;
}

static std::vector<float> capture(ggml_context * ctx, ggml_type type, std::vector<int64_t> ne,
                                  int repeats = 1, bool swap = false) {
    Cap c;
    parse_names(c, "x-1");
    c.n = 5;
    c.ub = 3;
    const int w = std::ranges::fold_left(ne, 1, std::multiplies());
    for (int first = 0; first < 5; first += 3)
        for (int r = 0; r < repeats; r++) {
            const int n = std::min(3, 5 - first);
            std::vector<int64_t> d = ne;
            d.push_back(n);
            ggml_tensor * t = ggml_new_tensor(ctx, type, d.size(), d.data());
            std::vector<float> f(w * n);
            for (int i = 0; i < n; i++)
                for (int j = 0; j < w; j++)
                    f[i * w + j] = 10 * (first + i) + j;
            if (type == GGML_TYPE_I32)
                std::ranges::copy(f, static_cast<int32_t *>(t->data));
            else if (type == GGML_TYPE_F16)
                ggml_fp32_to_fp16_row(f.data(), static_cast<ggml_fp16_t *>(t->data), f.size());
            else
                std::ranges::copy(f, static_cast<float *>(t->data));
            if (swap)
                t = ggml_transpose(ctx, t);
            t->buffer =
                ggml_backend_cpu_buffer_from_ptr(ggml_get_mem_buffer(ctx), ggml_get_mem_size(ctx));
            ggml_set_name(t, "x-1");
            if (on_eval(t, true, &c))
                on_eval(t, false, &c);
        }
    check_taps(c);
    return values(c);
}

// two texts with three tokens each, as in linear attention: [values, tokens, texts]
static bool by_text(ggml_context * ctx, int texts) {
    Cap c;
    parse_names(c, "x-1");
    c.n = c.ub = 6;
    c.texts = texts;
    ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 3, 2);
    const auto numbers = std::views::iota(0, 24);
    std::ranges::copy(numbers, static_cast<float *>(t->data));
    t->buffer = ggml_backend_cpu_buffer_from_ptr(ggml_get_mem_buffer(ctx), ggml_get_mem_size(ctx));
    ggml_set_name(t, "x-1");
    if (on_eval(t, true, &c))
        on_eval(t, false, &c);
    check_taps(c);
    return c.taps[0].width == 4 && std::ranges::equal(values(c), numbers);
}

int main() {
    ggml_context * ctx = ggml_init({1 << 20, nullptr, false});
    expect(dies([&] { by_text(ctx, 1); }), "rows: a text dimension without several texts");
    // OpenMP does not survive a fork, so everything that forks comes first
    expect(dies([&] { capture(ctx, GGML_TYPE_F32, {4}, 2); }), "rows: two tensors with one name");
    expect(dies([&] { capture(ctx, GGML_TYPE_F32, {4}, 1, true); }),
           "rows: tokens are not the last dimension");
    expect(dies([&] {
               Cap c;
               parse_names(c, "y");
               c.n = 1;
               check_taps(c);
           }),
           "rows: a name the model does not have");
    Cap names;
    parse_names(names, "l_out-3,all,result_norm");
    const auto & t = names.taps;
    expect(by_text(ctx, 2), "rows: several texts in one batch");
    expect(names.all && t.size() == 2 && t[0].name == "l_out-3" && t[1].name == "result_norm",
           "names: l_out-3,all,result_norm");
    for (const char * s : {"", ",", "a,,b", "a,a", "all,all"})
        expect(dies([&] {
                   Cap c;
                   parse_names(c, s);
               }),
               std::format("names: bad list '{}'", s));
    for (const char * s : {"", "abc", "3x", "3.5", "3000000000"})
        expect(dies([&] {
                   int x;
                   parse_number(s, x, "-n");
               }),
               std::format("numbers: bad number '{}'", s));
    int whole;
    float part;
    parse_number("-3", whole, "-n");
    parse_number("0.7", part, "-temp");
    expect(whole == -3 && part == 0.7f, "numbers: -3 and 0.7");

    // lengths and dot products survive on average, and a difference of sketches is exact
    double length = 0, dot = 0, gap = 0;
    const int d = 2048, tries = 400;
    std::mt19937 rng(0);
    std::normal_distribution<float> normal;
    for (int k = 0; k < tries; k++) {
        std::vector<float> x(d), y(d), z(d), sx(1 + SKETCH), sy(1 + SKETCH), sz(1 + SKETCH);
        for (int j = 0; j < d; j++) {
            x[j] = normal(rng), y[j] = x[j] / 2 + normal(rng);
            z[j] = x[j] - y[j];
        }
        sketch(x, sx);
        sketch(y, sy);
        sketch(z, sz);
        double xx = 0, xy = 0, sxx = 0, sxy = 0;
        for (int j = 0; j < d; j++)
            xx += x[j] * x[j], xy += x[j] * y[j];
        for (int j = 1; j <= SKETCH; j++) {
            sxx += sx[j] * sx[j], sxy += sx[j] * sy[j];
            gap = std::max(gap, std::fabs(double{sx[j]} - sy[j] - sz[j]));
        }
        length += sxx / xx / tries, dot += sxy / xy / tries;
        gap = std::max(gap, std::fabs(sx[0] - std::sqrt(xx)) / std::sqrt(xx));
    }
    expect(std::fabs(length - 1) < 0.05 && std::fabs(dot - 1) < 0.08 && gap < 1e-4,
           std::format("sketch: lengths {:.6f}, dot products {:.6f}, worst difference {:.6f}",
                       length, dot, gap));

    // several tokens at once take another path than one token
    const int many = 11;
    std::vector<float> x(many * d), together(many * (1 + SKETCH)), alone(together.size());
    for (float & v : x)
        v = normal(rng);
    sketch(x, together);
    for (int i = 0; i < many; i++)
        sketch(std::span(x).subspan(i * d, d),
               std::span(alone).subspan(i * (1 + SKETCH), 1 + SKETCH));
    expect(together == alone, "sketch: the same numbers for one token and for several");

    std::vector<llama_token> toks(100);
    std::ranges::iota(toks, 0);
    toks.insert(toks.end(), toks.begin() + 20, toks.begin() + 20 + REPEAT);
    expect(earlier_copy(toks, 10) == 20, "warning: the last tokens are a copy of earlier ones");
    expect(!earlier_copy(toks, 21), "warning: a copy of the prompt does not count");
    toks.back()++;
    expect(!earlier_copy(toks, 10), "warning: one token differs");
    expect(earlier_copy(std::vector<llama_token>(REPEAT + 1, 7), 0) == 0,
           "warning: one token over and over");

    std::vector<float> flat, wide;
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 4; j++)
            flat.push_back(10 * i + j);
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 8; j++)
            wide.push_back(10 * i + j);
    expect(capture(ctx, GGML_TYPE_F32, {4}) == flat, "rows: one vector per token");
    expect(capture(ctx, GGML_TYPE_F16, {4}) == flat, "rows: float16");
    expect(capture(ctx, GGML_TYPE_I32, {4}) == flat, "rows: integers, such as expert ids");
    expect(capture(ctx, GGML_TYPE_F32, {4, 2}) == wide, "rows: two parallel streams per token");
    return failed != 0;
}
