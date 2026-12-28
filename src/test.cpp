// needs no model; build with the build.sh command, using test.cpp
#define main capture_main
#include "capture.cpp"
#undef main
#include <cstring>
#include <functional>
#include <sys/wait.h>
#include <unistd.h>

static int failed = 0;
static void expect(bool ok, const std::string & what) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failed += !ok;
}

static bool dies(const std::function<void()> & f) {
    fflush(stdout);
    if (!fork()) {
        fclose(stderr);
        f();
        _exit(0);
    }
    int st;
    wait(&st);
    return st != 0;
}

static std::vector<float> capture(ggml_context * ctx, ggml_type type, std::vector<int64_t> ne,
                                  int repeats = 1, bool swap = false) {
    Cap c;
    c.taps = parse_names("x-1");
    c.n = 5;
    c.ub = 3;
    int w = 1;
    for (int64_t d : ne)
        w *= d;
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
                std::copy(f.begin(), f.end(), (int32_t *)t->data);
            else if (type == GGML_TYPE_F16)
                ggml_fp32_to_fp16_row(f.data(), (ggml_fp16_t *)t->data, f.size());
            else
                memcpy(t->data, f.data(), ggml_nbytes(t));
            if (swap)
                t = ggml_transpose(ctx, t);
            t->buffer =
                ggml_backend_cpu_buffer_from_ptr(ggml_get_mem_buffer(ctx), ggml_get_mem_size(ctx));
            ggml_set_name(t, "x-1");
            if (on_eval(t, true, &c))
                on_eval(t, false, &c);
        }
    check_taps(c);
    std::vector<float> out(c.taps[0].rows.size());
    ggml_fp16_to_fp32_row(c.taps[0].rows.data(), out.data(), out.size());
    return out;
}

int main() {
    ggml_context * ctx = ggml_init({1 << 20, nullptr, false});
    // OpenMP does not survive a fork, so everything that forks comes first
    expect(dies([&] { capture(ctx, GGML_TYPE_F32, {4}, 2); }), "rows: two tensors with one name");
    expect(dies([&] { capture(ctx, GGML_TYPE_F32, {4}, 1, true); }),
           "rows: tokens are not the last dimension");
    expect(dies([&] {
               Cap c;
               c.taps = parse_names("y");
               c.n = 1;
               check_taps(c);
           }),
           "rows: a name the model does not have");
    const auto t = parse_names("l_out-3,result_norm");
    expect(t.size() == 2 && t[0].name == "l_out-3" && t[1].name == "result_norm",
           "names: l_out-3,result_norm");
    for (const char * s : {"", ",", "a,,b", "a,a"})
        expect(dies([&] { parse_names(s); }), std::string("names: bad list '") + s + "'");

    std::vector<llama_token> toks;
    for (int i = 0; i < 100; i++)
        toks.push_back(i);
    toks.insert(toks.end(), toks.begin() + 20, toks.begin() + 20 + REPEAT);
    expect(earlier_copy(toks, 10) == 20, "warning: the last tokens are a copy of earlier ones");
    expect(earlier_copy(toks, 21) == -1, "warning: a copy of the prompt does not count");
    toks.back()++;
    expect(earlier_copy(toks, 10) == -1, "warning: one token differs");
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
