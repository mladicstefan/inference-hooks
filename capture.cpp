// capture: replay token ids through a qwen35 GGUF and save per-token internals.
//
// capture model.gguf ids.txt out.cap 15,31,47,62 [-ub 512] [-b 512] [-ngl -1] [-n GEN] [-temp T] [-seed S] [--no-cb] [-v]
//
// ids.txt: any text whose integers are the token ids (a JSON array works).
// out.cap: 64-byte header, then one fixed-size record per token, so numpy can memmap it (see read.py):
//   i32 token | i32 top_id[20] | f32 top_logprob[20] | f32 norm[3][n_layer] (attn, ffn, resid) | f16 resid[n_res][n_embd]
// Record i is the state after reading token i, so its top-20 predicts token i+1.
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static constexpr int K = 20, MAGIC = 0x50414351; // "QCAP"

// for the steps that run per tensor, row or token: splitting them must not add a call
#define INLINE [[gnu::always_inline]] static inline

[[noreturn, gnu::cold]] static void die(const std::string & s) { fprintf(stderr, "error: %s\n", s.c_str()); exit(1); }

// the three tensors added to / forming the residual in src/models/qwen35.cpp
enum Kind { ATTN, FFN, RESID, N_KIND, OTHER = -1 };

struct Head { int32_t token, top_id[K]; float top_lp[K]; };

// a record is Head | f32 norm[N_KIND][L] | f16 resid[res.size()][E]
struct Cap {
    int L, E;                      // number of layers, embedding size
    std::vector<int> res;          // layers whose full residual is kept
    size_t o_res, rs;              // offset of resid, record size
    std::vector<uint8_t> rec, raw; // records of the current batch, raw tensor bytes
    std::vector<float> f, prev, sum;
    std::vector<int> fill;         // rows received this batch, per [kind][layer]
    bool check = true;             // verify l_out[N] = l_out[N-1] + attn + ffn on the first batch
    double err = 0;
    long n_inf = 0;

    void set_layout() {
        o_res = sizeof(Head) + N_KIND*L*sizeof(float);
        rs    = o_res + res.size()*E*sizeof(ggml_fp16_t);
    }
    Head        & head (int i)                 { return *(Head *) (rec.data() + i*rs); }
    float       & norm (int i, Kind k, int il) { return ((float *) (rec.data() + i*rs + sizeof(Head)))[k*L + il]; }
    ggml_fp16_t * resid(int i, int slot)       { return (ggml_fp16_t *) (rec.data() + i*rs + o_res) + slot*E; }
};

INLINE Kind kind_of(const char * name, int & il) {
    static const struct { const char * pre; Kind kind; } T[] = {
        { "attn_output-", ATTN }, { "linear_attn_out-", ATTN }, { "ffn_out-", FFN }, { "l_out-", RESID } };
    for (const auto & t : T) {
        const size_t n = strlen(t.pre);
        if (strncmp(name, t.pre, n)) continue;
        char * end;
        il = strtol(name + n, &end, 10);
        return end != name + n && !*end ? t.kind : OTHER; // rejects "l_out-3 (view)" and the like
    }
    return OTHER;
}

// t as f32 in host memory, valid until the next call
INLINE const float * read_f32(Cap & c, const ggml_tensor * t) {
    c.raw.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, c.raw.data(), 0, c.raw.size());
    if (t->type == GGML_TYPE_F32) return (const float *) c.raw.data();
    c.f.resize(ggml_nelements(t)); // BF16/F16 activations; today llama.cpp forces F32 when cb_eval is set
    ggml_get_type_traits(t->type)->to_float(c.raw.data(), c.f.data(), c.f.size());
    return c.f.data();
}

INLINE float l2_norm(const float * x, int n) {
    double s = 0;
    #pragma omp simd reduction(+ : s)
    for (int j = 0; j < n; j++) s += (double) x[j]*x[j];
    return std::sqrt(s);
}

// returns how many values are not finite in f16: |x| > 65504, or NaN
INLINE long to_f16(const float * x, ggml_fp16_t * h, int n) {
    ggml_fp32_to_fp16_row(x, h, n);
    long n_inf = 0;
    for (int j = 0; j < n; j++) n_inf += (h[j] & 0x7c00) == 0x7c00;
    return n_inf;
}

// writes n rows of x into the records first, first + 1, ...
INLINE void store_rows(Cap & c, Kind k, int il, const float * x, int first, int n) {
    const auto slot = std::find(c.res.begin(), c.res.end(), il);
    const bool keep = k == RESID && slot != c.res.end();
    long n_inf = 0;
    #pragma omp parallel for reduction(+ : n_inf)
    for (int i = 0; i < n; i++) {
        const float * row = x + (size_t) i*c.E;
        c.norm(first + i, k, il) = l2_norm(row, c.E);
        if (keep) n_inf += to_f16(row, c.resid(first + i, slot - c.res.begin()), c.E);
    }
    c.n_inf += n_inf;
}

// l_out[il] = l_out[il-1] + attn + ffn; the tensors of a layer arrive in this order: ATTN, FFN, RESID
static void check_identity(Cap & c, Kind k, int il, const float * x, size_t N) {
    if (k == ATTN) c.sum.assign(x, x + N);
    if (k == FFN) for (size_t j = 0; j < N; j++) c.sum[j] += x[j];
    if (k != RESID) return;
    if (il > 0) {
        double d = 0, r = 0;
        for (size_t j = 0; j < N; j++) {
            const double e = x[j] - (double) c.prev[j] - c.sum[j];
            d += e*e;
            r += (double) x[j]*x[j];
        }
        const double e = d == 0 ? 0 : std::sqrt(d/r);
        c.err = std::max(c.err, std::isnan(e) ? INFINITY : e); // max() would drop a NaN
    }
    c.prev.assign(x, x + N);
}

static bool on_eval(ggml_tensor * t, bool ask, void * ud) {
    Cap & c = *(Cap *) ud;
    int il = -1;
    const Kind k = kind_of(t->name, il);
    // linear layers also have an "attn_output-N": the raw delta-net output [128, 48, n_tokens] before gate and projection
    if (ask) return k != OTHER && il < c.L && t->ne[0] == c.E;

    const int n = ggml_nelements(t) / c.E;
    int & fill = c.fill[k*c.L + il];
    if (!ggml_is_contiguous(t))                    die(std::string("unexpected layout of ") + t->name);
    if ((size_t) (fill + n)*c.rs > c.rec.size())   die(std::string("too many rows of ")     + t->name);

    const float * x = read_f32(c, t);
    store_rows(c, k, il, x, fill, n);
    if (c.check) check_identity(c, k, il, x, (size_t) n*c.E);
    fill += n;
    return true;
}

// the K largest of x, sorted; ties keep the lower id
INLINE void top_k(const float * x, int V, int32_t * id, float * top) {
    int n = 0;
    for (int v = 0; v < V; v++) {
        if (n == K && x[v] <= top[K - 1]) continue;
        int j = n < K ? n++ : K - 1;
        for (; j > 0 && top[j - 1] < x[v]; j--) { top[j] = top[j - 1]; id[j] = id[j - 1]; }
        top[j] = x[v]; id[j] = v;
    }
}

// top: logits from top_k -> log-probabilities over the whole vocabulary
INLINE void log_softmax(const float * x, int V, float * top) {
    const float m = top[0];
    double s = 0;
    for (int v = 0; v < V; v++) s += std::exp(x[v] - m);
    for (int j = 0; j < K; j++) top[j] -= m + std::log(s);
}

struct Args {
    const char * model, * ids, * out, * layers;
    int ub = 512, nb = 0, ngl = -1, gen = 0, seed = 0;
    float temp = 0;
    bool use_cb = true, verbose = false;
};

static Args parse_args(int argc, char ** argv) {
    if (argc < 5) die("usage: capture model.gguf ids.txt out.cap 15,31,47,62 [-ub N] [-b N] [-ngl N] [-n GEN] [-temp T] [-seed S] [--no-cb] [-v]");
    Args a;
    a.model = argv[1]; a.ids = argv[2]; a.out = argv[3]; a.layers = argv[4];
    for (int i = 5; i < argc; i++) {
        const std::string o = argv[i];
        auto val = [&] { if (++i >= argc) die("missing value for " + o); return argv[i]; };
        if      (o == "-ub")     a.ub = atoi(val());
        else if (o == "-b")      a.nb = atoi(val());
        else if (o == "-ngl")    a.ngl = atoi(val());
        else if (o == "-n")      a.gen = atoi(val());
        else if (o == "-temp")   a.temp = atof(val());
        else if (o == "-seed")   a.seed = atoi(val());
        else if (o == "--no-cb") a.use_cb = false; // timing baseline: norms and residuals stay 0
        else if (o == "-v")      a.verbose = true;
        else die("unknown option " + o);
    }
    a.nb = std::max(a.nb, a.ub);
    return a;
}

static std::vector<llama_token> read_tokens(const char * path) {
    std::ifstream in(path);
    const std::string txt((std::istreambuf_iterator<char>(in)), {});
    std::vector<llama_token> toks;
    for (const char * p = txt.c_str(); *p;) {
        if (*p >= '0' && *p <= '9') toks.push_back(strtol(p, (char **) &p, 10)); else p++;
    }
    if (toks.empty()) die("no token ids in " + std::string(path));
    return toks;
}

// integers separated by commas or spaces
static std::vector<int> parse_layers(const char * p, int L) {
    std::vector<int> res;
    while (*p) {
        char * end;
        const long il = strtol(p, &end, 10);
        const bool repeated = std::find(res.begin(), res.end(), il) != res.end(); // its second slot would stay zero
        if (end == p || il < 0 || il >= L || repeated || res.size() == 8) die("bad layer list");
        res.push_back(il);
        p = end + strspn(end, ", ");
    }
    return res;
}

static llama_sampler * make_sampler(float temp, int seed) {
    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (temp > 0) llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
    llama_sampler_chain_add(smpl, temp > 0 ? llama_sampler_init_dist(seed) : llama_sampler_init_greedy());
    return smpl;
}

static FILE * open_capture(const char * path, const Cap & c, int V) {
    FILE * out = fopen(path, "wb");
    if (!out) die("cannot open the output file");
    int32_t h[16] = { MAGIC, 1, c.E, c.L, K, (int) c.res.size(), (int) c.rs, V };
    std::copy(c.res.begin(), c.res.end(), h + 8);
    fwrite(h, sizeof h, 1, out);
    return out;
}

static void fill_batch(llama_batch_ext * batch, const std::vector<llama_token> & toks, size_t pos, int n) {
    llama_batch_ext_clear(batch);
    for (int i = 0; i < n; i++) {
        const llama_pos p = pos + i;
        if (llama_batch_ext_add_token(batch, 0, toks[p]) != i || !llama_batch_ext_set_pos(batch, i, &p) ||
            !llama_batch_ext_set_output_logits(batch, i, true)) die("cannot fill the batch"); // logits for ALL tokens: else the last layer is cropped
    }
}

// every tensor must have delivered exactly n rows, otherwise the names or the cropping changed
static void check_rows(const Cap & c, int n) {
    for (int i = 0; i < N_KIND*c.L; i++) if (c.fill[i] != n)
        die("kind " + std::to_string(i/c.L) + " layer " + std::to_string(i%c.L) + ": got " + std::to_string(c.fill[i]) + " rows, expected " + std::to_string(n));
}

static void store_heads(Cap & c, llama_context * ctx, const llama_token * toks, int n, int V) {
    std::vector<const float *> lg(n);
    for (int i = 0; i < n; i++) if (!(lg[i] = llama_get_logits_ith(ctx, i))) die("missing logits");
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        Head & h = c.head(i);
        h.token = toks[i];
        top_k(lg[i], V, h.top_id, h.top_lp);
        log_softmax(lg[i], V, h.top_lp);
    }
}

int main(int argc, char ** argv) {
    Args a = parse_args(argc, argv);
    std::vector<llama_token> toks = read_tokens(a.ids);

    if (!a.verbose) llama_log_set([](ggml_log_level l, const char * s, void *) { if (l == GGML_LOG_LEVEL_ERROR || l == GGML_LOG_LEVEL_WARN) fputs(s, stderr); }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = a.ngl;
    llama_model * model = llama_model_load_from_file(a.model, mp);
    if (!model) die("cannot load the model");
    const int V = llama_vocab_n_tokens(llama_model_get_vocab(model));

    Cap c;
    c.L = llama_model_n_layer(model); // trunk only, without the MTP block
    c.E = llama_model_n_embd(model);
    c.res = parse_layers(a.layers, c.L);
    c.set_layout();
    for (llama_token t : toks) if (t >= V) die("token id " + std::to_string(t) + " is outside the vocabulary");

    auto cp = llama_context_default_params();
    cp.n_ctx = toks.size() + a.gen; cp.n_batch = a.nb; cp.n_ubatch = a.ub;
    cp.n_threads = cp.n_threads_batch = omp_get_max_threads(); // same as our loops: two pools of different size fight (set OMP_NUM_THREADS)
    if (a.use_cb) { cp.cb_eval = on_eval; cp.cb_eval_user_data = &c; }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) die("cannot create the context");

    llama_sampler * smpl = make_sampler(a.temp, a.seed);
    FILE * out = open_capture(a.out, c, V);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    const int64_t t0 = ggml_time_us();
    int64_t t_dec = 0;
    for (size_t pos = 0; pos < toks.size();) {
        const int n = std::min<size_t>(a.nb, toks.size() - pos);
        c.rec.assign(n*c.rs, 0);
        c.fill.assign(N_KIND*c.L, 0);
        fill_batch(batch, toks, pos, n);

        const int64_t t1 = ggml_time_us();
        if (int e = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) die("decode failed: " + std::to_string(e)); // on_eval stores norms and residuals
        llama_synchronize(ctx);
        t_dec += ggml_time_us() - t1;

        if (a.use_cb) check_rows(c, n);
        c.check = false;
        store_heads(c, ctx, toks.data() + pos, n, V);
        if (fwrite(c.rec.data(), c.rs, n, out) != (size_t) n) die("write failed (disk full?)");
        pos += n;
        if (pos == toks.size() && a.gen > 0) { a.gen--; toks.push_back(llama_sampler_sample(smpl, ctx, -1)); } // live mode: one token per batch
    }
    if (fclose(out)) die("write failed (disk full?)");

    printf("%zu tokens, %zu B/token, layers=%d embd=%d vocab=%d ub=%d cb=%d | decode %.3f s, total %.3f s\n",
           toks.size(), c.rs, c.L, c.E, V, a.ub, a.use_cb, t_dec/1e6, (ggml_time_us() - t0)/1e6);
    if (a.use_cb) printf("identity l_out[N] = l_out[N-1] + attn + ffn: max relative error %.2e%s\n", c.err, c.err > 1e-4 ? "  <-- WRONG TENSORS, OR NaN/inf ACTIVATIONS?" : " (ok)");
    if (c.n_inf) printf("WARNING: %ld residual values overflowed float16 (|x| > 65504)\n", c.n_inf);
    return c.err > 1e-4;
}
