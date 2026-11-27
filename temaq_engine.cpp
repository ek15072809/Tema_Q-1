// TEMAQ int4 CPU engine.  Original MIT-licensed implementation.
// Build: g++ -O3 -march=native -fopenmp -std=c++17 -shared temaq_engine.cpp -o temaq_engine.dll
#include <windows.h>
#include <immintrin.h>
#include <omp.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <stdexcept>

#include "temaq_kernels.h"

static int g_pcore_threads = 0;
static DWORD_PTR g_pcore_mask = 0;
static float g_moe_scale_override = -1.0f;
static float g_domain_tau = 1.0f;

#ifdef TEMAQ_PROFILE
#include <chrono>
static double g_prof[6];
static inline double prof_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
#endif

static void init_f16() { init_f16_lut(); }

struct Tensor {
    std::string dtype;
    std::vector<int> shape;
    size_t start = 0, end = 0;
    const uint8_t* ptr = nullptr;
};

struct QLinear {
    const uint8_t* q = nullptr;
    const uint16_t* s = nullptr;
    int out = 0, in = 0, group = 64;
};

// (quantize_x16 / dot_i8_xq live in temaq_kernels.h)

// Preallocated per-model scratch.  Layers run sequentially, so one shared
// set of buffers is safe and keeps the token loop allocation-free.
struct Scratch {
    std::vector<float> x, h, op, ffn_in, ffn_out, g1, g3, act;   // step
    std::vector<float> q, k, v, g, ao, scores;                   // attention
    std::vector<float> bc, ccy;                                  // conv
    std::vector<float> xd, xe, tmp, mout, rl, gu_all, hh_all, dn_all;  // moe
    std::vector<int16_t> xq;                                     // quantized GEMV inputs
    std::vector<float> xs;
    std::vector<int16_t> xqh;                                    // per-expert hh (down proj)
    std::vector<float> xsh;
    std::vector<int> idx;
};

struct Layer {
    bool is_att = false;
    const uint16_t *op_norm = nullptr, *ffn_norm = nullptr, *post_op = nullptr, *post_ffn = nullptr;
    QLinear q, k, v, o, gate;
    const uint16_t *q_norm = nullptr, *k_norm = nullptr;
    QLinear conv_in, conv_out;
    const uint16_t* conv_w = nullptr;
    QLinear w1, w2, w3;
    bool has_moe = false;
    QLinear gate_up, down;
    const uint16_t *dom_w = nullptr, *dom_b = nullptr, *router_mean = nullptr;
    const uint16_t* router_w = nullptr;
    const uint16_t* router_b = nullptr;
    const uint16_t* moe_scale = nullptr;
    const uint16_t* moe_gain = nullptr;   // optional [D, H] per-domain junction gains
    bool has_gain = false;
    int gain_domains = 1;                 // rows of moe_gain (1 = shared gain)
    int E = 0;
    std::vector<float> kcache, vcache, conv_state;
};

struct Model {
    HANDLE file = INVALID_HANDLE_VALUE, map = nullptr;
    const uint8_t* base = nullptr;
    size_t size = 0;
    std::unordered_map<std::string, Tensor> tensors;
    int n_layers = 24, hidden = 2048, vocab = 128000, heads = 16, kv_heads = 4, head_dim = 128, inter = 7680;
    int topk = 8, max_seq = 2048;
    float router_input_scale = 1.3f;
    float expert_input_scale = 1.3f;
    std::vector<float> is_att, num_exp, rms_y;
    float gain_mode = 0.0f;   // 0 = legacy std-norm, 1 = shared pwc gain, 2 = per-domain gain
    int n_dom = 4;            // junction domains (rows of domain_classifier / scale)
    bool ffn_float = false;   // debug: use the int4 float path for the host FFN
    std::vector<Layer> layers;
    const uint16_t *embed = nullptr, *final_norm = nullptr;
    std::vector<float> logits;
    Scratch sb;
};

static void die(const std::string& s) { fprintf(stderr, "temaq: %s\n", s.c_str()); }

static std::string slurp_header(const uint8_t* p, size_t n) {
    return std::string((const char*)p, n);
}

static void parse_json_header(Model& m, size_t hlen) {
    const char* p = (const char*)m.base + 8;
    const char* end = p + hlen;
    auto skip_ws = [&](const char*& q) { while (q < end && (*q == ' ' || *q == '\n' || *q == '\r' || *q == '\t')) ++q; };
    auto read_string = [&](const char*& q) {
        if (*q != '"') throw std::runtime_error("expected string");
        ++q;
        const char* s = q;
        while (q < end && *q != '"') ++q;
        std::string r(s, q - s);
        ++q;
        return r;
    };
    auto read_int = [&](const char*& q) -> int64_t {
        skip_ws(q);
        bool neg = false;
        if (*q == '-') { neg = true; ++q; }
        int64_t v = 0;
        while (q < end && *q >= '0' && *q <= '9') { v = v * 10 + (*q - '0'); ++q; }
        return neg ? -v : v;
    };
    skip_ws(p);
    if (*p != '{') throw std::runtime_error("bad header");
    ++p;
    while (p < end) {
        skip_ws(p);
        if (*p == '}') break;
        std::string name = read_string(p);
        skip_ws(p); if (*p != ':') throw std::runtime_error("bad object"); ++p;
        skip_ws(p); if (*p != '{') throw std::runtime_error("bad tensor object"); ++p;
        Tensor t;
        while (p < end) {
            skip_ws(p);
            if (*p == '}') { ++p; break; }
            std::string key = read_string(p);
            skip_ws(p); if (*p != ':') throw std::runtime_error("bad field"); ++p;
            skip_ws(p);
            if (key == "dtype") {
                t.dtype = read_string(p);
            } else if (key == "shape") {
                if (*p != '[') throw std::runtime_error("bad shape"); ++p;
                skip_ws(p);
                while (p < end && *p != ']') {
                    t.shape.push_back((int)read_int(p));
                    skip_ws(p);
                    if (*p == ',') ++p;
                }
                if (*p == ']') ++p;
            } else if (key == "data_offsets") {
                if (*p != '[') throw std::runtime_error("bad offsets"); ++p;
                t.start = (size_t)read_int(p);
                skip_ws(p); if (*p == ',') ++p;
                t.end = (size_t)read_int(p);
                skip_ws(p); if (*p == ']') ++p;
            } else {
                // skip unknown value
                int depth = 0;
                while (p < end) {
                    if (*p == '"') { read_string(p); continue; }
                    if (*p == '[' || *p == '{') { ++depth; ++p; continue; }
                    if (*p == ']' || *p == '}') { if (depth == 0) break; --depth; ++p; continue; }
                    if (*p == ',' && depth == 0) { ++p; break; }
                    ++p;
                }
            }
            skip_ws(p);
            if (*p == ',') ++p;
        }
        t.ptr = m.base + 8 + hlen + t.start;
        m.tensors[name] = t;
        skip_ws(p);
        if (*p == ',') ++p;
    }
}

static const Tensor& get_t(Model& m, const std::string& name) {
    auto it = m.tensors.find(name);
    if (it == m.tensors.end()) throw std::runtime_error("missing tensor " + name);
    return it->second;
}

static const uint16_t* get_f16(Model& m, const std::string& name) {
    return (const uint16_t*)get_t(m, name).ptr;
}

static const uint16_t* try_f16(Model& m, const std::string& name, bool& ok) {
    auto it = m.tensors.find(name);
    if (it == m.tensors.end()) { ok = false; return nullptr; }
    ok = true;
    return (const uint16_t*)it->second.ptr;
}

static QLinear get_qlinear(Model& m, const std::string& name) {
    const Tensor& q = get_t(m, name + ".qweight");
    const Tensor& s = get_t(m, name + ".scales");
    QLinear l;
    l.q = q.ptr;
    l.s = (const uint16_t*)s.ptr;
    l.out = q.shape[0];
    l.in = q.shape[1] * 2;
    l.group = l.in / s.shape[1];
    return l;
}

static void gemv_q(const QLinear& l, const float* x, float* y) {
    if (l.out >= 256) {
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < l.out; ++o) {
            y[o] = dot_int4_row(l.q + (size_t)o * (l.in / 2), l.s + (size_t)o * (l.in / l.group), x, l.in, l.group);
        }
    } else {
        for (int o = 0; o < l.out; ++o) {
            y[o] = dot_int4_row(l.q + (size_t)o * (l.in / 2), l.s + (size_t)o * (l.in / l.group), x, l.in, l.group);
        }
    }
}

static void gemv_q_serial(const QLinear& l, const float* x, float* y) {
    for (int o = 0; o < l.out; ++o) {
        y[o] = dot_int4_row(l.q + (size_t)o * (l.in / 2), l.s + (size_t)o * (l.in / l.group), x, l.in, l.group);
    }
}

// int4 GEMV against a per-group int16-quantized activation (madd kernel).
static void gemv_qm(const QLinear& l, const int16_t* xq, const float* xs, float* y) {
    if (l.out >= 256) {
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < l.out; ++o) {
            y[o] = dot_i4m(l.q + (size_t)o * (l.in / 2), l.s + (size_t)o * (l.in / l.group),
                           xq, xs, l.in, l.group);
        }
    } else {
        for (int o = 0; o < l.out; ++o) {
            y[o] = dot_i4m(l.q + (size_t)o * (l.in / 2), l.s + (size_t)o * (l.in / l.group),
                           xq, xs, l.in, l.group);
        }
    }
}

static void gemv_qm_serial(const QLinear& l, const int16_t* xq, const float* xs, float* y) {
    for (int o = 0; o < l.out; ++o) {
        y[o] = dot_i4m(l.q + (size_t)o * (l.in / 2), l.s + (size_t)o * (l.in / l.group),
                       xq, xs, l.in, l.group);
    }
}

static void gemv_qm_range(const QLinear& l, const int16_t* xq, const float* xs, float* y, int r0, int r1) {
    for (int o = r0; o < r1; ++o) {
        y[o] = dot_i4m(l.q + (size_t)o * (l.in / 2), l.s + (size_t)o * (l.in / l.group),
                       xq, xs, l.in, l.group);
    }
}

static void gemv_q_range(const QLinear& l, const float* x, float* y, int r0, int r1) {
    for (int o = r0; o < r1; ++o) {
        y[o] = dot_int4_row(l.q + (size_t)o * (l.in / 2), l.s + (size_t)o * (l.in / l.group), x, l.in, l.group);
    }
}

static void gemv_f16(const uint16_t* w, int out, int in, const float* x, float* y) {
    if (out >= 256) {
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < out; ++o) y[o] = dot_f16(w + (size_t)o * in, x, in);
    } else {
        for (int o = 0; o < out; ++o) y[o] = dot_f16(w + (size_t)o * in, x, in);
    }
}

static void rmsnorm(float* out, const float* x, const uint16_t* w, int n, float eps = 1e-5f) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / n + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * h2f(w[i]);
}

static inline float silu(float x) { return x / (1.0f + expf(-x)); }

static void rope(float* v, int pos, bool full) {
    int nfreq = full ? 32 : 64;
    float theta = full ? 1000000.0f : 10000.0f;
    for (int j = 0; j < nfreq; ++j) {
        float ang = pos / powf(theta, (2.0f * j) / 128.0f);
        float c = cosf(ang), s = sinf(ang);
        float a = v[j], b = v[j + 64];
        v[j] = a * c - b * s;
        v[j + 64] = b * c + a * s;
    }
}

static inline float dot_f32(const float* a, const float* b, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float s = hsum256(acc);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

static void attention(Model& m, Layer& l, const float* h, int pos, float* out, Scratch& s) {
    int H = m.hidden, nh = m.heads, nkv = m.kv_heads, hd = m.head_dim;
    float* q = s.q.data(); float* k = s.k.data(); float* v = s.v.data();
    float* g = s.g.data();
    quantize_x16(h, H, 64, s.xq.data(), s.xs.data());
    gemv_qm(l.q, s.xq.data(), s.xs.data(), q);
    gemv_qm(l.k, s.xq.data(), s.xs.data(), k);
    gemv_qm(l.v, s.xq.data(), s.xs.data(), v);
    gemv_qm(l.gate, s.xq.data(), s.xs.data(), g);
    // full_attention is every fourth layer starting at index 2
    int li = (int)(&l - m.layers.data());
    bool full = (li % 4 == 2);
    for (int i = 0; i < nh; ++i) {
        float* qh = q + i * hd;
        rmsnorm(qh, qh, l.q_norm, hd);
        rope(qh, pos, full);
    }
    for (int i = 0; i < nkv; ++i) {
        float* kh = k + i * hd;
        rmsnorm(kh, kh, l.k_norm, hd);
        rope(kh, pos, full);
    }
    // store k/v
    int row = pos;
    float* krow = l.kcache.data() + (size_t)row * nkv * hd;
    float* vrow = l.vcache.data() + (size_t)row * nkv * hd;
    memcpy(krow, k, sizeof(float) * nkv * hd);
    memcpy(vrow, v, sizeof(float) * nkv * hd);
    int start = full ? 0 : std::max(0, pos - 255);
    float* scores = s.scores.data();
    float* ao = s.ao.data();
    for (int hh = 0; hh < nh; ++hh) {
        int kvh = hh / (nh / nkv);
        float* qh = q + hh * hd;
        float mx = -1e30f;
        for (int t = start; t <= pos; ++t) {
            const float* kr = l.kcache.data() + (size_t)t * nkv * hd + kvh * hd;
            float sc = dot_f32(qh, kr, hd) * 0.08838834764831845f; // 1/sqrt(128)
            scores[t - start] = sc;
            if (sc > mx) mx = sc;
        }
        float sum = 0.0f;
        for (int t = start; t <= pos; ++t) { float& e = scores[t - start]; e = expf(e - mx); sum += e; }
        float inv = 1.0f / sum;
        float gate = 1.0f / (1.0f + expf(-g[hh]));
        float* aoh = ao + hh * hd;
        std::fill(aoh, aoh + hd, 0.0f);
        for (int t = start; t <= pos; ++t) {
            float w = scores[t - start] * inv * gate;
            const float* vr = l.vcache.data() + (size_t)t * nkv * hd + kvh * hd;
            __m256 wv = _mm256_set1_ps(w);
            for (int d = 0; d < hd; d += 8) {
                __m256 av = _mm256_loadu_ps(aoh + d);
                av = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vr + d), av);
                _mm256_storeu_ps(aoh + d, av);
            }
        }
    }
    quantize_x16(ao, H, 64, s.xq.data(), s.xs.data());
    gemv_qm(l.o, s.xq.data(), s.xs.data(), out);
}

static void conv_op(Model& m, Layer& l, const float* h, float* out, Scratch& s) {
    int H = m.hidden;
    float* bc = s.bc.data();
    quantize_x16(h, H, 64, s.xq.data(), s.xs.data());
    gemv_qm(l.conv_in, s.xq.data(), s.xs.data(), bc);
    float* cy = s.ccy.data();
    const float* B = bc;
    const float* C = bc + H;
    const float* X = bc + 2 * H;
    for (int c = 0; c < H; ++c) {
        float hv = B[c] * X[c];
        float* st = l.conv_state.data() + c * 6;
        const uint16_t* w = l.conv_w + c * 7;
        float acc = 0.0f;
        for (int k = 0; k < 6; ++k) acc += h2f(w[k]) * st[k];
        acc += h2f(w[6]) * hv;
        for (int k = 0; k < 5; ++k) st[k] = st[k + 1];
        st[5] = hv;
        cy[c] = C[c] * acc;
    }
    quantize_x16(cy, H, 64, s.xq.data(), s.xs.data());
    gemv_qm(l.conv_out, s.xq.data(), s.xs.data(), out);
}

static void moe_op(Model& m, Layer& l, int li, const float* ffn_in, float* x, Scratch& s) {
    int H = m.hidden;
    float ss = 0.0f;
    for (int i = 0; i < H; ++i) ss += ffn_in[i] * ffn_in[i];
    float inv = 1.0f / sqrtf(ss / H + 1e-6f);
    float* xd = s.xd.data(); float* xe = s.xe.data(); float* tmp = s.tmp.data();
    for (int i = 0; i < H; ++i) {
        float v = ffn_in[i] * inv;
        xd[i] = v * m.router_input_scale;
        xe[i] = v * m.expert_input_scale;
    }
    const int D = m.n_dom;
    float dom[8], mx = -1e30f;
    for (int g = 0; g < D; ++g) {
        dom[g] = dot_f16(l.dom_w + (size_t)g * H, xd, H) + h2f(l.dom_b[g]);
        if (g_domain_tau != 1.0f) dom[g] /= g_domain_tau;
        if (dom[g] > mx) mx = dom[g];
    }
    float ds = 0.0f;
    for (int g = 0; g < D; ++g) { dom[g] = expf(dom[g] - mx); ds += dom[g]; }
    for (int g = 0; g < D; ++g) dom[g] /= ds;
    for (int i = 0; i < H; ++i) tmp[i] = xd[i] - h2f(l.router_mean[i]);
    float* rl = s.rl.data();
    gemv_f16(l.router_w, l.E, H, tmp, rl);
    int* idx = s.idx.data();
    for (int i = 0; i < l.E; ++i) idx[i] = i;
    std::partial_sort(idx, idx + m.topk, idx + l.E, [&](int a, int b) { return rl[a] > rl[b]; });
    float tv[8], tw[8], tmax = -1e30f;
    for (int k = 0; k < m.topk; ++k) { tv[k] = rl[idx[k]]; if (tv[k] > tmax) tmax = tv[k]; }
    float ts = 0.0f;
    for (int k = 0; k < m.topk; ++k) { tw[k] = expf(tv[k] - tmax); ts += tw[k]; }
    for (int k = 0; k < m.topk; ++k) tw[k] /= ts;
    quantize_x16(xe, H, 64, s.xq.data(), s.xs.data());
    float* mout = s.mout.data();
    std::fill(mout, mout + H, 0.0f);
    float* gu_all = s.gu_all.data();
    float* hh_all = s.hh_all.data();
    float* dn_all = s.dn_all.data();
    const int GU_BLOCKS = 4, DN_BLOCKS = 4;
    // phase 1: expert gate_up, row-block tasks for a better thread mix
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < m.topk * GU_BLOCKS; ++t) {
        int k = t / GU_BLOCKS, blk = t % GU_BLOCKS;
        int rows = 1024 / GU_BLOCKS;
        int r0 = blk * rows, r1 = r0 + rows;
        int e = idx[k];
        QLinear eg = l.gate_up;
        eg.q += (size_t)e * 1024 * (eg.in / 2);
        eg.s += (size_t)e * 1024 * (eg.in / eg.group);
        gemv_qm_range(eg, s.xq.data(), s.xs.data(), gu_all + (size_t)k * 1024, r0, r1);
    }
    for (int k = 0; k < m.topk; ++k) {
        const float* gu = gu_all + (size_t)k * 1024;
        float* hh = hh_all + (size_t)k * 512;
        for (int j = 0; j < 512; ++j) hh[j] = silu(gu[j]) * gu[512 + j];
        quantize_x16(hh, 512, 64, s.xqh.data() + (size_t)k * 512, s.xsh.data() + (size_t)k * 8);
    }
    // phase 2: expert down, row-block tasks
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < m.topk * DN_BLOCKS; ++t) {
        int k = t / DN_BLOCKS, blk = t % DN_BLOCKS;
        int rows = H / DN_BLOCKS;
        int r0 = blk * rows, r1 = r0 + rows;
        int e = idx[k];
        QLinear ed = l.down;
        ed.q += (size_t)e * 2048 * (ed.in / 2);
        ed.s += (size_t)e * 2048 * (ed.in / ed.group);
        gemv_qm_range(ed, s.xqh.data() + (size_t)k * 512, s.xsh.data() + (size_t)k * 8,
                      dn_all + (size_t)k * H, r0, r1);
    }
    for (int k = 0; k < m.topk; ++k) {
        const float* dn = dn_all + (size_t)k * H;
        float w = tw[k];
        for (int i = 0; i < H; ++i) mout[i] += dn[i] * w;
    }
    float sc = 0.0f;
    for (int g = 0; g < D; ++g) sc += dom[g] * h2f(l.moe_scale[g]);
    if (g_moe_scale_override >= 0.0f) sc = g_moe_scale_override;
    if (l.has_gain && m.gain_mode >= 1.5f && l.gain_domains > 1) {
        // Learned per-domain junction (mode 2): each domain has its own
        // per-channel gain; the token's domain mixture picks the blend and
        // the domain-softmax scale weights it.  out += b * gdom * s_eff.
        const uint16_t* gn = l.moe_gain;
        const int G = (l.gain_domains <= D) ? l.gain_domains : D;
        for (int i = 0; i < H; ++i) {
            float gd = 0.0f;
            for (int g = 0; g < G; ++g) gd += dom[g] * h2f(gn[(size_t)g * H + i]);
            x[i] += mout[i] * (sc * gd);
        }
    } else if (l.has_gain && m.gain_mode >= 0.5f) {
        // Learned junction (pwc): the per-channel gain multiplies the branch
        // and the full domain-softmax scale weights it.  out += b * g * s_eff.
        const uint16_t* gn = l.moe_gain;
        for (int i = 0; i < H; ++i) x[i] += mout[i] * (sc * h2f(gn[i]));
    } else {
        // fuse-1-Lite style stability: normalize the summed branch to the host
        // layer's FFN activation std (ratio clamped to 2.0) before the scale.
        float oss = 0.0f;
        for (int i = 0; i < H; ++i) oss += mout[i] * mout[i];
        float ofac = m.rms_y[li] / sqrtf(oss / H + 1e-8f);
        if (ofac > 2.0f) ofac = 2.0f;
        for (int i = 0; i < H; ++i) x[i] += mout[i] * (ofac * sc);
    }
}

static void detect_pcores() {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return;
    std::vector<BYTE> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
            (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data(), &len)) return;
    BYTE maxeff = 0;
    bool any = false;
    DWORD off = 0;
    while (off < len) {
        auto* e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
        if (e->Relationship == RelationProcessorCore) {
            BYTE eff = e->Processor.EfficiencyClass;
            if (!any || eff > maxeff) { maxeff = eff; any = true; }
        }
        off += e->Size;
    }
    if (!any) return;
    DWORD_PTR mask = 0;
    int count = 0;
    off = 0;
    while (off < len) {
        auto* e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
        if (e->Relationship == RelationProcessorCore && e->Processor.EfficiencyClass == maxeff) {
            for (WORD g = 0; g < e->Processor.GroupCount; ++g) {
                const GROUP_AFFINITY& ga = e->Processor.GroupMask[g];
                if (ga.Group == 0) {
                    DWORD_PTR m = (DWORD_PTR)ga.Mask;
                    while (m) { m &= m - 1; ++count; }
                    mask |= (DWORD_PTR)ga.Mask;
                }
            }
        }
        off += e->Size;
    }
    if (mask && count > 0 && count < (int)omp_get_num_procs()) {
        g_pcore_mask = mask;
        g_pcore_threads = count;
    }
}

static void alloc_scratch(Model& m) {
    int H = m.hidden;
    Scratch& s = m.sb;
    s.x.assign(H, 0.f); s.h.assign(H, 0.f); s.op.assign(H, 0.f);
    s.ffn_in.assign(H, 0.f); s.ffn_out.assign(H, 0.f);
    s.g1.assign(m.inter, 0.f); s.g3.assign(m.inter, 0.f); s.act.assign(m.inter, 0.f);
    s.q.assign(H, 0.f); s.k.assign(m.kv_heads * m.head_dim, 0.f);
    s.v.assign(m.kv_heads * m.head_dim, 0.f); s.g.assign(m.heads, 0.f);
    s.ao.assign(H, 0.f); s.scores.assign((size_t)m.max_seq + 1, 0.f);
    s.bc.assign(3 * H, 0.f); s.ccy.assign(H, 0.f);
    s.xd.assign(H, 0.f); s.xe.assign(H, 0.f); s.tmp.assign(H, 0.f); s.mout.assign(H, 0.f);
    s.xq.assign(std::max(H, m.inter), 0);
    s.xs.assign(std::max(H, m.inter) / 64 + 1, 0.f);
    s.xqh.assign((size_t)m.topk * 512, 0);
    s.xsh.assign((size_t)m.topk * 8, 0.f);
    int E = 0;
    for (auto& l : m.layers) E = std::max(E, l.E);
    s.rl.assign(std::max(E, 1), 0.f); s.idx.assign(std::max(E, 1), 0);
    s.gu_all.assign((size_t)m.topk * 1024, 0.f);
    s.hh_all.assign((size_t)m.topk * 512, 0.f);
    s.dn_all.assign((size_t)m.topk * H, 0.f);
}

static bool load_model(Model& m, const char* path) {
    init_f16();
    m.file = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (m.file == INVALID_HANDLE_VALUE) { die("cannot open model"); return false; }
    LARGE_INTEGER sz; GetFileSizeEx(m.file, &sz); m.size = (size_t)sz.QuadPart;
    m.map = CreateFileMappingA(m.file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m.map) { die("cannot map model"); return false; }
    m.base = (const uint8_t*)MapViewOfFile(m.map, FILE_MAP_READ, 0, 0, 0);
    if (!m.base) { die("cannot map view"); return false; }
    uint64_t hlen = *(const uint64_t*)m.base;
    parse_json_header(m, (size_t)hlen);
    m.embed = get_f16(m, "model.embed_tokens.weight");
    m.final_norm = get_f16(m, "model.embedding_norm.weight");
    auto meta = [&](const std::string& n) { return get_f16(m, n); };
    const uint16_t* ia = meta("temaq.is_attention");
    const uint16_t* ne = meta("temaq.moe_num_experts");
    const uint16_t* ry = meta("temaq.moe_rms_y");
    m.topk = (int)h2f(meta("temaq.moe_top_k")[0]);
    m.router_input_scale = 1.3f;
    m.expert_input_scale = h2f(meta("temaq.moe_input_scale")[0]);
    {
        bool ok = false;
        const uint16_t* gm = try_f16(m, "temaq.moe_gain_mode", ok);
        if (ok) m.gain_mode = h2f(gm[0]);
    }
    m.ffn_float = getenv("TEMAQ_FFN_FLOAT") != nullptr;
    m.rms_y.resize(m.n_layers);
    for (int i = 0; i < m.n_layers; ++i) m.rms_y[i] = h2f(ry[i]);
    m.layers.resize(m.n_layers);
    for (int i = 0; i < m.n_layers; ++i) {
        Layer& l = m.layers[i];
        std::string p = "model.layers." + std::to_string(i) + ".";
        l.is_att = h2f(ia[i]) > 0.5f;
        l.op_norm = get_f16(m, p + "operator_norm.weight");
        l.ffn_norm = get_f16(m, p + "ffn_norm.weight");
        l.post_op = get_f16(m, p + "post_operator_norm.weight");
        l.post_ffn = get_f16(m, p + "post_ffn_norm.weight");
        l.w1 = get_qlinear(m, p + "feed_forward.w1.weight");
        l.w2 = get_qlinear(m, p + "feed_forward.w2.weight");
        l.w3 = get_qlinear(m, p + "feed_forward.w3.weight");
        if (l.is_att) {
            l.q = get_qlinear(m, p + "self_attn.q_proj.weight");
            l.k = get_qlinear(m, p + "self_attn.k_proj.weight");
            l.v = get_qlinear(m, p + "self_attn.v_proj.weight");
            l.o = get_qlinear(m, p + "self_attn.o_proj.weight");
            l.gate = get_qlinear(m, p + "self_attn.gate_proj.weight");
            l.q_norm = get_f16(m, p + "self_attn.q_norm.weight");
            l.k_norm = get_f16(m, p + "self_attn.k_norm.weight");
            l.kcache.assign((size_t)m.max_seq * m.kv_heads * m.head_dim, 0.0f);
            l.vcache.assign((size_t)m.max_seq * m.kv_heads * m.head_dim, 0.0f);
        } else {
            l.conv_in = get_qlinear(m, p + "conv.in_proj.weight");
            l.conv_out = get_qlinear(m, p + "conv.out_proj.weight");
            l.conv_w = get_f16(m, p + "conv.conv.weight");
            l.conv_state.assign((size_t)m.hidden * 6, 0.0f);
        }
        int E = (int)h2f(ne[i]);
        if (E > 0) {
            l.has_moe = true;
            l.E = E;
            const Tensor& gq = get_t(m, p + "moe.gate_up.qweight");
            const Tensor& gs = get_t(m, p + "moe.gate_up.scales");
            l.gate_up.q = gq.ptr;
            l.gate_up.s = (const uint16_t*)gs.ptr;
            l.gate_up.out = gq.shape[1];
            l.gate_up.in = gq.shape[2] * 2;
            l.gate_up.group = l.gate_up.in / gs.shape[2];
            const Tensor& dq = get_t(m, p + "moe.down.qweight");
            const Tensor& ds = get_t(m, p + "moe.down.scales");
            l.down.q = dq.ptr;
            l.down.s = (const uint16_t*)ds.ptr;
            l.down.out = dq.shape[1];
            l.down.in = dq.shape[2] * 2;
            l.down.group = l.down.in / ds.shape[2];
            l.dom_w = get_f16(m, p + "moe.domain_classifier");
            l.dom_b = get_f16(m, p + "moe.domain_bias");
            l.router_mean = get_f16(m, p + "moe.router_mean");
            l.router_w = get_f16(m, p + "moe.router_weight");
            l.router_b = get_f16(m, p + "moe.router_bias");
            l.moe_scale = get_f16(m, p + "moe.scale");
            m.n_dom = (int)get_t(m, p + "moe.domain_classifier").shape[0];
            bool ok = false;
            l.moe_gain = try_f16(m, p + "moe.gain", ok);
            l.has_gain = ok;
            l.gain_domains = 1;
            if (ok) {
                const Tensor& gt = get_t(m, p + "moe.gain");
                if (gt.shape.size() == 2) l.gain_domains = gt.shape[0];
            }
        }
    }
    m.logits.assign(m.vocab, 0.0f);
    alloc_scratch(m);
    return true;
}

static void reset_model(Model& m) {
    for (auto& l : m.layers) {
        std::fill(l.kcache.begin(), l.kcache.end(), 0.0f);
        std::fill(l.vcache.begin(), l.vcache.end(), 0.0f);
        std::fill(l.conv_state.begin(), l.conv_state.end(), 0.0f);
    }
}

static const float* step_model(Model& m, int token, int pos, int want_logits) {
    if (pos < 0 || pos >= m.max_seq) return nullptr;
    int H = m.hidden;
    Scratch& s = m.sb;
    float* x = s.x.data(); float* h = s.h.data(); float* op = s.op.data();
    float* ffn_in = s.ffn_in.data(); float* ffn_out = s.ffn_out.data();
    float* g1 = s.g1.data(); float* g3 = s.g3.data(); float* act = s.act.data();
    for (int i = 0; i < H; ++i) x[i] = h2f(m.embed[(size_t)token * H + i]);
    for (int li = 0; li < m.n_layers; ++li) {
        Layer& l = m.layers[li];
        rmsnorm(h, x, l.op_norm, H);
#ifdef TEMAQ_PROFILE
        double t0 = prof_now();
#endif
        if (l.is_att) attention(m, l, h, pos, op, s);
        else conv_op(m, l, h, op, s);
#ifdef TEMAQ_PROFILE
        g_prof[0] += prof_now() - t0;
#endif
        rmsnorm(op, op, l.post_op, H);
        for (int i = 0; i < H; ++i) x[i] += op[i];
        rmsnorm(ffn_in, x, l.ffn_norm, H);
#ifdef TEMAQ_PROFILE
        t0 = prof_now();
#endif
        if (m.ffn_float) {
            gemv_q(l.w1, ffn_in, g1);
            gemv_q(l.w3, ffn_in, g3);
            for (int i = 0; i < m.inter; ++i) act[i] = silu(g1[i]) * g3[i];
            gemv_q(l.w2, act, ffn_out);
        } else {
            quantize_x16(ffn_in, H, 64, s.xq.data(), s.xs.data());
            gemv_qm(l.w1, s.xq.data(), s.xs.data(), g1);
            gemv_qm(l.w3, s.xq.data(), s.xs.data(), g3);
            for (int i = 0; i < m.inter; ++i) act[i] = silu(g1[i]) * g3[i];
            // w2 input is the silu activation (fresh values) -> re-quantize
            quantize_x16(act, m.inter, 64, s.xq.data(), s.xs.data());
            gemv_qm(l.w2, s.xq.data(), s.xs.data(), ffn_out);
        }
#ifdef TEMAQ_PROFILE
        g_prof[1] += prof_now() - t0;
#endif
        rmsnorm(ffn_out, ffn_out, l.post_ffn, H);
        for (int i = 0; i < H; ++i) x[i] += ffn_out[i];
        if (l.has_moe) {
#ifdef TEMAQ_PROFILE
            t0 = prof_now();
#endif
            moe_op(m, l, li, ffn_in, x, s);
#ifdef TEMAQ_PROFILE
            g_prof[2] += prof_now() - t0;
#endif
        }
    }
    rmsnorm(x, x, m.final_norm, H);
    if (!want_logits) return nullptr;
#ifdef TEMAQ_PROFILE
    double tl = prof_now();
#endif
    #pragma omp parallel for schedule(static)
    for (int v = 0; v < m.vocab; ++v) {
        m.logits[v] = dot_f16(m.embed + (size_t)v * H, x, H);
    }
#ifdef TEMAQ_PROFILE
    g_prof[3] += prof_now() - tl;
#endif
    return m.logits.data();
}

extern "C" {
__declspec(dllexport) void* temaq_load(const char* path) {
    try {
        detect_pcores();
        if (g_pcore_mask) SetProcessAffinityMask(GetCurrentProcess(), g_pcore_mask);
        int th = g_pcore_threads > 0 ? g_pcore_threads : omp_get_num_procs();
        if (const char* e = getenv("TEMAQ_THREADS")) {
            int v = atoi(e);
            if (v > 0) th = v;
        }
        omp_set_num_threads(th);
        Model* m = new Model();
        if (const char* e = getenv("TEMAQ_MAX_SEQ")) m->max_seq = atoi(e);
        if (!load_model(*m, path)) { delete m; return nullptr; }
        return m;
    } catch (const std::exception& e) {
        die(e.what());
        return nullptr;
    }
}
__declspec(dllexport) void temaq_free(void* p) {
    Model* m = (Model*)p;
    if (!m) return;
    if (m->base) UnmapViewOfFile(m->base);
    if (m->map) CloseHandle(m->map);
    if (m->file != INVALID_HANDLE_VALUE) CloseHandle(m->file);
    delete m;
}
__declspec(dllexport) void temaq_reset(void* p) { reset_model(*(Model*)p); }
__declspec(dllexport) const float* temaq_step(void* p, int token, int pos, int want_logits) {
    return step_model(*(Model*)p, token, pos, want_logits);
}
__declspec(dllexport) int temaq_vocab(void* p) { return ((Model*)p)->vocab; }
__declspec(dllexport) int temaq_hidden(void* p) { return ((Model*)p)->hidden; }
__declspec(dllexport) int temaq_max_seq(void* p) { return ((Model*)p)->max_seq; }
__declspec(dllexport) int temaq_set_max_seq(void* p, int n) {
    Model* m = (Model*)p;
    if (n < 64) n = 64;
    if (n > 131072) n = 131072;
    if (n != m->max_seq) {
        m->max_seq = n;
        for (auto& l : m->layers) {
            if (l.is_att) {
                l.kcache.assign((size_t)n * m->kv_heads * m->head_dim, 0.0f);
                l.vcache.assign((size_t)n * m->kv_heads * m->head_dim, 0.0f);
            }
        }
        alloc_scratch(*m);
    }
    return m->max_seq;
}
__declspec(dllexport) int temaq_omp_threads(void* p) { (void)p; return omp_get_max_threads(); }
__declspec(dllexport) int temaq_recommended_threads() { return g_pcore_threads > 0 ? g_pcore_threads : omp_get_num_procs(); }
__declspec(dllexport) void temaq_set_threads(void* p, int n) { (void)p; if (n > 0) omp_set_num_threads(n); }
__declspec(dllexport) void temaq_set_moe_scale(void* p, float s) { (void)p; g_moe_scale_override = s; }
__declspec(dllexport) void temaq_set_domain_tau(void* p, float t) { (void)p; g_domain_tau = (t > 0.0f) ? t : 1.0f; }
#ifdef TEMAQ_PROFILE
__declspec(dllexport) void temaq_prof() {
    fprintf(stderr, "[prof] att %.4f ffn %.4f moe %.4f logits %.4f\n",
            g_prof[0], g_prof[1], g_prof[2], g_prof[3]);
    for (int i = 0; i < 6; ++i) g_prof[i] = 0;
}
__declspec(dllexport) double temaq_bench_gemv(void* p, int reps) {
    Model* m = (Model*)p;
    std::vector<float> x(m->hidden, 0.01f), y(7680);
    double t0 = prof_now();
    for (int r = 0; r < reps; ++r) gemv_q(m->layers[0].w1, x.data(), y.data());
    return (prof_now() - t0) / reps;
}
#endif
}
