// Shared SIMD kernels for the TEMAQ engine (included by temaq_engine.cpp and
// work/kernel_test.cpp).  Original MIT-licensed implementation.
#pragma once
#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <cmath>

static float g_f16_lut[65536];
static bool g_f16_init = false;

static void init_f16_lut() {
    if (g_f16_init) return;
    for (uint32_t h = 0; h < 65536; ++h) {
        uint32_t sign = (h & 0x8000u) << 16;
        uint32_t exp = (h >> 10) & 0x1fu;
        uint32_t man = h & 0x3ffu;
        uint32_t bits;
        if (exp == 0) {
            if (man == 0) bits = sign;
            else {
                exp = 1;
                while ((man & 0x400u) == 0) { man <<= 1; exp--; }
                man &= 0x3ffu;
                bits = sign | ((exp + 112) << 23) | (man << 13);
            }
        } else if (exp == 31) {
            bits = sign | 0x7f800000u | (man << 13);
        } else {
            bits = sign | ((exp + 112) << 23) | (man << 13);
        }
        float f;
        memcpy(&f, &bits, 4);
        g_f16_lut[h] = f;
    }
    g_f16_init = true;
}

static inline float h2f(uint16_t h) { return g_f16_lut[h]; }

static inline unsigned short f32_to_f16_bits(float f) {
    // round-to-nearest f32 -> f16 for finite values (test helper)
    unsigned x;
    memcpy(&x, &f, 4);
    unsigned sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xffu) - 127 + 15;
    unsigned man = x & 0x7fffffu;
    if (exp <= 0) return (unsigned short)sign;
    if (exp >= 31) return (unsigned short)(sign | 0x7c00u);
    unsigned half = man >> 13;
    // round
    if (man & 0x1000u) half += 1;
    if (half & 0x400u) { half = 0; exp += 1; }
    if (exp >= 31) return (unsigned short)(sign | 0x7c00u);
    return (unsigned short)(sign | ((unsigned)exp << 10) | half);
}

static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static float dot_f16(const uint16_t* w, const float* x, int n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256 f0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + i)));
        __m256 f1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + i + 8)));
        __m256 f2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + i + 16)));
        __m256 f3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + i + 24)));
        a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + i + 8), a1);
        a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x + i + 16), a2);
        a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x + i + 24), a3);
    }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    float s = hsum256(acc);
    for (; i + 8 <= n; i += 8) {
        __m256 f = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + i)));
        s += hsum256(_mm256_mul_ps(f, _mm256_loadu_ps(x + i)));
    }
    for (; i < n; ++i) s += h2f(w[i]) * x[i];
    return s;
}

static float dot_int4_row(const uint8_t* q, const uint16_t* sc, const float* x, int in, int group) {
    const __m128i mask = _mm_set1_epi8(0x0f);
    const __m256 eight = _mm256_set1_ps(8.0f);
    __m256 acc = _mm256_setzero_ps();
    for (int g = 0; g < in; g += group) {
        const uint8_t* qg = q + g / 2;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int j = 0; j < group / 2; j += 16) {
            __m128i bytes = _mm_loadu_si128((const __m128i*)(qg + j));
            __m128i lo = _mm_and_si128(bytes, mask);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
            __m128i v0 = _mm_unpacklo_epi8(lo, hi);
            __m128i v1 = _mm_unpackhi_epi8(lo, hi);
            __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0));
            __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v0, 8)));
            __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v1));
            __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v1, 8)));
            f0 = _mm256_sub_ps(f0, eight);
            f1 = _mm256_sub_ps(f1, eight);
            f2 = _mm256_sub_ps(f2, eight);
            f3 = _mm256_sub_ps(f3, eight);
            const float* xp = x + g + 2 * j;
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xp), a0);
            a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xp + 8), a1);
            a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xp + 16), a2);
            a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xp + 24), a3);
        }
        __m256 gacc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        acc = _mm256_fmadd_ps(gacc, _mm256_set1_ps(h2f(sc[g / group])), acc);
    }
    return hsum256(acc);
}

// Single-scale int16 quantization of the activation vector.
// Returns S so that the true dot is sum(w8s * xq) / (K * S).
static float quantize_x(const float* x, int n, int16_t* xq) {
    float mx = 1e-8f;
    for (int i = 0; i < n; ++i) {
        float a = fabsf(x[i]);
        if (a > mx) mx = a;
    }
    float S = 16384.0f / mx;
    for (int i = 0; i < n; ++i) {
        float v = x[i] * S;
        v = v > 16384.0f ? 16384.0f : (v < -16384.0f ? -16384.0f : v);
        xq[i] = (int16_t)lrintf(v);
    }
    return S;
}

// Per-group int16 quantization of the activation vector.  inv_xs[g/group]
// holds 1/scale; the relative error is bounded by 2^-15 per group.
static void quantize_x16(const float* x, int n, int group, int16_t* xq, float* inv_xs) {
    for (int g = 0; g < n; g += group) {
        float mx = 1e-8f;
        for (int i = g; i < g + group; ++i) {
            float a = fabsf(x[i]);
            if (a > mx) mx = a;
        }
        float inv = mx / 32767.0f;
        inv_xs[g / group] = inv;
        float s = 1.0f / inv;
        for (int i = g; i < g + group; ++i) {
            float v = x[i] * s;
            v = v > 32767.0f ? 32767.0f : (v < -32768.0f ? -32768.0f : v);
            xq[i] = (int16_t)lrintf(v);
        }
    }
}

static inline int hsum_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s8 = _mm_add_epi32(lo, hi);
    s8 = _mm_add_epi32(s8, _mm_shuffle_epi32(s8, _MM_SHUFFLE(1, 0, 3, 2)));
    s8 = _mm_add_epi32(s8, _mm_shuffle_epi32(s8, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s8);
}

// int4 weights x int16-quantized activation with per-group float rescale.
// Numeric match to dot_int4_row within the x-quantization error (~1e-4).
static float dot_i4m(const uint8_t* q, const uint16_t* sc, const int16_t* xq,
                     const float* inv_xs, int in, int group) {
    const __m128i mask = _mm_set1_epi8(0x0f);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i eight = _mm256_set1_epi16(8);
    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int gi = 0;
    for (int g = 0; g < in; g += group) {
        const uint8_t* qg = q + g / 2;
        const int16_t* xg = xq + g;
        __m256i acc32 = zero;
        for (int j = 0; j < group / 2; j += 16) {
            __m128i bytes = _mm_loadu_si128((const __m128i*)(qg + j));
            __m128i lo = _mm_and_si128(bytes, mask);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
            __m256i w0 = _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(lo, hi));
            __m256i w1 = _mm256_cvtepi8_epi16(_mm_unpackhi_epi8(lo, hi));
            w0 = _mm256_sub_epi16(w0, eight);
            w1 = _mm256_sub_epi16(w1, eight);
            __m256i x0 = _mm256_loadu_si256((const __m256i*)(xg + 2 * j));
            __m256i x1 = _mm256_loadu_si256((const __m256i*)(xg + 2 * j + 16));
            acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(w0, x0));
            acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(w1, x1));
        }
        float ws = h2f(sc[g / group]) * inv_xs[g / group];
        facc[gi++ & 3] += (float)hsum_epi32(acc32) * ws;
    }
    return (facc[0] + facc[1]) + (facc[2] + facc[3]);
}

// Quantize the activation vector with the WEIGHT scales folded in:
//   xq[i] = round(x[i] * wscale[group(i)] * S)
// so that sum_i w8_i * xq_i = S * (true dot).  Returns S.
static float quantize_x_w(const float* x, const uint16_t* ws, int n, int group, int16_t* xq) {
    float mx = 1e-8f;
    for (int i = 0; i < n; ++i) {
        float v = fabsf(x[i]) * h2f(ws[i / group]);
        if (v > mx) mx = v;
    }
    float S = 32767.0f / mx;
    for (int i = 0; i < n; ++i) {
        float v = x[i] * h2f(ws[i / group]) * S;
        v = v > 32767.0f ? 32767.0f : (v < -32768.0f ? -32768.0f : v);
        xq[i] = (int16_t)lrintf(v);
    }
    return S;
}

// int8 weights x int16-quantized activation (single combined scale).
static float dot_i8_xq(const int8_t* w, const int16_t* xq, int in, float inv_scale) {
    const __m256i zero = _mm256_setzero_si256();
    __m256i acc32 = zero;
    for (int j = 0; j < in; j += 16) {
        __m256i w16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(w + j)));
        __m256i x16 = _mm256_loadu_si256((const __m256i*)(xq + j));
        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(w16, x16));
    }
    __m128i lo = _mm256_castsi256_si128(acc32);
    __m128i hi = _mm256_extracti128_si256(acc32, 1);
    __m128i s8 = _mm_add_epi32(lo, hi);
    s8 = _mm_add_epi32(s8, _mm_shuffle_epi32(s8, _MM_SHUFFLE(1, 0, 3, 2)));
    s8 = _mm_add_epi32(s8, _mm_shuffle_epi32(s8, _MM_SHUFFLE(2, 3, 0, 1)));
    return (float)_mm_cvtsi128_si32(s8) * inv_scale;
}
