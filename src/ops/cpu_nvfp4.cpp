#include "extensa/ops/cpu_nvfp4.hpp"

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace extensa::ops {
namespace {

struct ExpertMetaPod {
    float gate_input_scale;
    float gate_weight_scale2;
    float up_input_scale;
    float up_weight_scale2;
    float down_input_scale;
    float down_weight_scale2;
};

// Exact FP8-E4M3 -> FP32 table (256 entries, initialized once).
struct Fp8E4M3Lut {
    float v[256]{};
    Fp8E4M3Lut() {
        for (int i = 0; i < 256; ++i) {
            const int sign = (i >> 7) & 1;
            const int exp = (i >> 3) & 0xF;
            const int man = i & 0x7;
            float val = 0.0f;
            if (exp == 0) {
                val = std::ldexp(static_cast<float>(man), -9);
            } else if (exp == 15 && man == 7) {
                val = 0.0f;  // NaN code (never valid in UE4M3 scales)
            } else {
                val = std::ldexp(static_cast<float>(8 + man), exp - 10);
            }
            v[i] = sign ? -val : val;
        }
    }
};

inline const float* fp8_lut() {
    static const Fp8E4M3Lut lut;
    return lut.v;
}

// AVX2-vectorized FP32 -> per-16-element q8 quantization, pre-split into even [2j] and odd [2j+1] bytes,
// plus precomputed bias12[g] = 12 * sum_{j=0..15} q[g,j] for branchless unsigned-LUT AVX-VNNI!
void quantize_split_q8_16(const float* __restrict__ x,
                          uint32_t n,
                          int8_t* __restrict__ q_even,
                          int8_t* __restrict__ q_odd,
                          int32_t* __restrict__ bias12,
                          float* __restrict__ scales) {
    const uint32_t ng = n >> 4;
    const __m256 kSignMask = _mm256_set1_ps(-0.0f);
    const __m256 kMin127 = _mm256_set1_ps(-127.0f);
    const __m256 kMax127 = _mm256_set1_ps(127.0f);
    const __m128i kDeinterleave = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    for (uint32_t g = 0; g < ng; ++g) {
        const float* xg = x + g * 16u;
        const __m256 v0 = _mm256_loadu_ps(xg);
        const __m256 v1 = _mm256_loadu_ps(xg + 8u);
        const __m256 a = _mm256_max_ps(_mm256_andnot_ps(kSignMask, v0), _mm256_andnot_ps(kSignMask, v1));
        __m128 a128 = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        a128 = _mm_max_ps(a128, _mm_movehl_ps(a128, a128));
        a128 = _mm_max_ss(a128, _mm_movehdup_ps(a128));
        const float amax = _mm_cvtss_f32(a128);
        const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        scales[g] = sc * 0.5f;

        const __m256 vinv = _mm256_set1_ps(inv);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(kMax127, _mm256_max_ps(kMin127, _mm256_mul_ps(v0, vinv))));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(kMax127, _mm256_max_ps(kMin127, _mm256_mul_ps(v1, vinv))));
        // Exact sum of the 16 quantized int8 values * 12 for unsigned bias-12 VNNI!
        const __m256i sum8 = _mm256_add_epi32(i0, i1);
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sum8), _mm256_extracti128_si256(sum8, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
        bias12[g] = _mm_cvtsi128_si32(s4) * 12;

        const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        const __m128i packed = _mm_packs_epi16(p0, p1);
        const __m128i split = _mm_shuffle_epi8(packed, kDeinterleave);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(q_even + g * 8u), split);
        _mm_storeh_pi(reinterpret_cast<__m64*>(q_odd + g * 8u), _mm_castsi128_ps(split));
    }
}

// Fast Bias-12 Unsigned-LUT AVX-VNNI dot of 4 groups (32 even + 32 odd):
// u = w + 12 in [0..24] (unsigned!), so vpdpbusd runs DIRECTLY without vpabsb/vpsignb!
__attribute__((always_inline)) inline __m128i dot4_vnni_u8(
    __m256i u_ev, __m256i u_od, __m256i xe, __m256i xo, __m128i bias4) {
#ifdef __AVXVNNI__
    __m256i acc32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u_ev, xe);
    acc32 = _mm256_dpbusd_epi32(acc32, u_od, xo);
    const __m128i dots4 = _mm_hadd_epi32(_mm256_castsi256_si128(acc32), _mm256_extracti128_si256(acc32, 1));
    return _mm_sub_epi32(dots4, bias4);
#else
    const __m256i kOnes16 = _mm256_set1_epi16(1);
    const __m256i p_ev = _mm256_maddubs_epi16(u_ev, xe);
    const __m256i p_od = _mm256_maddubs_epi16(u_od, xo);
    const __m256i sum32 = _mm256_madd_epi16(_mm256_add_epi16(p_ev, p_od), kOnes16);
    const __m128i dots4 = _mm_hadd_epi32(_mm256_castsi256_si128(sum32), _mm256_extracti128_si256(sum32, 1));
    return _mm_sub_epi32(dots4, bias4);
#endif
}

inline float hsum_m128(__m128 v) {
    __m128 shuf = _mm_movehdup_ps(v);
    __m128 sums = _mm_add_ps(v, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}

// Bias-12 Unsigned-LUT AVX-VNNI dot product over groups of 16 NVFP4 values against pre-split q8 activations!
inline float nvfp4_row_dot_avx2(const uint8_t* __restrict__ w_data,
                                const uint8_t* __restrict__ w_scales,
                                const int8_t* __restrict__ x_even,
                                const int8_t* __restrict__ x_odd,
                                const int32_t* __restrict__ x_bias12,
                                const float* __restrict__ x_scales,
                                uint32_t num_groups) {
    // Unsigned bias-12 LUT: u = w + 12 in [0..24]
    const __m128i kLut128 = _mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0);
    const __m256i kLut256 = _mm256_broadcastsi128_si256(kLut128);
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    const float* f8 = fp8_lut();

    __m128 acc4 = _mm_setzero_ps();
    uint32_t g = 0;
    for (; g + 3u < num_groups; g += 4u) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_data + g * 8u));
        const __m256i u_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(raw, kMask0F));
        const __m256i u_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(raw, 4), kMask0F));
        const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u));
        const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u));
        const __m128i b4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_bias12 + g));
        const __m128i dots4 = dot4_vnni_u8(u_ev, u_od, xe, xo, b4);
        const __m128 wsc = _mm_setr_ps(f8[w_scales[g]], f8[w_scales[g + 1]], f8[w_scales[g + 2]], f8[w_scales[g + 3]]);
        const __m128 xsc = _mm_loadu_ps(x_scales + g);
        acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(dots4), _mm_mul_ps(wsc, xsc), acc4);
    }

    float total = hsum_m128(acc4);
    static constexpr int8_t kE2M1x2[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12};
    for (; g < num_groups; ++g) {
        int32_t dot = 0;
        const uint8_t* wd = w_data + g * 8u;
        const int8_t* xe = x_even + g * 8u;
        const int8_t* xo = x_odd + g * 8u;
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint8_t b = wd[j];
            dot += static_cast<int32_t>(kE2M1x2[b & 0xFu]) * static_cast<int32_t>(xe[j]);
            dot += static_cast<int32_t>(kE2M1x2[b >> 4]) * static_cast<int32_t>(xo[j]);
        }
        total += static_cast<float>(dot) * (f8[w_scales[g]] * x_scales[g]);
    }
    return total;
}

// Multi-token weight-reuse Bias-12 Unsigned-LUT AVX-VNNI dot: unpacks w_data ONCE across up to `cnt` tokens (cnt <= 64)!
inline void nvfp4_row_dot_multi_avx2(const uint8_t* __restrict__ w_data,
                                     const uint8_t* __restrict__ w_scales,
                                     const int8_t* __restrict__ x_even_base,
                                     const int8_t* __restrict__ x_odd_base,
                                     const int32_t* __restrict__ x_bias12_base,
                                     const float* __restrict__ x_scales_base,
                                     const uint32_t* __restrict__ tok_ids,
                                     uint32_t cnt,
                                     uint32_t num_groups,
                                     float* __restrict__ out_vals) {
    const __m128i kLut128 = _mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0);
    const __m256i kLut256 = _mm256_broadcastsi128_si256(kLut128);
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    const float* f8 = fp8_lut();
    const uint32_t x_stride_b = num_groups * 8u;

    __m128 acc[64];
    for (uint32_t k = 0; k < cnt; ++k) acc[k] = _mm_setzero_ps();

    for (uint32_t g = 0; g + 3u < num_groups; g += 4u) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_data + g * 8u));
        const __m256i u_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(raw, kMask0F));
        const __m256i u_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(raw, 4), kMask0F));
        const __m128 wsc = _mm_setr_ps(f8[w_scales[g]], f8[w_scales[g + 1]], f8[w_scales[g + 2]], f8[w_scales[g + 3]]);

        for (uint32_t k = 0; k < cnt; ++k) {
            const uint32_t tok = tok_ids[k];
            const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even_base + static_cast<size_t>(tok) * x_stride_b + g * 8u));
            const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd_base + static_cast<size_t>(tok) * x_stride_b + g * 8u));
            const __m128i b4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_bias12_base + static_cast<size_t>(tok) * num_groups + g));
            const __m128i dots4 = dot4_vnni_u8(u_ev, u_od, xe, xo, b4);
            const __m128 xsc = _mm_loadu_ps(x_scales_base + static_cast<size_t>(tok) * num_groups + g);
            acc[k] = _mm_fmadd_ps(_mm_cvtepi32_ps(dots4), _mm_mul_ps(wsc, xsc), acc[k]);
        }
    }
    for (uint32_t k = 0; k < cnt; ++k) out_vals[k] = hsum_m128(acc[k]);
}

// 4-Row ILP Bias-12 Unsigned-LUT AVX-VNNI dot: loads x ONCE across 4 weight rows (4x FMA/VNNI ILP!).
inline void nvfp4_row_dot4_avx2(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ s0,
                                const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1,
                                const uint8_t* __restrict__ w2, const uint8_t* __restrict__ s2,
                                const uint8_t* __restrict__ w3, const uint8_t* __restrict__ s3,
                                const int8_t* __restrict__ x_even,
                                const int8_t* __restrict__ x_odd,
                                const int32_t* __restrict__ x_bias12,
                                const float* __restrict__ x_scales,
                                uint32_t num_groups,
                                float out[4]) {
    const __m128i kLut128 = _mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0);
    const __m256i kLut256 = _mm256_broadcastsi128_si256(kLut128);
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    const float* f8 = fp8_lut();

    __m128 a0 = _mm_setzero_ps();
    __m128 a1 = _mm_setzero_ps();
    __m128 a2 = _mm_setzero_ps();
    __m128 a3 = _mm_setzero_ps();

    for (uint32_t g = 0; g + 3u < num_groups; g += 4u) {
        const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u));
        const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u));
        const __m128i b4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_bias12 + g));
        const __m128 xsc = _mm_loadu_ps(x_scales + g);

#define DOT4_STEP(W, S, ACC) do { \
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u)); \
        const __m256i u_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(raw, kMask0F)); \
        const __m256i u_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(raw, 4), kMask0F)); \
        const __m128i d4 = dot4_vnni_u8(u_ev, u_od, xe, xo, b4); \
        const __m128 wsc = _mm_setr_ps(f8[(S)[g]], f8[(S)[g + 1]], f8[(S)[g + 2]], f8[(S)[g + 3]]); \
        (ACC) = _mm_fmadd_ps(_mm_cvtepi32_ps(d4), _mm_mul_ps(wsc, xsc), (ACC)); \
    } while (0)
        DOT4_STEP(w0, s0, a0);
        DOT4_STEP(w1, s1, a1);
        DOT4_STEP(w2, s2, a2);
        DOT4_STEP(w3, s3, a3);
#undef DOT4_STEP
    }
    out[0] = hsum_m128(a0);
    out[1] = hsum_m128(a1);
    out[2] = hsum_m128(a2);
    out[3] = hsum_m128(a3);
}

// 2-Row Multi-Token Bias-12 Unsigned-LUT AVX-VNNI dot: reuses x across 2 weight rows & weights across `cnt` tokens!
inline void nvfp4_row_dot2_multi_avx2(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ s0,
                                      const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1,
                                      const int8_t* __restrict__ x_even_base,
                                      const int8_t* __restrict__ x_odd_base,
                                      const int32_t* __restrict__ x_bias12_base,
                                      const float* __restrict__ x_scales_base,
                                      const uint32_t* __restrict__ tok_ids,
                                      uint32_t cnt,
                                      uint32_t num_groups,
                                      float* __restrict__ out0,
                                      float* __restrict__ out1) {
    const __m128i kLut128 = _mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0);
    const __m256i kLut256 = _mm256_broadcastsi128_si256(kLut128);
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    const float* f8 = fp8_lut();
    const uint32_t x_stride_b = num_groups * 8u;

    __m128 a0[64], a1[64];
    for (uint32_t k = 0; k < cnt; ++k) {
        a0[k] = _mm_setzero_ps();
        a1[k] = _mm_setzero_ps();
    }

    for (uint32_t g = 0; g + 3u < num_groups; g += 4u) {
        const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + g * 8u));
        const __m256i u0_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(raw0, kMask0F));
        const __m256i u0_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(raw0, 4), kMask0F));
        const __m128 wsc0 = _mm_setr_ps(f8[s0[g]], f8[s0[g + 1]], f8[s0[g + 2]], f8[s0[g + 3]]);

        const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + g * 8u));
        const __m256i u1_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(raw1, kMask0F));
        const __m256i u1_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(raw1, 4), kMask0F));
        const __m128 wsc1 = _mm_setr_ps(f8[s1[g]], f8[s1[g + 1]], f8[s1[g + 2]], f8[s1[g + 3]]);

        for (uint32_t k = 0; k < cnt; ++k) {
            const uint32_t tok = tok_ids[k];
            const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even_base + static_cast<size_t>(tok) * x_stride_b + g * 8u));
            const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd_base + static_cast<size_t>(tok) * x_stride_b + g * 8u));
            const __m128i b4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_bias12_base + static_cast<size_t>(tok) * num_groups + g));
            const __m128 xsc = _mm_loadu_ps(x_scales_base + static_cast<size_t>(tok) * num_groups + g);
            a0[k] = _mm_fmadd_ps(_mm_cvtepi32_ps(dot4_vnni_u8(u0_ev, u0_od, xe, xo, b4)), _mm_mul_ps(wsc0, xsc), a0[k]);
            a1[k] = _mm_fmadd_ps(_mm_cvtepi32_ps(dot4_vnni_u8(u1_ev, u1_od, xe, xo, b4)), _mm_mul_ps(wsc1, xsc), a1[k]);
        }
    }
    for (uint32_t k = 0; k < cnt; ++k) {
        out0[k] = hsum_m128(a0[k]);
        out1[k] = hsum_m128(a1[k]);
    }
}

// Fused Gate + Up Bias-12 Unsigned-LUT AVX-VNNI dot product: loads x ONCE for BOTH gate & up rows!
inline void nvfp4_gate_up_dot_avx2(const uint8_t* __restrict__ g_data,
                                   const uint8_t* __restrict__ g_scales,
                                   const uint8_t* __restrict__ u_data,
                                   const uint8_t* __restrict__ u_scales,
                                   const int8_t* __restrict__ x_even,
                                   const int8_t* __restrict__ x_odd,
                                   const int32_t* __restrict__ x_bias12,
                                   const float* __restrict__ x_scales,
                                   uint32_t num_groups,
                                   float& out_g,
                                   float& out_u) {
    const __m128i kLut128 = _mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0);
    const __m256i kLut256 = _mm256_broadcastsi128_si256(kLut128);
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    const float* f8 = fp8_lut();

    __m128 g_acc4 = _mm_setzero_ps();
    __m128 u_acc4 = _mm_setzero_ps();

    uint32_t g = 0;
    for (; g + 3u < num_groups; g += 4u) {
        const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u));
        const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u));
        const __m128i b4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_bias12 + g));
        const __m128 xsc = _mm_loadu_ps(x_scales + g);

        {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g_data + g * 8u));
            const __m256i u_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(raw, kMask0F));
            const __m256i u_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(raw, 4), kMask0F));
            const __m128i dots4 = dot4_vnni_u8(u_ev, u_od, xe, xo, b4);
            const __m128 wsc = _mm_setr_ps(f8[g_scales[g]], f8[g_scales[g + 1]], f8[g_scales[g + 2]], f8[g_scales[g + 3]]);
            g_acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(dots4), _mm_mul_ps(wsc, xsc), g_acc4);
        }
        {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_data + g * 8u));
            const __m256i u_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(raw, kMask0F));
            const __m256i u_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(raw, 4), kMask0F));
            const __m128i dots4 = dot4_vnni_u8(u_ev, u_od, xe, xo, b4);
            const __m128 wsc = _mm_setr_ps(f8[u_scales[g]], f8[u_scales[g + 1]], f8[u_scales[g + 2]], f8[u_scales[g + 3]]);
            u_acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(dots4), _mm_mul_ps(wsc, xsc), u_acc4);
        }
    }

    out_g = hsum_m128(g_acc4);
    out_u = hsum_m128(u_acc4);

    if (g < num_groups) {
        out_g += nvfp4_row_dot_avx2(g_data + g * 8u, g_scales + g, x_even + g * 8u, x_odd + g * 8u,
                                    x_bias12 + g, x_scales + g, num_groups - g);
        out_u += nvfp4_row_dot_avx2(u_data + g * 8u, u_scales + g, x_even + g * 8u, x_odd + g * 8u,
                                    x_bias12 + g, x_scales + g, num_groups - g);
    }
}

void pin_thread_to_cpu(uint32_t cpu_idx) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_idx, &cpuset);
    (void) pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
}

}  // namespace

CpuNvfp4Pool::~CpuNvfp4Pool() { shutdown(); }

void CpuNvfp4Pool::init(uint32_t num_threads) {
    shutdown();
    const uint32_t hw = std::max<uint32_t>(1, std::thread::hardware_concurrency());
    // On 16-core Intel Arrow Lake (CPUs 0..5 = 6 P-cores @ 5.1 GHz, 6..13 = 8 E-cores @ 4.4 GHz,
    // 14..15 = 2 LPE-cores @ 2.5 GHz), use 12 fast P+E cores (leaving 2 E + 2 LPE cores free for OS/desktop/GPU)!
    const uint32_t max_fast = (hw >= 16u) ? 14u : hw;
    num_threads_ = std::clamp(num_threads, 1u, max_fast);
    stop_.store(false, std::memory_order_relaxed);
    epoch_.store(0, std::memory_order_relaxed);

    inter_f32_.assign(static_cast<size_t>(kMaxGroupedPairs) * 1024u, 0.0f);
    inter_q8_even_.assign(static_cast<size_t>(kMaxGroupedPairs) * 64u * 8u, 0);
    inter_q8_odd_.assign(static_cast<size_t>(kMaxGroupedPairs) * 64u * 8u, 0);
    inter_bias12_.assign(static_cast<size_t>(kMaxGroupedPairs) * 64u, 0);
    inter_scales_.assign(static_cast<size_t>(kMaxGroupedPairs) * 64u, 0.0f);

    // Pin calling thread (worker 0) to P-core 0 and spawn workers pinned to CPUs 1..num_threads_-1.
    if (hw >= 14u) pin_thread_to_cpu(0);
    workers_.reserve(num_threads_ - 1);
    for (uint32_t tid = 1; tid < num_threads_; ++tid) {
        workers_.emplace_back(&CpuNvfp4Pool::worker_loop, this, tid);
    }
}

void CpuNvfp4Pool::shutdown() {
    if (workers_.empty()) return;
    stop_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(cv_mu_);
        epoch_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
    workers_.clear();
    num_threads_ = 0;
}

void CpuNvfp4Pool::worker_loop(uint32_t tid) {
    if (std::thread::hardware_concurrency() >= 14u) pin_thread_to_cpu(tid);
    uint64_t seen = 0;
    while (true) {
        // Stay hot in userspace spin for ~12 ms between layers & across draft/lm_head (~5 ms) so Linux
        // never puts workers into C-states or futex sleep mid-generation, then sleep at 0% CPU when idle!
        uint64_t cur = epoch_.load(std::memory_order_acquire);
        if (cur == seen) {
            for (int spin = 0; spin < 400000; ++spin) {
                _mm_pause();
                cur = epoch_.load(std::memory_order_acquire);
                if (cur != seen) break;
            }
        }
        if (cur == seen) {
            std::unique_lock<std::mutex> lk(cv_mu_);
            sleeping_.fetch_add(1, std::memory_order_seq_cst);
            cv_.wait(lk, [&]() {
                return stop_.load(std::memory_order_seq_cst) ||
                       epoch_.load(std::memory_order_seq_cst) != seen;
            });
            sleeping_.fetch_sub(1, std::memory_order_seq_cst);
            cur = epoch_.load(std::memory_order_acquire);
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = cur;

        run_stage_slice(tid, cur_job_);
        done_count_.fetch_add(1, std::memory_order_release);
    }
}

void CpuNvfp4Pool::dispatch_stage(int stage) {
    cur_job_.stage = stage;
    next_work_.store(0, std::memory_order_relaxed);
    if (num_threads_ <= 1) {
        run_stage_slice(0, cur_job_);
        return;
    }
    done_count_.store(0, std::memory_order_relaxed);
    epoch_.fetch_add(1, std::memory_order_seq_cst);
    // Lock cv_mu_ whenever any worker might be entering cv_.wait (prevents lost wakeup!).
    if (sleeping_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(cv_mu_);
        cv_.notify_all();
    }

    // Main thread executes dynamic work chunks immediately.
    run_stage_slice(0, cur_job_);

    const uint32_t expected = num_threads_ - 1u;
    while (done_count_.load(std::memory_order_acquire) < expected) {
        _mm_pause();
    }
}

void CpuNvfp4Pool::run_stage_slice(uint32_t /*tid*/, const Job& job) {
    if (job.stage == 1) {
        // Gate + Up + SwiGLU with dynamic chunk stealing (ideal for Intel hybrid P+E cores!).
        const uint32_t total_rows = job.num_experts * job.inter_size;
        const uint32_t num_groups = job.hidden_size >> 4;
        const uint32_t row_data_bytes = job.hidden_size >> 1;
        constexpr uint32_t kChunk = 16u;

        while (true) {
            const uint32_t r0 = next_work_.fetch_add(kChunk, std::memory_order_relaxed);
            if (r0 >= total_rows) break;
            const uint32_t r1 = std::min(r0 + kChunk, total_rows);
            for (uint32_t flat = r0; flat < r1; ++flat) {
                const uint32_t k = flat / job.inter_size;
                const uint32_t row = flat % job.inter_size;
                const uint8_t* slot = job.host_slots[k];
                const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);

                const uint8_t* g_data = slot + job.gate_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* g_scale = slot + job.gate_scale_off + static_cast<size_t>(row) * num_groups;
                const uint8_t* u_data = slot + job.up_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* u_scale = slot + job.up_scale_off + static_cast<size_t>(row) * num_groups;

                float gv = 0.0f, uv = 0.0f;
                nvfp4_gate_up_dot_avx2(g_data, g_scale, u_data, u_scale,
                                       x_q8_even_, x_q8_odd_, x_bias12_, x_scales_, num_groups, gv, uv);
                gv *= meta->gate_weight_scale2;
                uv *= meta->up_weight_scale2;
                const float silu_g = gv / (1.0f + std::exp(-gv));
                inter_f32_[k * job.inter_size + row] = silu_g * uv;
            }
        }
    } else if (job.stage == 2) {
        // Down projection + weighted reduction with dynamic chunk stealing.
        const uint32_t num_groups = job.inter_size >> 4;
        const uint32_t row_data_bytes = job.inter_size >> 1;
        constexpr uint32_t kChunk = 64u;

        float ws[kMaxExperts];
        for (uint32_t k = 0; k < job.num_experts; ++k) {
            const auto* meta = reinterpret_cast<const ExpertMetaPod*>(job.host_slots[k] + job.meta_off);
            ws[k] = meta->down_weight_scale2 * job.weights[k];
        }

        while (true) {
            const uint32_t r0 = next_work_.fetch_add(kChunk, std::memory_order_relaxed);
            if (r0 >= job.hidden_size) break;
            const uint32_t r1 = std::min(r0 + kChunk, job.hidden_size);
            for (uint32_t row = r0; row < r1; ++row) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < job.num_experts; ++k) {
                    const uint8_t* slot = job.host_slots[k];
                    const uint8_t* d_data = slot + job.down_data_off + static_cast<size_t>(row) * row_data_bytes;
                    const uint8_t* d_scale = slot + job.down_scale_off + static_cast<size_t>(row) * num_groups;
                    const float dv = nvfp4_row_dot_avx2(
                        d_data, d_scale,
                        inter_q8_even_.data() + k * num_groups * 8u,
                        inter_q8_odd_.data() + k * num_groups * 8u,
                        inter_bias12_.data() + k * num_groups,
                        inter_scales_.data() + k * num_groups,
                        num_groups);
                    acc += dv * ws[k];
                }
                job.out_f32[row] = acc;
            }
        }
    } else if (job.stage == 3) {
        // Grouped prefill Gate + Up + SwiGLU: read each weight row ONCE, reuse across all batch_toks!
        const uint32_t num_groups = job.hidden_size >> 4;
        const uint32_t row_data_bytes = job.hidden_size >> 1;
        const uint8_t* slot = job.single_slot;
        const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
        constexpr uint32_t kChunk = 16u;

        while (true) {
            const uint32_t r0 = next_work_.fetch_add(kChunk, std::memory_order_relaxed);
            if (r0 >= job.inter_size) break;
            const uint32_t r1 = std::min(r0 + kChunk, job.inter_size);
            for (uint32_t row = r0; row < r1; ++row) {
                const uint8_t* g_data = slot + job.gate_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* g_scale = slot + job.gate_scale_off + static_cast<size_t>(row) * num_groups;
                const uint8_t* u_data = slot + job.up_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* u_scale = slot + job.up_scale_off + static_cast<size_t>(row) * num_groups;
                for (uint32_t b = 0; b < job.batch_toks; ++b) {
                    float gv = 0.0f, uv = 0.0f;
                    nvfp4_gate_up_dot_avx2(g_data, g_scale, u_data, u_scale,
                                           x_q8_even_ + b * num_groups * 8u,
                                           x_q8_odd_ + b * num_groups * 8u,
                                           x_bias12_ + b * num_groups,
                                           x_scales_ + b * num_groups,
                                           num_groups, gv, uv);
                    gv *= meta->gate_weight_scale2;
                    uv *= meta->up_weight_scale2;
                    inter_f32_[b * job.inter_size + row] = (gv / (1.0f + std::exp(-gv))) * uv;
                }
            }
        }
    } else if (job.stage == 4) {
        // Grouped prefill Down + Accumulate: read each down row ONCE, accumulate into all batch_toks outputs!
        const uint32_t num_groups = job.inter_size >> 4;
        const uint32_t row_data_bytes = job.inter_size >> 1;
        const uint8_t* slot = job.single_slot;
        const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
        const float ds2 = meta->down_weight_scale2;
        constexpr uint32_t kChunk = 64u;

        while (true) {
            const uint32_t r0 = next_work_.fetch_add(kChunk, std::memory_order_relaxed);
            if (r0 >= job.hidden_size) break;
            const uint32_t r1 = std::min(r0 + kChunk, job.hidden_size);
            for (uint32_t row = r0; row < r1; ++row) {
                const uint8_t* d_data = slot + job.down_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* d_scale = slot + job.down_scale_off + static_cast<size_t>(row) * num_groups;
                for (uint32_t b = 0; b < job.batch_toks; ++b) {
                    const float dv = nvfp4_row_dot_avx2(
                        d_data, d_scale,
                        inter_q8_even_.data() + b * num_groups * 8u,
                        inter_q8_odd_.data() + b * num_groups * 8u,
                        inter_bias12_.data() + b * num_groups,
                        inter_scales_.data() + b * num_groups,
                        num_groups);
                    job.batch_out_ptrs[b][row] += dv * (ds2 * job.weights[b]);
                }
            }
        }
    } else if (job.stage == 5) {
        // Single-barrier grouped Gate+Up across ALL unique missed experts in the layer (4-row / 2-row fused ILP!)
        const uint32_t total_rows = job.num_experts * job.inter_size;
        const uint32_t num_groups = job.hidden_size >> 4;
        const uint32_t row_data_bytes = job.hidden_size >> 1;
        constexpr uint32_t kChunk = 16u;

        while (true) {
            const uint32_t r0 = next_work_.fetch_add(kChunk, std::memory_order_relaxed);
            if (r0 >= total_rows) break;
            const uint32_t r1 = std::min(r0 + kChunk, total_rows);
            uint32_t flat = r0;
            while (flat < r1) {
                const uint32_t u = flat / job.inter_size;
                const uint32_t row = flat % job.inter_size;
                const uint32_t seg_end = std::min(r1, (u + 1u) * job.inter_size);
                const uint8_t* slot = job.host_slots[u];
                const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
                const uint32_t off = job.unique_off[u];
                const uint32_t cnt = job.unique_cnt[u];
                const float gsc = meta->gate_weight_scale2;
                const float usc = meta->up_weight_scale2;

                if (cnt == 1u) {
                    const uint32_t tok = job.pair_tok[off];
                    const int8_t* xe = x_q8_even_ + static_cast<size_t>(tok) * num_groups * 8u;
                    const int8_t* xo = x_q8_odd_ + static_cast<size_t>(tok) * num_groups * 8u;
                    const int32_t* xb = x_bias12_ + static_cast<size_t>(tok) * num_groups;
                    const float* xs = x_scales_ + static_cast<size_t>(tok) * num_groups;
                    float* dst_inter = inter_f32_.data() + static_cast<size_t>(off) * job.inter_size;

                    uint32_t r = row;
                    const uint32_t r_end = row + (seg_end - flat);
                    for (; r + 1u < r_end; r += 2u) {
                        const uint8_t* g0 = slot + job.gate_data_off + static_cast<size_t>(r) * row_data_bytes;
                        const uint8_t* gs0 = slot + job.gate_scale_off + static_cast<size_t>(r) * num_groups;
                        const uint8_t* u0 = slot + job.up_data_off + static_cast<size_t>(r) * row_data_bytes;
                        const uint8_t* us0 = slot + job.up_scale_off + static_cast<size_t>(r) * num_groups;
                        if (r + 2u < r_end) {
                            _mm_prefetch(reinterpret_cast<const char*>(g0 + 2u * row_data_bytes), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(u0 + 2u * row_data_bytes), _MM_HINT_T0);
                        }
                        float out4[4];
                        nvfp4_row_dot4_avx2(g0, gs0, u0, us0,
                                            g0 + row_data_bytes, gs0 + num_groups,
                                            u0 + row_data_bytes, us0 + num_groups,
                                            xe, xo, xb, xs, num_groups, out4);
                        const float gv0 = out4[0] * gsc, uv0 = out4[1] * usc;
                        const float gv1 = out4[2] * gsc, uv1 = out4[3] * usc;
                        dst_inter[r] = (gv0 / (1.0f + std::exp(-gv0))) * uv0;
                        dst_inter[r + 1u] = (gv1 / (1.0f + std::exp(-gv1))) * uv1;
                    }
                    for (; r < r_end; ++r) {
                        const uint8_t* g0 = slot + job.gate_data_off + static_cast<size_t>(r) * row_data_bytes;
                        const uint8_t* gs0 = slot + job.gate_scale_off + static_cast<size_t>(r) * num_groups;
                        const uint8_t* u0 = slot + job.up_data_off + static_cast<size_t>(r) * row_data_bytes;
                        const uint8_t* us0 = slot + job.up_scale_off + static_cast<size_t>(r) * num_groups;
                        float gv = 0.0f, uv = 0.0f;
                        nvfp4_gate_up_dot_avx2(g0, gs0, u0, us0, xe, xo, xb, xs, num_groups, gv, uv);
                        gv *= gsc;
                        uv *= usc;
                        dst_inter[r] = (gv / (1.0f + std::exp(-gv))) * uv;
                    }
                } else {
                    const uint32_t r_end = row + (seg_end - flat);
                    for (uint32_t r = row; r < r_end; ++r) {
                        const uint8_t* g_data = slot + job.gate_data_off + static_cast<size_t>(r) * row_data_bytes;
                        const uint8_t* g_scale = slot + job.gate_scale_off + static_cast<size_t>(r) * num_groups;
                        const uint8_t* u_data = slot + job.up_data_off + static_cast<size_t>(r) * row_data_bytes;
                        const uint8_t* u_scale = slot + job.up_scale_off + static_cast<size_t>(r) * num_groups;
                        if (r + 1u < r_end) {
                            _mm_prefetch(reinterpret_cast<const char*>(g_data + row_data_bytes), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(u_data + row_data_bytes), _MM_HINT_T0);
                        }
                        float g_vals[64], u_vals[64];
                        nvfp4_row_dot2_multi_avx2(g_data, g_scale, u_data, u_scale,
                                                  x_q8_even_, x_q8_odd_, x_bias12_, x_scales_,
                                                  job.pair_tok + off, cnt, num_groups, g_vals, u_vals);
                        for (uint32_t k = 0; k < cnt; ++k) {
                            const float gv = g_vals[k] * gsc;
                            const float uv = u_vals[k] * usc;
                            inter_f32_[static_cast<size_t>(off + k) * job.inter_size + r] = (gv / (1.0f + std::exp(-gv))) * uv;
                        }
                    }
                }
                flat = seg_end;
            }
        }
    } else if (job.stage == 6) {
        // Single-barrier grouped Down+Accumulate across ALL unique missed experts (4-row / 2-row ILP!)
        const uint32_t num_groups = job.inter_size >> 4;
        const uint32_t row_data_bytes = job.inter_size >> 1;
        constexpr uint32_t kChunk = 32u;

        while (true) {
            const uint32_t r0 = next_work_.fetch_add(kChunk, std::memory_order_relaxed);
            if (r0 >= job.hidden_size) break;
            const uint32_t r1 = std::min(r0 + kChunk, job.hidden_size);
            for (uint32_t b = 0; b < job.batch_toks; ++b) {
                std::memset(job.out_f32 + static_cast<size_t>(b) * job.hidden_size + r0, 0, (r1 - r0) * sizeof(float));
            }
            for (uint32_t u = 0; u < job.num_experts; ++u) {
                const uint8_t* slot = job.host_slots[u];
                const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
                const float ds2 = meta->down_weight_scale2;
                const uint32_t off = job.unique_off[u];
                const uint32_t cnt = job.unique_cnt[u];

                if (cnt == 1u) {
                    const uint32_t tok = job.pair_tok[off];
                    const float w = ds2 * job.pair_w[off];
                    float* dst = job.out_f32 + static_cast<size_t>(tok) * job.hidden_size;
                    const int8_t* ie = inter_q8_even_.data() + static_cast<size_t>(off) * num_groups * 8u;
                    const int8_t* io = inter_q8_odd_.data() + static_cast<size_t>(off) * num_groups * 8u;
                    const int32_t* ib = inter_bias12_.data() + static_cast<size_t>(off) * num_groups;
                    const float* is = inter_scales_.data() + static_cast<size_t>(off) * num_groups;

                    uint32_t row = r0;
                    for (; row + 3u < r1; row += 4u) {
                        const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_data_bytes;
                        const uint8_t* s0 = slot + job.down_scale_off + static_cast<size_t>(row) * num_groups;
                        if (row + 4u < r1) {
                            _mm_prefetch(reinterpret_cast<const char*>(d0 + 4u * row_data_bytes), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(d0 + 5u * row_data_bytes), _MM_HINT_T0);
                        }
                        float out4[4];
                        nvfp4_row_dot4_avx2(d0, s0,
                                            d0 + row_data_bytes, s0 + num_groups,
                                            d0 + 2u * row_data_bytes, s0 + 2u * num_groups,
                                            d0 + 3u * row_data_bytes, s0 + 3u * num_groups,
                                            ie, io, ib, is, num_groups, out4);
                        dst[row + 0u] += out4[0] * w;
                        dst[row + 1u] += out4[1] * w;
                        dst[row + 2u] += out4[2] * w;
                        dst[row + 3u] += out4[3] * w;
                    }
                    for (; row < r1; ++row) {
                        const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_data_bytes;
                        const uint8_t* s0 = slot + job.down_scale_off + static_cast<size_t>(row) * num_groups;
                        dst[row] += nvfp4_row_dot_avx2(d0, s0, ie, io, ib, is, num_groups) * w;
                    }
                } else {
                    uint32_t pair_indices[64];
                    for (uint32_t k = 0; k < cnt; ++k) pair_indices[k] = off + k;
                    uint32_t row = r0;
                    for (; row + 1u < r1; row += 2u) {
                        const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_data_bytes;
                        const uint8_t* s0 = slot + job.down_scale_off + static_cast<size_t>(row) * num_groups;
                        if (row + 2u < r1) {
                            _mm_prefetch(reinterpret_cast<const char*>(d0 + 2u * row_data_bytes), _MM_HINT_T0);
                        }
                        float v0[64], v1[64];
                        nvfp4_row_dot2_multi_avx2(d0, s0, d0 + row_data_bytes, s0 + num_groups,
                                                  inter_q8_even_.data(), inter_q8_odd_.data(),
                                                  inter_bias12_.data(), inter_scales_.data(),
                                                  pair_indices, cnt, num_groups, v0, v1);
                        for (uint32_t k = 0; k < cnt; ++k) {
                            const uint32_t tok = job.pair_tok[off + k];
                            const float w = ds2 * job.pair_w[off + k];
                            float* dst = job.out_f32 + static_cast<size_t>(tok) * job.hidden_size;
                            dst[row] += v0[k] * w;
                            dst[row + 1u] += v1[k] * w;
                        }
                    }
                    for (; row < r1; ++row) {
                        const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_data_bytes;
                        const uint8_t* s0 = slot + job.down_scale_off + static_cast<size_t>(row) * num_groups;
                        float d_vals[64];
                        nvfp4_row_dot_multi_avx2(d0, s0, inter_q8_even_.data(), inter_q8_odd_.data(),
                                                 inter_bias12_.data(), inter_scales_.data(),
                                                 pair_indices, cnt, num_groups, d_vals);
                        for (uint32_t k = 0; k < cnt; ++k) {
                            const uint32_t tok = job.pair_tok[off + k];
                            job.out_f32[static_cast<size_t>(tok) * job.hidden_size + row] +=
                                d_vals[k] * (ds2 * job.pair_w[off + k]);
                        }
                    }
                }
            }
        }
    }
}

void CpuNvfp4Pool::run_grouped_misses(const uint8_t* const* unique_slots,
                                      const uint32_t* unique_off,
                                      const uint32_t* unique_cnt,
                                      uint32_t num_unique,
                                      const uint32_t* pair_tok,
                                      const float* pair_w,
                                      const float* x_batch,
                                      float* out_batch,
                                      uint32_t batch,
                                      uint32_t hidden_size,
                                      uint32_t inter_size,
                                      uint64_t gate_data_off,
                                      uint64_t gate_scale_off,
                                      uint64_t up_data_off,
                                      uint64_t up_scale_off,
                                      uint64_t down_data_off,
                                      uint64_t down_scale_off,
                                      uint64_t meta_off,
                                      CpuStageProfile* prof) {
    if (num_unique == 0 || batch == 0) return;
    if (num_threads_ == 0) init(12);

    using Clock = std::chrono::steady_clock;
    const auto t0 = prof ? Clock::now() : Clock::time_point{};

    // 1. Quantize x_batch[0..batch-1] ONCE per layer!
    const uint32_t x_groups = hidden_size >> 4;
    for (uint32_t b = 0; b < batch; ++b) {
        quantize_split_q8_16(x_batch + static_cast<size_t>(b) * hidden_size, hidden_size,
                             x_q8_even_ + static_cast<size_t>(b) * x_groups * 8u,
                             x_q8_odd_ + static_cast<size_t>(b) * x_groups * 8u,
                             x_bias12_ + static_cast<size_t>(b) * x_groups,
                             x_scales_ + static_cast<size_t>(b) * x_groups);
    }

    uint32_t total_pairs = 0;
    for (uint32_t u = 0; u < num_unique; ++u) total_pairs += unique_cnt[u];

    cur_job_.host_slots = unique_slots;
    cur_job_.unique_off = unique_off;
    cur_job_.unique_cnt = unique_cnt;
    cur_job_.pair_tok = pair_tok;
    cur_job_.pair_w = pair_w;
    cur_job_.out_f32 = out_batch;
    cur_job_.batch_toks = batch;
    cur_job_.num_experts = num_unique;
    cur_job_.hidden_size = hidden_size;
    cur_job_.inter_size = inter_size;
    cur_job_.gate_data_off = gate_data_off;
    cur_job_.gate_scale_off = gate_scale_off;
    cur_job_.up_data_off = up_data_off;
    cur_job_.up_scale_off = up_scale_off;
    cur_job_.down_data_off = down_data_off;
    cur_job_.down_scale_off = down_scale_off;
    cur_job_.meta_off = meta_off;

    const auto t1 = prof ? Clock::now() : Clock::time_point{};

    // 2. Single-barrier Stage 5: ALL unique experts' Gate+Up+SwiGLU
    dispatch_stage(5);

    const auto t2 = prof ? Clock::now() : Clock::time_point{};

    // 3. Quantize all pair intermediates
    const uint32_t inter_groups = inter_size >> 4;
    for (uint32_t p = 0; p < total_pairs; ++p) {
        quantize_split_q8_16(inter_f32_.data() + static_cast<size_t>(p) * inter_size, inter_size,
                             inter_q8_even_.data() + static_cast<size_t>(p) * inter_groups * 8u,
                             inter_q8_odd_.data() + static_cast<size_t>(p) * inter_groups * 8u,
                             inter_bias12_.data() + static_cast<size_t>(p) * inter_groups,
                             inter_scales_.data() + static_cast<size_t>(p) * inter_groups);
    }

    const auto t3 = prof ? Clock::now() : Clock::time_point{};

    // 4. Single-barrier Stage 6: ALL unique experts' Down+Accumulate
    dispatch_stage(6);

    if (prof) {
        const auto t4 = Clock::now();
        prof->calls += 1;
        prof->x_quant_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        prof->stage5_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        prof->inter_quant_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
        prof->stage6_ms += std::chrono::duration<double, std::milli>(t4 - t3).count();
    }
}

void CpuNvfp4Pool::run_single_expert_batched(const uint8_t* host_slot,
                                             const float* const* x_ptrs,
                                             const float* weights,
                                             float* const* out_ptrs,
                                             uint32_t n_tok,
                                             uint32_t hidden_size,
                                             uint32_t inter_size,
                                             uint64_t gate_data_off,
                                             uint64_t gate_scale_off,
                                             uint64_t up_data_off,
                                             uint64_t up_scale_off,
                                             uint64_t down_data_off,
                                             uint64_t down_scale_off,
                                             uint64_t meta_off) {
    if (n_tok == 0) return;
    if (num_threads_ == 0) init(10);

    const uint32_t x_groups = hidden_size >> 4;
    for (uint32_t b = 0; b < n_tok; ++b) {
        quantize_split_q8_16(x_ptrs[b], hidden_size,
                             x_q8_even_ + b * x_groups * 8u,
                             x_q8_odd_ + b * x_groups * 8u,
                             x_bias12_ + b * x_groups,
                             x_scales_ + b * x_groups);
    }

    cur_job_.single_slot = host_slot;
    cur_job_.weights = weights;
    cur_job_.batch_out_ptrs = out_ptrs;
    cur_job_.batch_toks = n_tok;
    cur_job_.hidden_size = hidden_size;
    cur_job_.inter_size = inter_size;
    cur_job_.gate_data_off = gate_data_off;
    cur_job_.gate_scale_off = gate_scale_off;
    cur_job_.up_data_off = up_data_off;
    cur_job_.up_scale_off = up_scale_off;
    cur_job_.down_data_off = down_data_off;
    cur_job_.down_scale_off = down_scale_off;
    cur_job_.meta_off = meta_off;

    dispatch_stage(3);

    const uint32_t inter_groups = inter_size >> 4;
    for (uint32_t b = 0; b < n_tok; ++b) {
        quantize_split_q8_16(inter_f32_.data() + b * inter_size, inter_size,
                             inter_q8_even_.data() + b * inter_groups * 8u,
                             inter_q8_odd_.data() + b * inter_groups * 8u,
                             inter_bias12_.data() + b * inter_groups,
                             inter_scales_.data() + b * inter_groups);
    }

    dispatch_stage(4);
}

void CpuNvfp4Pool::run_experts(const uint8_t* const* host_slots,
                               const float* weights,
                               uint32_t num_experts,
                               const float* x_f32,
                               float* out_f32,
                               uint32_t hidden_size,
                               uint32_t inter_size,
                               uint64_t gate_data_off,
                               uint64_t gate_scale_off,
                               uint64_t up_data_off,
                               uint64_t up_scale_off,
                               uint64_t down_data_off,
                               uint64_t down_scale_off,
                               uint64_t meta_off) {
    if (num_experts == 0) {
        std::memset(out_f32, 0, static_cast<size_t>(hidden_size) * sizeof(float));
        return;
    }
    if (num_threads_ == 0) init(8);

    // 1. Quantize x_f32 once (~1.5 us)
    quantize_split_q8_16(x_f32, hidden_size, x_q8_even_, x_q8_odd_, x_bias12_, x_scales_);

    cur_job_.host_slots = host_slots;
    cur_job_.weights = weights;
    cur_job_.out_f32 = out_f32;
    cur_job_.num_experts = num_experts;
    cur_job_.hidden_size = hidden_size;
    cur_job_.inter_size = inter_size;
    cur_job_.gate_data_off = gate_data_off;
    cur_job_.gate_scale_off = gate_scale_off;
    cur_job_.up_data_off = up_data_off;
    cur_job_.up_scale_off = up_scale_off;
    cur_job_.down_data_off = down_data_off;
    cur_job_.down_scale_off = down_scale_off;
    cur_job_.meta_off = meta_off;

    // 2. Stage 1: Gate + Up + SwiGLU
    dispatch_stage(1);

    // 3. Quantize intermediate activations for down_proj (~1 us)
    const uint32_t inter_groups = inter_size >> 4;
    for (uint32_t k = 0; k < num_experts; ++k) {
        quantize_split_q8_16(inter_f32_.data() + k * inter_size, inter_size,
                             inter_q8_even_.data() + k * inter_groups * 8u,
                             inter_q8_odd_.data() + k * inter_groups * 8u,
                             inter_bias12_.data() + k * inter_groups,
                             inter_scales_.data() + k * inter_groups);
    }

    // 4. Stage 2: Down + Weighted Reduce
    dispatch_stage(2);
}

}  // namespace extensa::ops
