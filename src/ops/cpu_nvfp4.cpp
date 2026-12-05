#include "extensa/ops/cpu_nvfp4.hpp"

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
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

// AVX2-vectorized FP32 -> per-16-element q8 quantization, pre-split into even [2j] and odd [2j+1] bytes!
void quantize_split_q8_16(const float* __restrict__ x,
                          uint32_t n,
                          int8_t* __restrict__ q_even,
                          int8_t* __restrict__ q_odd,
                          float* __restrict__ scales) {
    const uint32_t ng = n >> 4;
    const __m256 kSignMask = _mm256_set1_ps(-0.0f);
    const __m256 kMin127 = _mm256_set1_ps(-127.0f);
    const __m256 kMax127 = _mm256_set1_ps(127.0f);
    // Deinterleave 16 bytes -> 8 even bytes [0,2,4,6,8,10,12,14] in lo64 + 8 odd bytes [1,3,5,7,9,11,13,15] in hi64!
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
        const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        const __m128i packed = _mm_packs_epi16(p0, p1);
        const __m128i split = _mm_shuffle_epi8(packed, kDeinterleave);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(q_even + g * 8u), split);
        _mm_storeh_pi(reinterpret_cast<__m64*>(q_odd + g * 8u), _mm_castsi128_ps(split));
    }
}

// Fast int8 dot of 4 groups (32 even + 32 odd) using Arrow Lake AVX-VNNI vpdpbusd (single-cycle, zero i16 overflow!).
__attribute__((always_inline)) inline __m128i dot4_vnni_i8(__m256i w_ev, __m256i w_od, __m256i xe, __m256i xo) {
#ifdef __AVXVNNI__
    __m256i acc32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_abs_epi8(w_ev), _mm256_sign_epi8(xe, w_ev));
    acc32 = _mm256_dpbusd_epi32(acc32, _mm256_abs_epi8(w_od), _mm256_sign_epi8(xo, w_od));
    return _mm_hadd_epi32(_mm256_castsi256_si128(acc32), _mm256_extracti128_si256(acc32, 1));
#else
    const __m256i kOnes16 = _mm256_set1_epi16(1);
    const __m256i p_ev = _mm256_maddubs_epi16(_mm256_abs_epi8(w_ev), _mm256_sign_epi8(xe, w_ev));
    const __m256i p_od = _mm256_maddubs_epi16(_mm256_abs_epi8(w_od), _mm256_sign_epi8(xo, w_od));
    const __m256i sum32 = _mm256_madd_epi16(_mm256_add_epi16(p_ev, p_od), kOnes16);
    return _mm_hadd_epi32(_mm256_castsi256_si128(sum32), _mm256_extracti128_si256(sum32, 1));
#endif
}

inline float hsum_m128(__m128 v) {
    __m128 shuf = _mm_movehdup_ps(v);
    __m128 sums = _mm_add_ps(v, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}

// AVX-VNNI exact signed-int8 dot product over groups of 16 NVFP4 values against pre-split q8 even/odd activations!
inline float nvfp4_row_dot_avx2(const uint8_t* __restrict__ w_data,
                                const uint8_t* __restrict__ w_scales,
                                const int8_t* __restrict__ x_even,
                                const int8_t* __restrict__ x_odd,
                                const float* __restrict__ x_scales,
                                uint32_t num_groups) {
    const __m128i kLut128 = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m256i kLut256 = _mm256_broadcastsi128_si256(kLut128);
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    const float* f8 = fp8_lut();

    __m128 acc4 = _mm_setzero_ps();
    uint32_t g = 0;
    for (; g + 3u < num_groups; g += 4u) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_data + g * 8u));
        const __m256i w_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(raw, kMask0F));
        const __m256i w_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(raw, 4), kMask0F));
        const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u));
        const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u));
        const __m128i dots4 = dot4_vnni_i8(w_ev, w_od, xe, xo);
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

// Multi-token weight-reuse AVX-VNNI dot: unpacks w_data ONCE across up to `cnt` tokens (cnt <= 32)!
inline void nvfp4_row_dot_multi_avx2(const uint8_t* __restrict__ w_data,
                                     const uint8_t* __restrict__ w_scales,
                                     const int8_t* __restrict__ x_even_base,
                                     const int8_t* __restrict__ x_odd_base,
                                     const float* __restrict__ x_scales_base,
                                     const uint32_t* __restrict__ tok_ids,
                                     uint32_t cnt,
                                     uint32_t num_groups,
                                     float* __restrict__ out_vals) {
    const __m128i kLut128 = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m256i kLut256 = _mm256_broadcastsi128_si256(kLut128);
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    const float* f8 = fp8_lut();
    const uint32_t x_stride_b = num_groups * 8u;

    __m128 acc[32];
    for (uint32_t k = 0; k < cnt; ++k) acc[k] = _mm_setzero_ps();

    for (uint32_t g = 0; g + 3u < num_groups; g += 4u) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_data + g * 8u));
        const __m256i w_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(raw, kMask0F));
        const __m256i w_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(raw, 4), kMask0F));
        const __m128 wsc = _mm_setr_ps(f8[w_scales[g]], f8[w_scales[g + 1]], f8[w_scales[g + 2]], f8[w_scales[g + 3]]);

        for (uint32_t k = 0; k < cnt; ++k) {
            const uint32_t tok = tok_ids[k];
            const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even_base + static_cast<size_t>(tok) * x_stride_b + g * 8u));
            const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd_base + static_cast<size_t>(tok) * x_stride_b + g * 8u));
            const __m128i dots4 = dot4_vnni_i8(w_ev, w_od, xe, xo);
            const __m128 xsc = _mm_loadu_ps(x_scales_base + static_cast<size_t>(tok) * num_groups + g);
            acc[k] = _mm_fmadd_ps(_mm_cvtepi32_ps(dots4), _mm_mul_ps(wsc, xsc), acc[k]);
        }
    }
    for (uint32_t k = 0; k < cnt; ++k) out_vals[k] = hsum_m128(acc[k]);
}

// Fused Gate + Up AVX-VNNI dot product: loads x ONCE for BOTH gate & up rows!
inline void nvfp4_gate_up_dot_avx2(const uint8_t* __restrict__ g_data,
                                   const uint8_t* __restrict__ g_scales,
                                   const uint8_t* __restrict__ u_data,
                                   const uint8_t* __restrict__ u_scales,
                                   const int8_t* __restrict__ x_even,
                                   const int8_t* __restrict__ x_odd,
                                   const float* __restrict__ x_scales,
                                   uint32_t num_groups,
                                   float& out_g,
                                   float& out_u) {
    const __m128i kLut128 = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m256i kLut256 = _mm256_broadcastsi128_si256(kLut128);
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    const float* f8 = fp8_lut();

    __m128 g_acc4 = _mm_setzero_ps();
    __m128 u_acc4 = _mm_setzero_ps();

    uint32_t g = 0;
    for (; g + 3u < num_groups; g += 4u) {
        const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u));
        const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u));
        const __m128 xsc = _mm_loadu_ps(x_scales + g);

        {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g_data + g * 8u));
            const __m256i w_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(raw, kMask0F));
            const __m256i w_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(raw, 4), kMask0F));
            const __m128i dots4 = dot4_vnni_i8(w_ev, w_od, xe, xo);
            const __m128 wsc = _mm_setr_ps(f8[g_scales[g]], f8[g_scales[g + 1]], f8[g_scales[g + 2]], f8[g_scales[g + 3]]);
            g_acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(dots4), _mm_mul_ps(wsc, xsc), g_acc4);
        }
        {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_data + g * 8u));
            const __m256i w_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(raw, kMask0F));
            const __m256i w_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(raw, 4), kMask0F));
            const __m128i dots4 = dot4_vnni_i8(w_ev, w_od, xe, xo);
            const __m128 wsc = _mm_setr_ps(f8[u_scales[g]], f8[u_scales[g + 1]], f8[u_scales[g + 2]], f8[u_scales[g + 3]]);
            u_acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(dots4), _mm_mul_ps(wsc, xsc), u_acc4);
        }
    }

    out_g = hsum_m128(g_acc4);
    out_u = hsum_m128(u_acc4);

    if (g < num_groups) {
        out_g += nvfp4_row_dot_avx2(g_data + g * 8u, g_scales + g, x_even + g * 8u, x_odd + g * 8u, x_scales + g,
                                    num_groups - g);
        out_u += nvfp4_row_dot_avx2(u_data + g * 8u, u_scales + g, x_even + g * 8u, x_odd + g * 8u, x_scales + g,
                                    num_groups - g);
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
    const uint32_t max_fast = (hw >= 16u) ? 12u : hw;
    num_threads_ = std::clamp(num_threads, 1u, max_fast);
    stop_.store(false, std::memory_order_relaxed);
    epoch_.store(0, std::memory_order_relaxed);

    inter_f32_.assign(static_cast<size_t>(kMaxGroupedPairs) * 1024u, 0.0f);
    inter_q8_even_.assign(static_cast<size_t>(kMaxGroupedPairs) * 64u * 8u, 0);
    inter_q8_odd_.assign(static_cast<size_t>(kMaxGroupedPairs) * 64u * 8u, 0);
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
                                       x_q8_even_, x_q8_odd_, x_scales_, num_groups, gv, uv);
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
                        inter_scales_.data() + b * num_groups,
                        num_groups);
                    job.batch_out_ptrs[b][row] += dv * (ds2 * job.weights[b]);
                }
            }
        }
    } else if (job.stage == 5) {
        // Single-barrier grouped Gate+Up across ALL unique missed experts in the layer!
        const uint32_t total_rows = job.num_experts * job.inter_size;
        const uint32_t num_groups = job.hidden_size >> 4;
        const uint32_t row_data_bytes = job.hidden_size >> 1;
        constexpr uint32_t kChunk = 16u;

        while (true) {
            const uint32_t r0 = next_work_.fetch_add(kChunk, std::memory_order_relaxed);
            if (r0 >= total_rows) break;
            const uint32_t r1 = std::min(r0 + kChunk, total_rows);
            for (uint32_t flat = r0; flat < r1; ++flat) {
                const uint32_t u = flat / job.inter_size;
                const uint32_t row = flat % job.inter_size;
                const uint8_t* slot = job.host_slots[u];
                const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
                const uint32_t off = job.unique_off[u];
                const uint32_t cnt = job.unique_cnt[u];

                const uint8_t* g_data = slot + job.gate_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* g_scale = slot + job.gate_scale_off + static_cast<size_t>(row) * num_groups;
                const uint8_t* u_data = slot + job.up_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* u_scale = slot + job.up_scale_off + static_cast<size_t>(row) * num_groups;

                if (cnt == 1u) {
                    const uint32_t tok = job.pair_tok[off];
                    float gv = 0.0f, uv = 0.0f;
                    nvfp4_gate_up_dot_avx2(g_data, g_scale, u_data, u_scale,
                                           x_q8_even_ + static_cast<size_t>(tok) * num_groups * 8u,
                                           x_q8_odd_ + static_cast<size_t>(tok) * num_groups * 8u,
                                           x_scales_ + static_cast<size_t>(tok) * num_groups,
                                           num_groups, gv, uv);
                    gv *= meta->gate_weight_scale2;
                    uv *= meta->up_weight_scale2;
                    inter_f32_[static_cast<size_t>(off) * job.inter_size + row] = (gv / (1.0f + std::exp(-gv))) * uv;
                } else {
                    float g_vals[32], u_vals[32];
                    nvfp4_row_dot_multi_avx2(g_data, g_scale, x_q8_even_, x_q8_odd_, x_scales_,
                                             job.pair_tok + off, cnt, num_groups, g_vals);
                    nvfp4_row_dot_multi_avx2(u_data, u_scale, x_q8_even_, x_q8_odd_, x_scales_,
                                             job.pair_tok + off, cnt, num_groups, u_vals);
                    const float gsc = meta->gate_weight_scale2;
                    const float usc = meta->up_weight_scale2;
                    for (uint32_t k = 0; k < cnt; ++k) {
                        const float gv = g_vals[k] * gsc;
                        const float uv = u_vals[k] * usc;
                        inter_f32_[static_cast<size_t>(off + k) * job.inter_size + row] = (gv / (1.0f + std::exp(-gv))) * uv;
                    }
                }
            }
        }
    } else if (job.stage == 6) {
        // Single-barrier grouped Down+Accumulate across ALL unique missed experts in the layer!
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
                uint32_t pair_indices[32];
                for (uint32_t k = 0; k < cnt; ++k) pair_indices[k] = off + k;

                for (uint32_t row = r0; row < r1; ++row) {
                    const uint8_t* d_data = slot + job.down_data_off + static_cast<size_t>(row) * row_data_bytes;
                    const uint8_t* d_scale = slot + job.down_scale_off + static_cast<size_t>(row) * num_groups;
                    if (cnt == 1u) {
                        const float dv = nvfp4_row_dot_avx2(
                            d_data, d_scale,
                            inter_q8_even_.data() + static_cast<size_t>(off) * num_groups * 8u,
                            inter_q8_odd_.data() + static_cast<size_t>(off) * num_groups * 8u,
                            inter_scales_.data() + static_cast<size_t>(off) * num_groups,
                            num_groups);
                        const uint32_t tok = job.pair_tok[off];
                        job.out_f32[static_cast<size_t>(tok) * job.hidden_size + row] += dv * (ds2 * job.pair_w[off]);
                    } else {
                        float d_vals[32];
                        nvfp4_row_dot_multi_avx2(d_data, d_scale,
                                                 inter_q8_even_.data(), inter_q8_odd_.data(), inter_scales_.data(),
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
                                      uint64_t meta_off) {
    if (num_unique == 0 || batch == 0) return;
    if (num_threads_ == 0) init(12);

    // 1. Quantize x_batch[0..batch-1] ONCE per layer!
    const uint32_t x_groups = hidden_size >> 4;
    for (uint32_t b = 0; b < batch; ++b) {
        quantize_split_q8_16(x_batch + static_cast<size_t>(b) * hidden_size, hidden_size,
                             x_q8_even_ + static_cast<size_t>(b) * x_groups * 8u,
                             x_q8_odd_ + static_cast<size_t>(b) * x_groups * 8u,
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

    // 2. Single-barrier Stage 5: ALL unique experts' Gate+Up+SwiGLU
    dispatch_stage(5);

    // 3. Quantize all pair intermediates
    const uint32_t inter_groups = inter_size >> 4;
    for (uint32_t p = 0; p < total_pairs; ++p) {
        quantize_split_q8_16(inter_f32_.data() + static_cast<size_t>(p) * inter_size, inter_size,
                             inter_q8_even_.data() + static_cast<size_t>(p) * inter_groups * 8u,
                             inter_q8_odd_.data() + static_cast<size_t>(p) * inter_groups * 8u,
                             inter_scales_.data() + static_cast<size_t>(p) * inter_groups);
    }

    // 4. Single-barrier Stage 6: ALL unique experts' Down+Accumulate
    dispatch_stage(6);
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
    quantize_split_q8_16(x_f32, hidden_size, x_q8_even_, x_q8_odd_, x_scales_);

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
                             inter_scales_.data() + k * inter_groups);
    }

    // 4. Stage 2: Down + Weighted Reduce
    dispatch_stage(2);
}

}  // namespace extensa::ops
