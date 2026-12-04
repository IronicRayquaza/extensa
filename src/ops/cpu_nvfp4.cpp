#include "extensa/ops/cpu_nvfp4.hpp"

#include <immintrin.h>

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

// Quantize FP32 vector `x[n]` (n % 16 == 0) into per-16-element q8 blocks,
// pre-split into even indices [2j] and odd indices [2j+1] (8 bytes each per group)
// so AVX2 low/high nibble unpack aligns directly with zero interleaving!
void quantize_split_q8_16(const float* __restrict__ x,
                          uint32_t n,
                          int8_t* __restrict__ q_even,
                          int8_t* __restrict__ q_odd,
                          float* __restrict__ scales) {
    const uint32_t ng = n >> 4;
    for (uint32_t g = 0; g < ng; ++g) {
        const float* xg = x + g * 16u;
        float amax = 0.0f;
        for (uint32_t i = 0; i < 16u; ++i) {
            const float a = std::fabs(xg[i]);
            if (a > amax) amax = a;
        }
        const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        // Fold the 0.5f factor from E2M1*2 integer table directly into x_scales!
        scales[g] = sc * 0.5f;
        int8_t* qe = q_even + g * 8u;
        int8_t* qo = q_odd + g * 8u;
        for (uint32_t j = 0; j < 8u; ++j) {
            const int ve = static_cast<int>(std::lrintf(xg[2u * j] * inv));
            const int vo = static_cast<int>(std::lrintf(xg[2u * j + 1u] * inv));
            qe[j] = static_cast<int8_t>(std::clamp(ve, -127, 127));
            qo[j] = static_cast<int8_t>(std::clamp(vo, -127, 127));
        }
    }
}

// AVX2 exact signed-int8 dot product over 2 groups of 16 NVFP4 values (16 packed bytes = 32 weights)
// against pre-split q8 even/odd activations!
// Returns float sum = dot(g0)*scale0 + dot(g1)*scale1.
inline float nvfp4_row_dot_avx2(const uint8_t* __restrict__ w_data,
                                const uint8_t* __restrict__ w_scales,
                                const int8_t* __restrict__ x_even,
                                const int8_t* __restrict__ x_odd,
                                const float* __restrict__ x_scales,
                                uint32_t num_groups) {
    // E2M1 * 2 exact int8 table: {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
    const __m128i kLut128 = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m256i kLut256 = _mm256_broadcastsi128_si256(kLut128);
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    const __m256i kOnes16 = _mm256_set1_epi16(1);
    const float* f8 = fp8_lut();

    __m128 acc4 = _mm_setzero_ps();

    // Process 4 groups (64 weights = 32 packed bytes) per loop iteration!
    uint32_t g = 0;
    for (; g + 3u < num_groups; g += 4u) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_data + g * 8u));
        const __m256i lo_idx = _mm256_and_si256(raw, kMask0F);
        const __m256i hi_idx = _mm256_and_si256(_mm256_srli_epi16(raw, 4), kMask0F);

        // Signed weights in [-12, +12], 32 bytes = 4 groups of 8 even & 8 odd elements
        const __m256i w_ev = _mm256_shuffle_epi8(kLut256, lo_idx);
        const __m256i w_od = _mm256_shuffle_epi8(kLut256, hi_idx);

        const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u));
        const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u));

        // Exact signed x signed int8 dot via abs(w) * sign(x, w) -> maddubs_epi16 -> madd_epi16
        const __m256i aw_ev = _mm256_abs_epi8(w_ev);
        const __m256i sx_ev = _mm256_sign_epi8(xe, w_ev);
        const __m256i p_ev16 = _mm256_maddubs_epi16(aw_ev, sx_ev);  // 16 x int16 (4 per group)

        const __m256i aw_od = _mm256_abs_epi8(w_od);
        const __m256i sx_od = _mm256_sign_epi8(xo, w_od);
        const __m256i p_od16 = _mm256_maddubs_epi16(aw_od, sx_od);  // 16 x int16 (4 per group)

        // Sum even + odd pairs into 8 x int32 (2 x int32 per group of 16)
        const __m256i sum16 = _mm256_add_epi16(p_ev16, p_od16);
        const __m256i sum32 = _mm256_madd_epi16(sum16, kOnes16);

        // Horizontally pair adjacent int32s -> 4 x int32 (one exact dot product per group g..g+3!)
        // In each 128-bit lane: [a0, a1, b0, b1] -> hadd -> [a0+a1, b0+b1, ...]
        const __m128i lane_lo = _mm256_castsi256_si128(sum32);
        const __m128i lane_hi = _mm256_extracti128_si256(sum32, 1);
        const __m128i dots4 = _mm_hadd_epi32(lane_lo, lane_hi);  // [g0, g1, g2, g3]

        const __m128 f_dots = _mm_cvtepi32_ps(dots4);
        const __m128 wsc = _mm_setr_ps(f8[w_scales[g]], f8[w_scales[g + 1]], f8[w_scales[g + 2]], f8[w_scales[g + 3]]);
        const __m128 xsc = _mm_loadu_ps(x_scales + g);
        const __m128 sc = _mm_mul_ps(wsc, xsc);
        acc4 = _mm_fmadd_ps(f_dots, sc, acc4);
    }

    // Horizontal sum of acc4
    __m128 shuf = _mm_movehdup_ps(acc4);
    __m128 sums = _mm_add_ps(acc4, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    float total = _mm_cvtss_f32(_mm_add_ss(sums, shuf));

    // Scalar tail (only needed if num_groups % 4 != 0, e.g. tiny unit tests)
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

// Fused Gate + Up AVX2 dot product: loads x_even, x_odd, x_scales ONCE for BOTH gate & up rows!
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
    const __m256i kOnes16 = _mm256_set1_epi16(1);
    const float* f8 = fp8_lut();

    __m128 g_acc4 = _mm_setzero_ps();
    __m128 u_acc4 = _mm_setzero_ps();

    uint32_t g = 0;
    for (; g + 3u < num_groups; g += 4u) {
        const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u));
        const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u));
        const __m128 xsc = _mm_loadu_ps(x_scales + g);

        // Gate 4 groups
        {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g_data + g * 8u));
            const __m256i w_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(raw, kMask0F));
            const __m256i w_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(raw, 4), kMask0F));
            const __m256i p_ev = _mm256_maddubs_epi16(_mm256_abs_epi8(w_ev), _mm256_sign_epi8(xe, w_ev));
            const __m256i p_od = _mm256_maddubs_epi16(_mm256_abs_epi8(w_od), _mm256_sign_epi8(xo, w_od));
            const __m256i sum32 = _mm256_madd_epi16(_mm256_add_epi16(p_ev, p_od), kOnes16);
            const __m128i dots4 = _mm_hadd_epi32(_mm256_castsi256_si128(sum32), _mm256_extracti128_si256(sum32, 1));
            const __m128 wsc = _mm_setr_ps(f8[g_scales[g]], f8[g_scales[g + 1]], f8[g_scales[g + 2]], f8[g_scales[g + 3]]);
            g_acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(dots4), _mm_mul_ps(wsc, xsc), g_acc4);
        }
        // Up 4 groups (reusing xe, xo, xsc in registers!)
        {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_data + g * 8u));
            const __m256i w_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(raw, kMask0F));
            const __m256i w_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(raw, 4), kMask0F));
            const __m256i p_ev = _mm256_maddubs_epi16(_mm256_abs_epi8(w_ev), _mm256_sign_epi8(xe, w_ev));
            const __m256i p_od = _mm256_maddubs_epi16(_mm256_abs_epi8(w_od), _mm256_sign_epi8(xo, w_od));
            const __m256i sum32 = _mm256_madd_epi16(_mm256_add_epi16(p_ev, p_od), kOnes16);
            const __m128i dots4 = _mm_hadd_epi32(_mm256_castsi256_si128(sum32), _mm256_extracti128_si256(sum32, 1));
            const __m128 wsc = _mm_setr_ps(f8[u_scales[g]], f8[u_scales[g + 1]], f8[u_scales[g + 2]], f8[u_scales[g + 3]]);
            u_acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(dots4), _mm_mul_ps(wsc, xsc), u_acc4);
        }
    }

    auto hsum = [](__m128 v) -> float {
        __m128 shuf = _mm_movehdup_ps(v);
        __m128 sums = _mm_add_ps(v, shuf);
        shuf = _mm_movehl_ps(shuf, sums);
        return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
    };
    out_g = hsum(g_acc4);
    out_u = hsum(u_acc4);

    if (g < num_groups) {
        out_g += nvfp4_row_dot_avx2(g_data + g * 8u, g_scales + g, x_even + g * 8u, x_odd + g * 8u, x_scales + g,
                                    num_groups - g);
        out_u += nvfp4_row_dot_avx2(u_data + g * 8u, u_scales + g, x_even + g * 8u, x_odd + g * 8u, x_scales + g,
                                    num_groups - g);
    }
}

}  // namespace

CpuNvfp4Pool::~CpuNvfp4Pool() { shutdown(); }

void CpuNvfp4Pool::init(uint32_t num_threads) {
    shutdown();
    const uint32_t hw = std::max<uint32_t>(1, std::thread::hardware_concurrency());
    num_threads_ = std::clamp(num_threads, 1u, std::min<uint32_t>(hw, 14u));
    stop_.store(false, std::memory_order_relaxed);
    epoch_.store(0, std::memory_order_relaxed);

    // Spawn num_threads_ - 1 background workers; calling thread acts as worker 0!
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
    uint64_t seen = 0;
    while (true) {
        // Short low-latency spin (~500 us) before sleeping on condvar (zero idle CPU, <1 us active wake!).
        uint64_t cur = epoch_.load(std::memory_order_acquire);
        if (cur == seen) {
            for (int spin = 0; spin < 20000; ++spin) {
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
                        inter_q8_even_ + k * num_groups * 8u,
                        inter_q8_odd_ + k * num_groups * 8u,
                        inter_scales_ + k * num_groups,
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
                        inter_q8_even_ + b * num_groups * 8u,
                        inter_q8_odd_ + b * num_groups * 8u,
                        inter_scales_ + b * num_groups,
                        num_groups);
                    job.batch_out_ptrs[b][row] += dv * (ds2 * job.weights[b]);
                }
            }
        }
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
        quantize_split_q8_16(inter_f32_ + b * inter_size, inter_size,
                             inter_q8_even_ + b * inter_groups * 8u,
                             inter_q8_odd_ + b * inter_groups * 8u,
                             inter_scales_ + b * inter_groups);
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
        quantize_split_q8_16(inter_f32_ + k * inter_size, inter_size,
                             inter_q8_even_ + k * inter_groups * 8u,
                             inter_q8_odd_ + k * inter_groups * 8u,
                             inter_scales_ + k * inter_groups);
    }

    // 4. Stage 2: Down + Weighted Reduce
    dispatch_stage(2);
}

}  // namespace extensa::ops
