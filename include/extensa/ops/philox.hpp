#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define EXTENSA_HD __host__ __device__ __forceinline__
#else
#define EXTENSA_HD inline
#endif

namespace extensa::ops {

// Stateless Philox4x32-10 counter-based PRNG (SPEC-09 §3.2.3):
// Deterministic per-(seed, position, purpose, sub_seq) draws, safe under speculative rollback & replay.
struct Philox4x32 {
    uint32_t v[4];
};

EXTENSA_HD Philox4x32 philox4x32_10(uint64_t seed, uint32_t ctr0, uint32_t ctr1, uint32_t ctr2 = 0u, uint32_t ctr3 = 0u) {
    constexpr uint32_t kMul0 = 0xD2511F53u;
    constexpr uint32_t kMul1 = 0xCD9E8D57u;
    constexpr uint32_t kWeyl0 = 0x9E3779B9u;
    constexpr uint32_t kWeyl1 = 0xBB67AE85u;

    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    uint32_t c0 = ctr0, c1 = ctr1, c2 = ctr2, c3 = ctr3;

#ifdef __CUDACC__
#pragma unroll
#endif
    for (int round = 0; round < 10; ++round) {
        const uint64_t p0 = static_cast<uint64_t>(kMul0) * c0;
        const uint64_t p1 = static_cast<uint64_t>(kMul1) * c2;
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kWeyl0;
        k1 += kWeyl1;
    }
    return Philox4x32{{c0, c1, c2, c3}};
}

// Convert 32-bit uniform output to [0, 1) float with exact 24-bit mantissa spacing.
EXTENSA_HD float philox_u01(uint64_t seed, uint32_t position, uint32_t purpose, uint32_t sub_seq = 0u) {
    const auto r = philox4x32_10(seed, position, purpose, sub_seq, 0u);
    return static_cast<float>(r.v[0] >> 8) * (1.0f / 16777216.0f);
}

enum PhiloxPurpose : uint32_t {
    kPhiloxSample = 0u,
    kPhiloxAccept = 1u,
    kPhiloxCorrect = 2u,
    kPhiloxBonus = 3u,
    kPhiloxDraft = 4u,
    kPhiloxDraftB = 5u,
    kPhiloxTreeAccept = 6u,
    kPhiloxTreeCorrect = 7u,
};

}  // namespace extensa::ops
