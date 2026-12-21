// SIMD stages, byte-identical to Stages.hpp; each kernel file sets EEDI2_SIMD_* and its own EEDI2_SCALAR_NS.
#ifndef EEDI2_KERNELS_IMPL_HPP_
#define EEDI2_KERNELS_IMPL_HPP_

#include <cstring>

#include "Stages.hpp"

#if defined(EEDI2_SIMD_AVX2)
#include <immintrin.h>
#define EEDI2_X86_SIMD 1
#elif defined(EEDI2_SIMD_SSE41)
#include <smmintrin.h>
#define EEDI2_X86_SIMD 1
#elif defined(EEDI2_SIMD_SSE2)
#include <emmintrin.h>
#define EEDI2_X86_SIMD 1
#elif defined(EEDI2_SIMD_NEON)
#include <arm_neon.h>
#else
#error "no instruction set selected"
#endif

namespace eedi2 {
namespace sc = EEDI2_SCALAR_NS;
namespace {

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Vector layer: V16 holds int16 lanes, V32 int32 lanes, VF float lanes. Masks are all-ones lanes of the same type.

#if defined(EEDI2_X86_SIMD)

#if defined(EEDI2_SIMD_AVX2)
typedef __m256i SI;
typedef __m256 SF;
#define MM(op) _mm256_##op
#define SI_AND _mm256_and_si256
#define SI_OR _mm256_or_si256
#define SI_ANDNOT _mm256_andnot_si256
#define SI_XOR _mm256_xor_si256
#define SI_ZERO _mm256_setzero_si256
#else
typedef __m128i SI;
typedef __m128 SF;
#define MM(op) _mm_##op
#define SI_AND _mm_and_si128
#define SI_OR _mm_or_si128
#define SI_ANDNOT _mm_andnot_si128
#define SI_XOR _mm_xor_si128
#define SI_ZERO _mm_setzero_si128
#endif

struct V16 { SI v; enum { N = sizeof(SI) / 2 }; };
struct V32 { SI v; enum { N = sizeof(SI) / 4 }; };
struct VF { SF v; };

inline V16 mk16(SI v) { return V16{ v }; }
inline V32 mk32(SI v) { return V32{ v }; }

template<class V> inline V vset(int x);
template<> inline V16 vset<V16>(int x) { return mk16(MM(set1_epi16)(static_cast<short>(x))); }
template<> inline V32 vset<V32>(int x) { return mk32(MM(set1_epi32)(x)); }
template<class V> inline V vzero() { return V{ SI_ZERO() }; }

inline V16 add(V16 a, V16 b) { return mk16(MM(add_epi16)(a.v, b.v)); }
inline V16 sub(V16 a, V16 b) { return mk16(MM(sub_epi16)(a.v, b.v)); }
inline V16 vmin(V16 a, V16 b) { return mk16(MM(min_epi16)(a.v, b.v)); }
inline V16 vmax(V16 a, V16 b) { return mk16(MM(max_epi16)(a.v, b.v)); }
inline V16 eq(V16 a, V16 b) { return mk16(MM(cmpeq_epi16)(a.v, b.v)); }
inline V16 gt(V16 a, V16 b) { return mk16(MM(cmpgt_epi16)(a.v, b.v)); }
inline V16 mul(V16 a, V16 b) { return mk16(MM(mullo_epi16)(a.v, b.v)); }
inline V16 sra(V16 a, int n) { return mk16(MM(sra_epi16)(a.v, _mm_cvtsi32_si128(n))); }
inline V16 srl(V16 a, int n) { return mk16(MM(srl_epi16)(a.v, _mm_cvtsi32_si128(n))); }
inline V16 sll(V16 a, int n) { return mk16(MM(sll_epi16)(a.v, _mm_cvtsi32_si128(n))); }

inline V32 add(V32 a, V32 b) { return mk32(MM(add_epi32)(a.v, b.v)); }
inline V32 sub(V32 a, V32 b) { return mk32(MM(sub_epi32)(a.v, b.v)); }
inline V32 eq(V32 a, V32 b) { return mk32(MM(cmpeq_epi32)(a.v, b.v)); }
inline V32 gt(V32 a, V32 b) { return mk32(MM(cmpgt_epi32)(a.v, b.v)); }
inline V32 sra(V32 a, int n) { return mk32(MM(sra_epi32)(a.v, _mm_cvtsi32_si128(n))); }
inline V32 srl(V32 a, int n) { return mk32(MM(srl_epi32)(a.v, _mm_cvtsi32_si128(n))); }
inline V32 sll(V32 a, int n) { return mk32(MM(sll_epi32)(a.v, _mm_cvtsi32_si128(n))); }

template<class V> inline V band(V a, V b) { return V{ SI_AND(a.v, b.v) }; }
template<class V> inline V bor(V a, V b) { return V{ SI_OR(a.v, b.v) }; }
// a & ~m
template<class V> inline V bclear(V a, V m) { return V{ SI_ANDNOT(m.v, a.v) }; }
template<class V> inline V bnot(V a) { return V{ SI_XOR(a.v, MM(set1_epi32)(-1)) }; }
template<class V> inline bool any(V m) { return MM(movemask_epi8)(m.v) != 0; }

#if defined(EEDI2_SIMD_SSE2)
template<class V> inline V blend(V m, V a, V b) { return V{ SI_OR(SI_AND(m.v, b.v), SI_ANDNOT(m.v, a.v)) }; }
inline V32 vmin(V32 a, V32 b) { return blend(gt(a, b), a, b); }
inline V32 vmax(V32 a, V32 b) { return blend(gt(a, b), b, a); }
inline V32 mul(V32 a, V32 b) {
    const __m128i even = _mm_mul_epu32(a.v, b.v);
    const __m128i odd = _mm_mul_epu32(_mm_srli_epi64(a.v, 32), _mm_srli_epi64(b.v, 32));
    return mk32(_mm_unpacklo_epi32(_mm_shuffle_epi32(even, _MM_SHUFFLE(0, 0, 2, 0)), _mm_shuffle_epi32(odd, _MM_SHUFFLE(0, 0, 2, 0))));
}
#else
template<class V> inline V blend(V m, V a, V b) { return V{ MM(blendv_epi8)(a.v, b.v, m.v) }; }
inline V32 vmin(V32 a, V32 b) { return mk32(MM(min_epi32)(a.v, b.v)); }
inline V32 vmax(V32 a, V32 b) { return mk32(MM(max_epi32)(a.v, b.v)); }
inline V32 mul(V32 a, V32 b) { return mk32(MM(mullo_epi32)(a.v, b.v)); }
#endif

// Loads of N samples, zero extended to the lane width.
#if defined(EEDI2_SIMD_AVX2)
inline V16 ld16(const uint8_t * p) { return mk16(_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p)))); }
inline V16 ld16(const uint16_t * p) { return mk16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p))); }
inline V32 ld32(const uint8_t * p) { return mk32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p)))); }
inline V32 ld32(const uint16_t * p) { return mk32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p)))); }
inline V32 ld32(const int * p) { return mk32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p))); }

inline void st(uint8_t * p, V16 a) {
    const __m256i q = _mm256_permute4x64_epi64(_mm256_packus_epi16(a.v, a.v), 0xD8);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(p), _mm256_castsi256_si128(q));
}
inline void st(uint16_t * p, V16 a) { _mm256_storeu_si256(reinterpret_cast<__m256i *>(p), a.v); }
inline void st(uint8_t * p, V32 a) {
    // bytes 0-3 of each 128 bit lane hold the eight samples
    const __m256i w = _mm256_packus_epi16(_mm256_packs_epi32(a.v, a.v), a.v);
    const __m256i q = _mm256_permutevar8x32_epi32(w, _mm256_setr_epi32(0, 4, 0, 0, 0, 0, 0, 0));
    _mm_storel_epi64(reinterpret_cast<__m128i *>(p), _mm256_castsi256_si128(q));
}
inline void st(uint16_t * p, V32 a) {
    const __m256i q = _mm256_permute4x64_epi64(_mm256_packus_epi32(a.v, a.v), 0xD8);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(p), _mm256_castsi256_si128(q));
}
inline void st(int * p, V32 a) { _mm256_storeu_si256(reinterpret_cast<__m256i *>(p), a.v); }
inline void st(int16_t * p, V16 a) { _mm256_storeu_si256(reinterpret_cast<__m256i *>(p), a.v); }
#else
inline V16 ld16(const uint8_t * p) { return mk16(_mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p)), _mm_setzero_si128())); }
inline V16 ld16(const uint16_t * p) { return mk16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p))); }
inline V32 ld32(const uint8_t * p) {
    int v;
    std::memcpy(&v, p, 4);
    const __m128i z = _mm_setzero_si128();
    return mk32(_mm_unpacklo_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128(v), z), z));
}
inline V32 ld32(const uint16_t * p) { return mk32(_mm_unpacklo_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p)), _mm_setzero_si128())); }
inline V32 ld32(const int * p) { return mk32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p))); }

inline void st(uint8_t * p, V16 a) { _mm_storel_epi64(reinterpret_cast<__m128i *>(p), _mm_packus_epi16(a.v, a.v)); }
inline void st(uint16_t * p, V16 a) { _mm_storeu_si128(reinterpret_cast<__m128i *>(p), a.v); }
inline void st(uint8_t * p, V32 a) {
    const int v = _mm_cvtsi128_si32(_mm_packus_epi16(_mm_packs_epi32(a.v, a.v), a.v));
    std::memcpy(p, &v, 4);
}
inline void st(uint16_t * p, V32 a) {
#if defined(EEDI2_SIMD_SSE2)
    // packs saturates signed: move 0..65535 into the int16 range and back
    const __m128i bias = _mm_set1_epi32(32768);
    const __m128i q = _mm_add_epi16(_mm_packs_epi32(_mm_sub_epi32(a.v, bias), _mm_sub_epi32(a.v, bias)), _mm_set1_epi16(-32768));
#else
    const __m128i q = _mm_packus_epi32(a.v, a.v);
#endif
    _mm_storel_epi64(reinterpret_cast<__m128i *>(p), q);
}
inline void st(int * p, V32 a) { _mm_storeu_si128(reinterpret_cast<__m128i *>(p), a.v); }
inline void st(int16_t * p, V16 a) { _mm_storeu_si128(reinterpret_cast<__m128i *>(p), a.v); }
#endif

// Float lanes from int32 lanes and back (truncating, like static_cast<int>).
inline VF tof(V32 a) { return VF{ MM(cvtepi32_ps)(a.v) }; }
inline V32 toi(VF a) { return mk32(MM(cvttps_epi32)(a.v)); }
inline VF fset(float x) { return VF{ MM(set1_ps)(x) }; }
inline VF fadd(VF a, VF b) { return VF{ MM(add_ps)(a.v, b.v) }; }
inline VF fsub(VF a, VF b) { return VF{ MM(sub_ps)(a.v, b.v) }; }
inline VF fmul(VF a, VF b) { return VF{ MM(mul_ps)(a.v, b.v) }; }
inline VF fdiv(VF a, VF b) { return VF{ MM(div_ps)(a.v, b.v) }; }

// Non-negative int16 lanes as two int32 halves and back; the halves pair up with pack16 in both lane orders.
inline void widen(V16 a, V32 * lo, V32 * hi) {
    lo->v = MM(unpacklo_epi16)(a.v, SI_ZERO());
    hi->v = MM(unpackhi_epi16)(a.v, SI_ZERO());
}
inline V16 pack16(V32 lo, V32 hi) { return mk16(MM(packs_epi32)(lo.v, hi.v)); }

#elif defined(EEDI2_SIMD_NEON)

struct V16 { int16x8_t v; enum { N = 8 }; };
struct V32 { int32x4_t v; enum { N = 4 }; };
struct VF { float32x4_t v; };

inline V16 mk16(int16x8_t v) { return V16{ v }; }
inline V32 mk32(int32x4_t v) { return V32{ v }; }
inline V16 m16(uint16x8_t m) { return V16{ vreinterpretq_s16_u16(m) }; }
inline V32 m32(uint32x4_t m) { return V32{ vreinterpretq_s32_u32(m) }; }

template<class V> inline V vset(int x);
template<> inline V16 vset<V16>(int x) { return mk16(vdupq_n_s16(static_cast<int16_t>(x))); }
template<> inline V32 vset<V32>(int x) { return mk32(vdupq_n_s32(x)); }
template<class V> inline V vzero() { return vset<V>(0); }

inline V16 add(V16 a, V16 b) { return mk16(vaddq_s16(a.v, b.v)); }
inline V16 sub(V16 a, V16 b) { return mk16(vsubq_s16(a.v, b.v)); }
inline V16 vmin(V16 a, V16 b) { return mk16(vminq_s16(a.v, b.v)); }
inline V16 vmax(V16 a, V16 b) { return mk16(vmaxq_s16(a.v, b.v)); }
inline V16 eq(V16 a, V16 b) { return m16(vceqq_s16(a.v, b.v)); }
inline V16 gt(V16 a, V16 b) { return m16(vcgtq_s16(a.v, b.v)); }
inline V16 mul(V16 a, V16 b) { return mk16(vmulq_s16(a.v, b.v)); }
inline V16 sra(V16 a, int n) { return mk16(vshlq_s16(a.v, vdupq_n_s16(static_cast<int16_t>(-n)))); }
inline V16 srl(V16 a, int n) { return mk16(vreinterpretq_s16_u16(vshlq_u16(vreinterpretq_u16_s16(a.v), vdupq_n_s16(static_cast<int16_t>(-n))))); }
inline V16 sll(V16 a, int n) { return mk16(vshlq_s16(a.v, vdupq_n_s16(static_cast<int16_t>(n)))); }

inline V32 add(V32 a, V32 b) { return mk32(vaddq_s32(a.v, b.v)); }
inline V32 sub(V32 a, V32 b) { return mk32(vsubq_s32(a.v, b.v)); }
inline V32 vmin(V32 a, V32 b) { return mk32(vminq_s32(a.v, b.v)); }
inline V32 vmax(V32 a, V32 b) { return mk32(vmaxq_s32(a.v, b.v)); }
inline V32 eq(V32 a, V32 b) { return m32(vceqq_s32(a.v, b.v)); }
inline V32 gt(V32 a, V32 b) { return m32(vcgtq_s32(a.v, b.v)); }
inline V32 mul(V32 a, V32 b) { return mk32(vmulq_s32(a.v, b.v)); }
inline V32 sra(V32 a, int n) { return mk32(vshlq_s32(a.v, vdupq_n_s32(-n))); }
inline V32 srl(V32 a, int n) { return mk32(vreinterpretq_s32_u32(vshlq_u32(vreinterpretq_u32_s32(a.v), vdupq_n_s32(-n)))); }
inline V32 sll(V32 a, int n) { return mk32(vshlq_s32(a.v, vdupq_n_s32(n))); }

inline V16 band(V16 a, V16 b) { return mk16(vandq_s16(a.v, b.v)); }
inline V32 band(V32 a, V32 b) { return mk32(vandq_s32(a.v, b.v)); }
inline V16 bor(V16 a, V16 b) { return mk16(vorrq_s16(a.v, b.v)); }
inline V32 bor(V32 a, V32 b) { return mk32(vorrq_s32(a.v, b.v)); }
inline V16 bclear(V16 a, V16 m) { return mk16(vbicq_s16(a.v, m.v)); }
inline V32 bclear(V32 a, V32 m) { return mk32(vbicq_s32(a.v, m.v)); }
inline V16 bnot(V16 a) { return mk16(vmvnq_s16(a.v)); }
inline V32 bnot(V32 a) { return mk32(vmvnq_s32(a.v)); }
inline bool any(V16 m) { return vmaxvq_u16(vreinterpretq_u16_s16(m.v)) != 0; }
inline bool any(V32 m) { return vmaxvq_u32(vreinterpretq_u32_s32(m.v)) != 0; }
inline V16 blend(V16 m, V16 a, V16 b) { return mk16(vbslq_s16(vreinterpretq_u16_s16(m.v), b.v, a.v)); }
inline V32 blend(V32 m, V32 a, V32 b) { return mk32(vbslq_s32(vreinterpretq_u32_s32(m.v), b.v, a.v)); }

inline V16 ld16(const uint8_t * p) { return mk16(vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p)))); }
inline V16 ld16(const uint16_t * p) { return mk16(vreinterpretq_s16_u16(vld1q_u16(p))); }
inline V32 ld32(const uint8_t * p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return mk32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(v)))))));
}
inline V32 ld32(const uint16_t * p) { return mk32(vreinterpretq_s32_u32(vmovl_u16(vld1_u16(p)))); }
inline V32 ld32(const int * p) { return mk32(vld1q_s32(p)); }

inline void st(uint8_t * p, V16 a) { vst1_u8(p, vqmovun_s16(a.v)); }
inline void st(uint16_t * p, V16 a) { vst1q_u16(p, vreinterpretq_u16_s16(a.v)); }
inline void st(uint8_t * p, V32 a) {
    const uint8x8_t b = vqmovn_u16(vcombine_u16(vqmovun_s32(a.v), vdup_n_u16(0)));
    const uint32_t v = vget_lane_u32(vreinterpret_u32_u8(b), 0);
    std::memcpy(p, &v, 4);
}
inline void st(uint16_t * p, V32 a) { vst1_u16(p, vqmovun_s32(a.v)); }
inline void st(int * p, V32 a) { vst1q_s32(p, a.v); }
inline void st(int16_t * p, V16 a) { vst1q_s16(p, a.v); }

inline VF tof(V32 a) { return VF{ vcvtq_f32_s32(a.v) }; }
inline V32 toi(VF a) { return mk32(vcvtq_s32_f32(a.v)); }
inline VF fset(float x) { return VF{ vdupq_n_f32(x) }; }
inline VF fadd(VF a, VF b) { return VF{ vaddq_f32(a.v, b.v) }; }
inline VF fsub(VF a, VF b) { return VF{ vsubq_f32(a.v, b.v) }; }
inline VF fmul(VF a, VF b) { return VF{ vmulq_f32(a.v, b.v) }; }
inline VF fdiv(VF a, VF b) { return VF{ vdivq_f32(a.v, b.v) }; }

inline void widen(V16 a, V32 * lo, V32 * hi) {
    lo->v = vmovl_s16(vget_low_s16(a.v));
    hi->v = vmovl_high_s16(a.v);
}
inline V16 pack16(V32 lo, V32 hi) { return mk16(vcombine_s16(vqmovn_s32(lo.v), vqmovn_s32(hi.v))); }

#endif

#if defined(EEDI2_X86_SIMD)
inline int popcnt32(unsigned v) {
    v = v - ((v >> 1) & 0x55555555u);
    v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
    return static_cast<int>((((v + (v >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24);
}
inline int laneCount(V16 m) { return popcnt32(static_cast<unsigned>(MM(movemask_epi8)(m.v))) / 2; }
inline int laneCount(V32 m) { return popcnt32(static_cast<unsigned>(MM(movemask_epi8)(m.v))) / 4; }
#else
inline int laneCount(V16 m) { return -vaddvq_s16(m.v); }
inline int laneCount(V32 m) { return -vaddvq_s32(m.v); }
#endif

// Helpers on top of the layer.
template<class V> inline V lt(V a, V b) { return gt(b, a); }
template<class V> inline V absd(V a, V b) { return sub(vmax(a, b), vmin(a, b)); }
template<class V> inline V vabs(V a) { return vmax(a, sub(vzero<V>(), a)); }
template<class V> inline V le(V a, V b) { return bnot(gt(a, b)); }

inline V16 ld(V16, const uint8_t * p) { return ld16(p); }
inline V16 ld(V16, const uint16_t * p) { return ld16(p); }
inline V32 ld(V32, const uint8_t * p) { return ld32(p); }
inline V32 ld(V32, const uint16_t * p) { return ld32(p); }
inline V32 ld(V32, const int * p) { return ld32(p); }

// Lane type for direction maps and source samples: int16 holds 8 bit sums, 16 bit samples need int32.
template<typename T> struct LaneFor;
template<> struct LaneFor<uint8_t> { typedef V16 type; };
template<> struct LaneFor<uint16_t> { typedef V32 type; };

alignas(64) const uint16_t kIota16[16] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
alignas(64) const int kIota32[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
inline V16 iota(V16) { return ld16(kIota16); }
inline V32 iota(V32) { return ld32(kIota32); }

inline void lanes(V16 a, int * out) {
    alignas(32) int16_t t[16];
    st(t, a);
    for (int i = 0; i < V16::N; i++)
        out[i] = t[i];
}
inline void lanes(V32 a, int * out) { st(out, a); }

// static_cast<int>(static_cast<float>(sum + mid) / (count + 1) + 0.5f) per lane.
inline V32 meanRound(V32 sum, V32 mid, V32 count) {
    const VF q = fdiv(tof(add(sum, mid)), tof(add(count, vset<V32>(1))));
    return toi(fadd(q, fset(0.5f)));
}
inline V16 meanRound(V16 sum, V16 mid, V16 count) {
    V32 s0, s1, m0, m1, c0, c1;
    widen(sum, &s0, &s1);
    widen(mid, &m0, &m1);
    widen(count, &c0, &c1);
    return pack16(meanRound(s0, m0, c0), meanRound(s1, m1, c1));
}

// limlut2[idx] of makeParams for idx 0..32: 6 6 7 7 8 8 9 9 9 10 10 11 11 12 ... 12 -1 -1, scaled by 1 << shift.
template<class V>
inline V limlut(V idx, int shift) {
    V lim = vset<V>(6);
    lim = sub(lim, gt(idx, vset<V>(1)));
    lim = sub(lim, gt(idx, vset<V>(3)));
    lim = sub(lim, gt(idx, vset<V>(5)));
    lim = sub(lim, gt(idx, vset<V>(8)));
    lim = sub(lim, gt(idx, vset<V>(10)));
    lim = sub(lim, gt(idx, vset<V>(12)));
    lim = blend(gt(idx, vset<V>(30)), lim, vset<V>(-1));
    return sll(lim, shift);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Edge mask, erode, dilate, small gaps

template<typename T>
void buildEdgeMask(const Ctx<T> & c, Plane<const T> src, Plane<T> dst) noexcept {
    typedef V32 V;
    const int N = V::N;
    const int shift = c.shift;
    sc::fillPlane(dst, c.width, c.height, 0);

    const V ten = vset<V>(10 << shift), peak = vset<V>(c.peak), nine = vset<V>(9), two = vset<V>(2), minus1 = vset<V>(-1);
    const V vth = vset<V>(c.prm->vthresh), mth = vset<V>(c.prm->mthresh), lth = vset<V>(c.prm->lthresh);

    for (int y = 1; y < c.height - 1; y++) {
        const T * pp = src.row(y - 1), * p = src.row(y), * pn = src.row(y + 1);
        T * d = dst.row(y);
        int x = 1;
        for (; x + N <= c.width - 1; x += N) {
            const V am = ld32(pp + x - 1), a0 = ld32(pp + x), ap = ld32(pp + x + 1);
            const V bm = ld32(p + x - 1), b0 = ld32(p + x), bp = ld32(p + x + 1);
            const V cm = ld32(pn + x - 1), c0 = ld32(pn + x), cp = ld32(pn + x + 1);

            auto flat = [&](V a, V b, V cc) { return band(band(lt(absd(a, b), ten), lt(absd(b, cc), ten)), lt(absd(a, cc), ten)); };
            const V skip = bor(flat(a0, b0, c0), band(flat(am, bm, cm), flat(ap, bp, cp)));
            if (!any(bnot(skip)))
                continue;

            const V sum = srl(add(add(add(add(am, a0), add(ap, bm)), add(add(b0, bp), add(cm, c0))), cp), shift);
            auto sq = [&](V v) { const V s = srl(v, shift); return mul(s, s); };
            const V sumsq = add(add(add(add(sq(am), sq(a0)), add(sq(ap), sq(bm))), add(add(sq(b0), sq(bp)), add(sq(cm), sq(c0)))), sq(cp));
            const V var = sub(mul(nine, sumsq), mul(sum, sum));
            // unsigned var < vthresh: a negative difference wraps to a large unsigned value
            const V lowVar = band(gt(var, minus1), lt(var, vth));

            const V ix = srl(absd(bp, bm), shift);
            const V iy = srl(vmax(vmax(absd(a0, c0), absd(a0, b0)), absd(b0, c0)), shift);
            const V weakGrad = lt(add(mul(ix, ix), mul(iy, iy)), mth);
            const V ixx = srl(vabs(sub(add(bm, bp), mul(two, b0))), shift);
            const V iyy = srl(vabs(sub(add(a0, c0), mul(two, b0))), shift);
            const V weakLap = lt(add(ixx, iyy), lth);

            const V noEdge = bor(bor(skip, lowVar), band(weakGrad, weakLap));
            st(d + x, bclear(peak, noEdge));
        }
        sc::edgeMaskRow(c, pp, p, pn, d, x, c.width - 1);
    }
}

// Number of peak samples around x, negated (each match adds -1).
template<typename T>
inline V16 negCount(const T * pp, const T * p, const T * pn, int x, V16 peak) {
    V16 s = add(add(eq(ld16(pp + x - 1), peak), eq(ld16(pp + x), peak)), eq(ld16(pp + x + 1), peak));
    s = add(s, add(eq(ld16(p + x - 1), peak), eq(ld16(p + x + 1), peak)));
    return add(s, add(add(eq(ld16(pn + x - 1), peak), eq(ld16(pn + x), peak)), eq(ld16(pn + x + 1), peak)));
}

template<typename T>
void erode(const Ctx<T> & c, Plane<const T> msk, Plane<T> dst) noexcept {
    const int N = V16::N;
    sc::copyPlane(dst, msk, c.width, c.height);
    const V16 peak = vset<V16>(c.peak);
    const V16 thr = vset<V16>(-sc::mn(c.prm->estr, 9));
    for (int y = 1; y < c.height - 1; y++) {
        const T * pp = msk.row(y - 1), * p = msk.row(y), * pn = msk.row(y + 1);
        T * d = dst.row(y);
        int x = 1;
        for (; x + N <= c.width - 1; x += N) {
            const V16 m = ld16(p + x);
            // count < estr
            const V16 clear = band(eq(m, peak), gt(negCount(pp, p, pn, x, peak), thr));
            st(d + x, bclear(m, clear));
        }
        sc::erodeRow(c, pp, p, pn, d, x, c.width - 1);
    }
}

template<typename T>
void dilate(const Ctx<T> & c, Plane<const T> msk, Plane<T> dst) noexcept {
    const int N = V16::N;
    sc::copyPlane(dst, msk, c.width, c.height);
    const V16 peak = vset<V16>(c.peak);
    const V16 thr = vset<V16>(-sc::mn(c.prm->dstr, 9));
    for (int y = 1; y < c.height - 1; y++) {
        const T * pp = msk.row(y - 1), * p = msk.row(y), * pn = msk.row(y + 1);
        T * d = dst.row(y);
        int x = 1;
        for (; x + N <= c.width - 1; x += N) {
            const V16 m = ld16(p + x);
            // count >= dstr
            const V16 set = bclear(eq(m, vzero<V16>()), gt(negCount(pp, p, pn, x, peak), thr));
            st(d + x, blend(set, m, peak));
        }
        sc::dilateRow(c, pp, p, pn, d, x, c.width - 1);
    }
}

template<typename T>
void removeSmallHorzGaps(const Ctx<T> & c, Plane<const T> msk, Plane<T> dst) noexcept {
    const int N = V16::N;
    sc::copyPlane(dst, msk, c.width, c.height);
    const V16 peak = vset<V16>(c.peak), zero = vzero<V16>();
    for (int y = 1; y < c.height - 1; y++) {
        const T * p = msk.row(y);
        T * d = dst.row(y);
        int x = 3;
        for (; x + N <= c.width - 3; x += N) {
            const V16 m = ld16(p + x);
            const V16 l1 = bnot(eq(ld16(p + x - 1), zero)), l2 = bnot(eq(ld16(p + x - 2), zero)), l3 = bnot(eq(ld16(p + x - 3), zero));
            const V16 r1 = bnot(eq(ld16(p + x + 1), zero)), r2 = bnot(eq(ld16(p + x + 2), zero)), r3 = bnot(eq(ld16(p + x + 3), zero));
            const V16 set = bnot(eq(m, zero));
            const V16 keep = bor(bor(bor(l1, l2), bor(l3, r1)), bor(r2, r3));
            const V16 fill = bor(bor(band(r1, bor(bor(l1, l2), l3)), band(r2, bor(l1, l2))), band(r3, l1));
            const V16 whenSet = band(m, keep);
            const V16 whenClear = blend(fill, m, peak);
            st(d + x, blend(set, whenClear, whenSet));
        }
        sc::gapsRow(c, p, d, x, c.width - 3);
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// calcDirections: the search over u runs for N pixels at once, each lane with its own range and masks.

template<typename T>
void calcDirections(const Ctx<T> & c, Plane<const T> src, Plane<const T> msk, Plane<T> dst) noexcept {
    typedef typename LaneFor<T>::type V;
    const int N = V::N;
    const int width = c.width, height = c.height;
    const int maxd = sc::planeMaxd(c);

    sc::fillPlane(dst, width, height, c.peak);

    const V peak = vset<V>(c.peak), none = vset<V>(-5000), one = vset<V>(1), six = vset<V>(6), nine = vset<V>(9);
    // min0 * 9 stays far below 2^30 (and below 2^15 for 8 bit), so clamping the thresholds keeps every minimum
    const int nt19 = static_cast<int>(sc::mn(c.prm->nt19, 1u << 30)), nt13 = static_cast<int>(sc::mn(c.prm->nt13, 1u << 30));
    const bool narrow = sizeof(T) == 1;
    const V vnt19 = vset<V>(narrow ? sc::mn(nt19, 32767) : nt19), vnt13 = vset<V>(narrow ? sc::mn(nt13, 32767) : nt13);
    const int sparse = N >= 16 ? 2 : 1;

    for (int y = 1; y < height - 1; y++) {
        const sc::DirRows<T> r = sc::dirRows(src, msk, dst, y);
        const bool first = y == 1, last = y == height - 2, hasPrev2 = y > 1, hasNext2 = y < height - 2;
        int x = 1;
        for (; x + N <= width - 1; x += N) {
            const V active = band(eq(ld(V(), r.mskp + x), peak), bor(eq(ld(V(), r.mskp + x - 1), peak), eq(ld(V(), r.mskp + x + 1), peak)));
            if (!any(active))
                continue;
            // A few edge pixels are cheaper one by one: the vector search always covers the whole u range.
            if (laneCount(active) <= sparse) {
                sc::dirRow(c, r, x, x + N, maxd);
                continue;
            }

            const V xv = add(vset<V>(x), iota(V()));
            const V uLim = vmin(vmin(sub(xv, one), sub(vset<V>(width - 2), xv)), vset<V>(maxd));

            const V sm = ld(V(), r.srcp + x - 1), s0 = ld(V(), r.srcp + x), sp = ld(V(), r.srcp + x + 1);
            const V pm = ld(V(), r.srcpp + x - 1), p0 = ld(V(), r.srcpp + x), pp = ld(V(), r.srcpp + x + 1);
            const V nm = ld(V(), r.srcpn + x - 1), n0 = ld(V(), r.srcpn + x), np = ld(V(), r.srcpn + x + 1);
            V qm = vzero<V>(), q0 = qm, qp = qm, wm = qm, w0 = qm, wp = qm;
            if (hasPrev2) {
                qm = ld(V(), r.src2p + x - 1);
                q0 = ld(V(), r.src2p + x);
                qp = ld(V(), r.src2p + x + 1);
            }
            if (hasNext2) {
                wm = ld(V(), r.src2n + x - 1);
                w0 = ld(V(), r.src2n + x);
                wp = ld(V(), r.src2n + x + 1);
            }

            const V min0 = add(absd(s0, n0), absd(s0, p0));
            V minA = vmin(vnt19, mul(min0, nine));
            V minB = vmin(vnt13, mul(min0, six));
            V minC = minA, minD = minB, minE = minB;
            V dirA = none, dirB = none, dirC = none, dirD = none, dirE = none;

            for (int u = -maxd; u <= maxd; u++) {
                V m = band(active, gt(uLim, vset<V>((u < 0 ? -u : u) - 1)));
                if (!first) {
                    const T * q = r.mskpp + x + u;
                    m = band(m, bor(bor(eq(ld(V(), q - 1), peak), eq(ld(V(), q), peak)), eq(ld(V(), q + 1), peak)));
                }
                if (!last) {
                    const T * q = r.mskpn + x - u;
                    m = band(m, bor(bor(eq(ld(V(), q - 1), peak), eq(ld(V(), q), peak)), eq(ld(V(), q + 1), peak)));
                }
                if (!any(m))
                    continue;

                const V uv = vset<V>(u);
                const T * pnm = r.srcpn + x - u, * ppp = r.srcpp + x + u, * psm = r.srcp + x - u, * psp = r.srcp + x + u;
                const V diffsn = add(add(absd(sm, ld(V(), pnm - 1)), absd(s0, ld(V(), pnm))), absd(sp, ld(V(), pnm + 1)));
                const V diffsp = add(add(absd(sm, ld(V(), ppp - 1)), absd(s0, ld(V(), ppp))), absd(sp, ld(V(), ppp + 1)));
                const V diffps = add(add(absd(pm, ld(V(), psm - 1)), absd(p0, ld(V(), psm))), absd(pp, ld(V(), psm + 1)));
                const V diffns = add(add(absd(nm, ld(V(), psp - 1)), absd(n0, ld(V(), psp))), absd(np, ld(V(), psp + 1)));
                const V diff = add(add(diffsn, diffsp), add(diffps, diffns));
                V diffD = add(diffsp, diffns);
                V diffE = add(diffsn, diffps);

                V upd = band(m, lt(diff, minB));
                minB = blend(upd, minB, diff);
                dirB = blend(upd, dirB, uv);

                if (hasPrev2) {
                    const T * a = r.srcpp + x - u, * b = r.src2p + x + u;
                    const V diff2pp = add(add(absd(qm, ld(V(), a - 1)), absd(q0, ld(V(), a))), absd(qp, ld(V(), a + 1)));
                    const V diffp2p = add(add(absd(pm, ld(V(), b - 1)), absd(p0, ld(V(), b))), absd(pp, ld(V(), b + 1)));
                    const V diffA = add(diff, add(diff2pp, diffp2p));
                    diffD = add(diffD, diffp2p);
                    diffE = add(diffE, diff2pp);
                    upd = band(m, lt(diffA, minA));
                    minA = blend(upd, minA, diffA);
                    dirA = blend(upd, dirA, uv);
                }

                if (hasNext2) {
                    const T * a = r.srcpn + x + u, * b = r.src2n + x - u;
                    const V diff2nn = add(add(absd(wm, ld(V(), a - 1)), absd(w0, ld(V(), a))), absd(wp, ld(V(), a + 1)));
                    const V diffn2n = add(add(absd(nm, ld(V(), b - 1)), absd(n0, ld(V(), b))), absd(np, ld(V(), b + 1)));
                    const V diffC = add(diff, add(diff2nn, diffn2n));
                    diffD = add(diffD, diff2nn);
                    diffE = add(diffE, diffn2n);
                    upd = band(m, lt(diffC, minC));
                    minC = blend(upd, minC, diffC);
                    dirC = blend(upd, dirC, uv);
                }

                upd = band(m, lt(diffD, minD));
                minD = blend(upd, minD, diffD);
                dirD = blend(upd, dirD, uv);

                upd = band(m, lt(diffE, minE));
                minE = blend(upd, minE, diffE);
                dirE = blend(upd, dirE, uv);
            }

            int act[16], a[16], b[16], cc[16], d[16], e[16];
            lanes(active, act);
            lanes(dirA, a);
            lanes(dirB, b);
            lanes(dirC, cc);
            lanes(dirD, d);
            lanes(dirE, e);
            for (int i = 0; i < N; i++)
                if (act[i])
                    sc::dirFinish(c, r.dstp, x + i, a[i], b[i], cc[i], d[i], e[i]);
        }
        sc::dirRow(c, r, x, width - 1, maxd);
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Direction map median filters: up to nine samples sorted per lane; peak marks a missing sample and sorts last.

template<class V>
inline void cmpSwap(V & a, V & b) {
    const V lo = vmin(a, b);
    b = vmax(a, b);
    a = lo;
}

template<class V>
inline void sort9(V * o) {
    static const unsigned char net[25][2] = { { 0, 1 }, { 3, 4 }, { 6, 7 }, { 1, 2 }, { 4, 5 }, { 7, 8 }, { 0, 1 }, { 3, 4 }, { 6, 7 }, { 0, 3 },
                                              { 3, 6 }, { 0, 3 }, { 1, 4 }, { 4, 7 }, { 1, 4 }, { 2, 5 }, { 5, 8 }, { 2, 5 }, { 1, 3 }, { 5, 7 },
                                              { 2, 6 }, { 4, 6 }, { 2, 4 }, { 2, 3 }, { 5, 6 } };
    for (int i = 0; i < 25; i++)
        cmpSwap(o[net[i][0]], o[net[i][1]]);
}

template<class V>
struct Median {
    V n;      // number of valid samples
    V mid;
    V lim;
    V sum;    // valid samples within lim of mid
    V count;
};

// s[9]: samples, missing ones equal to peak (larger than every valid one).
template<typename T, class V>
inline Median<V> median(const Ctx<T> & c, const V * s, V peak) {
    Median<V> r;
    V o[9];
    V n = vzero<V>();
    for (int i = 0; i < 9; i++) {
        o[i] = s[i];
        n = sub(n, bnot(eq(s[i], peak)));
    }
    sort9(o);

    // mid = (order[(n - 1) / 2] + order[n / 2] + 1) / 2, which is order[n / 2] for odd n
    const V one = vset<V>(1);
    const V hiIdx = sra(n, 1), loIdx = sra(sub(n, one), 1);
    V lo = o[0], hi = o[0];
    for (int k = 1; k < 5; k++) {
        const V kv = vset<V>(k);
        lo = blend(eq(loIdx, kv), lo, o[k]);
        hi = blend(eq(hiIdx, kv), hi, o[k]);
    }
    r.n = n;
    r.mid = srl(add(add(lo, hi), one), 1);
    r.lim = limlut(srl(absd(r.mid, vset<V>(c.neutral)), c.shift2), c.shift);

    V sum = vzero<V>(), count = vzero<V>();
    for (int i = 0; i < 9; i++) {
        const V in = bclear(le(absd(s[i], r.mid), r.lim), eq(s[i], peak));
        sum = add(sum, band(in, s[i]));
        count = sub(count, in);
    }
    r.sum = sum;
    r.count = count;
    return r;
}

template<typename T, class V>
inline void loadNeighbours(const sc::MedRows<T> & r, int x, V peak, bool center, V * s) {
    for (int i = 0; i < 3; i++) {
        s[i] = r.prev ? ld(V(), r.dmskpp + x - 1 + i) : peak;
        s[6 + i] = r.next ? ld(V(), r.dmskpn + x - 1 + i) : peak;
    }
    s[3] = ld(V(), r.dmskp + x - 1);
    s[4] = center ? ld(V(), r.dmskp + x) : peak;
    s[5] = ld(V(), r.dmskp + x + 1);
}

template<typename T>
void filterDirRows(const Ctx<T> & c, const sc::MedRows<T> & r) {
    typedef typename LaneFor<T>::type V;
    const int N = V::N;
    const V peak = vset<V>(c.peak), four = vset<V>(4), five = vset<V>(5);
    int x = 1;
    for (; x + N <= c.width - 1; x += N) {
        const V process = bor(eq(ld(V(), r.mskp + x), peak), eq(ld(V(), r.mskpn + x), peak));
        if (!any(process))
            continue;
        if (laneCount(process) <= N / 4) {
            sc::filterDirRow(c, r, x, x + N);
            continue;
        }
        V s[9];
        loadNeighbours(r, x, peak, true, s);
        const Median<V> m = median(c, s, peak);
        const V bad = bor(bor(lt(m.n, four), lt(m.count, four)), band(lt(m.count, five), eq(s[4], peak)));
        const V val = blend(bad, meanRound(m.sum, m.mid, m.count), peak);
        st(r.dstp + x, blend(process, ld(V(), r.dmskp + x), val));
    }
    sc::filterDirRow(c, r, x, c.width - 1);
}

template<typename T>
void expandDirRows(const Ctx<T> & c, const sc::MedRows<T> & r) {
    typedef typename LaneFor<T>::type V;
    const int N = V::N;
    const V peak = vset<V>(c.peak), five = vset<V>(5);
    int x = 1;
    for (; x + N <= c.width - 1; x += N) {
        const V center = ld(V(), r.dmskp + x);
        const V process = band(eq(center, peak), bor(eq(ld(V(), r.mskp + x), peak), eq(ld(V(), r.mskpn + x), peak)));
        if (!any(process))
            continue;
        if (laneCount(process) <= N / 4) {
            sc::expandDirRow(c, r, x, x + N);
            continue;
        }
        V s[9];
        loadNeighbours(r, x, peak, false, s);
        const Median<V> m = median(c, s, peak);
        const V ok = bclear(process, bor(lt(m.n, five), lt(m.count, five)));
        st(r.dstp + x, blend(ok, center, meanRound(m.sum, m.mid, m.count)));
    }
    sc::expandDirRow(c, r, x, c.width - 1);
}

template<typename T>
void filterDirMap(const Ctx<T> & c, Plane<const T> msk, Plane<const T> dmsk, Plane<T> dst) noexcept {
    sc::copyPlane(dst, dmsk, c.width, c.height);
    for (int y = 1; y < c.height - 1; y++)
        filterDirRows(c, sc::medRows(msk, dmsk, dst, y));
}

template<typename T>
void expandDirMap(const Ctx<T> & c, Plane<const T> msk, Plane<const T> dmsk, Plane<T> dst) noexcept {
    sc::copyPlane(dst, dmsk, c.width, c.height);
    for (int y = 1; y < c.height - 1; y++)
        expandDirRows(c, sc::medRows(msk, dmsk, dst, y));
}

template<typename T>
void filterDirMap2X(const Ctx<T> & c, Plane<const T> msk, Plane<const T> dmsk, Plane<T> dst, unsigned field) noexcept {
    sc::copyPlane(dst, dmsk, c.width, c.height);
    for (int y = 2 - field; y < c.height - 1; y += 2)
        filterDirRows(c, sc::medRows2X(c, msk, dmsk, dst, y));
}

template<typename T>
void expandDirMap2X(const Ctx<T> & c, Plane<const T> msk, Plane<const T> dmsk, Plane<T> dst, unsigned field) noexcept {
    sc::copyPlane(dst, dmsk, c.width, c.height);
    for (int y = 2 - field; y < c.height - 1; y += 2)
        expandDirRows(c, sc::medRows2X(c, msk, dmsk, dst, y));
}

template<typename T>
void markDirections2X(const Ctx<T> & c, Plane<const T> msk, Plane<const T> dmsk, Plane<T> dst, unsigned field) noexcept {
    typedef typename LaneFor<T>::type V;
    const int N = V::N;
    const V peak = vset<V>(c.peak), two = vset<V>(2), three = vset<V>(3);
    sc::fillPlane(dst, c.width, c.height, c.peak);

    for (int y = 2 - field; y < c.height - 1; y += 2) {
        const T * mskp = msk.row(y - 1), * mskpn = msk.row(y + 1), * dp = dmsk.row(y - 1), * dn = dmsk.row(y + 1);
        T * d = dst.row(y);
        int x = 1;
        for (; x + N <= c.width - 1; x += N) {
            const V process = bor(eq(ld(V(), mskp + x), peak), eq(ld(V(), mskpn + x), peak));
            if (!any(process))
                continue;
            if (laneCount(process) <= N / 4) {
                sc::markRow(c, mskp, mskpn, dp, dn, d, x, x + N);
                continue;
            }
            V s[9];
            for (int i = 0; i < 3; i++) {
                s[i] = ld(V(), dp + x - 1 + i);
                s[3 + i] = ld(V(), dn + x - 1 + i);
                s[6 + i] = peak;
            }
            const Median<V> m = median(c, s, peak);

            // The third test compares dmskp[x + 1] with dmskpn[x - 1], as in the AviSynth original.
            auto near = [&](V a, V b, V bPeak) { return bor(bor(le(absd(a, b), m.lim), eq(a, peak)), eq(bPeak, peak)); };
            const V u = sub(sub(sub(vzero<V>(), near(s[0], s[3], s[3])), near(s[1], s[4], s[4])), near(s[2], s[3], s[5]));

            const V bad = bor(bor(lt(m.n, three), lt(u, two)), bor(lt(m.count, sub(m.n, two)), lt(m.count, two)));
            st(d + x, blend(bclear(process, bad), peak, meanRound(m.sum, m.mid, m.count)));
        }
        sc::markRow(c, mskp, mskpn, dp, dn, d, x, c.width - 1);
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// filterMap, fillGaps2X and interpolateLattice stay scalar per pixel; vectors find the pixels that need work.

template<typename T>
void filterMap(const Ctx<T> & c, Plane<const T> msk, Plane<const T> dmsk, Plane<T> dst) noexcept {
    const int N = V16::N;
    const V16 peak = vset<V16>(c.peak);
    sc::copyPlane(dst, dmsk, c.width, c.height);
    for (int y = 1; y < c.height - 1; y++) {
        const T * mskp = msk.row(y), * dpp = dmsk.row(y - 1), * dp = dmsk.row(y), * dpn = dmsk.row(y + 1);
        T * d = dst.row(y);
        int x = 1;
        for (; x + N <= c.width - 1; x += N)
            if (any(bclear(eq(ld16(mskp + x), peak), eq(ld16(dp + x), peak))))
                sc::filterMapRow(c, mskp, dpp, dp, dpn, d, x, x + N);
        sc::filterMapRow(c, mskp, dpp, dp, dpn, d, x, c.width - 1);
    }
}

template<typename T>
void fillGaps2X(const Ctx<T> & c, Plane<const T> msk, Plane<const T> dmsk, Plane<T> dst, unsigned field) noexcept {
    const int N = V16::N;
    const V16 peak = vset<V16>(c.peak);
    sc::copyPlane(dst, dmsk, c.width, c.height);
    for (unsigned y = 2 - field; y < static_cast<unsigned>(c.height) - 1; y += 2) {
        const sc::GapRows<T> r = sc::gapRows(msk, dmsk, dst, y);
        unsigned x = 1;
        for (; x + N <= static_cast<unsigned>(c.width) - 1; x += N)
            if (any(band(eq(ld16(r.dmskp + x), peak), bor(eq(ld16(r.mskp + x), peak), eq(ld16(r.mskpn + x), peak)))))
                sc::gapRow(c, r, x, x + N);
        sc::gapRow(c, r, x, c.width - 1);
    }
}

// Vectors do the tests that ignore the left neighbour; a scalar pass from left to right does the direction test and search.
template<typename T>
void interpolateLattice(const Ctx<T> & c, Plane<const T> omsk, Plane<T> dmsk, Plane<T> dst, unsigned field) noexcept {
    typedef V32 V;
    const int N = V::N;
    const int width = c.width, shift = c.shift, shift2 = c.shift2;
    const V peak = vset<V>(c.peak), neutral = vset<V>(c.neutral), one = vset<V>(1), two = vset<V>(2), six = vset<V>(6), minus1 = vset<V>(-1);
    const V nine = vset<V>(9 << shift), three = vset<V>(3 << shift), v576 = vset<V>(576), zero = vzero<V>(), widthM1 = vset<V>(width - 1), widthM2 = vset<V>(width - 2);
    const int dt = 4 >> c.ssw;
    // differences stay below 2^30, so the clamp keeps every comparison and "found" is "minimum changed"
    const V nt7 = vset<V>(static_cast<int>(sc::mn(c.prm->nt7, 1u << 30)));

    sc::latticeEdgeRow(c, dst, field);

    for (int y = 2 - field; y < c.height - 1; y += 2) {
        const sc::LatRows<T> r = sc::latRows(omsk, dmsk, dst, y);
        T * dmskp = r.dmskp;
        int x = 0;
        for (; x + N <= width; x += N) {
            const V dm = ld32(dmskp + x);
            const V a = ld32(r.dstp + x), b = ld32(r.dstpnn + x);
            const V mean = srl(add(add(a, b), one), 1);
            st(r.dstpn + x, mean);
            const V todo = bnot(eq(dm, peak));
            if (!any(todo))
                continue;

            int t[8];
            lanes(todo, t);
            if (laneCount(todo) <= 1) {
                for (int i = 0; i < N; i++)
                    if (t[i])
                        sc::latticePixel(c, r, x + i);
                continue;
            }

            const V lim = limlut(srl(absd(dm, neutral), shift2), shift);
            const V am = ld32(r.dstp + x - 1), ap = ld32(r.dstp + x + 1), bm = ld32(r.dstpnn + x - 1), bp = ld32(r.dstpnn + x + 1);

            // latticeFlat; unsigned var < 576
            const V sum = srl(add(add(add(am, a), add(ap, bm)), add(b, bp)), shift);
            auto sq = [&](V v) { const V s = srl(v, shift); return mul(s, s); };
            const V sumsq = add(add(add(sq(am), sq(a)), add(sq(ap), sq(bm))), add(sq(b), sq(bp)));
            const V var = sub(mul(six, sumsq), mul(sum, sum));
            const V flat = band(lt(lim, nine), band(gt(var, minus1), lt(var, v576)));

            // latticeExtremum
            const V xv = add(vset<V>(x), iota(V()));
            const V am2 = ld32(r.dstp + x - 2), ap2 = ld32(r.dstp + x + 2), bm2 = ld32(r.dstpnn + x - 2), bp2 = ld32(r.dstpnn + x + 2);
            const V low = band(band(lt(a, sub(vmax(am2, am), three)), lt(a, sub(vmax(ap2, ap), three))),
                               band(lt(b, sub(vmax(bm2, bm), three)), lt(b, sub(vmax(bp2, bp), three))));
            const V high = band(band(gt(a, add(vmin(am2, am), three)), gt(a, add(vmin(ap2, ap), three))),
                                band(gt(b, add(vmin(bm2, bm), three)), gt(b, add(vmin(bp2, bp), three))));
            const V ext = band(band(gt(xv, one), lt(xv, widthM2)), bor(low, high));

            // latticeFallback
            const V minm = vmin(a, b), maxm = vmax(a, b);
            V minE = nt7, valE = mean, dirE = zero, found = zero;
            for (int u = -dt; u <= dt; u++) {
                const V xu = add(xv, vset<V>(u));
                const V inRange = band(gt(xu, zero), lt(xu, widthM1));
                const int h0 = u >> 1, h1 = (u + 1) >> 1;
                const V p1 = add(ld32(r.dstp + x + h0), ld32(r.dstp + x + h1));
                const V p2 = add(ld32(r.dstpnn + x - h0), ld32(r.dstpnn + x - h1));
                V diff = add(add(absd(am, ld32(r.dstpnn + x - u - 1)), absd(a, ld32(r.dstpnn + x - u))), absd(ap, ld32(r.dstpnn + x - u + 1)));
                diff = add(diff, add(add(absd(bm, ld32(r.dstp + x + u - 1)), absd(b, ld32(r.dstp + x + u))), absd(bp, ld32(r.dstp + x + u + 1))));
                diff = add(diff, absd(p1, p2));
                const V valt = srl(add(add(p1, p2), two), 2);
                const V ok = bclear(bclear(band(inRange, lt(diff, minE)), lt(valt, minm)), gt(valt, maxm));
                valE = blend(ok, valE, valt);
                minE = blend(ok, minE, diff);
                dirE = blend(ok, dirE, vset<V>(u));
                found = bor(found, ok);
            }

            int li[8], fl[8], ex[8], ve[8], de[8], fo[8];
            lanes(lim, li);
            lanes(flat, fl);
            lanes(ext, ex);
            lanes(valE, ve);
            lanes(dirE, de);
            lanes(found, fo);
            for (int i = 0; i < N; i++) {
                if (!t[i])
                    continue;
                const int xx = x + i;
                const int dmx = dmskp[xx];
                if (std::abs(dmx - dmskp[xx - 1]) > li[i] && std::abs(dmx - dmskp[xx + 1]) > li[i]) {
                    dmskp[xx] = static_cast<T>(c.neutral);
                    continue;
                }
                if (fl[i]) {
                    dmskp[xx] = static_cast<T>(c.peak);
                    continue;
                }
                if (ex[i]) {
                    dmskp[xx] = static_cast<T>(c.neutral);
                    continue;
                }
                unsigned val;
                int dir;
                if (sc::latticeSearch(c, r, xx, li[i], &val, &dir)) {
                    r.dstpn[xx] = static_cast<T>(val);
                    dmskp[xx] = static_cast<T>(c.neutral + (dir << shift2));
                    continue;
                }
                r.dstpn[xx] = static_cast<T>(ve[i]);
                dmskp[xx] = static_cast<T>(fo[i] ? c.neutral + (de[i] << shift2) : c.neutral);
            }
        }
        for (; x < width; x++)
            sc::latticePixel(c, r, x);
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Post processing and the corner test

template<typename T>
void postProcess(const Ctx<T> & c, Plane<const T> nmsk, Plane<const T> omsk, Plane<T> dst, unsigned field) noexcept {
    typedef V32 V;
    const int N = V::N;
    const V peak = vset<V>(c.peak), neutral = vset<V>(c.neutral), one = vset<V>(1);
    for (int y = 2 - field; y < c.height - 1; y += 2) {
        const T * np = nmsk.row(y), * op = omsk.row(y), * dpp = dst.row(y - 1), * dpn = dst.row(y + 1);
        T * d = dst.row(y);
        int x = 0;
        for (; x + N <= c.width; x += N) {
            const V nv = ld32(np + x), ov = ld32(op + x);
            const V lim = limlut(srl(absd(nv, neutral), c.shift2), c.shift);
            const V fix = bclear(bclear(gt(absd(nv, ov), lim), eq(ov, peak)), eq(ov, neutral));
            if (!any(fix))
                continue;
            const V avg = srl(add(add(ld32(dpp + x), ld32(dpn + x)), one), 1);
            st(d + x, blend(fix, ld32(d + x), avg));
        }
        sc::postProcessRow(c, np, op, dpp, d, dpn, x, c.width);
    }
}

template<typename T>
void gaussianBlur1(const Ctx<T> & c, Plane<const T> src, Plane<T> tmp, Plane<T> dst) noexcept {
    typedef V32 V;
    const int N = V::N;
    const int width = c.width, height = c.height;
    const V k291 = vset<V>(291), k3539 = vset<V>(3539), k15862 = vset<V>(15862), k26152 = vset<V>(26152), round = vset<V>(32768);

    for (int y = 0; y < height; y++) {
        const T * s = src.row(y);
        T * d = tmp.row(y);
        sc::blur1hEdges(s, d, width);
        int x = 3;
        for (; x + N <= width - 3; x += N) {
            V acc = add(mul(add(ld32(s + x - 3), ld32(s + x + 3)), k291), mul(add(ld32(s + x - 2), ld32(s + x + 2)), k3539));
            acc = add(acc, add(mul(add(ld32(s + x - 1), ld32(s + x + 1)), k15862), mul(ld32(s + x), k26152)));
            st(d + x, srl(add(acc, round), 16));
        }
        for (; x < width - 3; x++)
            d[x] = sc::blur1h(s, x);
    }

    const Plane<const T> t{ tmp.p, tmp.s };
    sc::blur1vEdges(t, dst, width, height);
    for (int y = 3; y < height - 3; y++) {
        const T * r[7];
        for (int i = 0; i < 7; i++)
            r[i] = t.row(y - 3 + i);
        T * d = dst.row(y);
        int x = 0;
        for (; x + N <= width; x += N) {
            V acc = add(mul(add(ld32(r[0] + x), ld32(r[6] + x)), k291), mul(add(ld32(r[1] + x), ld32(r[5] + x)), k3539));
            acc = add(acc, add(mul(add(ld32(r[2] + x), ld32(r[4] + x)), k15862), mul(ld32(r[3] + x), k26152)));
            st(d + x, srl(add(acc, round), 16));
        }
        sc::blur1vRow(r[0], r[1], r[2], r[3], r[4], r[5], r[6], d, x, width);
    }
}

template<typename T>
void calcDerivatives(const Ctx<T> & c, Plane<const T> src, int * x2, int * y2, int * xy) noexcept {
    typedef V32 V;
    const int N = V::N;
    const int width = c.width, height = c.height;
    for (int y = 0; y < height; y++) {
        const T * sp = src.row(y);
        const T * spp = y == 0 ? sp : src.row(y - 1);
        const T * spn = y == height - 1 ? sp : src.row(y + 1);
        int * rx2 = x2 + static_cast<ptrdiff_t>(width) * y, * ry2 = y2 + static_cast<ptrdiff_t>(width) * y, * rxy = xy + static_cast<ptrdiff_t>(width) * y;
        sc::derivRowEdges(spp, sp, spn, rx2, ry2, rxy, width, c.shift);
        int x = 1;
        for (; x + N <= width - 1; x += N) {
            const V ix = sra(sub(ld32(sp + x + 1), ld32(sp + x - 1)), c.shift);
            const V iy = sra(sub(ld32(spp + x), ld32(spn + x)), c.shift);
            st(rx2 + x, srl(mul(ix, ix), 1));
            st(ry2 + x, srl(mul(iy, iy), 1));
            st(rxy + x, sra(mul(ix, iy), 1));
        }
        sc::derivRow(spp, sp, spn, rx2, ry2, rxy, x, width - 1, c.shift);
    }
}

void gaussianBlurSqrt2(const int * src, int * tmp, int * dst, int width, int height) noexcept {
    typedef V32 V;
    const int N = V::N;
    const V k339 = vset<V>(339), k1951 = vset<V>(1951), k6809 = vset<V>(6809), k14415 = vset<V>(14415), k18508 = vset<V>(18508), round = vset<V>(32768);

    for (int y = 0; y < height; y++) {
        const int * s = src + static_cast<ptrdiff_t>(width) * y;
        int * d = tmp + static_cast<ptrdiff_t>(width) * y;
        sc::blurS2hEdges(s, d, width);
        int x = 4;
        for (; x + N <= width - 4; x += N) {
            V acc = add(mul(add(ld32(s + x - 4), ld32(s + x + 4)), k339), mul(add(ld32(s + x - 3), ld32(s + x + 3)), k1951));
            acc = add(acc, mul(add(ld32(s + x - 2), ld32(s + x + 2)), k6809));
            acc = add(acc, add(mul(add(ld32(s + x - 1), ld32(s + x + 1)), k14415), mul(ld32(s + x), k18508)));
            st(d + x, sra(add(acc, round), 16));
        }
        for (; x < width - 4; x++)
            d[x] = sc::blurS2h(s, x);
    }

    sc::blurS2vEdges(tmp, dst, width, height);
    for (int y = 4; y < height - 4; y++) {
        const int * r[9];
        for (int i = 0; i < 9; i++)
            r[i] = tmp + static_cast<ptrdiff_t>(width) * (y - 4 + i);
        int * d = dst + static_cast<ptrdiff_t>(width) * y;
        int x = 0;
        for (; x + N <= width; x += N) {
            V acc = add(mul(add(ld32(r[0] + x), ld32(r[8] + x)), k339), mul(add(ld32(r[1] + x), ld32(r[7] + x)), k1951));
            acc = add(acc, mul(add(ld32(r[2] + x), ld32(r[6] + x)), k6809));
            acc = add(acc, add(mul(add(ld32(r[3] + x), ld32(r[5] + x)), k14415), mul(ld32(r[4] + x), k18508)));
            st(d + x, sra(add(acc, round), 18));
        }
        sc::blurS2vRow(r, d, x, width);
    }
}

// static_cast<int>(x2 * y2 - xy * xy - 0.09f * (x2 + y2) * (x2 + y2)) > 775, in the same operation order.
inline V32 cornerTest(V32 x2, V32 y2, V32 xy) {
    const VF s = tof(add(x2, y2));
    const VF det = tof(sub(mul(x2, y2), mul(xy, xy)));
    return gt(toi(fsub(det, fmul(fmul(fset(0.09f), s), s))), vset<V32>(775));
}

template<typename T>
void postProcessCorner(const Ctx<T> & c, Plane<const T> msk, Plane<T> dst, const int * x2, const int * y2, const int * xy, unsigned field) noexcept {
    typedef V32 V;
    const int N = V::N;
    const int width = c.width;
    const V peak = vset<V>(c.peak), neutral = vset<V>(c.neutral), one = vset<V>(1);
    for (int y = 8 - field, i = 3; y < c.height - 7; y += 2, i++) {
        const ptrdiff_t o = static_cast<ptrdiff_t>(width) * i;
        const int * a2 = x2 + o, * b2 = y2 + o, * ab = xy + o;
        const int * a2n = a2 + width, * b2n = b2 + width, * abn = ab + width;
        const T * mp = msk.row(y), * dpp = dst.row(y - 1), * dpn = dst.row(y + 1);
        T * d = dst.row(y);
        int x = 4;
        for (; x + N <= width - 4; x += N) {
            const V mv = ld32(mp + x);
            const V cand = bclear(bnot(eq(mv, peak)), eq(mv, neutral));
            if (!any(cand))
                continue;
            const V fix = band(cand, bor(cornerTest(ld32(a2 + x), ld32(b2 + x), ld32(ab + x)), cornerTest(ld32(a2n + x), ld32(b2n + x), ld32(abn + x))));
            const V avg = srl(add(add(ld32(dpp + x), ld32(dpn + x)), one), 1);
            st(d + x, blend(fix, ld32(d + x), avg));
        }
        sc::cornerRow(c, mp, dpp, d, dpn, a2, b2, ab, a2n, b2n, abn, x, width - 4);
    }
}

template<typename T>
constexpr StageTable<T> simdStages() noexcept {
    StageTable<T> t = sc::scalarStages<T>();
    t.buildEdgeMask = buildEdgeMask<T>;
    t.erode = erode<T>;
    t.dilate = dilate<T>;
    t.removeSmallHorzGaps = removeSmallHorzGaps<T>;
    t.calcDirections = calcDirections<T>;
    t.filterDirMap = filterDirMap<T>;
    t.expandDirMap = expandDirMap<T>;
    t.markDirections2X = markDirections2X<T>;
    t.filterDirMap2X = filterDirMap2X<T>;
    t.expandDirMap2X = expandDirMap2X<T>;
    t.filterMap = filterMap<T>;
    t.fillGaps2X = fillGaps2X<T>;
    t.interpolateLattice = interpolateLattice<T>;
    t.postProcess = postProcess<T>;
    t.gaussianBlur1 = gaussianBlur1<T>;
    t.calcDerivatives = calcDerivatives<T>;
    t.postProcessCorner = postProcessCorner<T>;
    return t;
}

constexpr Kernels makeSimdKernels() {
    return Kernels{ simdStages<uint8_t>(), simdStages<uint16_t>(), gaussianBlurSqrt2 };
}

}
}

#endif
