/* Auto-generated Ivaldi Zero-Dependency Cross-Device Runtime ISA Dispatcher */
#include <stdint.h>
#define IVALDI_STATIC_OBJECT 1
#ifndef IVALDI_EXPORT
#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(IVALDI_STATIC_OBJECT)
#    define IVALDI_EXPORT
#  else
#    define IVALDI_EXPORT __declspec(dllexport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define IVALDI_EXPORT __attribute__((visibility("default")))
#else
#  define IVALDI_EXPORT
#endif
#endif

extern int32_t melos_mel_drc_kernel_ivaldi_generic(const float* spec_re, const float* spec_im, int32_t n_frames, int32_t n_bins, const int32_t* row_k_start, const int32_t* row_offset, const int32_t* row_len, int32_t n_mels, const float* weights, int32_t n_weights, float mag_scale, float clip_val, float drc_c, float* out_mel);
extern int32_t melos_mel_drc_kernel_ivaldi_x86_64_v3(const float* spec_re, const float* spec_im, int32_t n_frames, int32_t n_bins, const int32_t* row_k_start, const int32_t* row_offset, const int32_t* row_len, int32_t n_mels, const float* weights, int32_t n_weights, float mag_scale, float clip_val, float drc_c, float* out_mel);
extern int32_t melos_mel_drc_kernel_ivaldi_x86_64_v4(const float* spec_re, const float* spec_im, int32_t n_frames, int32_t n_bins, const int32_t* row_k_start, const int32_t* row_offset, const int32_t* row_len, int32_t n_mels, const float* weights, int32_t n_weights, float mag_scale, float clip_val, float drc_c, float* out_mel);

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER) && !defined(__clang__) && !defined(__GNUC__)
#include <intrin.h>
static __inline void ivaldi_cpuid_query(uint32_t leaf, uint32_t subleaf, uint32_t out[4]) {
    int regs[4];
    __cpuidex(regs, (int)leaf, (int)subleaf);
    out[0] = (uint32_t)regs[0];
    out[1] = (uint32_t)regs[1];
    out[2] = (uint32_t)regs[2];
    out[3] = (uint32_t)regs[3];
}
static __inline uint64_t ivaldi_xgetbv_query(uint32_t idx) {
    return (uint64_t)_xgetbv((unsigned int)idx);
}
#else
static inline void ivaldi_cpuid_query(uint32_t leaf, uint32_t subleaf, uint32_t out[4]) {
    __asm__ __volatile__("cpuid"
                         : "=a"(out[0]), "=b"(out[1]), "=c"(out[2]), "=d"(out[3])
                         : "a"(leaf), "c"(subleaf));
}
static inline uint64_t ivaldi_xgetbv_query(uint32_t idx) {
    uint32_t eax, edx;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(idx));
    return ((uint64_t)edx << 32) | eax;
}
#endif
static inline int32_t ivaldi_detect_host_tier(void) {
    uint32_t r0[4];
    ivaldi_cpuid_query(0u, 0u, r0);
    if (r0[0] < 7u) return 1;
    uint32_t r1[4];
    ivaldi_cpuid_query(1u, 0u, r1);
    /* Require OSXSAVE(27), AVX(28), FMA(12), MOVBE(22), F16C(29), POPCNT(23), SSE4.2(20) */
    const uint32_t need_ecx1 = (1u << 27) | (1u << 28) | (1u << 12) | (1u << 22) | (1u << 29) | (1u << 23) | (1u << 20);
    if ((r1[2] & need_ecx1) != need_ecx1) return 1;
    const uint64_t xcr0 = ivaldi_xgetbv_query(0u);
    if ((xcr0 & 0x6ULL) != 0x6ULL) return 1; /* OS XMM + YMM state enabled */
    uint32_t r7[4];
    ivaldi_cpuid_query(7u, 0u, r7);
    /* Require BMI1(3), AVX2(5), BMI2(8) */
    const uint32_t need_ebx7_v3 = (1u << 3) | (1u << 5) | (1u << 8);
    if ((r7[1] & need_ebx7_v3) != need_ebx7_v3) return 1;
    uint32_t r_ext[4];
    ivaldi_cpuid_query(0x80000000u, 0u, r_ext);
    if (r_ext[0] < 0x80000001u) return 1;
    ivaldi_cpuid_query(0x80000001u, 0u, r_ext);
    if ((r_ext[2] & (1u << 5)) == 0u) return 1; /* LZCNT / ABM */
    /* Check x86-64-v4: AVX512F(16), AVX512DQ(17), AVX512CD(28), AVX512BW(30), AVX512VL(31) + XCR0 ZMM/opmask(0xE6) */
    const uint32_t need_ebx7_v4 = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
    if (((r7[1] & need_ebx7_v4) == need_ebx7_v4) && ((xcr0 & 0xE6ULL) == 0xE6ULL)) {
        return 4;
    }
    return 3;
}
#else
static inline int32_t ivaldi_detect_host_tier(void) { return 1; }
#endif

IVALDI_EXPORT int32_t melos_mel_drc_kernel_ivaldi_tier_level(void) {
    return ivaldi_detect_host_tier();
}

IVALDI_EXPORT int32_t melos_mel_drc_kernel_ivaldi_call_tier(int32_t ivaldi_requested_tier, const float* spec_re, const float* spec_im, int32_t n_frames, int32_t n_bins, const int32_t* row_k_start, const int32_t* row_offset, const int32_t* row_len, int32_t n_mels, const float* weights, int32_t n_weights, float mag_scale, float clip_val, float drc_c, float* out_mel) {
    const int32_t host_max = ivaldi_detect_host_tier();
    if (ivaldi_requested_tier > host_max) {
        return -2; /* Requested ISA tier not supported on this CPU */
    }
    if (ivaldi_requested_tier == 4) return melos_mel_drc_kernel_ivaldi_x86_64_v4(spec_re, spec_im, n_frames, n_bins, row_k_start, row_offset, row_len, n_mels, weights, n_weights, mag_scale, clip_val, drc_c, out_mel);
    if (ivaldi_requested_tier == 3) return melos_mel_drc_kernel_ivaldi_x86_64_v3(spec_re, spec_im, n_frames, n_bins, row_k_start, row_offset, row_len, n_mels, weights, n_weights, mag_scale, clip_val, drc_c, out_mel);
    if (ivaldi_requested_tier == 1) return melos_mel_drc_kernel_ivaldi_generic(spec_re, spec_im, n_frames, n_bins, row_k_start, row_offset, row_len, n_mels, weights, n_weights, mag_scale, clip_val, drc_c, out_mel);
    return -2;
}

IVALDI_EXPORT int32_t melos_mel_drc_kernel(const float* spec_re, const float* spec_im, int32_t n_frames, int32_t n_bins, const int32_t* row_k_start, const int32_t* row_offset, const int32_t* row_len, int32_t n_mels, const float* weights, int32_t n_weights, float mag_scale, float clip_val, float drc_c, float* out_mel) {
    const int32_t tier = ivaldi_detect_host_tier();
    if (tier >= 4) return melos_mel_drc_kernel_ivaldi_x86_64_v4(spec_re, spec_im, n_frames, n_bins, row_k_start, row_offset, row_len, n_mels, weights, n_weights, mag_scale, clip_val, drc_c, out_mel);
    if (tier >= 3) return melos_mel_drc_kernel_ivaldi_x86_64_v3(spec_re, spec_im, n_frames, n_bins, row_k_start, row_offset, row_len, n_mels, weights, n_weights, mag_scale, clip_val, drc_c, out_mel);
    return melos_mel_drc_kernel_ivaldi_generic(spec_re, spec_im, n_frames, n_bins, row_k_start, row_offset, row_len, n_mels, weights, n_weights, mag_scale, clip_val, drc_c, out_mel);
}
