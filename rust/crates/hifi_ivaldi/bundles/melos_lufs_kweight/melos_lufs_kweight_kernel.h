#ifndef IVALDI_MELOS_LUFS_KWEIGHT_KERNEL_H
#define IVALDI_MELOS_LUFS_KWEIGHT_KERNEL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Guaranteed Input Accuracy Preconditions (memory safety holds for all inputs):
 *   - Buffer `audio` (f32[n]): elements in `[-10.0, 10.0]`
 *   - Buffer `sos` (f64[12]): elements in `[-16.0, 16.0]`
 */
int32_t melos_lufs_kweight_kernel(
    const float* audio,
    int32_t n,
    const double* sos,
    int32_t block_samples,
    int32_t hop_samples,
    double* out_lufs,
    int32_t* out_gated_blocks
);

/* Returns active runtime ISA tier selected on current CPU (1=generic, 3=x86-64-v3, 4=x86-64-v4). */
int32_t melos_lufs_kweight_kernel_ivaldi_tier_level(void);

/* Explicitly invoke a compiled ISA tier (1, 3, or 4); returns -2 if unsupported on host CPU. */
int32_t melos_lufs_kweight_kernel_ivaldi_call_tier(
    int32_t tier_level,
    const float* audio,
    int32_t n,
    const double* sos,
    int32_t block_samples,
    int32_t hop_samples,
    double* out_lufs,
    int32_t* out_gated_blocks
);

#ifdef __cplusplus
}
#endif

#endif /* IVALDI_MELOS_LUFS_KWEIGHT_KERNEL_H */
