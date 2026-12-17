#ifndef IVALDI_MELOS_MEL_DRC_KERNEL_H
#define IVALDI_MELOS_MEL_DRC_KERNEL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Guaranteed Input Accuracy Preconditions (memory safety holds for all inputs):
 *   - Buffer `spec_re` (f32[n_frames * n_bins]): elements in `[-2048.0, 2048.0]`
 *   - Buffer `spec_im` (f32[n_frames * n_bins]): elements in `[-2048.0, 2048.0]`
 *   - Buffer `weights` (f32[n_weights]): elements in `[0.0, 8.0]`
 */
int32_t melos_mel_drc_kernel(
    const float* spec_re,
    const float* spec_im,
    int32_t n_frames,
    int32_t n_bins,
    const int32_t* row_k_start,
    const int32_t* row_offset,
    const int32_t* row_len,
    int32_t n_mels,
    const float* weights,
    int32_t n_weights,
    float mag_scale,
    float clip_val,
    float drc_c,
    float* out_mel
);

/* Returns active runtime ISA tier selected on current CPU (1=generic, 3=x86-64-v3, 4=x86-64-v4). */
int32_t melos_mel_drc_kernel_ivaldi_tier_level(void);

/* Explicitly invoke a compiled ISA tier (1, 3, or 4); returns -2 if unsupported on host CPU. */
int32_t melos_mel_drc_kernel_ivaldi_call_tier(
    int32_t tier_level,
    const float* spec_re,
    const float* spec_im,
    int32_t n_frames,
    int32_t n_bins,
    const int32_t* row_k_start,
    const int32_t* row_offset,
    const int32_t* row_len,
    int32_t n_mels,
    const float* weights,
    int32_t n_weights,
    float mag_scale,
    float clip_val,
    float drc_c,
    float* out_mel
);

#ifdef __cplusplus
}
#endif

#endif /* IVALDI_MELOS_MEL_DRC_KERNEL_H */
