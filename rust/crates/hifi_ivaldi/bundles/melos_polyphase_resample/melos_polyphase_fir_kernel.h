#ifndef IVALDI_MELOS_POLYPHASE_FIR_KERNEL_H
#define IVALDI_MELOS_POLYPHASE_FIR_KERNEL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Guaranteed Input Accuracy Preconditions (memory safety holds for all inputs):
 *   - Buffer `x` (f32[n_in]): elements in `[-10.0, 10.0]`
 *   - Buffer `branches` (f32[up * branch_len]): elements in `[-8.0, 8.0]`
 */
int32_t melos_polyphase_fir_kernel(
    const float* x,
    int32_t n_in,
    const float* branches,
    int32_t up,
    int32_t down,
    int32_t branch_len,
    int32_t half_len,
    int32_t n_out,
    float* y
);

/* Returns active runtime ISA tier selected on current CPU (1=generic, 3=x86-64-v3, 4=x86-64-v4). */
int32_t melos_polyphase_fir_kernel_ivaldi_tier_level(void);

/* Explicitly invoke a compiled ISA tier (1, 3, or 4); returns -2 if unsupported on host CPU. */
int32_t melos_polyphase_fir_kernel_ivaldi_call_tier(
    int32_t tier_level,
    const float* x,
    int32_t n_in,
    const float* branches,
    int32_t up,
    int32_t down,
    int32_t branch_len,
    int32_t half_len,
    int32_t n_out,
    float* y
);

#ifdef __cplusplus
}
#endif

#endif /* IVALDI_MELOS_POLYPHASE_FIR_KERNEL_H */
