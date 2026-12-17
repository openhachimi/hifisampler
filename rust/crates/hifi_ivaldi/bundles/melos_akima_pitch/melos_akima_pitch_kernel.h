#ifndef IVALDI_MELOS_AKIMA_PITCH_KERNEL_H
#define IVALDI_MELOS_AKIMA_PITCH_KERNEL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Guaranteed Input Accuracy Preconditions (memory safety holds for all inputs):
 *   - Buffer `y` (f64[n_knots]): elements in `[-128.0, 256.0]`
 */
int32_t melos_akima_pitch_kernel(
    const double* x,
    const double* y,
    int32_t n_knots,
    const double* xq,
    int32_t n_query,
    double* out_midi,
    float* out_f0_hz
);

/* Returns active runtime ISA tier selected on current CPU (1=generic, 3=x86-64-v3, 4=x86-64-v4). */
int32_t melos_akima_pitch_kernel_ivaldi_tier_level(void);

/* Explicitly invoke a compiled ISA tier (1, 3, or 4); returns -2 if unsupported on host CPU. */
int32_t melos_akima_pitch_kernel_ivaldi_call_tier(
    int32_t tier_level,
    const double* x,
    const double* y,
    int32_t n_knots,
    const double* xq,
    int32_t n_query,
    double* out_midi,
    float* out_f0_hz
);

#ifdef __cplusplus
}
#endif

#endif /* IVALDI_MELOS_AKIMA_PITCH_KERNEL_H */
