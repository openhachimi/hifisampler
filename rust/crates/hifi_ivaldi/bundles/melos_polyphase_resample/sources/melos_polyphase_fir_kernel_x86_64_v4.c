#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <math.h>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#define REV_STACK_ELEMS 4096
#define TILE_IN_SIZE 1024

static int check_all_finite_and_maxabs_f32(const float* arr, int32_t n, double* out_max_abs) {
    int32_t i = 0;
    float max_abs = 0.0f;
#if defined(__AVX512F__)
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    __mmask16 bad = 0;
    __m512 vmax0 = _mm512_setzero_ps();
    __m512 vmax1 = _mm512_setzero_ps();
    __m512 vmax2 = _mm512_setzero_ps();
    __m512 vmax3 = _mm512_setzero_ps();

    for (; i + 64 <= n; i += 64) {
        __m512i v0 = _mm512_castps_si512(_mm512_loadu_ps(arr + i));
        __m512i v1 = _mm512_castps_si512(_mm512_loadu_ps(arr + i + 16));
        __m512i v2 = _mm512_castps_si512(_mm512_loadu_ps(arr + i + 32));
        __m512i v3 = _mm512_castps_si512(_mm512_loadu_ps(arr + i + 48));
        bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(v0, exp_mask), exp_mask);
        bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(v1, exp_mask), exp_mask);
        bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(v2, exp_mask), exp_mask);
        bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(v3, exp_mask), exp_mask);
        vmax0 = _mm512_max_ps(vmax0, _mm512_castsi512_ps(_mm512_and_si512(v0, abs_mask)));
        vmax1 = _mm512_max_ps(vmax1, _mm512_castsi512_ps(_mm512_and_si512(v1, abs_mask)));
        vmax2 = _mm512_max_ps(vmax2, _mm512_castsi512_ps(_mm512_and_si512(v2, abs_mask)));
        vmax3 = _mm512_max_ps(vmax3, _mm512_castsi512_ps(_mm512_and_si512(v3, abs_mask)));
    }
    for (; i + 16 <= n; i += 16) {
        __m512i v = _mm512_castps_si512(_mm512_loadu_ps(arr + i));
        bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(v, exp_mask), exp_mask);
        vmax0 = _mm512_max_ps(vmax0, _mm512_castsi512_ps(_mm512_and_si512(v, abs_mask)));
    }
    if (bad != 0) {
        return 0;
    }
    vmax0 = _mm512_max_ps(_mm512_max_ps(vmax0, vmax1), _mm512_max_ps(vmax2, vmax3));
    max_abs = _mm512_reduce_max_ps(vmax0);
#elif defined(__AVX2__)
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256i bad_v = _mm256_setzero_si256();
    __m256 vmax0 = _mm256_setzero_ps();
    __m256 vmax1 = _mm256_setzero_ps();

    for (; i + 16 <= n; i += 16) {
        __m256 f0 = _mm256_loadu_ps(arr + i);
        __m256 f1 = _mm256_loadu_ps(arr + i + 8);
        bad_v = _mm256_or_si256(bad_v, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(f0), exp_mask), exp_mask));
        bad_v = _mm256_or_si256(bad_v, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(f1), exp_mask), exp_mask));
        vmax0 = _mm256_max_ps(vmax0, _mm256_and_ps(f0, abs_mask));
        vmax1 = _mm256_max_ps(vmax1, _mm256_and_ps(f1, abs_mask));
    }
    if (!_mm256_testz_si256(bad_v, bad_v)) {
        return 0;
    }
    vmax0 = _mm256_max_ps(vmax0, vmax1);
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax0), _mm256_extractf128_ps(vmax0, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    max_abs = _mm_cvtss_f32(m128);
#endif
    for (; i < n; ++i) {
        float val = arr[i];
        if (!isfinite(val)) {
            return 0;
        }
        float aval = fabsf(val);
        if (aval > max_abs) {
            max_abs = aval;
        }
    }
    *out_max_abs = (double)max_abs;
    return 1;
}

static inline float eval_boundary_sample(
    const float* x,
    int32_t n_in,
    const double* rev_row,
    int32_t branch_len,
    int64_t p_end,
    double x_first,
    double x_last,
    double slope
) {
    double acc = 0.0;
    const int64_t n_in_m1 = (int64_t)(n_in - 1);
    for (int32_t m = branch_len - 1; m >= 0; --m) {
        int64_t p = p_end + (int64_t)m;
        double xv;
        if (p < 0) {
            xv = x_first + (double)p * slope;
        } else if (p >= (int64_t)n_in) {
            xv = x_last + (double)(p - n_in_m1) * slope;
        } else {
            xv = (double)x[p];
        }
        acc += rev_row[m] * xv;
    }
    return (float)acc;
}

#if defined(__AVX512F__)
static inline __m128 reduce4_zmm_pd_to_ps(__m512d a0, __m512d a1, __m512d a2, __m512d a3) {
    __m256d b0 = _mm256_add_pd(_mm512_castpd512_pd256(a0), _mm512_extractf64x4_pd(a0, 1));
    __m256d b1 = _mm256_add_pd(_mm512_castpd512_pd256(a1), _mm512_extractf64x4_pd(a1, 1));
    __m256d b2 = _mm256_add_pd(_mm512_castpd512_pd256(a2), _mm512_extractf64x4_pd(a2, 1));
    __m256d b3 = _mm256_add_pd(_mm512_castpd512_pd256(a3), _mm512_extractf64x4_pd(a3, 1));

    __m256d t0 = _mm256_hadd_pd(b0, b1);
    __m256d t1 = _mm256_hadd_pd(b2, b3);

    __m256d lo = _mm256_permute2f128_pd(t0, t1, 0x20);
    __m256d hi = _mm256_permute2f128_pd(t0, t1, 0x31);

    __m256d sum4 = _mm256_add_pd(lo, hi);
    return _mm256_cvtpd_ps(sum4);
}

static inline __m128 reduce4_zmm_pd_to_ps_seq(__m512d a0, __m512d a1, __m512d a2, __m512d a3) {
    __m256d h0 = _mm512_extractf64x4_pd(a0, 1);
    __m256d h1 = _mm512_extractf64x4_pd(a1, 1);
    __m256d h2 = _mm512_extractf64x4_pd(a2, 1);
    __m256d h3 = _mm512_extractf64x4_pd(a3, 1);

    __m256d u0 = _mm256_unpacklo_pd(h0, h1);
    __m256d u1 = _mm256_unpackhi_pd(h0, h1);
    __m256d u2 = _mm256_unpacklo_pd(h2, h3);
    __m256d u3 = _mm256_unpackhi_pd(h2, h3);

    __m256d v4 = _mm256_permute2f128_pd(u0, u2, 0x20);
    __m256d v6 = _mm256_permute2f128_pd(u0, u2, 0x31);
    __m256d v5 = _mm256_permute2f128_pd(u1, u3, 0x20);
    __m256d v7 = _mm256_permute2f128_pd(u1, u3, 0x31);

    __m256d l0 = _mm512_castpd512_pd256(a0);
    __m256d l1 = _mm512_castpd512_pd256(a1);
    __m256d l2 = _mm512_castpd512_pd256(a2);
    __m256d l3 = _mm512_castpd512_pd256(a3);

    __m256d w0 = _mm256_unpacklo_pd(l0, l1);
    __m256d w1 = _mm256_unpackhi_pd(l0, l1);
    __m256d w2 = _mm256_unpacklo_pd(l2, l3);
    __m256d w3 = _mm256_unpackhi_pd(l2, l3);

    __m256d v0 = _mm256_permute2f128_pd(w0, w2, 0x20);
    __m256d v2 = _mm256_permute2f128_pd(w0, w2, 0x31);
    __m256d v1 = _mm256_permute2f128_pd(w1, w3, 0x20);
    __m256d v3 = _mm256_permute2f128_pd(w1, w3, 0x31);

    __m256d sum4 = _mm256_add_pd(v7, v6);
    sum4 = _mm256_add_pd(sum4, v5);
    sum4 = _mm256_add_pd(sum4, v4);
    sum4 = _mm256_add_pd(sum4, v3);
    sum4 = _mm256_add_pd(sum4, v2);
    sum4 = _mm256_add_pd(sum4, v1);
    sum4 = _mm256_add_pd(sum4, v0);
    return _mm256_cvtpd_ps(sum4);
}

static inline void convert_f32_to_f64_tile(const float* src, double* dst, int32_t len) {
    int32_t i = 0;
    for (; i + 32 <= len; i += 32) {
        _mm512_store_pd(dst + i,      _mm512_cvtps_pd(_mm256_loadu_ps(src + i)));
        _mm512_store_pd(dst + i + 8,  _mm512_cvtps_pd(_mm256_loadu_ps(src + i + 8)));
        _mm512_store_pd(dst + i + 16, _mm512_cvtps_pd(_mm256_loadu_ps(src + i + 16)));
        _mm512_store_pd(dst + i + 24, _mm512_cvtps_pd(_mm256_loadu_ps(src + i + 24)));
    }
    for (; i + 8 <= len; i += 8) {
        _mm512_store_pd(dst + i, _mm512_cvtps_pd(_mm256_loadu_ps(src + i)));
    }
    for (; i < len; ++i) {
        dst[i] = (double)src[i];
    }
    for (int32_t p = 0; p < 8; ++p) {
        dst[len + p] = 0.0;
    }
}
#elif defined(__AVX2__) && defined(__FMA__)
static inline __m128 reduce4_ymm_pd_to_ps(__m256d a0, __m256d a1, __m256d a2, __m256d a3) {
    __m256d t0 = _mm256_hadd_pd(a0, a1);
    __m256d t1 = _mm256_hadd_pd(a2, a3);
    __m256d sum4 = _mm256_add_pd(
        _mm256_permute2f128_pd(t0, t1, 0x20),
        _mm256_permute2f128_pd(t0, t1, 0x31)
    );
    return _mm256_cvtpd_ps(sum4);
}

static inline double hsum_ymm_pd(__m256d v) {
    __m128d s = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    s = _mm_add_sd(s, _mm_unpackhi_pd(s, s));
    return _mm_cvtsd_f64(s);
}

static inline void convert_f32_to_f64_tile_avx2(const float* src, double* dst, int32_t len) {
    int32_t i = 0;
    for (; i + 16 <= len; i += 16) {
        _mm256_store_pd(dst + i,      _mm256_cvtps_pd(_mm_loadu_ps(src + i)));
        _mm256_store_pd(dst + i + 4,  _mm256_cvtps_pd(_mm_loadu_ps(src + i + 4)));
        _mm256_store_pd(dst + i + 8,  _mm256_cvtps_pd(_mm_loadu_ps(src + i + 8)));
        _mm256_store_pd(dst + i + 12, _mm256_cvtps_pd(_mm_loadu_ps(src + i + 12)));
    }
    for (; i + 4 <= len; i += 4) {
        _mm256_store_pd(dst + i, _mm256_cvtps_pd(_mm_loadu_ps(src + i)));
    }
    for (; i < len; ++i) {
        dst[i] = (double)src[i];
    }
    for (int32_t p = 0; p < 8; ++p) {
        dst[len + p] = 0.0;
    }
}
#endif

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
) {
    if (n_in < 1 || n_in > 2000000) return -1;
    if (up < 1 || up > 256) return -1;
    if (down < 1 || down > 256) return -1;
    if (branch_len < 1 || branch_len > 512) return -1;
    if (half_len < 0 || half_len > 65536) return -1;
    if (n_out < 0 || n_out > 2000000) return -1;
    if (x == NULL || branches == NULL) return -1;
    if (n_out > 0 && y == NULL) return -1;

    double max_abs_x = 0.0;
    double max_abs_b = 0.0;
    if (!check_all_finite_and_maxabs_f32(x, n_in, &max_abs_x)) return -1;
    if (!check_all_finite_and_maxabs_f32(branches, up * branch_len, &max_abs_b)) return -1;

    if (n_out == 0) return 0;

    const double err_bound =
        (double)branch_len * (double)branch_len * max_abs_b * max_abs_x * 1.1102230246251565e-16;
    const int use_fast_simd = (err_bound <= 1e-7);

    const int32_t padded_len = (branch_len + 7) & ~7;
    __attribute__((aligned(64))) double rev_stack[REV_STACK_ELEMS];
    void* rev_heap_raw = NULL;
    double* rev_b = rev_stack;
    const size_t rev_elems = (size_t)up * (size_t)padded_len;

    if (rev_elems > REV_STACK_ELEMS) {
        rev_heap_raw = malloc(rev_elems * sizeof(double) + 64u);
        if (rev_heap_raw == NULL) return -1;
        uintptr_t addr = (uintptr_t)rev_heap_raw;
        rev_b = (double*)((addr + 63u) & ~(uintptr_t)63u);
    }

    for (int32_t ph = 0; ph < up; ++ph) {
        const float* src_row = branches + (size_t)ph * (size_t)branch_len;
        double* dst_row = rev_b + (size_t)ph * (size_t)padded_len;
        for (int32_t m = 0; m < branch_len; ++m) {
            dst_row[m] = (double)src_row[branch_len - 1 - m];
        }
        for (int32_t m = branch_len; m < padded_len; ++m) {
            dst_row[m] = 0.0;
        }
    }

    const double x_first = (double)x[0];
    const double x_last = (double)x[n_in - 1];
    const double slope = (n_in > 1) ? ((x_last - x_first) / (double)(n_in - 1)) : 0.0;

    const int64_t up64 = (int64_t)up;
    const int64_t down64 = (int64_t)down;
    const int64_t half64 = (int64_t)half_len;

    int64_t num_start = (int64_t)(branch_len - 1) * up64 - half64;
    int64_t k_int_start = (num_start <= 0) ? 0 : (num_start + down64 - 1) / down64;
    if (k_int_start > (int64_t)n_out) k_int_start = (int64_t)n_out;

    int64_t num_end = (int64_t)n_in * up64 - 1 - half64;
    int64_t k_int_end = (num_end < 0) ? 0 : (num_end / down64) + 1;
    if (k_int_end > (int64_t)n_out) k_int_end = (int64_t)n_out;
    if (k_int_end < k_int_start) k_int_end = k_int_start;

    const int32_t step_p = down / up;
    const int32_t step_ph = down % up;

    /* 1. Prefix boundary region: k in [0, k_int_start) */
    if (k_int_start > 0) {
        int32_t phase = (int32_t)(half64 % up64);
        int64_t p_end = (half64 - (int64_t)phase) / up64 - (int64_t)(branch_len - 1);
        for (int64_t k = 0; k < k_int_start; ++k) {
            y[k] = eval_boundary_sample(
                x, n_in, rev_b + (size_t)phase * (size_t)padded_len,
                branch_len, p_end, x_first, x_last, slope
            );
            phase += step_ph;
            p_end += (int64_t)step_p;
            if (phase >= up) {
                phase -= up;
                p_end += 1;
            }
        }
    }

    /* 2. Fast branch-free interior region: k in [k_int_start, k_int_end) */
    if (k_int_start < k_int_end) {
        int64_t t0 = k_int_start * down64 + half64;
        int32_t phase = (int32_t)(t0 % up64);
        int64_t p_end = (t0 - (int64_t)phase) / up64 - (int64_t)(branch_len - 1);

#if defined(__AVX512F__)
        if (!use_fast_simd) {
            for (int64_t k = k_int_start; k < k_int_end; ++k) {
                const double* b0 = rev_b + (size_t)phase * (size_t)padded_len;
                const float* xp0 = x + p_end;
                double acc = 0.0;
                for (int32_t m = branch_len - 1; m >= 0; --m) {
                    acc += b0[m] * (double)xp0[m];
                }
                y[k] = (float)acc;
                phase += step_ph;
                p_end += (int64_t)step_p;
                if (phase >= up) {
                    phase -= up;
                    p_end += 1;
                }
            }
        } else {
            const int32_t step_b_off = step_ph * padded_len;
            const int32_t up_b_off = up * padded_len;
            int32_t b_off = phase * padded_len;

            if ((int64_t)branch_len * up64 >= 2 * down64) {
                __attribute__((aligned(64))) double x_tile[TILE_IN_SIZE + 8];
                int64_t k = k_int_start;

                while (k < k_int_end) {
                    int64_t tile_in_start = p_end;
                    int64_t tile_in_end = tile_in_start + TILE_IN_SIZE;
                    if (tile_in_end > (int64_t)n_in) tile_in_end = (int64_t)n_in;

                    int64_t t_max = tile_in_end * up64 - 1 - half64;
                    int64_t k_tile_end = (t_max < 0) ? 0 : (t_max / down64) + 1;
                    if (k_tile_end > k_int_end) k_tile_end = k_int_end;

                    int32_t tile_len = (int32_t)(tile_in_end - tile_in_start);
                    convert_f32_to_f64_tile(x + tile_in_start, x_tile, tile_len);

                    int32_t rel_p = 0;

                    if (padded_len == 24) {
                        for (; k + 4 <= k_tile_end; k += 4) {
                            const double* b0 = rev_b + b_off;
                            const double* xp0 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            const double* b1 = rev_b + b_off;
                            const double* xp1 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            const double* b2 = rev_b + b_off;
                            const double* xp2 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            const double* b3 = rev_b + b_off;
                            const double* xp3 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            __m512d acc0 = _mm512_mul_pd(_mm512_load_pd(b0),      _mm512_loadu_pd(xp0));
                            __m512d acc1 = _mm512_mul_pd(_mm512_load_pd(b1),      _mm512_loadu_pd(xp1));
                            __m512d acc2 = _mm512_mul_pd(_mm512_load_pd(b2),      _mm512_loadu_pd(xp2));
                            __m512d acc3 = _mm512_mul_pd(_mm512_load_pd(b3),      _mm512_loadu_pd(xp3));

                            acc0 = _mm512_fmadd_pd(_mm512_load_pd(b0 + 8),  _mm512_loadu_pd(xp0 + 8),  acc0);
                            acc1 = _mm512_fmadd_pd(_mm512_load_pd(b1 + 8),  _mm512_loadu_pd(xp1 + 8),  acc1);
                            acc2 = _mm512_fmadd_pd(_mm512_load_pd(b2 + 8),  _mm512_loadu_pd(xp2 + 8),  acc2);
                            acc3 = _mm512_fmadd_pd(_mm512_load_pd(b3 + 8),  _mm512_loadu_pd(xp3 + 8),  acc3);

                            acc0 = _mm512_fmadd_pd(_mm512_load_pd(b0 + 16), _mm512_loadu_pd(xp0 + 16), acc0);
                            acc1 = _mm512_fmadd_pd(_mm512_load_pd(b1 + 16), _mm512_loadu_pd(xp1 + 16), acc1);
                            acc2 = _mm512_fmadd_pd(_mm512_load_pd(b2 + 16), _mm512_loadu_pd(xp2 + 16), acc2);
                            acc3 = _mm512_fmadd_pd(_mm512_load_pd(b3 + 16), _mm512_loadu_pd(xp3 + 16), acc3);

                            _mm_storeu_ps(y + k, reduce4_zmm_pd_to_ps(acc0, acc1, acc2, acc3));
                        }
                    } else if (padded_len == 16) {
                        for (; k + 4 <= k_tile_end; k += 4) {
                            const double* b0 = rev_b + b_off;
                            const double* xp0 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            const double* b1 = rev_b + b_off;
                            const double* xp1 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            const double* b2 = rev_b + b_off;
                            const double* xp2 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            const double* b3 = rev_b + b_off;
                            const double* xp3 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            __m512d acc0 = _mm512_mul_pd(_mm512_load_pd(b0),     _mm512_loadu_pd(xp0));
                            __m512d acc1 = _mm512_mul_pd(_mm512_load_pd(b1),     _mm512_loadu_pd(xp1));
                            __m512d acc2 = _mm512_mul_pd(_mm512_load_pd(b2),     _mm512_loadu_pd(xp2));
                            __m512d acc3 = _mm512_mul_pd(_mm512_load_pd(b3),     _mm512_loadu_pd(xp3));

                            acc0 = _mm512_fmadd_pd(_mm512_load_pd(b0 + 8), _mm512_loadu_pd(xp0 + 8), acc0);
                            acc1 = _mm512_fmadd_pd(_mm512_load_pd(b1 + 8), _mm512_loadu_pd(xp1 + 8), acc1);
                            acc2 = _mm512_fmadd_pd(_mm512_load_pd(b2 + 8), _mm512_loadu_pd(xp2 + 8), acc2);
                            acc3 = _mm512_fmadd_pd(_mm512_load_pd(b3 + 8), _mm512_loadu_pd(xp3 + 8), acc3);

                            _mm_storeu_ps(y + k, reduce4_zmm_pd_to_ps(acc0, acc1, acc2, acc3));
                        }
                    } else if (padded_len == 8) {
                        for (; k + 4 <= k_tile_end; k += 4) {
                            const double* b0 = rev_b + b_off;
                            const double* xp0 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            const double* b1 = rev_b + b_off;
                            const double* xp1 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            const double* b2 = rev_b + b_off;
                            const double* xp2 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            const double* b3 = rev_b + b_off;
                            const double* xp3 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            __m512d acc0 = _mm512_mul_pd(_mm512_load_pd(b0), _mm512_loadu_pd(xp0));
                            __m512d acc1 = _mm512_mul_pd(_mm512_load_pd(b1), _mm512_loadu_pd(xp1));
                            __m512d acc2 = _mm512_mul_pd(_mm512_load_pd(b2), _mm512_loadu_pd(xp2));
                            __m512d acc3 = _mm512_mul_pd(_mm512_load_pd(b3), _mm512_loadu_pd(xp3));

                            _mm_storeu_ps(y + k, reduce4_zmm_pd_to_ps_seq(acc0, acc1, acc2, acc3));
                        }
                    } else {
                        for (; k + 4 <= k_tile_end; k += 4) {
                            const double* b0 = rev_b + b_off;
                            const double* xp0 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            const double* b1 = rev_b + b_off;
                            const double* xp1 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            const double* b2 = rev_b + b_off;
                            const double* xp2 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            const double* b3 = rev_b + b_off;
                            const double* xp3 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            __m512d acc0 = _mm512_mul_pd(_mm512_load_pd(b0), _mm512_loadu_pd(xp0));
                            __m512d acc1 = _mm512_mul_pd(_mm512_load_pd(b1), _mm512_loadu_pd(xp1));
                            __m512d acc2 = _mm512_mul_pd(_mm512_load_pd(b2), _mm512_loadu_pd(xp2));
                            __m512d acc3 = _mm512_mul_pd(_mm512_load_pd(b3), _mm512_loadu_pd(xp3));

                            for (int32_t m = 8; m < padded_len; m += 8) {
                                acc0 = _mm512_fmadd_pd(_mm512_load_pd(b0 + m), _mm512_loadu_pd(xp0 + m), acc0);
                                acc1 = _mm512_fmadd_pd(_mm512_load_pd(b1 + m), _mm512_loadu_pd(xp1 + m), acc1);
                                acc2 = _mm512_fmadd_pd(_mm512_load_pd(b2 + m), _mm512_loadu_pd(xp2 + m), acc2);
                                acc3 = _mm512_fmadd_pd(_mm512_load_pd(b3 + m), _mm512_loadu_pd(xp3 + m), acc3);
                            }

                            _mm_storeu_ps(y + k, reduce4_zmm_pd_to_ps(acc0, acc1, acc2, acc3));
                        }
                    }

                    if (padded_len == 8) {
                        for (; k < k_tile_end; ++k) {
                            const double* b0 = rev_b + b_off;
                            const double* xp0 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            double acc = 0.0;
                            for (int32_t m = branch_len - 1; m >= 0; --m) {
                                acc += b0[m] * xp0[m];
                            }
                            y[k] = (float)acc;
                        }
                    } else {
                        for (; k < k_tile_end; ++k) {
                            const double* b0 = rev_b + b_off;
                            const double* xp0 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            __m512d acc = _mm512_mul_pd(_mm512_load_pd(b0), _mm512_loadu_pd(xp0));
                            for (int32_t m = 8; m < padded_len; m += 8) {
                                acc = _mm512_fmadd_pd(_mm512_load_pd(b0 + m), _mm512_loadu_pd(xp0 + m), acc);
                            }
                            y[k] = (float)_mm512_reduce_add_pd(acc);
                        }
                    }

                    p_end = tile_in_start + (int64_t)rel_p;
                }
            } else {
                if (branch_len <= 8) {
                    for (int64_t k = k_int_start; k < k_int_end; ++k) {
                        const double* b0 = rev_b + b_off;
                        const float* xp0 = x + p_end;
                        b_off += step_b_off; p_end += (int64_t)step_p;
                        if (b_off >= up_b_off) { b_off -= up_b_off; p_end += 1; }

                        double total = 0.0;
                        for (int32_t m = branch_len - 1; m >= 0; --m) {
                            total += b0[m] * (double)xp0[m];
                        }
                        y[k] = (float)total;
                    }
                } else {
                    const int32_t vec_len = branch_len & ~7;
                    for (int64_t k = k_int_start; k < k_int_end; ++k) {
                        const double* b0 = rev_b + b_off;
                        const float* xp0 = x + p_end;
                        b_off += step_b_off; p_end += (int64_t)step_p;
                        if (b_off >= up_b_off) { b_off -= up_b_off; p_end += 1; }

                        double total = 0.0;
                        if (vec_len > 0) {
                            __m512d acc = _mm512_mul_pd(_mm512_load_pd(b0), _mm512_cvtps_pd(_mm256_loadu_ps(xp0)));
                            for (int32_t m = 8; m < vec_len; m += 8) {
                                acc = _mm512_fmadd_pd(
                                    _mm512_load_pd(b0 + m),
                                    _mm512_cvtps_pd(_mm256_loadu_ps(xp0 + m)),
                                    acc
                                );
                            }
                            total = _mm512_reduce_add_pd(acc);
                        }
                        for (int32_t m = vec_len; m < branch_len; ++m) {
                            total += b0[m] * (double)xp0[m];
                        }
                        y[k] = (float)total;
                    }
                }
            }
        }
#elif defined(__AVX2__) && defined(__FMA__)
        if (!use_fast_simd) {
            for (int64_t k = k_int_start; k < k_int_end; ++k) {
                const double* b0 = rev_b + (size_t)phase * (size_t)padded_len;
                const float* xp0 = x + p_end;
                double acc = 0.0;
                for (int32_t m = branch_len - 1; m >= 0; --m) {
                    acc += b0[m] * (double)xp0[m];
                }
                y[k] = (float)acc;
                phase += step_ph;
                p_end += (int64_t)step_p;
                if (phase >= up) {
                    phase -= up;
                    p_end += 1;
                }
            }
        } else {
            const int32_t step_b_off = step_ph * padded_len;
            const int32_t up_b_off = up * padded_len;
            int32_t b_off = phase * padded_len;

            if ((int64_t)branch_len * up64 >= 2 * down64 && padded_len > 8) {
                /* L1-tiled f32->f64 conversion + 4-output-blocked AVX2+FMA */
                __attribute__((aligned(64))) double x_tile[TILE_IN_SIZE + 8];
                int64_t k = k_int_start;

                while (k < k_int_end) {
                    int64_t tile_in_start = p_end;
                    int64_t tile_in_end = tile_in_start + TILE_IN_SIZE;
                    if (tile_in_end > (int64_t)n_in) tile_in_end = (int64_t)n_in;

                    int64_t t_max = tile_in_end * up64 - 1 - half64;
                    int64_t k_tile_end = (t_max < 0) ? 0 : (t_max / down64) + 1;
                    if (k_tile_end > k_int_end) k_tile_end = k_int_end;

                    int32_t tile_len = (int32_t)(tile_in_end - tile_in_start);
                    convert_f32_to_f64_tile_avx2(x + tile_in_start, x_tile, tile_len);

                    int32_t rel_p = 0;

                    if (padded_len == 24) {
                        for (; k + 4 <= k_tile_end; k += 4) {
                            const double* b0 = rev_b + b_off;
                            const double* xp0 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            const double* b1 = rev_b + b_off;
                            const double* xp1 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            const double* b2 = rev_b + b_off;
                            const double* xp2 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            const double* b3 = rev_b + b_off;
                            const double* xp3 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            __m256d acc0 = _mm256_mul_pd(_mm256_load_pd(b0),      _mm256_loadu_pd(xp0));
                            __m256d acc1 = _mm256_mul_pd(_mm256_load_pd(b1),      _mm256_loadu_pd(xp1));
                            __m256d acc2 = _mm256_mul_pd(_mm256_load_pd(b2),      _mm256_loadu_pd(xp2));
                            __m256d acc3 = _mm256_mul_pd(_mm256_load_pd(b3),      _mm256_loadu_pd(xp3));

                            acc0 = _mm256_fmadd_pd(_mm256_load_pd(b0 + 4),  _mm256_loadu_pd(xp0 + 4),  acc0);
                            acc1 = _mm256_fmadd_pd(_mm256_load_pd(b1 + 4),  _mm256_loadu_pd(xp1 + 4),  acc1);
                            acc2 = _mm256_fmadd_pd(_mm256_load_pd(b2 + 4),  _mm256_loadu_pd(xp2 + 4),  acc2);
                            acc3 = _mm256_fmadd_pd(_mm256_load_pd(b3 + 4),  _mm256_loadu_pd(xp3 + 4),  acc3);

                            acc0 = _mm256_fmadd_pd(_mm256_load_pd(b0 + 8),  _mm256_loadu_pd(xp0 + 8),  acc0);
                            acc1 = _mm256_fmadd_pd(_mm256_load_pd(b1 + 8),  _mm256_loadu_pd(xp1 + 8),  acc1);
                            acc2 = _mm256_fmadd_pd(_mm256_load_pd(b2 + 8),  _mm256_loadu_pd(xp2 + 8),  acc2);
                            acc3 = _mm256_fmadd_pd(_mm256_load_pd(b3 + 8),  _mm256_loadu_pd(xp3 + 8),  acc3);

                            acc0 = _mm256_fmadd_pd(_mm256_load_pd(b0 + 12), _mm256_loadu_pd(xp0 + 12), acc0);
                            acc1 = _mm256_fmadd_pd(_mm256_load_pd(b1 + 12), _mm256_loadu_pd(xp1 + 12), acc1);
                            acc2 = _mm256_fmadd_pd(_mm256_load_pd(b2 + 12), _mm256_loadu_pd(xp2 + 12), acc2);
                            acc3 = _mm256_fmadd_pd(_mm256_load_pd(b3 + 12), _mm256_loadu_pd(xp3 + 12), acc3);

                            acc0 = _mm256_fmadd_pd(_mm256_load_pd(b0 + 16), _mm256_loadu_pd(xp0 + 16), acc0);
                            acc1 = _mm256_fmadd_pd(_mm256_load_pd(b1 + 16), _mm256_loadu_pd(xp1 + 16), acc1);
                            acc2 = _mm256_fmadd_pd(_mm256_load_pd(b2 + 16), _mm256_loadu_pd(xp2 + 16), acc2);
                            acc3 = _mm256_fmadd_pd(_mm256_load_pd(b3 + 16), _mm256_loadu_pd(xp3 + 16), acc3);

                            acc0 = _mm256_fmadd_pd(_mm256_load_pd(b0 + 20), _mm256_loadu_pd(xp0 + 20), acc0);
                            acc1 = _mm256_fmadd_pd(_mm256_load_pd(b1 + 20), _mm256_loadu_pd(xp1 + 20), acc1);
                            acc2 = _mm256_fmadd_pd(_mm256_load_pd(b2 + 20), _mm256_loadu_pd(xp2 + 20), acc2);
                            acc3 = _mm256_fmadd_pd(_mm256_load_pd(b3 + 20), _mm256_loadu_pd(xp3 + 20), acc3);

                            _mm_storeu_ps(y + k, reduce4_ymm_pd_to_ps(acc0, acc1, acc2, acc3));
                        }
                    } else {
                        for (; k + 4 <= k_tile_end; k += 4) {
                            const double* b0 = rev_b + b_off;
                            const double* xp0 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            const double* b1 = rev_b + b_off;
                            const double* xp1 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            const double* b2 = rev_b + b_off;
                            const double* xp2 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            const double* b3 = rev_b + b_off;
                            const double* xp3 = x_tile + rel_p;
                            b_off += step_b_off; rel_p += step_p;
                            if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                            __m256d acc0 = _mm256_mul_pd(_mm256_load_pd(b0), _mm256_loadu_pd(xp0));
                            __m256d acc1 = _mm256_mul_pd(_mm256_load_pd(b1), _mm256_loadu_pd(xp1));
                            __m256d acc2 = _mm256_mul_pd(_mm256_load_pd(b2), _mm256_loadu_pd(xp2));
                            __m256d acc3 = _mm256_mul_pd(_mm256_load_pd(b3), _mm256_loadu_pd(xp3));

                            for (int32_t m = 4; m < padded_len; m += 4) {
                                acc0 = _mm256_fmadd_pd(_mm256_load_pd(b0 + m), _mm256_loadu_pd(xp0 + m), acc0);
                                acc1 = _mm256_fmadd_pd(_mm256_load_pd(b1 + m), _mm256_loadu_pd(xp1 + m), acc1);
                                acc2 = _mm256_fmadd_pd(_mm256_load_pd(b2 + m), _mm256_loadu_pd(xp2 + m), acc2);
                                acc3 = _mm256_fmadd_pd(_mm256_load_pd(b3 + m), _mm256_loadu_pd(xp3 + m), acc3);
                            }

                            _mm_storeu_ps(y + k, reduce4_ymm_pd_to_ps(acc0, acc1, acc2, acc3));
                        }
                    }

                    for (; k < k_tile_end; ++k) {
                        const double* b0 = rev_b + b_off;
                        const double* xp0 = x_tile + rel_p;
                        b_off += step_b_off; rel_p += step_p;
                        if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                        __m256d acc = _mm256_mul_pd(_mm256_load_pd(b0), _mm256_loadu_pd(xp0));
                        for (int32_t m = 4; m < padded_len; m += 4) {
                            acc = _mm256_fmadd_pd(_mm256_load_pd(b0 + m), _mm256_loadu_pd(xp0 + m), acc);
                        }
                        y[k] = (float)hsum_ymm_pd(acc);
                    }

                    p_end = tile_in_start + (int64_t)rel_p;
                }
            } else if (branch_len <= 8) {
                for (int64_t k = k_int_start; k < k_int_end; ++k) {
                    const double* b0 = rev_b + b_off;
                    const float* xp0 = x + p_end;
                    b_off += step_b_off; p_end += (int64_t)step_p;
                    if (b_off >= up_b_off) { b_off -= up_b_off; p_end += 1; }

                    double total = 0.0;
                    for (int32_t m = branch_len - 1; m >= 0; --m) {
                        total += b0[m] * (double)xp0[m];
                    }
                    y[k] = (float)total;
                }
            } else {
                const int32_t vec_len = branch_len & ~3;
                for (int64_t k = k_int_start; k < k_int_end; ++k) {
                    const double* b0 = rev_b + b_off;
                    const float* xp0 = x + p_end;
                    b_off += step_b_off; p_end += (int64_t)step_p;
                    if (b_off >= up_b_off) { b_off -= up_b_off; p_end += 1; }

                    double total = 0.0;
                    if (vec_len > 0) {
                        __m256d acc = _mm256_mul_pd(_mm256_load_pd(b0), _mm256_cvtps_pd(_mm_loadu_ps(xp0)));
                        for (int32_t m = 4; m < vec_len; m += 4) {
                            acc = _mm256_fmadd_pd(
                                _mm256_load_pd(b0 + m),
                                _mm256_cvtps_pd(_mm_loadu_ps(xp0 + m)),
                                acc
                            );
                        }
                        total = hsum_ymm_pd(acc);
                    }
                    for (int32_t m = vec_len; m < branch_len; ++m) {
                        total += b0[m] * (double)xp0[m];
                    }
                    y[k] = (float)total;
                }
            }
        }
#else
        if (!use_fast_simd || branch_len <= 8 || (int64_t)branch_len * up64 < 2 * down64) {
            for (int64_t k = k_int_start; k < k_int_end; ++k) {
                const double* b0 = rev_b + (size_t)phase * (size_t)padded_len;
                const float* xp0 = x + p_end;
                double acc = 0.0;
                for (int32_t m = branch_len - 1; m >= 0; --m) {
                    acc += b0[m] * (double)xp0[m];
                }
                y[k] = (float)acc;
                phase += step_ph;
                p_end += (int64_t)step_p;
                if (phase >= up) {
                    phase -= up;
                    p_end += 1;
                }
            }
        } else {
            __attribute__((aligned(64))) double x_tile[TILE_IN_SIZE + 8];
            const int32_t step_b_off = step_ph * padded_len;
            const int32_t up_b_off = up * padded_len;
            int32_t b_off = phase * padded_len;
            int64_t k = k_int_start;

            while (k < k_int_end) {
                int64_t tile_in_start = p_end;
                int64_t tile_in_end = tile_in_start + TILE_IN_SIZE;
                if (tile_in_end > (int64_t)n_in) tile_in_end = (int64_t)n_in;

                int64_t t_max = tile_in_end * up64 - 1 - half64;
                int64_t k_tile_end = (t_max < 0) ? 0 : (t_max / down64) + 1;
                if (k_tile_end > k_int_end) k_tile_end = k_int_end;

                int32_t tile_len = (int32_t)(tile_in_end - tile_in_start);
                for (int32_t i = 0; i < tile_len; ++i) {
                    x_tile[i] = (double)x[tile_in_start + i];
                }
                for (int32_t p = 0; p < 8; ++p) {
                    x_tile[tile_len + p] = 0.0;
                }

                int32_t rel_p = 0;
                for (; k < k_tile_end; ++k) {
                    const double* b0 = rev_b + b_off;
                    const double* xp0 = x_tile + rel_p;
                    b_off += step_b_off; rel_p += step_p;
                    if (b_off >= up_b_off) { b_off -= up_b_off; rel_p += 1; }

                    double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
                    for (int32_t m = 0; m < padded_len; m += 4) {
                        a0 += b0[m + 0] * xp0[m + 0];
                        a1 += b0[m + 1] * xp0[m + 1];
                        a2 += b0[m + 2] * xp0[m + 2];
                        a3 += b0[m + 3] * xp0[m + 3];
                    }
                    y[k] = (float)((a0 + a1) + (a2 + a3));
                }
                p_end = tile_in_start + (int64_t)rel_p;
            }
        }
#endif
    }

    /* 3. Suffix boundary region: k in [k_int_end, n_out) */
    if (k_int_end < (int64_t)n_out) {
        int64_t t_suf = k_int_end * down64 + half64;
        int32_t phase = (int32_t)(t_suf % up64);
        int64_t p_end = (t_suf - (int64_t)phase) / up64 - (int64_t)(branch_len - 1);
        for (int64_t k = k_int_end; k < (int64_t)n_out; ++k) {
            y[k] = eval_boundary_sample(
                x, n_in, rev_b + (size_t)phase * (size_t)padded_len,
                branch_len, p_end, x_first, x_last, slope
            );
            phase += step_ph;
            p_end += (int64_t)step_p;
            if (phase >= up) {
                phase -= up;
                p_end += 1;
            }
        }
    }

    if (rev_heap_raw != NULL) {
        free(rev_heap_raw);
    }
    return 0;
}
