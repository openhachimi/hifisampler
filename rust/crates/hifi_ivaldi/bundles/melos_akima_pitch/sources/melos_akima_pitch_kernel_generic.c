#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>

#define STACK_KNOT_LIMIT 1024

static inline int32_t find_seg_hint(const double* __restrict x, int32_t last_seg, double tc, int32_t seg) {
    if (tc >= x[seg]) {
        if (seg == last_seg || tc < x[seg + 1]) return seg;
        if (seg + 1 == last_seg || tc < x[seg + 2]) return seg + 1;
        if (seg + 2 == last_seg || tc < x[seg + 3]) return seg + 2;
    } else if (seg > 0 && tc >= x[seg - 1]) {
        return seg - 1;
    }
    if (tc >= x[last_seg]) return last_seg;
    int32_t lo = 0;
    int32_t hi = last_seg;
    while (lo + 1 < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        if (x[mid] <= tc) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static inline float eval_f0_scalar_fast(double midi) {
    double e = midi * (1.0 / 12.0) - 5.75;
    if (!(e >= -1020.0 && e <= 1020.0)) {
        return (float)(440.0 * exp2((midi - 69.0) * (1.0 / 12.0)));
    }
    double k = floor(e + 0.5);
    int64_t ki = (int64_t)k;
    double f = e - k;
    double u = f * 0.693147180559945309417232121458176568;
    double u2 = u * u;
    double u4 = u2 * u2;
    double p01 = 1.0 + u;
    double p23 = 0.5 + u * (1.0 / 6.0);
    double p45 = (1.0 / 24.0) + u * (1.0 / 120.0);
    double p67 = (1.0 / 720.0) + u * (1.0 / 5040.0);
    double p03 = p01 + u2 * p23;
    double p48 = p45 + u2 * (p67 + u2 * (1.0 / 40320.0));
    double poly = p03 + u4 * p48;
    union { uint64_t u; double d; } pow2k;
    pow2k.u = (uint64_t)(ki + 1023) << 52;
    return (float)((poly * 440.0) * pow2k.d);
}

#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
static inline __m256 eval_f0_vec8(__m512d v_midi) {
    const __m512d v_inv12  = _mm512_set1_pd(1.0 / 12.0);
    const __m512d v_neg575 = _mm512_set1_pd(-5.75);
    const __m512d v_ln2    = _mm512_set1_pd(0.693147180559945309417232121458176568);
    const __m512d v_440    = _mm512_set1_pd(440.0);
    const __m512d v_c0     = _mm512_set1_pd(1.0);
    const __m512d v_c2     = _mm512_set1_pd(0.5);
    const __m512d v_c3     = _mm512_set1_pd(1.0 / 6.0);
    const __m512d v_c4     = _mm512_set1_pd(1.0 / 24.0);
    const __m512d v_c5     = _mm512_set1_pd(1.0 / 120.0);
    const __m512d v_c6     = _mm512_set1_pd(1.0 / 720.0);
    const __m512d v_c7     = _mm512_set1_pd(1.0 / 5040.0);
    const __m512d v_c8     = _mm512_set1_pd(1.0 / 40320.0);

    __m512d v_e = _mm512_fmadd_pd(v_midi, v_inv12, v_neg575);
    __m512d v_k = _mm512_roundscale_pd(v_e, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512d v_f = _mm512_sub_pd(v_e, v_k);
    __m512d v_u = _mm512_mul_pd(v_f, v_ln2);
    __m512d v_u2 = _mm512_mul_pd(v_u, v_u);
    __m512d v_u4 = _mm512_mul_pd(v_u2, v_u2);

    __m512d p01 = _mm512_add_pd(v_c0, v_u);
    __m512d p23 = _mm512_fmadd_pd(v_u, v_c3, v_c2);
    __m512d p45 = _mm512_fmadd_pd(v_u, v_c5, v_c4);
    __m512d p67 = _mm512_fmadd_pd(v_u, v_c7, v_c6);

    __m512d p03 = _mm512_fmadd_pd(v_u2, p23, p01);
    __m512d p68 = _mm512_fmadd_pd(v_u2, v_c8, p67);
    __m512d p48 = _mm512_fmadd_pd(v_u2, p68, p45);
    __m512d poly = _mm512_fmadd_pd(v_u4, p48, p03);

    __m512d v_hz = _mm512_scalef_pd(_mm512_mul_pd(poly, v_440), v_k);
    return _mm512_cvtpd_ps(v_hz);
}

static inline void eval_f0_vec16(__m512d v_midi_a, __m512d v_midi_b, __m256* out_a, __m256* out_b) {
    *out_a = eval_f0_vec8(v_midi_a);
    *out_b = eval_f0_vec8(v_midi_b);
}

static inline void lookup_vec8(
    const double* __restrict x,
    const double* __restrict c0,
    const double* __restrict c1,
    const double* __restrict t,
    const double* __restrict y,
    int32_t last_seg,
    __m512d v_tc,
    int32_t* __restrict p_seg,
    __m512d* __restrict out_x0,
    __m512d* __restrict out_c0,
    __m512d* __restrict out_c1,
    __m512d* __restrict out_c2,
    __m512d* __restrict out_c3
) {
    int32_t seg = *p_seg;
    __m512d v_x_lo = _mm512_set1_pd(x[seg]);
    __mmask8 m_ge_lo = _mm512_cmp_pd_mask(v_tc, v_x_lo, _CMP_GE_OQ);

    if (m_ge_lo == 0xFF) {
        if (seg == last_seg) {
            *out_x0 = v_x_lo;
            *out_c0 = _mm512_set1_pd(c0[seg]);
            *out_c1 = _mm512_set1_pd(c1[seg]);
            *out_c2 = _mm512_set1_pd(t[seg]);
            *out_c3 = _mm512_set1_pd(y[seg]);
            return;
        }
        __m512d v_x_hi = _mm512_set1_pd(x[seg + 1]);
        __mmask8 m_lt_hi = _mm512_cmp_pd_mask(v_tc, v_x_hi, _CMP_LT_OQ);
        if (m_lt_hi == 0xFF) {
            *out_x0 = v_x_lo;
            *out_c0 = _mm512_set1_pd(c0[seg]);
            *out_c1 = _mm512_set1_pd(c1[seg]);
            *out_c2 = _mm512_set1_pd(t[seg]);
            *out_c3 = _mm512_set1_pd(y[seg]);
            return;
        }
        if (m_lt_hi == 0x00) {
            seg++;
            v_x_lo = v_x_hi;
            if (seg == last_seg) {
                *p_seg = seg;
                *out_x0 = v_x_lo;
                *out_c0 = _mm512_set1_pd(c0[seg]);
                *out_c1 = _mm512_set1_pd(c1[seg]);
                *out_c2 = _mm512_set1_pd(t[seg]);
                *out_c3 = _mm512_set1_pd(y[seg]);
                return;
            }
            v_x_hi = _mm512_set1_pd(x[seg + 1]);
            m_lt_hi = _mm512_cmp_pd_mask(v_tc, v_x_hi, _CMP_LT_OQ);
            if (m_lt_hi == 0xFF) {
                *p_seg = seg;
                *out_x0 = v_x_lo;
                *out_c0 = _mm512_set1_pd(c0[seg]);
                *out_c1 = _mm512_set1_pd(c1[seg]);
                *out_c2 = _mm512_set1_pd(t[seg]);
                *out_c3 = _mm512_set1_pd(y[seg]);
                return;
            }
        }
        if (m_lt_hi != 0x00) {
            int32_t seg1 = seg + 1;
            if (seg1 == last_seg ||
                _mm512_cmp_pd_mask(v_tc, _mm512_set1_pd(x[seg1 + 1]), _CMP_LT_OQ) == 0xFF) {
                __mmask8 m1 = (__mmask8)(~m_lt_hi);
                *out_x0 = _mm512_mask_blend_pd(m1, v_x_lo, v_x_hi);
                *out_c0 = _mm512_mask_blend_pd(m1, _mm512_set1_pd(c0[seg]), _mm512_set1_pd(c0[seg1]));
                *out_c1 = _mm512_mask_blend_pd(m1, _mm512_set1_pd(c1[seg]), _mm512_set1_pd(c1[seg1]));
                *out_c2 = _mm512_mask_blend_pd(m1, _mm512_set1_pd(t[seg]),  _mm512_set1_pd(t[seg1]));
                *out_c3 = _mm512_mask_blend_pd(m1, _mm512_set1_pd(y[seg]),  _mm512_set1_pd(y[seg1]));
                *p_seg = seg1;
                return;
            }
        }
    }

    double tc_arr[8];
    int32_t seg_idx[8];
    _mm512_storeu_pd(tc_arr, v_tc);
    for (int k = 0; k < 8; ++k) {
        seg = find_seg_hint(x, last_seg, tc_arr[k], seg);
        seg_idx[k] = seg;
    }
    *p_seg = seg;

    __m256i v_idx = _mm256_loadu_si256((const __m256i*)seg_idx);
    *out_x0 = _mm512_i32gather_pd(v_idx, x, 8);
    *out_c0 = _mm512_i32gather_pd(v_idx, c0, 8);
    *out_c1 = _mm512_i32gather_pd(v_idx, c1, 8);
    *out_c2 = _mm512_i32gather_pd(v_idx, t, 8);
    *out_c3 = _mm512_i32gather_pd(v_idx, y, 8);
}
#elif defined(__AVX2__) && defined(__FMA__)
static inline __m128 eval_f0_vec4_avx2(__m256d v_midi) {
    const __m256d v_inv12  = _mm256_set1_pd(1.0 / 12.0);
    const __m256d v_neg575 = _mm256_set1_pd(-5.75);
    const __m256d v_ln2    = _mm256_set1_pd(0.693147180559945309417232121458176568);
    const __m256d v_440    = _mm256_set1_pd(440.0);
    const __m256d v_c0     = _mm256_set1_pd(1.0);
    const __m256d v_c2     = _mm256_set1_pd(0.5);
    const __m256d v_c3     = _mm256_set1_pd(1.0 / 6.0);
    const __m256d v_c4     = _mm256_set1_pd(1.0 / 24.0);
    const __m256d v_c5     = _mm256_set1_pd(1.0 / 120.0);
    const __m256d v_c6     = _mm256_set1_pd(1.0 / 720.0);
    const __m256d v_c7     = _mm256_set1_pd(1.0 / 5040.0);
    const __m256d v_c8     = _mm256_set1_pd(1.0 / 40320.0);
    const __m256d v_lim_lo = _mm256_set1_pd(-1020.0);
    const __m256d v_lim_hi = _mm256_set1_pd(1020.0);

    __m256d v_e = _mm256_fmadd_pd(v_midi, v_inv12, v_neg575);
    __m256d in_rng = _mm256_and_pd(
        _mm256_cmp_pd(v_e, v_lim_lo, _CMP_GE_OQ),
        _mm256_cmp_pd(v_e, v_lim_hi, _CMP_LE_OQ)
    );
    if (_mm256_movemask_pd(in_rng) != 0xF) {
        double ma[4];
        float fa[4];
        _mm256_storeu_pd(ma, v_midi);
        for (int k = 0; k < 4; ++k) {
            fa[k] = (float)(440.0 * exp2((ma[k] - 69.0) * (1.0 / 12.0)));
        }
        return _mm_loadu_ps(fa);
    }

    __m256d v_k = _mm256_round_pd(v_e, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d v_f = _mm256_sub_pd(v_e, v_k);
    __m256d v_u = _mm256_mul_pd(v_f, v_ln2);
    __m256d v_u2 = _mm256_mul_pd(v_u, v_u);
    __m256d v_u4 = _mm256_mul_pd(v_u2, v_u2);

    __m256d p01 = _mm256_add_pd(v_c0, v_u);
    __m256d p23 = _mm256_fmadd_pd(v_u, v_c3, v_c2);
    __m256d p45 = _mm256_fmadd_pd(v_u, v_c5, v_c4);
    __m256d p67 = _mm256_fmadd_pd(v_u, v_c7, v_c6);

    __m256d p03 = _mm256_fmadd_pd(v_u2, p23, p01);
    __m256d p68 = _mm256_fmadd_pd(v_u2, v_c8, p67);
    __m256d p48 = _mm256_fmadd_pd(v_u2, p68, p45);
    __m256d poly = _mm256_fmadd_pd(v_u4, p48, p03);

    __m128i ki32 = _mm256_cvttpd_epi32(v_k);
    __m256i ki64 = _mm256_cvtepi32_epi64(ki32);
    __m256d pow2k = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_add_epi64(ki64, _mm256_set1_epi64x(1023)), 52));
    __m256d v_hz = _mm256_mul_pd(_mm256_mul_pd(poly, v_440), pow2k);
    return _mm256_cvtpd_ps(v_hz);
}

static inline void lookup_vec4_avx2(
    const double* __restrict x,
    const double* __restrict c0,
    const double* __restrict c1,
    const double* __restrict t,
    const double* __restrict y,
    int32_t last_seg,
    __m256d v_tc,
    int32_t* __restrict p_seg,
    __m256d* __restrict out_x0,
    __m256d* __restrict out_c0,
    __m256d* __restrict out_c1,
    __m256d* __restrict out_c2,
    __m256d* __restrict out_c3
) {
    int32_t seg = *p_seg;
    __m256d v_x_lo = _mm256_set1_pd(x[seg]);
    int m_ge_lo = _mm256_movemask_pd(_mm256_cmp_pd(v_tc, v_x_lo, _CMP_GE_OQ));

    if (m_ge_lo == 0xF) {
        if (seg == last_seg) {
            *out_x0 = v_x_lo;
            *out_c0 = _mm256_set1_pd(c0[seg]);
            *out_c1 = _mm256_set1_pd(c1[seg]);
            *out_c2 = _mm256_set1_pd(t[seg]);
            *out_c3 = _mm256_set1_pd(y[seg]);
            return;
        }
        __m256d v_x_hi = _mm256_set1_pd(x[seg + 1]);
        __m256d cmp_lt_hi = _mm256_cmp_pd(v_tc, v_x_hi, _CMP_LT_OQ);
        int m_lt_hi = _mm256_movemask_pd(cmp_lt_hi);
        if (m_lt_hi == 0xF) {
            *out_x0 = v_x_lo;
            *out_c0 = _mm256_set1_pd(c0[seg]);
            *out_c1 = _mm256_set1_pd(c1[seg]);
            *out_c2 = _mm256_set1_pd(t[seg]);
            *out_c3 = _mm256_set1_pd(y[seg]);
            return;
        }
        if (m_lt_hi == 0x0) {
            seg++;
            v_x_lo = v_x_hi;
            if (seg == last_seg) {
                *p_seg = seg;
                *out_x0 = v_x_lo;
                *out_c0 = _mm256_set1_pd(c0[seg]);
                *out_c1 = _mm256_set1_pd(c1[seg]);
                *out_c2 = _mm256_set1_pd(t[seg]);
                *out_c3 = _mm256_set1_pd(y[seg]);
                return;
            }
            v_x_hi = _mm256_set1_pd(x[seg + 1]);
            cmp_lt_hi = _mm256_cmp_pd(v_tc, v_x_hi, _CMP_LT_OQ);
            m_lt_hi = _mm256_movemask_pd(cmp_lt_hi);
            if (m_lt_hi == 0xF) {
                *p_seg = seg;
                *out_x0 = v_x_lo;
                *out_c0 = _mm256_set1_pd(c0[seg]);
                *out_c1 = _mm256_set1_pd(c1[seg]);
                *out_c2 = _mm256_set1_pd(t[seg]);
                *out_c3 = _mm256_set1_pd(y[seg]);
                return;
            }
        }
        if (m_lt_hi != 0x0) {
            int32_t seg1 = seg + 1;
            if (seg1 == last_seg ||
                _mm256_movemask_pd(_mm256_cmp_pd(v_tc, _mm256_set1_pd(x[seg1 + 1]), _CMP_LT_OQ)) == 0xF) {
                *out_x0 = _mm256_blendv_pd(v_x_hi, v_x_lo, cmp_lt_hi);
                *out_c0 = _mm256_blendv_pd(_mm256_set1_pd(c0[seg1]), _mm256_set1_pd(c0[seg]), cmp_lt_hi);
                *out_c1 = _mm256_blendv_pd(_mm256_set1_pd(c1[seg1]), _mm256_set1_pd(c1[seg]), cmp_lt_hi);
                *out_c2 = _mm256_blendv_pd(_mm256_set1_pd(t[seg1]),  _mm256_set1_pd(t[seg]),  cmp_lt_hi);
                *out_c3 = _mm256_blendv_pd(_mm256_set1_pd(y[seg1]),  _mm256_set1_pd(y[seg]),  cmp_lt_hi);
                *p_seg = seg1;
                return;
            }
        }
    }

    double tc_arr[4];
    int32_t seg_idx[4];
    _mm256_storeu_pd(tc_arr, v_tc);
    for (int k = 0; k < 4; ++k) {
        seg = find_seg_hint(x, last_seg, tc_arr[k], seg);
        seg_idx[k] = seg;
    }
    *p_seg = seg;

    __m128i v_idx = _mm_loadu_si128((const __m128i*)seg_idx);
    *out_x0 = _mm256_i32gather_pd(x, v_idx, 8);
    *out_c0 = _mm256_i32gather_pd(c0, v_idx, 8);
    *out_c1 = _mm256_i32gather_pd(c1, v_idx, 8);
    *out_c2 = _mm256_i32gather_pd(t, v_idx, 8);
    *out_c3 = _mm256_i32gather_pd(y, v_idx, 8);
}
#endif

int32_t melos_akima_pitch_kernel(
    const double* x,
    const double* y,
    int32_t n_knots,
    const double* xq,
    int32_t n_query,
    double* out_midi,
    float* out_f0_hz
) {
    if (n_knots < 2 || n_knots > 262144) return -1;
    if (n_query < 0 || n_query > 2000000) return -1;
    if (x == NULL || y == NULL) return -1;
    if (n_query > 0) {
        if (xq == NULL || out_midi == NULL || out_f0_hz == NULL) return -1;
    }

    const int32_t n_seg = n_knots - 1;

#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
    {
        int32_t i = 0;
        __mmask8 bad = 0;
        for (; i + 8 <= n_knots; i += 8) {
            bad |= _mm512_fpclass_pd_mask(_mm512_loadu_pd(x + i), 0x99);
            bad |= _mm512_fpclass_pd_mask(_mm512_loadu_pd(y + i), 0x99);
        }
        if (i < n_knots) {
            __mmask8 m = (__mmask8)((1u << (uint32_t)(n_knots - i)) - 1u);
            bad |= _mm512_mask_fpclass_pd_mask(m, _mm512_maskz_loadu_pd(m, x + i), 0x99);
            bad |= _mm512_mask_fpclass_pd_mask(m, _mm512_maskz_loadu_pd(m, y + i), 0x99);
        }
        if (bad != 0) return -1;
    }
    {
        int32_t i = 0;
        __mmask8 mono_bad = 0;
        for (; i + 8 <= n_seg; i += 8) {
            mono_bad |= _mm512_cmp_pd_mask(_mm512_loadu_pd(x + i + 1), _mm512_loadu_pd(x + i), _CMP_LE_OQ);
        }
        if (i < n_seg) {
            __mmask8 m = (__mmask8)((1u << (uint32_t)(n_seg - i)) - 1u);
            mono_bad |= _mm512_mask_cmp_pd_mask(m, _mm512_maskz_loadu_pd(m, x + i + 1), _mm512_maskz_loadu_pd(m, x + i), _CMP_LE_OQ);
        }
        if (mono_bad != 0) return -1;
    }
    {
        int32_t q = 0;
        __mmask8 qbad = 0;
        for (; q + 32 <= n_query; q += 32) {
            qbad |= _mm512_fpclass_pd_mask(_mm512_loadu_pd(xq + q), 0x99);
            qbad |= _mm512_fpclass_pd_mask(_mm512_loadu_pd(xq + q + 8), 0x99);
            qbad |= _mm512_fpclass_pd_mask(_mm512_loadu_pd(xq + q + 16), 0x99);
            qbad |= _mm512_fpclass_pd_mask(_mm512_loadu_pd(xq + q + 24), 0x99);
        }
        for (; q + 8 <= n_query; q += 8) {
            qbad |= _mm512_fpclass_pd_mask(_mm512_loadu_pd(xq + q), 0x99);
        }
        if (q < n_query) {
            __mmask8 m = (__mmask8)((1u << (uint32_t)(n_query - q)) - 1u);
            qbad |= _mm512_mask_fpclass_pd_mask(m, _mm512_maskz_loadu_pd(m, xq + q), 0x99);
        }
        if (qbad != 0) return -1;
    }
#elif defined(__AVX2__)
    {
        const __m256i exp_mask = _mm256_set1_epi64x(0x7FF0000000000000LL);
        __m256i bad_v = _mm256_setzero_si256();
        int32_t i = 0;
        for (; i + 4 <= n_knots; i += 4) {
            __m256i ix = _mm256_castpd_si256(_mm256_loadu_pd(x + i));
            __m256i iy = _mm256_castpd_si256(_mm256_loadu_pd(y + i));
            bad_v = _mm256_or_si256(bad_v, _mm256_cmpeq_epi64(_mm256_and_si256(ix, exp_mask), exp_mask));
            bad_v = _mm256_or_si256(bad_v, _mm256_cmpeq_epi64(_mm256_and_si256(iy, exp_mask), exp_mask));
        }
        if (!_mm256_testz_si256(bad_v, bad_v)) return -1;
        for (; i < n_knots; ++i) {
            if (!isfinite(x[i]) || !isfinite(y[i])) return -1;
        }

        int32_t s_i = 0;
        for (; s_i + 4 <= n_seg; s_i += 4) {
            __m256d v0 = _mm256_loadu_pd(x + s_i);
            __m256d v1 = _mm256_loadu_pd(x + s_i + 1);
            if (_mm256_movemask_pd(_mm256_cmp_pd(v1, v0, _CMP_GT_OQ)) != 0xF) return -1;
        }
        for (; s_i < n_seg; ++s_i) {
            if (!(x[s_i + 1] > x[s_i])) return -1;
        }

        __m256i qbad_v = _mm256_setzero_si256();
        int32_t q = 0;
        for (; q + 8 <= n_query; q += 8) {
            __m256i iq0 = _mm256_castpd_si256(_mm256_loadu_pd(xq + q));
            __m256i iq1 = _mm256_castpd_si256(_mm256_loadu_pd(xq + q + 4));
            qbad_v = _mm256_or_si256(qbad_v, _mm256_cmpeq_epi64(_mm256_and_si256(iq0, exp_mask), exp_mask));
            qbad_v = _mm256_or_si256(qbad_v, _mm256_cmpeq_epi64(_mm256_and_si256(iq1, exp_mask), exp_mask));
        }
        if (!_mm256_testz_si256(qbad_v, qbad_v)) return -1;
        for (; q < n_query; ++q) {
            if (!isfinite(xq[q])) return -1;
        }
    }
#else
    for (int32_t i = 0; i < n_knots; ++i) {
        if (!isfinite(x[i]) || !isfinite(y[i])) return -1;
    }
    for (int32_t i = 0; i < n_seg; ++i) {
        if (!(x[i + 1] > x[i])) return -1;
    }
    for (int32_t q = 0; q < n_query; ++q) {
        if (!isfinite(xq[q])) return -1;
    }
#endif

    if (n_query == 0) return 0;

    const double x_lo = x[0];
    const double x_hi = x[n_knots - 1];

    if (n_knots == 2) {
        const double mk = (y[1] - y[0]) / (x[1] - x[0]);
        for (int32_t q = 0; q < n_query; ++q) {
            double tc = xq[q];
            if (tc < x_lo) tc = x_lo;
            else if (tc > x_hi) tc = x_hi;
            double midi = (tc - x_lo) * mk + y[0];
            out_midi[q] = midi;
            out_f0_hz[q] = eval_f0_scalar_fast(midi);
        }
        return 0;
    }

    const size_t stride = ((size_t)n_knots + 15u) & ~(size_t)7u;
    const size_t total_doubles = 5u * stride;
    double stack_ws[5 * ((STACK_KNOT_LIMIT + 15) & ~7)];
    double* heap_ws = NULL;
    double* ws = stack_ws;
    if (n_knots > STACK_KNOT_LIMIT) {
        heap_ws = (double*)malloc(total_doubles * sizeof(double));
        if (heap_ws == NULL) return -1;
        ws = heap_ws;
    }

    double* m_arr  = ws;
    double* dm_arr = ws + stride;
    double* t_arr  = ws + 2u * stride;
    double* c0_arr = ws + 3u * stride;
    double* c1_arr = ws + 4u * stride;

    for (int32_t i = 0; i < n_seg; ++i) {
        m_arr[i + 2] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
    }
    m_arr[1] = 2.0 * m_arr[2] - m_arr[3];
    m_arr[0] = 2.0 * m_arr[1] - m_arr[2];
    m_arr[n_knots + 1] = 2.0 * m_arr[n_knots] - m_arr[n_knots - 1];
    m_arr[n_knots + 2] = 2.0 * m_arr[n_knots + 1] - m_arr[n_knots];

    const int32_t n_dm = n_knots + 2;
    for (int32_t j = 0; j < n_dm; ++j) {
        dm_arr[j] = fabs(m_arr[j + 1] - m_arr[j]);
    }

    double mmax = -1.0;
    for (int32_t i = 0; i < n_knots; ++i) {
        double f12 = dm_arr[i + 2] + dm_arr[i];
        if (f12 > mmax) mmax = f12;
    }
    const double cutoff = 1.0e-9 * mmax;

    for (int32_t i = 0; i < n_knots; ++i) {
        double dm0 = dm_arr[i];
        double f12 = dm_arr[i + 2] + dm0;
        if (f12 > cutoff) {
            t_arr[i] = m_arr[i + 1] + (dm0 / f12) * (m_arr[i + 2] - m_arr[i + 1]);
        } else {
            t_arr[i] = 0.5 * (m_arr[i + 3] + m_arr[i]);
        }
    }

    for (int32_t i = 0; i < n_seg; ++i) {
        double dx = x[i + 1] - x[i];
        double slope = m_arr[i + 2];
        double t0 = t_arr[i];
        double t1 = t_arr[i + 1];
        double tt = (t0 + t1 - 2.0 * slope) / dx;
        c0_arr[i] = tt / dx;
        c1_arr[i] = (slope - t0) / dx - tt;
    }

    const int32_t last_seg = n_knots - 2;
    int32_t seg = 0;
    int32_t q = 0;

#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
    const __m512d v_xlo = _mm512_set1_pd(x_lo);
    const __m512d v_xhi = _mm512_set1_pd(x_hi);

    for (; q + 16 <= n_query; q += 16) {
        __m512d tc_a = _mm512_min_pd(_mm512_max_pd(_mm512_loadu_pd(xq + q), v_xlo), v_xhi);
        __m512d tc_b = _mm512_min_pd(_mm512_max_pd(_mm512_loadu_pd(xq + q + 8), v_xlo), v_xhi);

        __m512d x0_a, c0_a, c1_a, c2_a, c3_a;
        __m512d x0_b, c0_b, c1_b, c2_b, c3_b;
        lookup_vec8(x, c0_arr, c1_arr, t_arr, y, last_seg, tc_a, &seg, &x0_a, &c0_a, &c1_a, &c2_a, &c3_a);
        lookup_vec8(x, c0_arr, c1_arr, t_arr, y, last_seg, tc_b, &seg, &x0_b, &c0_b, &c1_b, &c2_b, &c3_b);

        __m512d u_a = _mm512_sub_pd(tc_a, x0_a);
        __m512d u_b = _mm512_sub_pd(tc_b, x0_b);
        __m512d m_a = _mm512_fmadd_pd(c0_a, u_a, c1_a);
        __m512d m_b = _mm512_fmadd_pd(c0_b, u_b, c1_b);
        m_a = _mm512_fmadd_pd(m_a, u_a, c2_a);
        m_b = _mm512_fmadd_pd(m_b, u_b, c2_b);
        m_a = _mm512_fmadd_pd(m_a, u_a, c3_a);
        m_b = _mm512_fmadd_pd(m_b, u_b, c3_b);

        _mm512_storeu_pd(out_midi + q, m_a);
        _mm512_storeu_pd(out_midi + q + 8, m_b);

        __m256 f0_a, f0_b;
        eval_f0_vec16(m_a, m_b, &f0_a, &f0_b);
        _mm256_storeu_ps(out_f0_hz + q, f0_a);
        _mm256_storeu_ps(out_f0_hz + q + 8, f0_b);
    }

    for (; q + 8 <= n_query; q += 8) {
        __m512d tc = _mm512_min_pd(_mm512_max_pd(_mm512_loadu_pd(xq + q), v_xlo), v_xhi);
        __m512d x0, vc0, vc1, vc2, vc3;
        lookup_vec8(x, c0_arr, c1_arr, t_arr, y, last_seg, tc, &seg, &x0, &vc0, &vc1, &vc2, &vc3);

        __m512d u = _mm512_sub_pd(tc, x0);
        __m512d vm = _mm512_fmadd_pd(vc0, u, vc1);
        vm = _mm512_fmadd_pd(vm, u, vc2);
        vm = _mm512_fmadd_pd(vm, u, vc3);

        _mm512_storeu_pd(out_midi + q, vm);
        _mm256_storeu_ps(out_f0_hz + q, eval_f0_vec8(vm));
    }

    if (q < n_query) {
        __mmask8 mask = (__mmask8)((1u << (uint32_t)(n_query - q)) - 1u);
        __m512d tc = _mm512_min_pd(_mm512_max_pd(_mm512_mask_loadu_pd(v_xlo, mask, xq + q), v_xlo), v_xhi);
        __m512d x0, vc0, vc1, vc2, vc3;
        lookup_vec8(x, c0_arr, c1_arr, t_arr, y, last_seg, tc, &seg, &x0, &vc0, &vc1, &vc2, &vc3);

        __m512d u = _mm512_sub_pd(tc, x0);
        __m512d vm = _mm512_fmadd_pd(vc0, u, vc1);
        vm = _mm512_fmadd_pd(vm, u, vc2);
        vm = _mm512_fmadd_pd(vm, u, vc3);

        _mm512_mask_storeu_pd(out_midi + q, mask, vm);
        _mm256_mask_storeu_ps(out_f0_hz + q, mask, eval_f0_vec8(vm));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d v_xlo = _mm256_set1_pd(x_lo);
    const __m256d v_xhi = _mm256_set1_pd(x_hi);

    for (; q + 8 <= n_query; q += 8) {
        __m256d tc_a = _mm256_min_pd(_mm256_max_pd(_mm256_loadu_pd(xq + q), v_xlo), v_xhi);
        __m256d tc_b = _mm256_min_pd(_mm256_max_pd(_mm256_loadu_pd(xq + q + 4), v_xlo), v_xhi);

        __m256d x0_a, c0_a, c1_a, c2_a, c3_a;
        __m256d x0_b, c0_b, c1_b, c2_b, c3_b;
        lookup_vec4_avx2(x, c0_arr, c1_arr, t_arr, y, last_seg, tc_a, &seg, &x0_a, &c0_a, &c1_a, &c2_a, &c3_a);
        lookup_vec4_avx2(x, c0_arr, c1_arr, t_arr, y, last_seg, tc_b, &seg, &x0_b, &c0_b, &c1_b, &c2_b, &c3_b);

        __m256d u_a = _mm256_sub_pd(tc_a, x0_a);
        __m256d u_b = _mm256_sub_pd(tc_b, x0_b);
        __m256d m_a = _mm256_fmadd_pd(c0_a, u_a, c1_a);
        __m256d m_b = _mm256_fmadd_pd(c0_b, u_b, c1_b);
        m_a = _mm256_fmadd_pd(m_a, u_a, c2_a);
        m_b = _mm256_fmadd_pd(m_b, u_b, c2_b);
        m_a = _mm256_fmadd_pd(m_a, u_a, c3_a);
        m_b = _mm256_fmadd_pd(m_b, u_b, c3_b);

        _mm256_storeu_pd(out_midi + q, m_a);
        _mm256_storeu_pd(out_midi + q + 4, m_b);

        _mm_storeu_ps(out_f0_hz + q, eval_f0_vec4_avx2(m_a));
        _mm_storeu_ps(out_f0_hz + q + 4, eval_f0_vec4_avx2(m_b));
    }

    for (; q + 4 <= n_query; q += 4) {
        __m256d tc = _mm256_min_pd(_mm256_max_pd(_mm256_loadu_pd(xq + q), v_xlo), v_xhi);
        __m256d x0, vc0, vc1, vc2, vc3;
        lookup_vec4_avx2(x, c0_arr, c1_arr, t_arr, y, last_seg, tc, &seg, &x0, &vc0, &vc1, &vc2, &vc3);

        __m256d u = _mm256_sub_pd(tc, x0);
        __m256d vm = _mm256_fmadd_pd(vc0, u, vc1);
        vm = _mm256_fmadd_pd(vm, u, vc2);
        vm = _mm256_fmadd_pd(vm, u, vc3);

        _mm256_storeu_pd(out_midi + q, vm);
        _mm_storeu_ps(out_f0_hz + q, eval_f0_vec4_avx2(vm));
    }
#endif

    for (; q < n_query; ++q) {
        double tc = xq[q];
        if (tc < x_lo) tc = x_lo;
        else if (tc > x_hi) tc = x_hi;
        seg = find_seg_hint(x, last_seg, tc, seg);
        double u = tc - x[seg];
        double midi = ((c0_arr[seg] * u + c1_arr[seg]) * u + t_arr[seg]) * u + y[seg];
        out_midi[q] = midi;
        out_f0_hz[q] = eval_f0_scalar_fast(midi);
    }

    if (heap_ws != NULL) {
        free(heap_ws);
    }
    return 0;
}
