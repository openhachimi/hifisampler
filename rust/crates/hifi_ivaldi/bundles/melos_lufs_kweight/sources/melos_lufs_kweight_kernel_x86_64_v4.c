#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    double b0_0, b1_0, b2_0, a1_0, a2_0;
    double b0_1, b1_1, b2_1, a1_1, a2_1;
    /* L = 8 lifted state-space tables */
    double h[8];
    double g_row[4][8];
    double o_col[4][8];
    double a8_col[4][4];
    int use_simd;
} KWeightLifted8;

static inline double biquad_step_scalar(
    const KWeightLifted8* kw,
    double x,
    double* z0_0,
    double* z1_0,
    double* z0_1,
    double* z1_1
) {
    double y0 = kw->b0_0 * x + *z0_0;
    *z0_0 = kw->b1_0 * x - kw->a1_0 * y0 + *z1_0;
    *z1_0 = kw->b2_0 * x - kw->a2_0 * y0;

    double y1 = kw->b0_1 * y0 + *z0_1;
    *z0_1 = kw->b1_1 * y0 - kw->a1_1 * y1 + *z1_1;
    *z1_1 = kw->b2_1 * y0 - kw->a2_1 * y1;
    return y1;
}

static void init_kweight_lifted8(KWeightLifted8* kw, const double* sos) {
    double inv0 = (sos[3] == 1.0) ? 1.0 : (1.0 / sos[3]);
    kw->b0_0 = sos[0] * inv0;
    kw->b1_0 = sos[1] * inv0;
    kw->b2_0 = sos[2] * inv0;
    kw->a1_0 = sos[4] * inv0;
    kw->a2_0 = sos[5] * inv0;

    double inv1 = (sos[9] == 1.0) ? 1.0 : (1.0 / sos[9]);
    kw->b0_1 = sos[6] * inv1;
    kw->b1_1 = sos[7] * inv1;
    kw->b2_1 = sos[8] * inv1;
    kw->a1_1 = sos[10] * inv1;
    kw->a2_1 = sos[11] * inv1;

    int ok = 1;
    const double max_coeff = 1e6;

    /* 1) Impulse response h[0..7] and input-to-state matrix G[4][8] */
    {
        double z0 = 0.0, z1 = 0.0, z2 = 0.0, z3 = 0.0;
        for (int k = 0; k < 8; ++k) {
            double x = (k == 0) ? 1.0 : 0.0;
            double y = biquad_step_scalar(kw, x, &z0, &z1, &z2, &z3);
            kw->h[k] = y;
            int j = 7 - k;
            kw->g_row[0][j] = z0;
            kw->g_row[1][j] = z1;
            kw->g_row[2][j] = z2;
            kw->g_row[3][j] = z3;
            if (!isfinite(y) || fabs(y) > max_coeff ||
                !isfinite(z0) || fabs(z0) > max_coeff ||
                !isfinite(z1) || fabs(z1) > max_coeff ||
                !isfinite(z2) || fabs(z2) > max_coeff ||
                !isfinite(z3) || fabs(z3) > max_coeff) {
                ok = 0;
            }
        }
    }

    /* 2) Observability columns O_col[4][8] and transition A^8 columns A8_col[4][4] */
    for (int c = 0; c < 4; ++c) {
        double z0 = (c == 0) ? 1.0 : 0.0;
        double z1 = (c == 1) ? 1.0 : 0.0;
        double z2 = (c == 2) ? 1.0 : 0.0;
        double z3 = (c == 3) ? 1.0 : 0.0;
        for (int k = 0; k < 8; ++k) {
            double y = biquad_step_scalar(kw, 0.0, &z0, &z1, &z2, &z3);
            kw->o_col[c][k] = y;
            if (!isfinite(y) || fabs(y) > max_coeff) {
                ok = 0;
            }
        }
        kw->a8_col[c][0] = z0;
        kw->a8_col[c][1] = z1;
        kw->a8_col[c][2] = z2;
        kw->a8_col[c][3] = z3;
        if (!isfinite(z0) || fabs(z0) > max_coeff ||
            !isfinite(z1) || fabs(z1) > max_coeff ||
            !isfinite(z2) || fabs(z2) > max_coeff ||
            !isfinite(z3) || fabs(z3) > max_coeff) {
            ok = 0;
        }
    }

    kw->use_simd = ok;
}

/* Filter audio[start..end-1] and return sum of y^2, updating state[0..3]. */
static double filter_sum_sq_range(
    const KWeightLifted8* kw,
    const float* audio,
    int32_t start,
    int32_t end,
    double state[4]
) {
    int32_t i = start;
    double total_sq = 0.0;

#if defined(__AVX512F__)
    if (kw->use_simd && (end - start) >= 8) {
        const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
        const __m256i inf_bits = _mm256_set1_epi32(0x7F800000);
        const __m512i vzero_i = _mm512_setzero_si512();

        const __m512d vh0 = _mm512_set1_pd(kw->h[0]);
        const __m512d vh1 = _mm512_set1_pd(kw->h[1]);
        const __m512d vh2 = _mm512_set1_pd(kw->h[2]);
        const __m512d vh3 = _mm512_set1_pd(kw->h[3]);
        const __m512d vh4 = _mm512_set1_pd(kw->h[4]);
        const __m512d vh5 = _mm512_set1_pd(kw->h[5]);
        const __m512d vh6 = _mm512_set1_pd(kw->h[6]);
        const __m512d vh7 = _mm512_set1_pd(kw->h[7]);

        const __m512d g0 = _mm512_loadu_pd(kw->g_row[0]);
        const __m512d g1 = _mm512_loadu_pd(kw->g_row[1]);
        const __m512d g2 = _mm512_loadu_pd(kw->g_row[2]);
        const __m512d g3 = _mm512_loadu_pd(kw->g_row[3]);

        const __m512d o0 = _mm512_loadu_pd(kw->o_col[0]);
        const __m512d o1 = _mm512_loadu_pd(kw->o_col[1]);
        const __m512d o2 = _mm512_loadu_pd(kw->o_col[2]);
        const __m512d o3 = _mm512_loadu_pd(kw->o_col[3]);

        const __m256d a0 = _mm256_loadu_pd(kw->a8_col[0]);
        const __m256d a1 = _mm256_loadu_pd(kw->a8_col[1]);
        const __m256d a2 = _mm256_loadu_pd(kw->a8_col[2]);
        const __m256d a3 = _mm256_loadu_pd(kw->a8_col[3]);

        __m256d s = _mm256_loadu_pd(state);
        __m512d vsum_sq = _mm512_setzero_pd();

        for (; i + 8 <= end; i += 8) {
            __m256 xf = _mm256_loadu_ps(audio + i);
            __m256i xi = _mm256_and_si256(_mm256_castps_si256(xf), abs_mask);
            __mmask8 fin_mask = _mm256_cmplt_epi32_mask(xi, inf_bits);
            __m512d x = _mm512_maskz_cvtps_pd(fin_mask, xf);

            __m512i x_i = _mm512_castpd_si512(x);
            __m512d x1 = _mm512_castsi512_pd(_mm512_alignr_epi64(x_i, vzero_i, 7));
            __m512d x2 = _mm512_castsi512_pd(_mm512_alignr_epi64(x_i, vzero_i, 6));
            __m512d x3 = _mm512_castsi512_pd(_mm512_alignr_epi64(x_i, vzero_i, 5));
            __m512d x4 = _mm512_castsi512_pd(_mm512_alignr_epi64(x_i, vzero_i, 4));
            __m512d x5 = _mm512_castsi512_pd(_mm512_alignr_epi64(x_i, vzero_i, 3));
            __m512d x6 = _mm512_castsi512_pd(_mm512_alignr_epi64(x_i, vzero_i, 2));
            __m512d x7 = _mm512_castsi512_pd(_mm512_alignr_epi64(x_i, vzero_i, 1));

            __m512d yf0 = _mm512_mul_pd(vh0, x);
            __m512d yf1 = _mm512_mul_pd(vh1, x1);
            yf0 = _mm512_fmadd_pd(vh2, x2, yf0);
            yf1 = _mm512_fmadd_pd(vh3, x3, yf1);
            yf0 = _mm512_fmadd_pd(vh4, x4, yf0);
            yf1 = _mm512_fmadd_pd(vh5, x5, yf1);
            yf0 = _mm512_fmadd_pd(vh6, x6, yf0);
            yf1 = _mm512_fmadd_pd(vh7, x7, yf1);

            __m512d p0 = _mm512_mul_pd(g0, x);
            __m512d p1 = _mm512_mul_pd(g1, x);
            __m512d p2 = _mm512_mul_pd(g2, x);
            __m512d p3 = _mm512_mul_pd(g3, x);

            __m256d q0 = _mm256_add_pd(_mm512_castpd512_pd256(p0), _mm512_extractf64x4_pd(p0, 1));
            __m256d q1 = _mm256_add_pd(_mm512_castpd512_pd256(p1), _mm512_extractf64x4_pd(p1, 1));
            __m256d q2 = _mm256_add_pd(_mm512_castpd512_pd256(p2), _mm512_extractf64x4_pd(p2, 1));
            __m256d q3 = _mm256_add_pd(_mm512_castpd512_pd256(p3), _mm512_extractf64x4_pd(p3, 1));

            __m256d t0 = _mm256_hadd_pd(q0, q1);
            __m256d t1 = _mm256_hadd_pd(q2, q3);
            __m256d u = _mm256_add_pd(
                _mm256_permute2f128_pd(t0, t1, 0x20),
                _mm256_permute2f128_pd(t0, t1, 0x31)
            );

            __m512d s_dup = _mm512_insertf64x4(_mm512_castpd256_pd512(s), s, 1);
            __m512d s0_8 = _mm512_permutex_pd(s_dup, 0x00);
            __m512d s1_8 = _mm512_permutex_pd(s_dup, 0x55);
            __m512d s2_8 = _mm512_permutex_pd(s_dup, 0xAA);
            __m512d s3_8 = _mm512_permutex_pd(s_dup, 0xFF);

            __m256d ns0 = _mm256_fmadd_pd(a0, _mm512_castpd512_pd256(s0_8), u);
            __m256d ns1 = _mm256_mul_pd(a1, _mm512_castpd512_pd256(s1_8));
            ns0 = _mm256_fmadd_pd(a2, _mm512_castpd512_pd256(s2_8), ns0);
            ns1 = _mm256_fmadd_pd(a3, _mm512_castpd512_pd256(s3_8), ns1);
            s = _mm256_add_pd(ns0, ns1);

            yf0 = _mm512_fmadd_pd(o0, s0_8, yf0);
            yf1 = _mm512_fmadd_pd(o1, s1_8, yf1);
            yf0 = _mm512_fmadd_pd(o2, s2_8, yf0);
            yf1 = _mm512_fmadd_pd(o3, s3_8, yf1);
            __m512d y = _mm512_add_pd(yf0, yf1);

            vsum_sq = _mm512_fmadd_pd(y, y, vsum_sq);
        }

        _mm256_storeu_pd(state, s);
        total_sq = _mm512_reduce_add_pd(vsum_sq);
    }
#elif defined(__AVX2__) && defined(__FMA__)
    if (kw->use_simd && (end - start) >= 8) {
        const __m128i abs_mask = _mm_set1_epi32(0x7FFFFFFF);
        const __m128i inf_bits = _mm_set1_epi32(0x7F800000);

        const __m256d vh0 = _mm256_set1_pd(kw->h[0]);
        const __m256d vh1 = _mm256_set1_pd(kw->h[1]);
        const __m256d vh2 = _mm256_set1_pd(kw->h[2]);
        const __m256d vh3 = _mm256_set1_pd(kw->h[3]);
        const __m256d vh4 = _mm256_set1_pd(kw->h[4]);
        const __m256d vh5 = _mm256_set1_pd(kw->h[5]);
        const __m256d vh6 = _mm256_set1_pd(kw->h[6]);
        const __m256d vh7 = _mm256_set1_pd(kw->h[7]);

        const __m256d g0_lo = _mm256_loadu_pd(kw->g_row[0]);
        const __m256d g0_hi = _mm256_loadu_pd(kw->g_row[0] + 4);
        const __m256d g1_lo = _mm256_loadu_pd(kw->g_row[1]);
        const __m256d g1_hi = _mm256_loadu_pd(kw->g_row[1] + 4);
        const __m256d g2_lo = _mm256_loadu_pd(kw->g_row[2]);
        const __m256d g2_hi = _mm256_loadu_pd(kw->g_row[2] + 4);
        const __m256d g3_lo = _mm256_loadu_pd(kw->g_row[3]);
        const __m256d g3_hi = _mm256_loadu_pd(kw->g_row[3] + 4);

        const __m256d o0_lo = _mm256_loadu_pd(kw->o_col[0]);
        const __m256d o0_hi = _mm256_loadu_pd(kw->o_col[0] + 4);
        const __m256d o1_lo = _mm256_loadu_pd(kw->o_col[1]);
        const __m256d o1_hi = _mm256_loadu_pd(kw->o_col[1] + 4);
        const __m256d o2_lo = _mm256_loadu_pd(kw->o_col[2]);
        const __m256d o2_hi = _mm256_loadu_pd(kw->o_col[2] + 4);
        const __m256d o3_lo = _mm256_loadu_pd(kw->o_col[3]);
        const __m256d o3_hi = _mm256_loadu_pd(kw->o_col[3] + 4);

        const __m256d a0 = _mm256_loadu_pd(kw->a8_col[0]);
        const __m256d a1 = _mm256_loadu_pd(kw->a8_col[1]);
        const __m256d a2 = _mm256_loadu_pd(kw->a8_col[2]);
        const __m256d a3 = _mm256_loadu_pd(kw->a8_col[3]);

        __attribute__((aligned(32))) double xw[16] = {0.0};
        __m256d s = _mm256_loadu_pd(state);
        __m256d vsum_lo = _mm256_setzero_pd();
        __m256d vsum_hi = _mm256_setzero_pd();

        for (; i + 8 <= end; i += 8) {
            __m128 xf_lo = _mm_loadu_ps(audio + i);
            __m128 xf_hi = _mm_loadu_ps(audio + i + 4);
            __m128i m_lo = _mm_cmplt_epi32(_mm_and_si128(_mm_castps_si128(xf_lo), abs_mask), inf_bits);
            __m128i m_hi = _mm_cmplt_epi32(_mm_and_si128(_mm_castps_si128(xf_hi), abs_mask), inf_bits);
            __m256d x_lo = _mm256_cvtps_pd(_mm_and_ps(xf_lo, _mm_castsi128_ps(m_lo)));
            __m256d x_hi = _mm256_cvtps_pd(_mm_and_ps(xf_hi, _mm_castsi128_ps(m_hi)));

            _mm256_store_pd(xw + 8, x_lo);
            _mm256_store_pd(xw + 12, x_hi);

            __m256d yf0_lo = _mm256_mul_pd(vh0, x_lo);
            __m256d yf1_lo = _mm256_mul_pd(vh1, _mm256_loadu_pd(xw + 7));
            yf0_lo = _mm256_fmadd_pd(vh2, _mm256_loadu_pd(xw + 6), yf0_lo);
            yf1_lo = _mm256_fmadd_pd(vh3, _mm256_loadu_pd(xw + 5), yf1_lo);

            __m256d yf0_hi = _mm256_mul_pd(vh0, x_hi);
            __m256d yf1_hi = _mm256_mul_pd(vh1, _mm256_loadu_pd(xw + 11));
            yf0_hi = _mm256_fmadd_pd(vh2, _mm256_loadu_pd(xw + 10), yf0_hi);
            yf1_hi = _mm256_fmadd_pd(vh3, _mm256_loadu_pd(xw + 9), yf1_hi);
            yf0_hi = _mm256_fmadd_pd(vh4, x_lo, yf0_hi);
            yf1_hi = _mm256_fmadd_pd(vh5, _mm256_loadu_pd(xw + 7), yf1_hi);
            yf0_hi = _mm256_fmadd_pd(vh6, _mm256_loadu_pd(xw + 6), yf0_hi);
            yf1_hi = _mm256_fmadd_pd(vh7, _mm256_loadu_pd(xw + 5), yf1_hi);

            __m256d q0 = _mm256_fmadd_pd(g0_hi, x_hi, _mm256_mul_pd(g0_lo, x_lo));
            __m256d q1 = _mm256_fmadd_pd(g1_hi, x_hi, _mm256_mul_pd(g1_lo, x_lo));
            __m256d q2 = _mm256_fmadd_pd(g2_hi, x_hi, _mm256_mul_pd(g2_lo, x_lo));
            __m256d q3 = _mm256_fmadd_pd(g3_hi, x_hi, _mm256_mul_pd(g3_lo, x_lo));

            __m256d t0 = _mm256_hadd_pd(q0, q1);
            __m256d t1 = _mm256_hadd_pd(q2, q3);
            __m256d u = _mm256_add_pd(
                _mm256_permute2f128_pd(t0, t1, 0x20),
                _mm256_permute2f128_pd(t0, t1, 0x31)
            );

            __m256d s0_4 = _mm256_permute4x64_pd(s, 0x00);
            __m256d s1_4 = _mm256_permute4x64_pd(s, 0x55);
            __m256d s2_4 = _mm256_permute4x64_pd(s, 0xAA);
            __m256d s3_4 = _mm256_permute4x64_pd(s, 0xFF);

            __m256d ns0 = _mm256_fmadd_pd(a0, s0_4, u);
            __m256d ns1 = _mm256_mul_pd(a1, s1_4);
            ns0 = _mm256_fmadd_pd(a2, s2_4, ns0);
            ns1 = _mm256_fmadd_pd(a3, s3_4, ns1);
            s = _mm256_add_pd(ns0, ns1);

            yf0_lo = _mm256_fmadd_pd(o0_lo, s0_4, yf0_lo);
            yf1_lo = _mm256_fmadd_pd(o1_lo, s1_4, yf1_lo);
            yf0_lo = _mm256_fmadd_pd(o2_lo, s2_4, yf0_lo);
            yf1_lo = _mm256_fmadd_pd(o3_lo, s3_4, yf1_lo);
            __m256d y_lo = _mm256_add_pd(yf0_lo, yf1_lo);

            yf0_hi = _mm256_fmadd_pd(o0_hi, s0_4, yf0_hi);
            yf1_hi = _mm256_fmadd_pd(o1_hi, s1_4, yf1_hi);
            yf0_hi = _mm256_fmadd_pd(o2_hi, s2_4, yf0_hi);
            yf1_hi = _mm256_fmadd_pd(o3_hi, s3_4, yf1_hi);
            __m256d y_hi = _mm256_add_pd(yf0_hi, yf1_hi);

            vsum_lo = _mm256_fmadd_pd(y_lo, y_lo, vsum_lo);
            vsum_hi = _mm256_fmadd_pd(y_hi, y_hi, vsum_hi);
        }

        _mm256_storeu_pd(state, s);
        __m256d vtot = _mm256_add_pd(vsum_lo, vsum_hi);
        __m128d s128 = _mm_add_pd(_mm256_castpd256_pd128(vtot), _mm256_extractf128_pd(vtot, 1));
        s128 = _mm_add_sd(s128, _mm_unpackhi_pd(s128, s128));
        total_sq = _mm_cvtsd_f64(s128);
    }
#endif

    double z0 = state[0], z1 = state[1], z2 = state[2], z3 = state[3];
    for (; i < end; ++i) {
        double raw = (double)audio[i];
        double x = isfinite(raw) ? raw : 0.0;
        double y1 = biquad_step_scalar(kw, x, &z0, &z1, &z2, &z3);
        total_sq += y1 * y1;
    }
    state[0] = z0;
    state[1] = z1;
    state[2] = z2;
    state[3] = z3;
    return total_sq;
}

/* Filter audio[start..end-1] and write y^2 into out_sq[0..end-start-1]. */
static void filter_sq_buffer(
    const KWeightLifted8* kw,
    const float* audio,
    int32_t start,
    int32_t end,
    double state[4],
    double* out_sq
) {
    int32_t i = start;
    int32_t k = 0;

#if defined(__AVX512F__)
    if (kw->use_simd && (end - start) >= 8) {
        const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
        const __m256i inf_bits = _mm256_set1_epi32(0x7F800000);
        const __m512i vzero_i = _mm512_setzero_si512();

        const __m512d vh0 = _mm512_set1_pd(kw->h[0]);
        const __m512d vh1 = _mm512_set1_pd(kw->h[1]);
        const __m512d vh2 = _mm512_set1_pd(kw->h[2]);
        const __m512d vh3 = _mm512_set1_pd(kw->h[3]);
        const __m512d vh4 = _mm512_set1_pd(kw->h[4]);
        const __m512d vh5 = _mm512_set1_pd(kw->h[5]);
        const __m512d vh6 = _mm512_set1_pd(kw->h[6]);
        const __m512d vh7 = _mm512_set1_pd(kw->h[7]);

        const __m512d g0 = _mm512_loadu_pd(kw->g_row[0]);
        const __m512d g1 = _mm512_loadu_pd(kw->g_row[1]);
        const __m512d g2 = _mm512_loadu_pd(kw->g_row[2]);
        const __m512d g3 = _mm512_loadu_pd(kw->g_row[3]);

        const __m512d o0 = _mm512_loadu_pd(kw->o_col[0]);
        const __m512d o1 = _mm512_loadu_pd(kw->o_col[1]);
        const __m512d o2 = _mm512_loadu_pd(kw->o_col[2]);
        const __m512d o3 = _mm512_loadu_pd(kw->o_col[3]);

        const __m256d a0 = _mm256_loadu_pd(kw->a8_col[0]);
        const __m256d a1 = _mm256_loadu_pd(kw->a8_col[1]);
        const __m256d a2 = _mm256_loadu_pd(kw->a8_col[2]);
        const __m256d a3 = _mm256_loadu_pd(kw->a8_col[3]);

        __m256d s = _mm256_loadu_pd(state);

        for (; i + 8 <= end; i += 8, k += 8) {
            __m256 xf = _mm256_loadu_ps(audio + i);
            __m256i xi = _mm256_and_si256(_mm256_castps_si256(xf), abs_mask);
            __mmask8 fin_mask = _mm256_cmplt_epi32_mask(xi, inf_bits);
            __m512d x = _mm512_maskz_cvtps_pd(fin_mask, xf);

            __m512i x_i = _mm512_castpd_si512(x);
            __m512d x1 = _mm512_castsi512_pd(_mm512_alignr_epi64(x_i, vzero_i, 7));
            __m512d x2 = _mm512_castsi512_pd(_mm512_alignr_epi64(x_i, vzero_i, 6));
            __m512d x3 = _mm512_castsi512_pd(_mm512_alignr_epi64(x_i, vzero_i, 5));
            __m512d x4 = _mm512_castsi512_pd(_mm512_alignr_epi64(x_i, vzero_i, 4));
            __m512d x5 = _mm512_castsi512_pd(_mm512_alignr_epi64(x_i, vzero_i, 3));
            __m512d x6 = _mm512_castsi512_pd(_mm512_alignr_epi64(x_i, vzero_i, 2));
            __m512d x7 = _mm512_castsi512_pd(_mm512_alignr_epi64(x_i, vzero_i, 1));

            __m512d yf0 = _mm512_mul_pd(vh0, x);
            __m512d yf1 = _mm512_mul_pd(vh1, x1);
            yf0 = _mm512_fmadd_pd(vh2, x2, yf0);
            yf1 = _mm512_fmadd_pd(vh3, x3, yf1);
            yf0 = _mm512_fmadd_pd(vh4, x4, yf0);
            yf1 = _mm512_fmadd_pd(vh5, x5, yf1);
            yf0 = _mm512_fmadd_pd(vh6, x6, yf0);
            yf1 = _mm512_fmadd_pd(vh7, x7, yf1);

            __m512d p0 = _mm512_mul_pd(g0, x);
            __m512d p1 = _mm512_mul_pd(g1, x);
            __m512d p2 = _mm512_mul_pd(g2, x);
            __m512d p3 = _mm512_mul_pd(g3, x);

            __m256d q0 = _mm256_add_pd(_mm512_castpd512_pd256(p0), _mm512_extractf64x4_pd(p0, 1));
            __m256d q1 = _mm256_add_pd(_mm512_castpd512_pd256(p1), _mm512_extractf64x4_pd(p1, 1));
            __m256d q2 = _mm256_add_pd(_mm512_castpd512_pd256(p2), _mm512_extractf64x4_pd(p2, 1));
            __m256d q3 = _mm256_add_pd(_mm512_castpd512_pd256(p3), _mm512_extractf64x4_pd(p3, 1));

            __m256d t0 = _mm256_hadd_pd(q0, q1);
            __m256d t1 = _mm256_hadd_pd(q2, q3);
            __m256d u = _mm256_add_pd(
                _mm256_permute2f128_pd(t0, t1, 0x20),
                _mm256_permute2f128_pd(t0, t1, 0x31)
            );

            __m512d s_dup = _mm512_insertf64x4(_mm512_castpd256_pd512(s), s, 1);
            __m512d s0_8 = _mm512_permutex_pd(s_dup, 0x00);
            __m512d s1_8 = _mm512_permutex_pd(s_dup, 0x55);
            __m512d s2_8 = _mm512_permutex_pd(s_dup, 0xAA);
            __m512d s3_8 = _mm512_permutex_pd(s_dup, 0xFF);

            __m256d ns0 = _mm256_fmadd_pd(a0, _mm512_castpd512_pd256(s0_8), u);
            __m256d ns1 = _mm256_mul_pd(a1, _mm512_castpd512_pd256(s1_8));
            ns0 = _mm256_fmadd_pd(a2, _mm512_castpd512_pd256(s2_8), ns0);
            ns1 = _mm256_fmadd_pd(a3, _mm512_castpd512_pd256(s3_8), ns1);
            s = _mm256_add_pd(ns0, ns1);

            yf0 = _mm512_fmadd_pd(o0, s0_8, yf0);
            yf1 = _mm512_fmadd_pd(o1, s1_8, yf1);
            yf0 = _mm512_fmadd_pd(o2, s2_8, yf0);
            yf1 = _mm512_fmadd_pd(o3, s3_8, yf1);
            __m512d y = _mm512_add_pd(yf0, yf1);

            _mm512_storeu_pd(out_sq + k, _mm512_mul_pd(y, y));
        }

        _mm256_storeu_pd(state, s);
    }
#elif defined(__AVX2__) && defined(__FMA__)
    if (kw->use_simd && (end - start) >= 8) {
        const __m128i abs_mask = _mm_set1_epi32(0x7FFFFFFF);
        const __m128i inf_bits = _mm_set1_epi32(0x7F800000);

        const __m256d vh0 = _mm256_set1_pd(kw->h[0]);
        const __m256d vh1 = _mm256_set1_pd(kw->h[1]);
        const __m256d vh2 = _mm256_set1_pd(kw->h[2]);
        const __m256d vh3 = _mm256_set1_pd(kw->h[3]);
        const __m256d vh4 = _mm256_set1_pd(kw->h[4]);
        const __m256d vh5 = _mm256_set1_pd(kw->h[5]);
        const __m256d vh6 = _mm256_set1_pd(kw->h[6]);
        const __m256d vh7 = _mm256_set1_pd(kw->h[7]);

        const __m256d g0_lo = _mm256_loadu_pd(kw->g_row[0]);
        const __m256d g0_hi = _mm256_loadu_pd(kw->g_row[0] + 4);
        const __m256d g1_lo = _mm256_loadu_pd(kw->g_row[1]);
        const __m256d g1_hi = _mm256_loadu_pd(kw->g_row[1] + 4);
        const __m256d g2_lo = _mm256_loadu_pd(kw->g_row[2]);
        const __m256d g2_hi = _mm256_loadu_pd(kw->g_row[2] + 4);
        const __m256d g3_lo = _mm256_loadu_pd(kw->g_row[3]);
        const __m256d g3_hi = _mm256_loadu_pd(kw->g_row[3] + 4);

        const __m256d o0_lo = _mm256_loadu_pd(kw->o_col[0]);
        const __m256d o0_hi = _mm256_loadu_pd(kw->o_col[0] + 4);
        const __m256d o1_lo = _mm256_loadu_pd(kw->o_col[1]);
        const __m256d o1_hi = _mm256_loadu_pd(kw->o_col[1] + 4);
        const __m256d o2_lo = _mm256_loadu_pd(kw->o_col[2]);
        const __m256d o2_hi = _mm256_loadu_pd(kw->o_col[2] + 4);
        const __m256d o3_lo = _mm256_loadu_pd(kw->o_col[3]);
        const __m256d o3_hi = _mm256_loadu_pd(kw->o_col[3] + 4);

        const __m256d a0 = _mm256_loadu_pd(kw->a8_col[0]);
        const __m256d a1 = _mm256_loadu_pd(kw->a8_col[1]);
        const __m256d a2 = _mm256_loadu_pd(kw->a8_col[2]);
        const __m256d a3 = _mm256_loadu_pd(kw->a8_col[3]);

        __attribute__((aligned(32))) double xw[16] = {0.0};
        __m256d s = _mm256_loadu_pd(state);

        for (; i + 8 <= end; i += 8, k += 8) {
            __m128 xf_lo = _mm_loadu_ps(audio + i);
            __m128 xf_hi = _mm_loadu_ps(audio + i + 4);
            __m128i m_lo = _mm_cmplt_epi32(_mm_and_si128(_mm_castps_si128(xf_lo), abs_mask), inf_bits);
            __m128i m_hi = _mm_cmplt_epi32(_mm_and_si128(_mm_castps_si128(xf_hi), abs_mask), inf_bits);
            __m256d x_lo = _mm256_cvtps_pd(_mm_and_ps(xf_lo, _mm_castsi128_ps(m_lo)));
            __m256d x_hi = _mm256_cvtps_pd(_mm_and_ps(xf_hi, _mm_castsi128_ps(m_hi)));

            _mm256_store_pd(xw + 8, x_lo);
            _mm256_store_pd(xw + 12, x_hi);

            __m256d yf0_lo = _mm256_mul_pd(vh0, x_lo);
            __m256d yf1_lo = _mm256_mul_pd(vh1, _mm256_loadu_pd(xw + 7));
            yf0_lo = _mm256_fmadd_pd(vh2, _mm256_loadu_pd(xw + 6), yf0_lo);
            yf1_lo = _mm256_fmadd_pd(vh3, _mm256_loadu_pd(xw + 5), yf1_lo);

            __m256d yf0_hi = _mm256_mul_pd(vh0, x_hi);
            __m256d yf1_hi = _mm256_mul_pd(vh1, _mm256_loadu_pd(xw + 11));
            yf0_hi = _mm256_fmadd_pd(vh2, _mm256_loadu_pd(xw + 10), yf0_hi);
            yf1_hi = _mm256_fmadd_pd(vh3, _mm256_loadu_pd(xw + 9), yf1_hi);
            yf0_hi = _mm256_fmadd_pd(vh4, x_lo, yf0_hi);
            yf1_hi = _mm256_fmadd_pd(vh5, _mm256_loadu_pd(xw + 7), yf1_hi);
            yf0_hi = _mm256_fmadd_pd(vh6, _mm256_loadu_pd(xw + 6), yf0_hi);
            yf1_hi = _mm256_fmadd_pd(vh7, _mm256_loadu_pd(xw + 5), yf1_hi);

            __m256d q0 = _mm256_fmadd_pd(g0_hi, x_hi, _mm256_mul_pd(g0_lo, x_lo));
            __m256d q1 = _mm256_fmadd_pd(g1_hi, x_hi, _mm256_mul_pd(g1_lo, x_lo));
            __m256d q2 = _mm256_fmadd_pd(g2_hi, x_hi, _mm256_mul_pd(g2_lo, x_lo));
            __m256d q3 = _mm256_fmadd_pd(g3_hi, x_hi, _mm256_mul_pd(g3_lo, x_lo));

            __m256d t0 = _mm256_hadd_pd(q0, q1);
            __m256d t1 = _mm256_hadd_pd(q2, q3);
            __m256d u = _mm256_add_pd(
                _mm256_permute2f128_pd(t0, t1, 0x20),
                _mm256_permute2f128_pd(t0, t1, 0x31)
            );

            __m256d s0_4 = _mm256_permute4x64_pd(s, 0x00);
            __m256d s1_4 = _mm256_permute4x64_pd(s, 0x55);
            __m256d s2_4 = _mm256_permute4x64_pd(s, 0xAA);
            __m256d s3_4 = _mm256_permute4x64_pd(s, 0xFF);

            __m256d ns0 = _mm256_fmadd_pd(a0, s0_4, u);
            __m256d ns1 = _mm256_mul_pd(a1, s1_4);
            ns0 = _mm256_fmadd_pd(a2, s2_4, ns0);
            ns1 = _mm256_fmadd_pd(a3, s3_4, ns1);
            s = _mm256_add_pd(ns0, ns1);

            yf0_lo = _mm256_fmadd_pd(o0_lo, s0_4, yf0_lo);
            yf1_lo = _mm256_fmadd_pd(o1_lo, s1_4, yf1_lo);
            yf0_lo = _mm256_fmadd_pd(o2_lo, s2_4, yf0_lo);
            yf1_lo = _mm256_fmadd_pd(o3_lo, s3_4, yf1_lo);
            __m256d y_lo = _mm256_add_pd(yf0_lo, yf1_lo);

            yf0_hi = _mm256_fmadd_pd(o0_hi, s0_4, yf0_hi);
            yf1_hi = _mm256_fmadd_pd(o1_hi, s1_4, yf1_hi);
            yf0_hi = _mm256_fmadd_pd(o2_hi, s2_4, yf0_hi);
            yf1_hi = _mm256_fmadd_pd(o3_hi, s3_4, yf1_hi);
            __m256d y_hi = _mm256_add_pd(yf0_hi, yf1_hi);

            _mm256_storeu_pd(out_sq + k, _mm256_mul_pd(y_lo, y_lo));
            _mm256_storeu_pd(out_sq + k + 4, _mm256_mul_pd(y_hi, y_hi));
        }

        _mm256_storeu_pd(state, s);
    }
#endif

    double z0 = state[0], z1 = state[1], z2 = state[2], z3 = state[3];
    for (; i < end; ++i, ++k) {
        double raw = (double)audio[i];
        double x = isfinite(raw) ? raw : 0.0;
        double y1 = biquad_step_scalar(kw, x, &z0, &z1, &z2, &z3);
        out_sq[k] = y1 * y1;
    }
    state[0] = z0;
    state[1] = z1;
    state[2] = z2;
    state[3] = z3;
}

int32_t melos_lufs_kweight_kernel(
    const float* audio,
    int32_t n,
    const double* sos,
    int32_t block_samples,
    int32_t hop_samples,
    double* out_lufs,
    int32_t* out_gated_blocks
) {
    if (n < 0 || n > 4000000) return -1;
    if (block_samples < 4 || block_samples > 200000) return -1;
    if (hop_samples < 1 || hop_samples > 200000) return -1;
    if (out_lufs == NULL || out_gated_blocks == NULL || sos == NULL) return -1;
    if (n > 0 && audio == NULL) return -1;

    for (int k = 0; k < 12; ++k) {
        if (!isfinite(sos[k])) return -1;
    }
    if (sos[3] == 0.0 || sos[9] == 0.0) return -1;

    if (n == 0) {
        *out_lufs = -120.0;
        *out_gated_blocks = 0;
        return 0;
    }

    KWeightLifted8 kw;
    init_kweight_lifted8(&kw, sos);

    double state[4] = {0.0, 0.0, 0.0, 0.0};

    if (n < block_samples) {
        double total_sq = filter_sum_sq_range(&kw, audio, 0, n, state);
        double mean_sq = total_sq / (double)n;
        if (mean_sq < 1e-20) {
            *out_lufs = -120.0;
            *out_gated_blocks = 0;
        } else {
            *out_lufs = -0.691 + 10.0 * log10(mean_sq);
            *out_gated_blocks = 1;
        }
        return 0;
    }

    const int32_t num_blocks = (n - block_samples) / hop_samples + 1;
    const double abs_gate = pow(10.0, (-70.0 + 0.691) / 10.0);
    const double inv_block = 1.0 / (double)block_samples;

    double stack_powers[4096];
    double* block_powers = stack_powers;
    int powers_heap = 0;
    if (num_blocks > 4096) {
        block_powers = (double*)malloc((size_t)num_blocks * sizeof(double));
        if (block_powers == NULL) return -1;
        powers_heap = 1;
    }

    const int32_t ring_cap = (block_samples / hop_samples) + 2;
    double stack_ring[256];
    double* start_ring = stack_ring;
    int ring_heap = 0;
    if (ring_cap > 256) {
        start_ring = (double*)malloc((size_t)ring_cap * sizeof(double));
        if (start_ring == NULL) {
            if (powers_heap) free(block_powers);
            return -1;
        }
        ring_heap = 1;
    }

    double abs_sum = 0.0;
    int32_t abs_count = 0;
    double running_cs = 0.0;

    int32_t next_s_idx = 0;
    int32_t next_e_idx = 0;
    int64_t next_s_pos = 0;
    int64_t next_e_pos = (int64_t)block_samples;

    if (hop_samples >= 32) {
        int32_t pos = 0;
        for (;;) {
            if (next_s_idx < num_blocks && (int64_t)pos == next_s_pos) {
                start_ring[next_s_idx % ring_cap] = running_cs;
                next_s_idx++;
                next_s_pos += (int64_t)hop_samples;
            }
            if ((int64_t)pos == next_e_pos) {
                double p = (running_cs - start_ring[next_e_idx % ring_cap]) * inv_block;
                block_powers[next_e_idx] = p;
                if (p >= abs_gate) {
                    abs_sum += p;
                    abs_count++;
                }
                next_e_idx++;
                next_e_pos += (int64_t)hop_samples;
                if (next_e_idx == num_blocks) break;
            }

            int64_t target64 = next_e_pos;
            if (next_s_idx < num_blocks && next_s_pos < target64) {
                target64 = next_s_pos;
            }
            int32_t target = (int32_t)target64;
            running_cs += filter_sum_sq_range(&kw, audio, pos, target, state);
            pos = target;
        }
    } else {
        double sq_buf[512];
        const int32_t end_needed = (num_blocks - 1) * hop_samples + block_samples;
        int32_t pos = 0;

        start_ring[0] = 0.0;
        next_s_idx = 1;
        next_s_pos = (int64_t)hop_samples;

        while (pos < end_needed) {
            int32_t chunk_end = pos + 512;
            if (chunk_end > end_needed) chunk_end = end_needed;
            filter_sq_buffer(&kw, audio, pos, chunk_end, state, sq_buf);

            int32_t chunk_len = chunk_end - pos;
            for (int32_t k = 0; k < chunk_len; ++k) {
                running_cs += sq_buf[k];
                pos++;

                if (next_s_idx < num_blocks && (int64_t)pos == next_s_pos) {
                    start_ring[next_s_idx % ring_cap] = running_cs;
                    next_s_idx++;
                    next_s_pos += (int64_t)hop_samples;
                }
                if ((int64_t)pos == next_e_pos) {
                    double p = (running_cs - start_ring[next_e_idx % ring_cap]) * inv_block;
                    block_powers[next_e_idx] = p;
                    if (p >= abs_gate) {
                        abs_sum += p;
                        abs_count++;
                    }
                    next_e_idx++;
                    next_e_pos += (int64_t)hop_samples;
                }
            }
        }
    }

    if (ring_heap) free(start_ring);

    if (abs_count == 0) {
        if (powers_heap) free(block_powers);
        *out_lufs = -120.0;
        *out_gated_blocks = 0;
        return 0;
    }

    const double rel_gate = (abs_sum / (double)abs_count) * 0.1;
    double rel_sum = 0.0;
    int32_t rel_count = 0;

    int32_t b = 0;
#if defined(__AVX512F__)
    if (num_blocks >= 8) {
        const __m512d v_abs = _mm512_set1_pd(abs_gate);
        const __m512d v_rel = _mm512_set1_pd(rel_gate);
        __m512d v_sum = _mm512_setzero_pd();
        for (; b + 8 <= num_blocks; b += 8) {
            __m512d vp = _mm512_loadu_pd(block_powers + b);
            __mmask8 m_abs = _mm512_cmp_pd_mask(vp, v_abs, _CMP_GE_OQ);
            __mmask8 m_rel = _mm512_cmp_pd_mask(vp, v_rel, _CMP_GT_OQ);
            __mmask8 m = m_abs & m_rel;
            v_sum = _mm512_mask_add_pd(v_sum, m, v_sum, vp);
            rel_count += __builtin_popcount((unsigned int)m);
        }
        rel_sum = _mm512_reduce_add_pd(v_sum);
    }
#elif defined(__AVX2__)
    if (num_blocks >= 4) {
        const __m256d v_abs = _mm256_set1_pd(abs_gate);
        const __m256d v_rel = _mm256_set1_pd(rel_gate);
        __m256d v_sum = _mm256_setzero_pd();
        for (; b + 4 <= num_blocks; b += 4) {
            __m256d vp = _mm256_loadu_pd(block_powers + b);
            __m256d m = _mm256_and_pd(_mm256_cmp_pd(vp, v_abs, _CMP_GE_OQ), _mm256_cmp_pd(vp, v_rel, _CMP_GT_OQ));
            v_sum = _mm256_add_pd(v_sum, _mm256_and_pd(vp, m));
            rel_count += __builtin_popcount((unsigned int)_mm256_movemask_pd(m));
        }
        __m128d s128 = _mm_add_pd(_mm256_castpd256_pd128(v_sum), _mm256_extractf128_pd(v_sum, 1));
        s128 = _mm_add_sd(s128, _mm_unpackhi_pd(s128, s128));
        rel_sum = _mm_cvtsd_f64(s128);
    }
#endif
    for (; b < num_blocks; ++b) {
        double p = block_powers[b];
        if (p >= abs_gate && p > rel_gate) {
            rel_sum += p;
            rel_count++;
        }
    }

    if (powers_heap) free(block_powers);

    if (rel_count == 0) {
        *out_lufs = -120.0;
        *out_gated_blocks = 0;
        return 0;
    }

    double mean_rel = rel_sum / (double)rel_count;
    if (mean_rel < 1e-20) {
        *out_lufs = -120.0;
        *out_gated_blocks = 0;
        return 0;
    }

    *out_lufs = -0.691 + 10.0 * log10(mean_rel);
    *out_gated_blocks = rel_count;
    return 0;
}
