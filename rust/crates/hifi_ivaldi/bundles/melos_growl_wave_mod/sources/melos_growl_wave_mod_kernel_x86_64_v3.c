#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline int check_audio_finite_portable(const float* audio, int32_t n) {
    int32_t i = 0;
#if defined(__AVX512F__)
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    __mmask16 bad0 = 0, bad1 = 0, bad2 = 0, bad3 = 0;
    for (; i + 64 <= n; i += 64) {
        __m512i v0 = _mm512_loadu_si512((const void*)(audio + i));
        __m512i v1 = _mm512_loadu_si512((const void*)(audio + i + 16));
        __m512i v2 = _mm512_loadu_si512((const void*)(audio + i + 32));
        __m512i v3 = _mm512_loadu_si512((const void*)(audio + i + 48));
        bad0 |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(v0, exp_mask), exp_mask);
        bad1 |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(v1, exp_mask), exp_mask);
        bad2 |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(v2, exp_mask), exp_mask);
        bad3 |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(v3, exp_mask), exp_mask);
    }
    __mmask16 bad = bad0 | bad1 | bad2 | bad3;
    for (; i + 16 <= n; i += 16) {
        __m512i v = _mm512_loadu_si512((const void*)(audio + i));
        bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(v, exp_mask), exp_mask);
    }
    if (bad != 0) return 0;
#elif defined(__AVX2__)
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    __m256i bad_v = _mm256_setzero_si256();
    for (; i + 32 <= n; i += 32) {
        __m256i v0 = _mm256_loadu_si256((const __m256i*)(audio + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i*)(audio + i + 8));
        __m256i v2 = _mm256_loadu_si256((const __m256i*)(audio + i + 16));
        __m256i v3 = _mm256_loadu_si256((const __m256i*)(audio + i + 24));
        bad_v = _mm256_or_si256(bad_v, _mm256_cmpeq_epi32(_mm256_and_si256(v0, exp_mask), exp_mask));
        bad_v = _mm256_or_si256(bad_v, _mm256_cmpeq_epi32(_mm256_and_si256(v1, exp_mask), exp_mask));
        bad_v = _mm256_or_si256(bad_v, _mm256_cmpeq_epi32(_mm256_and_si256(v2, exp_mask), exp_mask));
        bad_v = _mm256_or_si256(bad_v, _mm256_cmpeq_epi32(_mm256_and_si256(v3, exp_mask), exp_mask));
    }
    if (!_mm256_testz_si256(bad_v, bad_v)) return 0;
#endif
    for (; i < n; ++i) {
        if (!isfinite(audio[i])) return 0;
    }
    return 1;
}

static inline double biquad1_step(
    double x,
    double b0, double b1, double b2, double a1, double a2,
    double* s0, double* s1)
{
    double y = b0 * x + *s0;
    *s0 = b1 * x - a1 * y + *s1;
    *s1 = b2 * x - a2 * y;
    return y;
}

static inline double biquad2_step(
    double x,
    double b0_1, double b1_1, double b2_1, double a1_1, double a2_1,
    double b0_2, double b1_2, double b2_2, double a1_2, double a2_2,
    double s[4])
{
    double y1 = b0_1 * x + s[0];
    s[0] = b1_1 * x - a1_1 * y1 + s[1];
    s[1] = b2_1 * x - a2_1 * y1;
    double y2 = b0_2 * y1 + s[2];
    s[2] = b1_2 * y1 - a1_2 * y2 + s[3];
    s[3] = b2_2 * y1 - a2_2 * y2;
    return y2;
}

static inline int arr_stable(const double* a, int len) {
    for (int i = 0; i < len; i++) {
        if (!isfinite(a[i]) || fabs(a[i]) > 1e6) return 0;
    }
    return 1;
}

#if defined(__AVX512F__) && defined(__AVX512VL__)
static inline __m512d shift_up_pd(__m512d x, __m512i zero, int k) {
    switch (k) {
        case 1: return _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(x), zero, 7));
        case 2: return _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(x), zero, 6));
        case 3: return _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(x), zero, 5));
        case 4: return _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(x), zero, 4));
        case 5: return _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(x), zero, 3));
        case 6: return _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(x), zero, 2));
        default: return _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(x), zero, 1));
    }
}
#endif

static int run_hp4_fused(
    const float* audio,
    float* band,
    int32_t n,
    float step,
    double b0_1, double b1_1, double b2_1, double a1_1, double a2_1,
    double b0_2, double b1_2, double b2_2, double a1_2, double a2_2,
    double* out_sq_orig,
    int32_t* out_total_ones)
{
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
    double Z[4][8];
    double A[4][4];
    double h[8];
    double B[4][8];

    for (int m = 0; m < 4; m++) {
        double s[4] = {0.0, 0.0, 0.0, 0.0};
        s[m] = 1.0;
        for (int k = 0; k < 8; k++) {
            Z[m][k] = biquad2_step(0.0, b0_1, b1_1, b2_1, a1_1, a2_1,
                                   b0_2, b1_2, b2_2, a1_2, a2_2, s);
        }
        for (int r = 0; r < 4; r++) A[m][r] = s[r];
    }
    {
        double s[4] = {0.0, 0.0, 0.0, 0.0};
        for (int k = 0; k < 8; k++) {
            double x = (k == 0) ? 1.0 : 0.0;
            h[k] = biquad2_step(x, b0_1, b1_1, b2_1, a1_1, a2_1,
                                b0_2, b1_2, b2_2, a1_2, a2_2, s);
            B[0][7 - k] = s[0];
            B[1][7 - k] = s[1];
            B[2][7 - k] = s[2];
            B[3][7 - k] = s[3];
        }
    }

    int stable = (n >= 16) &&
                 arr_stable(&Z[0][0], 32) &&
                 arr_stable(&A[0][0], 16) &&
                 arr_stable(h, 8) &&
                 arr_stable(&B[0][0], 32);
    if (!stable)
#endif
    {
        double s[4] = {0.0, 0.0, 0.0, 0.0};
        double sq_orig = 0.0;
        int32_t total_ones = 0;
        for (int32_t i = 0; i < n; i++) {
            float a = audio[i];
            if (!isfinite(a)) return 0;
            total_ones += ((int32_t)((float)i * step)) & 1;
            double y = biquad2_step((double)a, b0_1, b1_1, b2_1, a1_1, a2_1,
                                    b0_2, b1_2, b2_2, a1_2, a2_2, s);
            float hf = (float)y;
            band[i] = hf;
            double d = (double)hf;
            sq_orig += d * d;
        }
        *out_sq_orig = sq_orig;
        *out_total_ones = total_ones;
        return 1;
    }

#if defined(__AVX512F__) && defined(__AVX512VL__)
    const __m512i vzero_i = _mm512_setzero_si512();
    const __m512i exp_mask16 = _mm512_set1_epi32(0x7F800000);
    const __m512i vone16 = _mm512_set1_epi32(1);
    const __m512i v16 = _mm512_set1_epi32(16);
    const __m512 vstep16 = _mm512_set1_ps(step);

    const __m512i vidx1 = _mm512_set1_epi64(1);
    const __m512i vidx2 = _mm512_set1_epi64(2);
    const __m512i vidx3 = _mm512_set1_epi64(3);

    const __m512d vh0 = _mm512_set1_pd(h[0]), vh1 = _mm512_set1_pd(h[1]), vh2 = _mm512_set1_pd(h[2]), vh3 = _mm512_set1_pd(h[3]);
    const __m512d vh4 = _mm512_set1_pd(h[4]), vh5 = _mm512_set1_pd(h[5]), vh6 = _mm512_set1_pd(h[6]), vh7 = _mm512_set1_pd(h[7]);

    const __m512d vZ0 = _mm512_loadu_pd(Z[0]), vZ1 = _mm512_loadu_pd(Z[1]), vZ2 = _mm512_loadu_pd(Z[2]), vZ3 = _mm512_loadu_pd(Z[3]);
    const __m512d vB0 = _mm512_loadu_pd(B[0]), vB1 = _mm512_loadu_pd(B[1]), vB2 = _mm512_loadu_pd(B[2]), vB3 = _mm512_loadu_pd(B[3]);
    const __m256d vA0 = _mm256_loadu_pd(A[0]), vA1 = _mm256_loadu_pd(A[1]), vA2 = _mm256_loadu_pd(A[2]), vA3 = _mm256_loadu_pd(A[3]);

    __m512i vi16 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m512i vacc_ones = _mm512_setzero_si512();
    __mmask16 bad_mask = 0;

    __m256d vS = _mm256_setzero_pd();
    __m512d vsq0 = _mm512_setzero_pd();
    __m512d vsq1 = _mm512_setzero_pd();

    int32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 va16 = _mm512_loadu_ps(audio + i);
        bad_mask |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(va16), exp_mask16), exp_mask16);

        __m512i b16 = _mm512_and_si512(_mm512_cvttps_epi32(_mm512_mul_ps(_mm512_cvtepi32_ps(vi16), vstep16)), vone16);
        vacc_ones = _mm512_add_epi32(vacc_ones, b16);
        vi16 = _mm512_add_epi32(vi16, v16);

        for (int half = 0; half < 2; ++half) {
            __m256 va8 = (half == 0) ? _mm512_castps512_ps256(va16) : _mm512_extractf32x8_ps(va16, 1);
            __m512d vx = _mm512_cvtps_pd(va8);

            __m512d vy = _mm512_mul_pd(vh0, vx);
            vy = _mm512_fmadd_pd(vh1, shift_up_pd(vx, vzero_i, 1), vy);
            vy = _mm512_fmadd_pd(vh2, shift_up_pd(vx, vzero_i, 2), vy);
            vy = _mm512_fmadd_pd(vh3, shift_up_pd(vx, vzero_i, 3), vy);
            vy = _mm512_fmadd_pd(vh4, shift_up_pd(vx, vzero_i, 4), vy);
            vy = _mm512_fmadd_pd(vh5, shift_up_pd(vx, vzero_i, 5), vy);
            vy = _mm512_fmadd_pd(vh6, shift_up_pd(vx, vzero_i, 6), vy);
            vy = _mm512_fmadd_pd(vh7, shift_up_pd(vx, vzero_i, 7), vy);

            __m512d p0 = _mm512_mul_pd(vB0, vx), p1 = _mm512_mul_pd(vB1, vx), p2 = _mm512_mul_pd(vB2, vx), p3 = _mm512_mul_pd(vB3, vx);
            __m256d q0 = _mm256_add_pd(_mm512_castpd512_pd256(p0), _mm512_extractf64x4_pd(p0, 1));
            __m256d q1 = _mm256_add_pd(_mm512_castpd512_pd256(p1), _mm512_extractf64x4_pd(p1, 1));
            __m256d q2 = _mm256_add_pd(_mm512_castpd512_pd256(p2), _mm512_extractf64x4_pd(p2, 1));
            __m256d q3 = _mm256_add_pd(_mm512_castpd512_pd256(p3), _mm512_extractf64x4_pd(p3, 1));

            __m256d t01 = _mm256_add_pd(_mm256_unpacklo_pd(q0, q1), _mm256_unpackhi_pd(q0, q1));
            __m256d t23 = _mm256_add_pd(_mm256_unpacklo_pd(q2, q3), _mm256_unpackhi_pd(q2, q3));
            __m256d bx = _mm256_add_pd(_mm256_permute2f128_pd(t01, t23, 0x20), _mm256_permute2f128_pd(t01, t23, 0x31));

            __m512d vS_512 = _mm512_castpd256_pd512(vS);
            __m512d vs0 = _mm512_broadcastsd_pd(_mm256_castpd256_pd128(vS));
            __m512d vs1 = _mm512_permutexvar_pd(vidx1, vS_512);
            __m512d vs2 = _mm512_permutexvar_pd(vidx2, vS_512);
            __m512d vs3 = _mm512_permutexvar_pd(vidx3, vS_512);

            __m256d u0 = _mm256_fmadd_pd(vA0, _mm512_castpd512_pd256(vs0), bx);
            __m256d u1 = _mm256_mul_pd(vA2, _mm512_castpd512_pd256(vs2));
            u0 = _mm256_fmadd_pd(vA1, _mm512_castpd512_pd256(vs1), u0);
            u1 = _mm256_fmadd_pd(vA3, _mm512_castpd512_pd256(vs3), u1);
            vS = _mm256_add_pd(u0, u1);

            vy = _mm512_fmadd_pd(vs0, vZ0, vy);
            vy = _mm512_fmadd_pd(vs1, vZ1, vy);
            vy = _mm512_fmadd_pd(vs2, vZ2, vy);
            vy = _mm512_fmadd_pd(vs3, vZ3, vy);

            __m256 hf = _mm512_cvtpd_ps(vy);
            _mm256_store_ps(band + i + half * 8, hf);
            __m512d hf_d = _mm512_cvtps_pd(hf);
            if (half == 0) vsq0 = _mm512_fmadd_pd(hf_d, hf_d, vsq0);
            else vsq1 = _mm512_fmadd_pd(hf_d, hf_d, vsq1);
        }
    }

    if (bad_mask != 0) return 0;

    double sq_orig = _mm512_reduce_add_pd(_mm512_add_pd(vsq0, vsq1));
    int32_t total_ones = _mm512_reduce_add_epi32(vacc_ones);

    if (i < n) {
        double s[4];
        _mm256_storeu_pd(s, vS);
        for (; i < n; i++) {
            float a = audio[i];
            if (!isfinite(a)) return 0;
            total_ones += ((int32_t)((float)i * step)) & 1;
            double y = biquad2_step((double)a, b0_1, b1_1, b2_1, a1_1, a2_1,
                                    b0_2, b1_2, b2_2, a1_2, a2_2, s);
            float hf = (float)y;
            band[i] = hf;
            double d = (double)hf;
            sq_orig += d * d;
        }
    }

    *out_sq_orig = sq_orig;
    *out_total_ones = total_ones;
    return 1;
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256i exp_mask8 = _mm256_set1_epi32(0x7F800000);
    const __m256i vone8 = _mm256_set1_epi32(1);
    const __m256i v8 = _mm256_set1_epi32(8);
    const __m256 vstep8 = _mm256_set1_ps(step);

    const __m256d vh0 = _mm256_set1_pd(h[0]), vh1 = _mm256_set1_pd(h[1]), vh2 = _mm256_set1_pd(h[2]), vh3 = _mm256_set1_pd(h[3]);
    const __m256d vh4 = _mm256_set1_pd(h[4]), vh5 = _mm256_set1_pd(h[5]), vh6 = _mm256_set1_pd(h[6]), vh7 = _mm256_set1_pd(h[7]);

    const __m256d vZ0_lo = _mm256_loadu_pd(Z[0]), vZ0_hi = _mm256_loadu_pd(Z[0] + 4);
    const __m256d vZ1_lo = _mm256_loadu_pd(Z[1]), vZ1_hi = _mm256_loadu_pd(Z[1] + 4);
    const __m256d vZ2_lo = _mm256_loadu_pd(Z[2]), vZ2_hi = _mm256_loadu_pd(Z[2] + 4);
    const __m256d vZ3_lo = _mm256_loadu_pd(Z[3]), vZ3_hi = _mm256_loadu_pd(Z[3] + 4);

    const __m256d vB0_lo = _mm256_loadu_pd(B[0]), vB0_hi = _mm256_loadu_pd(B[0] + 4);
    const __m256d vB1_lo = _mm256_loadu_pd(B[1]), vB1_hi = _mm256_loadu_pd(B[1] + 4);
    const __m256d vB2_lo = _mm256_loadu_pd(B[2]), vB2_hi = _mm256_loadu_pd(B[2] + 4);
    const __m256d vB3_lo = _mm256_loadu_pd(B[3]), vB3_hi = _mm256_loadu_pd(B[3] + 4);

    const __m256d vA0 = _mm256_loadu_pd(A[0]), vA1 = _mm256_loadu_pd(A[1]), vA2 = _mm256_loadu_pd(A[2]), vA3 = _mm256_loadu_pd(A[3]);

    __attribute__((aligned(32))) double xw[16] = {0.0};
    __m256i vi8 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256i vacc_ones = _mm256_setzero_si256();
    __m256i bad_v = _mm256_setzero_si256();

    __m256d vS = _mm256_setzero_pd();
    __m256d vsq_lo = _mm256_setzero_pd();
    __m256d vsq_hi = _mm256_setzero_pd();

    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va8 = _mm256_loadu_ps(audio + i);
        bad_v = _mm256_or_si256(bad_v, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(va8), exp_mask8), exp_mask8));

        __m256i b8 = _mm256_and_si256(_mm256_cvttps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(vi8), vstep8)), vone8);
        vacc_ones = _mm256_add_epi32(vacc_ones, b8);
        vi8 = _mm256_add_epi32(vi8, v8);

        __m256d vx_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(va8));
        __m256d vx_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(va8, 1));
        _mm256_store_pd(xw + 8, vx_lo);
        _mm256_store_pd(xw + 12, vx_hi);

        __m256d vy_lo = _mm256_mul_pd(vh0, vx_lo);
        vy_lo = _mm256_fmadd_pd(vh1, _mm256_loadu_pd(xw + 7), vy_lo);
        vy_lo = _mm256_fmadd_pd(vh2, _mm256_loadu_pd(xw + 6), vy_lo);
        vy_lo = _mm256_fmadd_pd(vh3, _mm256_loadu_pd(xw + 5), vy_lo);

        __m256d vy_hi = _mm256_mul_pd(vh0, vx_hi);
        vy_hi = _mm256_fmadd_pd(vh1, _mm256_loadu_pd(xw + 11), vy_hi);
        vy_hi = _mm256_fmadd_pd(vh2, _mm256_loadu_pd(xw + 10), vy_hi);
        vy_hi = _mm256_fmadd_pd(vh3, _mm256_loadu_pd(xw + 9), vy_hi);
        vy_hi = _mm256_fmadd_pd(vh4, vx_lo, vy_hi);
        vy_hi = _mm256_fmadd_pd(vh5, _mm256_loadu_pd(xw + 7), vy_hi);
        vy_hi = _mm256_fmadd_pd(vh6, _mm256_loadu_pd(xw + 6), vy_hi);
        vy_hi = _mm256_fmadd_pd(vh7, _mm256_loadu_pd(xw + 5), vy_hi);

        __m256d q0 = _mm256_fmadd_pd(vB0_hi, vx_hi, _mm256_mul_pd(vB0_lo, vx_lo));
        __m256d q1 = _mm256_fmadd_pd(vB1_hi, vx_hi, _mm256_mul_pd(vB1_lo, vx_lo));
        __m256d q2 = _mm256_fmadd_pd(vB2_hi, vx_hi, _mm256_mul_pd(vB2_lo, vx_lo));
        __m256d q3 = _mm256_fmadd_pd(vB3_hi, vx_hi, _mm256_mul_pd(vB3_lo, vx_lo));

        __m256d t01 = _mm256_hadd_pd(q0, q1);
        __m256d t23 = _mm256_hadd_pd(q2, q3);
        __m256d bx = _mm256_add_pd(_mm256_permute2f128_pd(t01, t23, 0x20), _mm256_permute2f128_pd(t01, t23, 0x31));

        __m256d vs0 = _mm256_permute4x64_pd(vS, 0x00);
        __m256d vs1 = _mm256_permute4x64_pd(vS, 0x55);
        __m256d vs2 = _mm256_permute4x64_pd(vS, 0xAA);
        __m256d vs3 = _mm256_permute4x64_pd(vS, 0xFF);

        __m256d u0 = _mm256_fmadd_pd(vA0, vs0, bx);
        __m256d u1 = _mm256_mul_pd(vA2, vs2);
        u0 = _mm256_fmadd_pd(vA1, vs1, u0);
        u1 = _mm256_fmadd_pd(vA3, vs3, u1);
        vS = _mm256_add_pd(u0, u1);

        vy_lo = _mm256_fmadd_pd(vs0, vZ0_lo, vy_lo);
        vy_lo = _mm256_fmadd_pd(vs1, vZ1_lo, vy_lo);
        vy_lo = _mm256_fmadd_pd(vs2, vZ2_lo, vy_lo);
        vy_lo = _mm256_fmadd_pd(vs3, vZ3_lo, vy_lo);

        vy_hi = _mm256_fmadd_pd(vs0, vZ0_hi, vy_hi);
        vy_hi = _mm256_fmadd_pd(vs1, vZ1_hi, vy_hi);
        vy_hi = _mm256_fmadd_pd(vs2, vZ2_hi, vy_hi);
        vy_hi = _mm256_fmadd_pd(vs3, vZ3_hi, vy_hi);

        __m128 hf_lo = _mm256_cvtpd_ps(vy_lo);
        __m128 hf_hi = _mm256_cvtpd_ps(vy_hi);
        _mm_store_ps(band + i, hf_lo);
        _mm_store_ps(band + i + 4, hf_hi);

        __m256d hfd_lo = _mm256_cvtps_pd(hf_lo);
        __m256d hfd_hi = _mm256_cvtps_pd(hf_hi);
        vsq_lo = _mm256_fmadd_pd(hfd_lo, hfd_lo, vsq_lo);
        vsq_hi = _mm256_fmadd_pd(hfd_hi, hfd_hi, vsq_hi);
    }

    if (!_mm256_testz_si256(bad_v, bad_v)) return 0;

    __m256d vtot = _mm256_add_pd(vsq_lo, vsq_hi);
    __m128d s128 = _mm_add_pd(_mm256_castpd256_pd128(vtot), _mm256_extractf128_pd(vtot, 1));
    s128 = _mm_add_sd(s128, _mm_unpackhi_pd(s128, s128));
    double sq_orig = _mm_cvtsd_f64(s128);

    __m128i o128 = _mm_add_epi32(_mm256_castsi256_si128(vacc_ones), _mm256_extracti128_si256(vacc_ones, 1));
    o128 = _mm_add_epi32(o128, _mm_srli_si128(o128, 8));
    o128 = _mm_add_epi32(o128, _mm_srli_si128(o128, 4));
    int32_t total_ones = _mm_cvtsi128_si32(o128);

    if (i < n) {
        double s[4];
        _mm256_storeu_pd(s, vS);
        for (; i < n; i++) {
            float a = audio[i];
            if (!isfinite(a)) return 0;
            total_ones += ((int32_t)((float)i * step)) & 1;
            double y = biquad2_step((double)a, b0_1, b1_1, b2_1, a1_1, a2_1,
                                    b0_2, b1_2, b2_2, a1_2, a2_2, s);
            float hf = (float)y;
            band[i] = hf;
            double d = (double)hf;
            sq_orig += d * d;
        }
    }

    *out_sq_orig = sq_orig;
    *out_total_ones = total_ones;
    return 1;
#endif
}

static double run_drift_gather(
    const float* band,
    float* mod_dst,
    int32_t n,
    float step,
    double bit_mean,
    double half_diff,
    double b0, double b1, double b2, double a1, double a2)
{
    const double max_idx = (double)(n - 1);
    const double two_half_diff = 2.0 * half_diff;

#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
    double Z[2][8];
    double A[2][2];
    double h[8];
    double B[2][8];

    for (int m = 0; m < 2; m++) {
        double s0 = (m == 0) ? 1.0 : 0.0;
        double s1 = (m == 1) ? 1.0 : 0.0;
        for (int k = 0; k < 8; k++) {
            Z[m][k] = biquad1_step(0.0, b0, b1, b2, a1, a2, &s0, &s1);
        }
        A[m][0] = s0;
        A[m][1] = s1;
    }
    {
        double s0 = 0.0, s1 = 0.0;
        for (int k = 0; k < 8; k++) {
            double x = (k == 0) ? 1.0 : 0.0;
            h[k] = biquad1_step(x, b0, b1, b2, a1, a2, &s0, &s1);
            B[0][7 - k] = s0;
            B[1][7 - k] = s1;
        }
    }

    int stable = arr_stable(&Z[0][0], 16) &&
                 arr_stable(&A[0][0], 4) &&
                 arr_stable(h, 8) &&
                 arr_stable(&B[0][0], 16);
    if (!stable)
#endif
    {
        double s0 = 0.0, s1 = 0.0;
        int32_t cumsum_bit = 0;
        double sq_new = 0.0;
        for (int32_t i = 0; i < n; i++) {
            cumsum_bit += ((int32_t)((float)i * step)) & 1;
            double raw_d = two_half_diff * ((double)i * bit_mean - (double)cumsum_bit);
            double drift = biquad1_step(raw_d, b0, b1, b2, a1, a2, &s0, &s1);
            double idx = (double)i + drift;
            if (idx < 0.0) idx = 0.0;
            else if (idx > max_idx) idx = max_idx;
            int32_t i0 = (int32_t)idx;
            float frac = (float)(idx - (double)i0);
            float bv0 = band[i0];
            float bv1 = band[i0 + 1];
            float mv = bv0 + (bv1 - bv0) * frac;
            mod_dst[i] = mv;
            double md = (double)mv;
            sq_new += md * md;
        }
        return sq_new;
    }

#if defined(__AVX512F__) && defined(__AVX512VL__)
    const double scale_c = -two_half_diff;
    for (int k = 0; k < 8; k++) {
        h[k] *= scale_c;
        B[0][k] *= scale_c;
        B[1][k] *= scale_c;
    }

    const __m512i vzero_i = _mm512_setzero_si512();
    const __m512d vzero_d = _mm512_setzero_pd();
    const __m512d vmax_idx_d = _mm512_set1_pd(max_idx);
    const __m512d vbit_mean = _mm512_set1_pd(bit_mean);

    const __m512d vh0 = _mm512_set1_pd(h[0]), vh1 = _mm512_set1_pd(h[1]), vh2 = _mm512_set1_pd(h[2]), vh3 = _mm512_set1_pd(h[3]);
    const __m512d vh4 = _mm512_set1_pd(h[4]), vh5 = _mm512_set1_pd(h[5]), vh6 = _mm512_set1_pd(h[6]), vh7 = _mm512_set1_pd(h[7]);

    const __m512d vZ0 = _mm512_loadu_pd(Z[0]), vZ1 = _mm512_loadu_pd(Z[1]);
    const __m512d vB0 = _mm512_loadu_pd(B[0]), vB1 = _mm512_loadu_pd(B[1]);
    const __m128d vA0 = _mm_loadu_pd(A[0]), vA1 = _mm_loadu_pd(A[1]);

    const __m512 vstep16 = _mm512_set1_ps(step);
    const __m512i vone16 = _mm512_set1_epi32(1);
    const __m512i v16 = _mm512_set1_epi32(16);
    const __m256i vthree8 = _mm256_set1_epi32(3);
    const __m256i vseven8 = _mm256_set1_epi32(7);

    __m512i vi16 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m256i vrunning = _mm256_setzero_si256();

    __m128d vS = _mm_setzero_pd();
    __m512d vsq0 = _mm512_setzero_pd();
    __m512d vsq1 = _mm512_setzero_pd();

    int32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512i bit16 = _mm512_and_si512(_mm512_cvttps_epi32(_mm512_mul_ps(_mm512_cvtepi32_ps(vi16), vstep16)), vone16);

        for (int half = 0; half < 2; ++half) {
            __m256i bit = (half == 0) ? _mm512_castsi512_si256(bit16) : _mm512_extracti64x4_epi64(bit16, 1);
            __m256i p = _mm256_add_epi32(bit, _mm256_slli_si256(bit, 4));
            p = _mm256_add_epi32(p, _mm256_slli_si256(p, 8));
            p = _mm256_mask_add_epi32(p, (__mmask8)0xF0, p, _mm256_permutexvar_epi32(vthree8, p));
            __m256i cumsum_bit = _mm256_add_epi32(p, vrunning);
            vrunning = _mm256_permutexvar_epi32(vseven8, cumsum_bit);

            __m256i vi8 = (half == 0) ? _mm512_castsi512_si256(vi16) : _mm512_extracti64x4_epi64(vi16, 1);
            __m512d i_d = _mm512_cvtepi32_pd(vi8);
            __m512d vx = _mm512_fnmadd_pd(i_d, vbit_mean, _mm512_cvtepi32_pd(cumsum_bit));

            __m512d vy = _mm512_mul_pd(vh0, vx);
            vy = _mm512_fmadd_pd(vh1, shift_up_pd(vx, vzero_i, 1), vy);
            vy = _mm512_fmadd_pd(vh2, shift_up_pd(vx, vzero_i, 2), vy);
            vy = _mm512_fmadd_pd(vh3, shift_up_pd(vx, vzero_i, 3), vy);
            vy = _mm512_fmadd_pd(vh4, shift_up_pd(vx, vzero_i, 4), vy);
            vy = _mm512_fmadd_pd(vh5, shift_up_pd(vx, vzero_i, 5), vy);
            vy = _mm512_fmadd_pd(vh6, shift_up_pd(vx, vzero_i, 6), vy);
            vy = _mm512_fmadd_pd(vh7, shift_up_pd(vx, vzero_i, 7), vy);

            __m512d p0 = _mm512_mul_pd(vB0, vx), p1 = _mm512_mul_pd(vB1, vx);
            __m256d q0 = _mm256_add_pd(_mm512_castpd512_pd256(p0), _mm512_extractf64x4_pd(p0, 1));
            __m256d q1 = _mm256_add_pd(_mm512_castpd512_pd256(p1), _mm512_extractf64x4_pd(p1, 1));
            __m256d t01 = _mm256_add_pd(_mm256_unpacklo_pd(q0, q1), _mm256_unpackhi_pd(q0, q1));
            __m128d bx = _mm_add_pd(_mm256_castpd256_pd128(t01), _mm256_extractf128_pd(t01, 1));

            __m512d vs0 = _mm512_broadcastsd_pd(vS);
            __m512d vs1 = _mm512_broadcastsd_pd(_mm_unpackhi_pd(vS, vS));
            vS = _mm_fmadd_pd(vA1, _mm512_castpd512_pd128(vs1), _mm_fmadd_pd(vA0, _mm512_castpd512_pd128(vs0), bx));

            vy = _mm512_fmadd_pd(vs0, vZ0, vy);
            vy = _mm512_fmadd_pd(vs1, vZ1, vy);

            __m512d idx = _mm512_min_pd(_mm512_max_pd(_mm512_add_pd(i_d, vy), vzero_d), vmax_idx_d);
            __m256i i0 = _mm512_cvttpd_epi32(idx);
            __m256 frac = _mm512_cvtpd_ps(_mm512_sub_pd(idx, _mm512_cvtepi32_pd(i0)));

            __m512i g = _mm512_i32gather_epi64(i0, (const void*)band, 4);
            __m256 bv0 = _mm256_castsi256_ps(_mm512_cvtepi64_epi32(g));
            __m256 bv1 = _mm256_castsi256_ps(_mm512_cvtepi64_epi32(_mm512_srli_epi64(g, 32)));

            __m256 mv = _mm256_fmadd_ps(_mm256_sub_ps(bv1, bv0), frac, bv0);
            _mm256_storeu_ps(mod_dst + i + half * 8, mv);

            __m512d mv_d = _mm512_cvtps_pd(mv);
            if (half == 0) vsq0 = _mm512_fmadd_pd(mv_d, mv_d, vsq0);
            else vsq1 = _mm512_fmadd_pd(mv_d, mv_d, vsq1);
        }
        vi16 = _mm512_add_epi32(vi16, v16);
    }

    double sq_new = _mm512_reduce_add_pd(_mm512_add_pd(vsq0, vsq1));
    if (i < n) {
        double s_arr[2];
        _mm_storeu_pd(s_arr, vS);
        double s0 = s_arr[0], s1 = s_arr[1];
        int32_t cumsum_bit = _mm256_cvtsi256_si32(vrunning);
        for (; i < n; i++) {
            cumsum_bit += ((int32_t)((float)i * step)) & 1;
            double raw_d = two_half_diff * ((double)i * bit_mean - (double)cumsum_bit);
            double drift = biquad1_step(raw_d, b0, b1, b2, a1, a2, &s0, &s1);
            double idx = (double)i + drift;
            if (idx < 0.0) idx = 0.0;
            else if (idx > max_idx) idx = max_idx;
            int32_t i0 = (int32_t)idx;
            float frac = (float)(idx - (double)i0);
            float bv0 = band[i0];
            float bv1 = band[i0 + 1];
            float mv = bv0 + (bv1 - bv0) * frac;
            mod_dst[i] = mv;
            double md = (double)mv;
            sq_new += md * md;
        }
    }
    return sq_new;
#elif defined(__AVX2__) && defined(__FMA__)
    const double scale_c = -two_half_diff;
    for (int k = 0; k < 8; k++) {
        h[k] *= scale_c;
        B[0][k] *= scale_c;
        B[1][k] *= scale_c;
    }

    const __m256d vzero_d = _mm256_setzero_pd();
    const __m256d vmax_idx_d = _mm256_set1_pd(max_idx);
    const __m256d vbit_mean = _mm256_set1_pd(bit_mean);

    const __m256d vh0 = _mm256_set1_pd(h[0]), vh1 = _mm256_set1_pd(h[1]), vh2 = _mm256_set1_pd(h[2]), vh3 = _mm256_set1_pd(h[3]);
    const __m256d vh4 = _mm256_set1_pd(h[4]), vh5 = _mm256_set1_pd(h[5]), vh6 = _mm256_set1_pd(h[6]), vh7 = _mm256_set1_pd(h[7]);

    const __m256d vZ0_lo = _mm256_loadu_pd(Z[0]), vZ0_hi = _mm256_loadu_pd(Z[0] + 4);
    const __m256d vZ1_lo = _mm256_loadu_pd(Z[1]), vZ1_hi = _mm256_loadu_pd(Z[1] + 4);
    const __m256d vB0_lo = _mm256_loadu_pd(B[0]), vB0_hi = _mm256_loadu_pd(B[0] + 4);
    const __m256d vB1_lo = _mm256_loadu_pd(B[1]), vB1_hi = _mm256_loadu_pd(B[1] + 4);
    const __m128d vA0 = _mm_loadu_pd(A[0]), vA1 = _mm_loadu_pd(A[1]);

    const __m256 vstep8 = _mm256_set1_ps(step);
    const __m256i vone8 = _mm256_set1_epi32(1);
    const __m256i v8 = _mm256_set1_epi32(8);
    const __m256i vshuf_even = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    const __m256i vshuf_odd  = _mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7);

    __attribute__((aligned(32))) double xw[16] = {0.0};
    __m256i vi8 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    int32_t running_bit = 0;

    __m128d vS = _mm_setzero_pd();
    __m256d vsq_lo = _mm256_setzero_pd();
    __m256d vsq_hi = _mm256_setzero_pd();

    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i bit8 = _mm256_and_si256(_mm256_cvttps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(vi8), vstep8)), vone8);
        __m128i b_lo = _mm256_castsi256_si128(bit8);
        __m128i b_hi = _mm256_extracti128_si256(bit8, 1);

        b_lo = _mm_add_epi32(b_lo, _mm_slli_si128(b_lo, 4));
        b_lo = _mm_add_epi32(b_lo, _mm_slli_si128(b_lo, 8));
        __m128i c_lo = _mm_add_epi32(b_lo, _mm_set1_epi32(running_bit));
        int32_t mid_carry = _mm_extract_epi32(c_lo, 3);

        b_hi = _mm_add_epi32(b_hi, _mm_slli_si128(b_hi, 4));
        b_hi = _mm_add_epi32(b_hi, _mm_slli_si128(b_hi, 8));
        __m128i c_hi = _mm_add_epi32(b_hi, _mm_set1_epi32(mid_carry));
        running_bit = _mm_extract_epi32(c_hi, 3);

        __m256d i_lo = _mm256_cvtepi32_pd(_mm256_castsi256_si128(vi8));
        __m256d i_hi = _mm256_cvtepi32_pd(_mm256_extracti128_si256(vi8, 1));
        __m256d vx_lo = _mm256_fnmadd_pd(i_lo, vbit_mean, _mm256_cvtepi32_pd(c_lo));
        __m256d vx_hi = _mm256_fnmadd_pd(i_hi, vbit_mean, _mm256_cvtepi32_pd(c_hi));

        _mm256_store_pd(xw + 8, vx_lo);
        _mm256_store_pd(xw + 12, vx_hi);

        __m256d vy_lo = _mm256_mul_pd(vh0, vx_lo);
        vy_lo = _mm256_fmadd_pd(vh1, _mm256_loadu_pd(xw + 7), vy_lo);
        vy_lo = _mm256_fmadd_pd(vh2, _mm256_loadu_pd(xw + 6), vy_lo);
        vy_lo = _mm256_fmadd_pd(vh3, _mm256_loadu_pd(xw + 5), vy_lo);

        __m256d vy_hi = _mm256_mul_pd(vh0, vx_hi);
        vy_hi = _mm256_fmadd_pd(vh1, _mm256_loadu_pd(xw + 11), vy_hi);
        vy_hi = _mm256_fmadd_pd(vh2, _mm256_loadu_pd(xw + 10), vy_hi);
        vy_hi = _mm256_fmadd_pd(vh3, _mm256_loadu_pd(xw + 9), vy_hi);
        vy_hi = _mm256_fmadd_pd(vh4, vx_lo, vy_hi);
        vy_hi = _mm256_fmadd_pd(vh5, _mm256_loadu_pd(xw + 7), vy_hi);
        vy_hi = _mm256_fmadd_pd(vh6, _mm256_loadu_pd(xw + 6), vy_hi);
        vy_hi = _mm256_fmadd_pd(vh7, _mm256_loadu_pd(xw + 5), vy_hi);

        __m256d q0 = _mm256_fmadd_pd(vB0_hi, vx_hi, _mm256_mul_pd(vB0_lo, vx_lo));
        __m256d q1 = _mm256_fmadd_pd(vB1_hi, vx_hi, _mm256_mul_pd(vB1_lo, vx_lo));
        __m256d t01 = _mm256_hadd_pd(q0, q1);
        __m128d bx = _mm_add_pd(_mm256_castpd256_pd128(t01), _mm256_extractf128_pd(t01, 1));

        __m256d vs0 = _mm256_broadcastsd_pd(vS);
        __m256d vs1 = _mm256_broadcastsd_pd(_mm_unpackhi_pd(vS, vS));
        vS = _mm_fmadd_pd(vA1, _mm256_castpd256_pd128(vs1), _mm_fmadd_pd(vA0, _mm256_castpd256_pd128(vs0), bx));

        vy_lo = _mm256_fmadd_pd(vs0, vZ0_lo, vy_lo);
        vy_lo = _mm256_fmadd_pd(vs1, vZ1_lo, vy_lo);
        vy_hi = _mm256_fmadd_pd(vs0, vZ0_hi, vy_hi);
        vy_hi = _mm256_fmadd_pd(vs1, vZ1_hi, vy_hi);

        __m256d idx_lo = _mm256_min_pd(_mm256_max_pd(_mm256_add_pd(i_lo, vy_lo), vzero_d), vmax_idx_d);
        __m256d idx_hi = _mm256_min_pd(_mm256_max_pd(_mm256_add_pd(i_hi, vy_hi), vzero_d), vmax_idx_d);

        __m128i i0_lo = _mm256_cvttpd_epi32(idx_lo);
        __m128i i0_hi = _mm256_cvttpd_epi32(idx_hi);
        __m128 frac_lo = _mm256_cvtpd_ps(_mm256_sub_pd(idx_lo, _mm256_cvtepi32_pd(i0_lo)));
        __m128 frac_hi = _mm256_cvtpd_ps(_mm256_sub_pd(idx_hi, _mm256_cvtepi32_pd(i0_hi)));

        __m256i g_lo = _mm256_i32gather_epi64((const long long*)band, i0_lo, 4);
        __m256i g_hi = _mm256_i32gather_epi64((const long long*)band, i0_hi, 4);

        __m128 bv0_lo = _mm256_castps256_ps128(_mm256_permutevar8x32_ps(_mm256_castsi256_ps(g_lo), vshuf_even));
        __m128 bv1_lo = _mm256_castps256_ps128(_mm256_permutevar8x32_ps(_mm256_castsi256_ps(g_lo), vshuf_odd));
        __m128 bv0_hi = _mm256_castps256_ps128(_mm256_permutevar8x32_ps(_mm256_castsi256_ps(g_hi), vshuf_even));
        __m128 bv1_hi = _mm256_castps256_ps128(_mm256_permutevar8x32_ps(_mm256_castsi256_ps(g_hi), vshuf_odd));

        __m128 mv_lo = _mm_fmadd_ps(_mm_sub_ps(bv1_lo, bv0_lo), frac_lo, bv0_lo);
        __m128 mv_hi = _mm_fmadd_ps(_mm_sub_ps(bv1_hi, bv0_hi), frac_hi, bv0_hi);
        _mm_storeu_ps(mod_dst + i, mv_lo);
        _mm_storeu_ps(mod_dst + i + 4, mv_hi);

        __m256d mvd_lo = _mm256_cvtps_pd(mv_lo);
        __m256d mvd_hi = _mm256_cvtps_pd(mv_hi);
        vsq_lo = _mm256_fmadd_pd(mvd_lo, mvd_lo, vsq_lo);
        vsq_hi = _mm256_fmadd_pd(mvd_hi, mvd_hi, vsq_hi);

        vi8 = _mm256_add_epi32(vi8, v8);
    }

    __m256d vtot = _mm256_add_pd(vsq_lo, vsq_hi);
    __m128d s128 = _mm_add_pd(_mm256_castpd256_pd128(vtot), _mm256_extractf128_pd(vtot, 1));
    s128 = _mm_add_sd(s128, _mm_unpackhi_pd(s128, s128));
    double sq_new = _mm_cvtsd_f64(s128);

    if (i < n) {
        double s_arr[2];
        _mm_storeu_pd(s_arr, vS);
        double s0 = s_arr[0], s1 = s_arr[1];
        int32_t cumsum_bit = running_bit;
        for (; i < n; i++) {
            cumsum_bit += ((int32_t)((float)i * step)) & 1;
            double raw_d = two_half_diff * ((double)i * bit_mean - (double)cumsum_bit);
            double drift = biquad1_step(raw_d, b0, b1, b2, a1, a2, &s0, &s1);
            double idx = (double)i + drift;
            if (idx < 0.0) idx = 0.0;
            else if (idx > max_idx) idx = max_idx;
            int32_t i0 = (int32_t)idx;
            float frac = (float)(idx - (double)i0);
            float bv0 = band[i0];
            float bv1 = band[i0 + 1];
            float mv = bv0 + (bv1 - bv0) * frac;
            mod_dst[i] = mv;
            double md = (double)mv;
            sq_new += md * md;
        }
    }
    return sq_new;
#endif
}

int32_t melos_growl_wave_mod_kernel(
    const float* audio,
    int32_t n,
    int32_t sample_rate,
    double lfo_freq,
    double strength,
    const double* hp4_sos,
    const double* hp2_sos,
    float* out_audio)
{
    if (n < 0 || n > 2000000) return -1;
    if (sample_rate < 8000 || sample_rate > 192000) return -1;
    if (!(lfo_freq >= 1.0 && lfo_freq <= 1000.0)) return -1;
    if (!(strength >= 0.0 && strength <= 2.0)) return -1;
    if (hp4_sos == NULL || hp2_sos == NULL) return -1;
    if (n > 0 && (audio == NULL || out_audio == NULL)) return -1;

    for (int k = 0; k < 12; k++) {
        if (!isfinite(hp4_sos[k])) return -1;
    }
    for (int k = 0; k < 6; k++) {
        if (!isfinite(hp2_sos[k])) return -1;
    }
    if (fabs(hp4_sos[3]) < 1e-300 || fabs(hp4_sos[9]) < 1e-300 || fabs(hp2_sos[3]) < 1e-300) {
        return -1;
    }

    if (n == 0) return 0;

    if (strength == 0.0) {
        if (!check_audio_finite_portable(audio, n)) return -1;
        if (out_audio != audio) {
            memcpy(out_audio, audio, (size_t)n * sizeof(float));
        }
        return 0;
    }

    enum { BAND_STACK_CAP = 48000 };
    float band_stack[BAND_STACK_CAP + 16] __attribute__((aligned(64)));
    void* band_raw = NULL;
    float* band = band_stack;
    if (n > BAND_STACK_CAP) {
        band_raw = malloc(((size_t)n + 16u) * sizeof(float) + 64u);
        if (!band_raw) return -1;
        band = (float*)(((uintptr_t)band_raw + 63u) & ~(uintptr_t)63u);
    }

    void* mod_raw = NULL;
    float* mod_dst = out_audio;
    if (out_audio == audio) {
        mod_raw = malloc(((size_t)n + 16u) * sizeof(float) + 64u);
        if (!mod_raw) {
            free(band_raw);
            return -1;
        }
        mod_dst = (float*)(((uintptr_t)mod_raw + 63u) & ~(uintptr_t)63u);
    }

    float step = (float)(2.0 * lfo_freq / (double)sample_rate);

    double inv_a0_1 = 1.0 / hp4_sos[3];
    double b0_1 = hp4_sos[0] * inv_a0_1, b1_1 = hp4_sos[1] * inv_a0_1, b2_1 = hp4_sos[2] * inv_a0_1;
    double a1_1 = hp4_sos[4] * inv_a0_1, a2_1 = hp4_sos[5] * inv_a0_1;

    double inv_a0_2 = 1.0 / hp4_sos[9];
    double b0_2 = hp4_sos[6] * inv_a0_2, b1_2 = hp4_sos[7] * inv_a0_2, b2_2 = hp4_sos[8] * inv_a0_2;
    double a1_2 = hp4_sos[10] * inv_a0_2, a2_2 = hp4_sos[11] * inv_a0_2;

    double sq_orig = 0.0;
    int32_t total_ones = 0;
    if (!run_hp4_fused(
            audio, band, n, step,
            b0_1, b1_1, b2_1, a1_1, a2_1,
            b0_2, b1_2, b2_2, a1_2, a2_2,
            &sq_orig, &total_ones)) {
        free(mod_raw);
        free(band_raw);
        return -1;
    }

    band[n] = band[n - 1];

    double inv_n = 1.0 / (double)n;
    double bit_mean = (double)total_ones * inv_n;
    double exp_arg = strength * (100.0 / 1200.0);
    double half_diff = 0.5 * (exp2(exp_arg) - exp2(-exp_arg));

    double sq_new = 0.0;
    if (n > 100) {
        double inv_a0_h2 = 1.0 / hp2_sos[3];
        double hb0 = hp2_sos[0] * inv_a0_h2, hb1 = hp2_sos[1] * inv_a0_h2, hb2 = hp2_sos[2] * inv_a0_h2;
        double ha1 = hp2_sos[4] * inv_a0_h2, ha2 = hp2_sos[5] * inv_a0_h2;
        sq_new = run_drift_gather(band, mod_dst, n, step, bit_mean, half_diff, hb0, hb1, hb2, ha1, ha2);
    } else {
        const double max_idx = (double)(n - 1);
        const double two_half_diff = 2.0 * half_diff;
        int32_t cumsum_bit = 0;
        for (int32_t i = 0; i < n; i++) {
            cumsum_bit += ((int32_t)((float)i * step)) & 1;
            double drift = two_half_diff * ((double)i * bit_mean - (double)cumsum_bit);
            double idx = (double)i + drift;
            if (idx < 0.0) idx = 0.0;
            else if (idx > max_idx) idx = max_idx;
            int32_t i0 = (int32_t)idx;
            float frac = (float)(idx - (double)i0);
            float bv0 = band[i0];
            float bv1 = band[i0 + 1];
            float mv = bv0 + (bv1 - bv0) * frac;
            mod_dst[i] = mv;
            double md = (double)mv;
            sq_new += md * md;
        }
    }

    double rms_orig = sqrt(sq_orig * inv_n);
    double rms_new = sqrt(sq_new * inv_n);
    float scale = (rms_new > 1e-10) ? (float)(rms_orig / rms_new) : 1.0f;

    int32_t i = 0;
#if defined(__AVX512F__)
    const __m512 vscale = _mm512_set1_ps(scale);
    for (; i + 64 <= n; i += 64) {
        __m512 a0 = _mm512_loadu_ps(audio + i),      a1 = _mm512_loadu_ps(audio + i + 16);
        __m512 a2 = _mm512_loadu_ps(audio + i + 32), a3 = _mm512_loadu_ps(audio + i + 48);
        __m512 b0 = _mm512_load_ps(band + i),        b1 = _mm512_load_ps(band + i + 16);
        __m512 b2 = _mm512_load_ps(band + i + 32),   b3 = _mm512_load_ps(band + i + 48);
        __m512 m0 = _mm512_loadu_ps(mod_dst + i),    m1 = _mm512_loadu_ps(mod_dst + i + 16);
        __m512 m2 = _mm512_loadu_ps(mod_dst + i + 32), m3 = _mm512_loadu_ps(mod_dst + i + 48);

        _mm512_storeu_ps(out_audio + i,      _mm512_fmadd_ps(m0, vscale, _mm512_sub_ps(a0, b0)));
        _mm512_storeu_ps(out_audio + i + 16, _mm512_fmadd_ps(m1, vscale, _mm512_sub_ps(a1, b1)));
        _mm512_storeu_ps(out_audio + i + 32, _mm512_fmadd_ps(m2, vscale, _mm512_sub_ps(a2, b2)));
        _mm512_storeu_ps(out_audio + i + 48, _mm512_fmadd_ps(m3, vscale, _mm512_sub_ps(a3, b3)));
    }
    for (; i + 16 <= n; i += 16) {
        __m512 a0 = _mm512_loadu_ps(audio + i);
        __m512 b0 = _mm512_load_ps(band + i);
        __m512 m0 = _mm512_loadu_ps(mod_dst + i);
        _mm512_storeu_ps(out_audio + i, _mm512_fmadd_ps(m0, vscale, _mm512_sub_ps(a0, b0)));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256 vscale = _mm256_set1_ps(scale);
    for (; i + 32 <= n; i += 32) {
        __m256 a0 = _mm256_loadu_ps(audio + i),      a1 = _mm256_loadu_ps(audio + i + 8);
        __m256 a2 = _mm256_loadu_ps(audio + i + 16), a3 = _mm256_loadu_ps(audio + i + 24);
        __m256 b0 = _mm256_load_ps(band + i),        b1 = _mm256_load_ps(band + i + 8);
        __m256 b2 = _mm256_load_ps(band + i + 16),   b3 = _mm256_load_ps(band + i + 24);
        __m256 m0 = _mm256_loadu_ps(mod_dst + i),    m1 = _mm256_loadu_ps(mod_dst + i + 8);
        __m256 m2 = _mm256_loadu_ps(mod_dst + i + 16), m3 = _mm256_loadu_ps(mod_dst + i + 24);

        _mm256_storeu_ps(out_audio + i,      _mm256_fmadd_ps(m0, vscale, _mm256_sub_ps(a0, b0)));
        _mm256_storeu_ps(out_audio + i + 8,  _mm256_fmadd_ps(m1, vscale, _mm256_sub_ps(a1, b1)));
        _mm256_storeu_ps(out_audio + i + 16, _mm256_fmadd_ps(m2, vscale, _mm256_sub_ps(a2, b2)));
        _mm256_storeu_ps(out_audio + i + 24, _mm256_fmadd_ps(m3, vscale, _mm256_sub_ps(a3, b3)));
    }
    for (; i + 8 <= n; i += 8) {
        __m256 a0 = _mm256_loadu_ps(audio + i);
        __m256 b0 = _mm256_load_ps(band + i);
        __m256 m0 = _mm256_loadu_ps(mod_dst + i);
        _mm256_storeu_ps(out_audio + i, _mm256_fmadd_ps(m0, vscale, _mm256_sub_ps(a0, b0)));
    }
#endif
    for (; i < n; ++i) {
        out_audio[i] = (audio[i] - band[i]) + mod_dst[i] * scale;
    }

    free(mod_raw);
    free(band_raw);
    return 0;
}
