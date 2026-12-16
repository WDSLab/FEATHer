/*
 * FEATHer v1 forward, mirroring baselines/FEATHer_v1/FEATHer.py:
 *   RevIN (FV1_NORM) -> in_proj Linear(D, D) -> bands (conv k=1 | k=3 | k=5 | AvgPool4 + linear upsampling)
 *   -> per band the temporal kernel (in_proj D->S, K-tap conv with padding K-1 cut to L, out_proj S->D)
 *   -> FFT gate (|rfft| -> channel mean -> Conv1d k=5 -> mean -> softmax) -> weighted sum
 *   -> head (residual + per-channel aggregation conv, per-phase Linear(n, m)) -> RevIN^-1.
 *
 * MEMORY = ORDER ONLY (deployment/README.md, the same rule as every port; nothing is computed twice).
 * The model mixes channels, so three things cannot be one channel wide:
 *   s_A   x_norm, (L, D) - only with RevIN (without it x_norm is the caller's window).  Both the gate (columns)
 *         and in_proj (rows) read it.
 *   the bottleneck between the temporal kernel and the head, held for every time step.  Two cuts, the smaller
 *   one chosen at build time (FV1_HID):
 *     0  the kernel's state, (bands, L, S): out_proj and the gated sum then run one channel at a time
 *     1  the gated sum, (L, D): the kernel's conv then keeps only its last K rows per band
 *   the gate's magnitudes, (L/2+1, D): written into s_A when it is free (RevIN, cut 0: the gate runs last and
 *         each column is dead once transformed), else into the work buffer before anything else uses it.
 * Everything before the temporal kernel runs as a stream over time: x_proj is never held (the convs keep 5
 * rows, the pooling 4 pooled rows), each band's row goes into the kernel as soon as its inputs exist.
 */
#include <math.h>

#include "feather_v1_infer.h"
#include "mcu_pt.h"
#include "feather_v1_weights.h"    /* generated: golden/feather_v1_weights.h */
#include "mcu_rfft96_plan.h"       /* generated: golden/mcu_rfft96_plan.h (export/pocket_plan.py) */

_Static_assert(FV1_H == FV1_H_GEN, "FV1_H does not match the exported weights - re-run export_golden_feather_v1.py --pred_len");
_Static_assert(FV1_D == FV1_D_GEN, "FV1_D does not match the exported weights - re-run export_golden_feather_v1.py --d_model");
_Static_assert(FV1_L == FV1_L_GEN && FV1_L == 96, "the gate's FFT plan is the 96-point one");
_Static_assert(FV1_L % FV1_P == 0 && FV1_H % FV1_P == 0, "the period must divide L and H");
_Static_assert(FV1_NB >= 2 && FV1_NB <= 4 && FV1_K >= 1 && FV1_K <= FV1_L && FV1_S >= 1, "num_bands 2..4, kernel 1..L");
_Static_assert((FV1_L * FV1_D) % 32 == 0, "the band sum's cascade shape (mcu_pt.c)");

#define FV1_NF (FV1_L / 2 + 1)              /* rfft bins */
#define FV1_LP (FV1_L / 4)                  /* pooled length */
#define FV1_N  (FV1_L / FV1_P)
#define FV1_M  (FV1_H / FV1_P)
#define FV1_AK (2 * (FV1_P / 2) + 1)        /* the head's aggregation kernel */
#define FV1_BL (FV1_NB - 1)                 /* bands: 0 POINT, [HIGH,] [MID,] last LOW */
#define FV1_BM (FV1_NB - 2)
#define FV1_BH 1

#define FV1_MAX2(a, b) ((a) > (b) ? (a) : (b))
#define FV1_XR (FV1_NB >= 3 ? 5 : 1)        /* rows of x_proj the band convs read */
#define FV1_STREAM ((FV1_XR + 4) * FV1_D)   /* + 4 pooled rows */
#define FV1_YN (FV1_NB * FV1_L * FV1_S)
#define FV1_RN (FV1_NB * FV1_K * FV1_S)
#define FV1_GN (2 * FV1_L + FV1_NF * FV1_D) /* gate: FFT data + FFT work + magnitudes */
#define FV1_WY (FV1_NORM ? FV1_YN + FV1_MAX2(FV1_STREAM, 2 * FV1_L)                                        \
                         : FV1_MAX2(FV1_GN, FV1_YN + FV1_MAX2(FV1_STREAM, 2 * FV1_L)))
#define FV1_WH FV1_MAX2(FV1_GN, FV1_L * FV1_D + FV1_RN + FV1_MAX2(FV1_STREAM + FV1_S, 2 * FV1_L))
#define FV1_HID (FV1_WH < FV1_WY)
#define FV1_GATE_LAST (FV1_NORM && !FV1_HID)

#if FV1_NORM
static float s_A[FV1_L * FV1_D];
static float s_mean[FV1_D], s_std[FV1_D];
#endif
static float s_W[FV1_HID ? FV1_WH : FV1_WY];
static float s_g[FV1_NB];
#define s_Y  s_W                                            /* cut 0: the kernel's state (band, t, s) */
#define s_HD s_W                                            /* cut 1: the gated sum (t, d) */
#define s_RG (s_W + FV1_L * FV1_D)                          /* cut 1: per band the last K rows of the state */
#define s_T  (s_W + (FV1_HID ? FV1_L * FV1_D + FV1_RN : FV1_YN))   /* stream rows / the channel's two columns */

#ifdef FV1_CAPTURE_STAGES
float fv1_st_gate[FV1_NB];
float fv1_st_hid[FV1_D * FV1_L];
float fv1_st_hagg[FV1_D * FV1_L];
#endif

/* ------------------------------------------------------------------ gate
 * xn (L, D) is read one column at a time; mags (NF, D) may be xn itself (a column is dead once transformed). */
static void fv1_gate(const float *xn, float *fft, float *work, float *mags)
{
    _Static_assert(FV1_D >= FV1_NB, "the gate keeps NB x NF values where the NF x D magnitudes were");
    const float zero = mcu_rt(0.0f);
    for (int d = 0; d < FV1_D; ++d) {
        for (int t = 0; t < FV1_L; ++t)
            fft[t] = xn[t * FV1_D + d];
        pk_rfft_forward(&MCU_RFFT96_F, fft, work, 1.0f);     /* r0 r1 i1 r2 i2 ... r48 */
        /* |.| of every bin, the two real ones (imaginary part 0, read at run time) included */
        const float im0 = mcu_rt(0.0f), imn = mcu_rt(0.0f);
        mags[d] = sqrtf(fft[0] * fft[0] + im0 * im0);
        for (int f = 1; f < FV1_NF - 1; ++f)
            mags[f * FV1_D + d] = sqrtf(fft[2 * f - 1] * fft[2 * f - 1] + fft[2 * f] * fft[2 * f]);
        mags[(FV1_NF - 1) * FV1_D + d] = sqrtf(fft[FV1_L - 1] * fft[FV1_L - 1] + imn * imn);
    }
    {                                                        /* mag.mean(dim=2) */
        const int shape[3] = {1, FV1_NF, FV1_D}, stride[3] = {FV1_NF * FV1_D, FV1_D, 1};
        pt_mean(mags, fft, 3, shape, stride, 1u << 2);
    }
    /* Conv1d(1, NB, 5, padding 2), then the mean over the bins.  The conv input (1, 1, NF) comes from a permute with
     * strides (NF, 1, 1), which PyTorch reads as channels-last, so the conv output lies bin by bin (f, b) and the
     * mean adds it up in that layout.  mags is free after the channel mean. */
    float z[FV1_NB];
    (void)work;
    for (int b = 0; b < FV1_NB; ++b)
        for (int f = 0; f < FV1_NF; ++f) {
            float acc = FV1_B_G[b];
            for (int j = 0; j < 5; ++j) {
                const int s = f + j - 2;
                acc += FV1_W_G[b * 5 + j] * ((s >= 0 && s < FV1_NF) ? fft[s] : zero);
            }
            mags[f * FV1_NB + b] = acc;
        }
    {
        const int shape[4] = {1, FV1_NB, 1, FV1_NF}, stride[4] = {FV1_NB * FV1_NF, 1, FV1_NB * FV1_NF, FV1_NB};
        pt_mean(mags, z, 4, shape, stride, (1u << 2) | (1u << 3));
    }
    pt_softmax(z, s_g, 1, FV1_NB);
#ifdef FV1_CAPTURE_STAGES
    for (int b = 0; b < FV1_NB; ++b) fv1_st_gate[b] = s_g[b];
#endif
}

/* ------------------------------------------------------------------ temporal kernel, one band row at a time
 * open: the row of the state that band b's step t goes to; add: in_proj, one channel's value; close: cut 1 runs
 * the conv on the rows kept, then out_proj and the gated sum for this step. */
static float *fv1_z_open(int b, int t)
{
#if FV1_HID
    float *z = s_RG + (b * FV1_K + t % FV1_K) * FV1_S;
#else
    float *z = s_Y + (b * FV1_L + t) * FV1_S;
#endif
    for (int s = 0; s < FV1_S; ++s) z[s] = 0.0f;
    return z;
}

static inline void fv1_z_add(float *z, int e, float f)
{
    for (int s = 0; s < FV1_S; ++s)
        z[s] += FV1_W_DIN[s * FV1_D + e] * f;
}

static void fv1_z_close(int b, int t)
{
#if FV1_HID
    const float zero = mcu_rt(0.0f);
    const float *rg = s_RG + b * FV1_K * FV1_S;
    float *ys = s_T + FV1_STREAM;
    /* u = 0: output t.  After the last step also the K-1 outputs PyTorch computes and cuts off ([:, :, :L]). */
    const int last = (t == FV1_L - 1) ? FV1_K - 1 : 0;
    for (int u = 0; u <= last; ++u) {
        for (int s = 0; s < FV1_S; ++s) {
            float acc = 0.0f;
            for (int j = 0; j < FV1_K; ++j) {
                const int i = t + u - FV1_K + 1 + j;
                acc += FV1_W_DK[s * FV1_K + j] * ((i >= 0 && i < FV1_L) ? rg[(i % FV1_K) * FV1_S + s] : zero);
            }
            if (u) mcu_drop(acc);
            else ys[s] = acc;
        }
    }
    for (int d = 0; d < FV1_D; ++d) {
        float o = 0.0f;
        for (int s = 0; s < FV1_S; ++s)
            o += FV1_W_DOUT[d * FV1_S + s] * ys[s];
        s_HD[t * FV1_D + d] += s_g[b] * o;
    }
#else
    (void)b; (void)t;
#endif
}

#if !FV1_HID
/* cut 0: the conv in place, last output first (output t reads the state at t-K+1 .. t) */
static void fv1_dtk_inplace(void)
{
    const float zero = mcu_rt(0.0f);
    for (int b = 0; b < FV1_NB; ++b)
        for (int s = 0; s < FV1_S; ++s) {
            float *col = s_Y + b * FV1_L * FV1_S + s;
            for (int tau = FV1_L + FV1_K - 2; tau >= 0; --tau) {
                float acc = 0.0f;
                for (int j = 0; j < FV1_K; ++j) {
                    const int i = tau - FV1_K + 1 + j;
                    acc += FV1_W_DK[s * FV1_K + j] * ((i >= 0 && i < FV1_L) ? col[i * FV1_S] : zero);
                }
                if (tau >= FV1_L) mcu_drop(acc);             /* computed by PyTorch, then cut off */
                else col[tau * FV1_S] = acc;
            }
        }
}
#endif

#if FV1_NB >= 3
/* one step t of a conv band (zero padding multiplied like any sample), into the temporal kernel */
static void fv1_conv_band(int b, int t, const float *xr, const float *w, const float *bias, int k)
{
    const float zero = mcu_rt(0.0f);
    const int pad = k / 2;
    float *z = fv1_z_open(b, t);
    for (int e = 0; e < FV1_D; ++e) {
        float acc = bias[e];
        for (int j = 0; j < k; ++j) {
            const int s = t + j - pad;
            acc += w[e * k + j] * ((s >= 0 && s < FV1_L) ? xr[(s % FV1_XR) * FV1_D + e] : zero);
        }
        fv1_z_add(z, e, acc);
    }
    fv1_z_close(b, t);
}
#endif

/* ------------------------------------------------------------------ in_proj -> bands -> temporal kernel, over time
 * Step r makes row r of x_proj; a band's step t runs when its inputs exist: POINT at r = t, HIGH at t + 1,
 * MID at t + 2, LOW at t + 7 (its two pooled rows) - in the order PyTorch stacks the bands. */
static void fv1_front(const float *xn)
{
    float *xr = s_T;                            /* the last FV1_XR rows of x_proj */
    float *pl = s_T + FV1_XR * FV1_D;           /* 4 pooled rows */
    const float zero = mcu_rt(0.0f), n4 = mcu_rt(4.0f);
    const float sc = mcu_rt((float)FV1_LP) / mcu_rt((float)FV1_L);
#if FV1_HID
    for (int i = 0; i < FV1_L * FV1_D; ++i) s_HD[i] = zero;
#endif
    for (int r = 0; r < FV1_L + 7; ++r) {
        if (r < FV1_L) {
            float *xp = xr + (r % FV1_XR) * FV1_D;
            const float *row = xn + r * FV1_D;
            for (int e = 0; e < FV1_D; ++e) {
                float acc = FV1_B_IN[e];
                for (int d = 0; d < FV1_D; ++d)
                    acc += FV1_W_IN[e * FV1_D + d] * row[d];
                xp[e] = acc;
            }
            float *pa = pl + ((r / 4) % 4) * FV1_D;          /* AvgPool1d(4): ATen output = 0, then += sum / 4 */
            if (r % 4 == 0)
                for (int e = 0; e < FV1_D; ++e) pa[e] = 0.0f;
            for (int e = 0; e < FV1_D; ++e) pa[e] += xp[e];
            if (r % 4 == 3)
                for (int e = 0; e < FV1_D; ++e) pa[e] = zero + pa[e] / n4;
            float *z = fv1_z_open(0, r);                     /* POINT: conv k = 1 */
            for (int e = 0; e < FV1_D; ++e) {
                float acc = FV1_B_CP[e];
                acc += FV1_W_CP[e] * xp[e];
                fv1_z_add(z, e, acc);
            }
            fv1_z_close(0, r);
        }
#if FV1_NB == 4
        if (r >= 1 && r - 1 < FV1_L) fv1_conv_band(FV1_BH, r - 1, xr, FV1_W_CH, FV1_B_CH, 3);
#endif
#if FV1_NB >= 3
        if (r >= 2 && r - 2 < FV1_L) fv1_conv_band(FV1_BM, r - 2, xr, FV1_W_CM, FV1_B_CM, 5);
#endif
        if (r >= 7) {                                        /* LOW: upsample_linear1d, align_corners = False */
            const int t = r - 7;
            float p = sc * ((float)t + 0.5f) - 0.5f;
            if (p < 0.0f) p = 0.0f;
            int i0 = (int)floorf(p);
            if (i0 > FV1_LP - 1) i0 = FV1_LP - 1;
            float l1 = p - (float)i0;
            l1 = l1 < 0.0f ? 0.0f : l1;
            l1 = 1.0f < l1 ? 1.0f : l1;
            const float l0 = 1.0f - l1;
            const int i1 = (i0 + 1 < FV1_LP) ? i0 + 1 : FV1_LP - 1;
            const float *p0 = pl + (i0 % 4) * FV1_D, *p1 = pl + (i1 % 4) * FV1_D;
            float *z = fv1_z_open(FV1_BL, t);
            for (int e = 0; e < FV1_D; ++e)
                fv1_z_add(z, e, p0[e] * l0 + p1[e] * l1);
            fv1_z_close(FV1_BL, t);
        }
    }
}

/* ------------------------------------------------------------------ everything shared by the channels */
static void fv1_shared(const float *x)
{
#if FV1_NORM
    pt_mean_t(x, s_mean, FV1_L, FV1_D);                      /* x.mean(1), torch.var(x, 1, unbiased=False): mcu_pt.c */
    pt_var(x, s_std, FV1_D, 1, FV1_L, FV1_D, 0);
    for (int d = 0; d < FV1_D; ++d)
        s_std[d] = sqrtf(s_std[d] + 1e-5f);
    for (int t = 0; t < FV1_L; ++t)
        for (int d = 0; d < FV1_D; ++d)
            s_A[t * FV1_D + d] = (x[t * FV1_D + d] - s_mean[d]) / s_std[d];
    const float *xn = s_A;
#else
    const float *xn = x;
#endif
#if FV1_GATE_LAST
    fv1_front(xn);
    fv1_dtk_inplace();
    fv1_gate(xn, s_T, s_T + FV1_L, s_A);
#else
    fv1_gate(xn, s_W, s_W + FV1_L, s_W + 2 * FV1_L);
    fv1_front(xn);
#if !FV1_HID
    fv1_dtk_inplace();
#endif
#endif
}

/* ------------------------------------------------------------------ one channel: gated sum -> head */
static void fv1_channel(int d, float *yd, int ys, mcu_emit_fn emit)
{
    const float zero = mcu_rt(0.0f);
    float *col = s_T, *hag = s_T + FV1_L;
    /* (g * bands).sum(dim=1) = SumKernel's outer sum (mcu_pt.c): per value 0 + p_0 + .. + p_NB-1, the three empty
     * cascade levels, then the store into the zeroed output */
    for (int t = 0; t < FV1_L; ++t) {
#if FV1_HID
        const float acc = s_HD[t * FV1_D + d];
#else
        float acc = zero;
        for (int b = 0; b < FV1_NB; ++b) {
            const float *yr = s_Y + (b * FV1_L + t) * FV1_S;
            float o = 0.0f;
            for (int s = 0; s < FV1_S; ++s)
                o += FV1_W_DOUT[d * FV1_S + s] * yr[s];
            acc += s_g[b] * o;
        }
#endif
        col[t] = zero + (((acc + zero) + zero) + zero);
    }
    const int pad = FV1_AK / 2;                              /* h + agg_conv(h) */
    for (int t = 0; t < FV1_L; ++t) {
        float acc = 0.0f;
        for (int j = 0; j < FV1_AK; ++j) {
            const int s = t + j - pad;
            acc += FV1_W_AGG[d * FV1_AK + j] * ((s >= 0 && s < FV1_L) ? col[s] : zero);
        }
        hag[t] = acc + col[t];
    }
#ifdef FV1_CAPTURE_STAGES
    for (int t = 0; t < FV1_L; ++t) {
        fv1_st_hid[d * FV1_L + t] = col[t];
        fv1_st_hagg[d * FV1_L + t] = hag[t];
    }
#endif
    for (int ph = 0; ph < FV1_P; ++ph)                       /* per phase Linear(n, m), then RevIN^-1 */
        for (int om = 0; om < FV1_M; ++om) {
            float acc = 0.0f;
            for (int in = 0; in < FV1_N; ++in)
                acc += FV1_W_BB[om * FV1_N + in] * hag[in * FV1_P + ph];
#if FV1_NORM
            acc = acc * s_std[d] + s_mean[d];
#endif
            MCU_OUT(yd, ys, emit, d, om * FV1_P + ph, acc);
        }
}

static void fv1_run(const float *x, float *y, int d0, int d1, int ys, mcu_emit_fn emit)
{
    for (int d = d0; d < d1; ++d) {
        if (d == 0)
            fv1_shared(x);
        fv1_channel(d, y ? ((ys == 1) ? y : y + d) : 0, ys, emit);
    }
}

void feather_v1_forward(const float *x, float *y) { fv1_run(x, y, 0, FV1_D, FV1_D, 0); }
void feather_v1_forward_ch(const float *x, int d, float *yc) { fv1_run(x, yc, d, d + 1, 1, 0); }
void feather_v1_forward_emit(const float *x, int d, mcu_emit_fn emit) { fv1_run(x, 0, d, d + 1, 1, emit); }
