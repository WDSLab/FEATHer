/* FEATHer forward (baselines/FEATHer/FEATHer.py), written like the other ports here: float32, weights in RAM,
 * static buffers, direct O(N^2) DFT.  Buffers follow models/lighter (one band at a time, summed into buf_hidden)
 * plus the parts that port leaves out: input projection, band filters, low-band pooling. */
#include "feather.h"
#include "../../common/fmath.h"

/* Weights */
static float w_in[D_MODEL][D_MODEL];
static float b_in[D_MODEL];
static float w_point[D_MODEL];
static float b_point[D_MODEL];
#if NUM_BANDS == 4
static float w_high[D_MODEL][3];
static float b_high[D_MODEL];
#endif
#if NUM_BANDS >= 3
static float w_mid[D_MODEL][5];
static float b_mid[D_MODEL];
#endif
static float w_in_proj[D_STATE][D_MODEL];
static float w_out_proj[D_MODEL][D_STATE];
static float w_kernel[D_STATE][KERNEL_SIZE];
static float w_gate_conv[NUM_BANDS][GATE_CONV_K];
static float w_gate_bias[NUM_BANDS];
static float w_agg_conv[D_MODEL][AGG_K];
static float w_backbone[N_PERIODS_OUT][N_PERIODS_IN];

/* Working memory */
static float buf_norm[SEQ_LEN][D_MODEL];
static float buf_xproj[SEQ_LEN][D_MODEL];
static float buf_band[SEQ_LEN][D_MODEL];
static float buf_low[SEQ_LEN / 4][D_MODEL];
static float buf_proj[SEQ_LEN][D_STATE];
static float buf_conv[SEQ_LEN][D_STATE];
static float buf_temp[SEQ_LEN][D_MODEL];
static float buf_hidden[SEQ_LEN][D_MODEL];
static float buf_agg[SEQ_LEN][D_MODEL];
static float buf_dft_mag[FREQ_LEN];
static float buf_gate[NUM_BANDS];
static float means[D_MODEL];
static float stdev[D_MODEL];

/* Random init (the ports here measure memory, not accuracy) */
static uint32_t rand_state = 13579;
static float rand_float(void) {
    rand_state = rand_state * 1103515245u + 12345u;
    return ((float)(rand_state & 0x7FFF) / 32768.0f - 0.5f) * 0.6f;
}

#define FILL1(a, n)     for (i = 0; i < (n); i++) a[i] = rand_float()
#define FILL2(a, n, m)  for (i = 0; i < (n); i++) for (j = 0; j < (m); j++) a[i][j] = rand_float()

void feather_init(void) {
    int i, j;
    FILL2(w_in, D_MODEL, D_MODEL); FILL1(b_in, D_MODEL);
    FILL1(w_point, D_MODEL); FILL1(b_point, D_MODEL);
#if NUM_BANDS == 4
    FILL2(w_high, D_MODEL, 3); FILL1(b_high, D_MODEL);
#endif
#if NUM_BANDS >= 3
    FILL2(w_mid, D_MODEL, 5); FILL1(b_mid, D_MODEL);
#endif
    FILL2(w_in_proj, D_STATE, D_MODEL);
    FILL2(w_out_proj, D_MODEL, D_STATE);
    FILL2(w_kernel, D_STATE, KERNEL_SIZE);
    FILL2(w_gate_conv, NUM_BANDS, GATE_CONV_K); FILL1(w_gate_bias, NUM_BANDS);
    FILL2(w_agg_conv, D_MODEL, AGG_K);
    FILL2(w_backbone, N_PERIODS_OUT, N_PERIODS_IN);
}

static void instance_norm(const float input[SEQ_LEN][D_MODEL]) {
    int t, d;
    for (d = 0; d < D_MODEL; d++) {
        float sum = 0.0f, sq = 0.0f;
        for (t = 0; t < SEQ_LEN; t++) sum += input[t][d];
        means[d] = sum / SEQ_LEN;
        for (t = 0; t < SEQ_LEN; t++) {
            float diff = input[t][d] - means[d];
            sq += diff * diff;
        }
        stdev[d] = f_sqrt(sq / SEQ_LEN + 1e-5f);
        for (t = 0; t < SEQ_LEN; t++) buf_norm[t][d] = (input[t][d] - means[d]) / stdev[d];
    }
}

/* gate: |rfft| averaged over channels -> conv (1 -> NUM_BANDS) -> mean -> softmax */
static void fft_gate(void) {
    int b, k, kk, t, d;
    for (k = 0; k < FREQ_LEN; k++) {
        float total = 0.0f;
        for (d = 0; d < D_MODEL; d++) {
            float re = 0.0f, im = 0.0f;
            for (t = 0; t < SEQ_LEN; t++) {
                float a = f_angle(k, t, SEQ_LEN);
                re += buf_norm[t][d] * f_cos(a);
                im -= buf_norm[t][d] * f_sin(a);
            }
            total += f_sqrt(re * re + im * im);
        }
        buf_dft_mag[k] = total / D_MODEL;
    }
    float top = 0.0f, total = 0.0f;
    for (b = 0; b < NUM_BANDS; b++) {
        float sum = 0.0f;
        for (k = 0; k < FREQ_LEN; k++)
            for (kk = 0; kk < GATE_CONV_K; kk++) {
                int idx = k + kk - GATE_CONV_K / 2;
                if (idx >= 0 && idx < FREQ_LEN) sum += buf_dft_mag[idx] * w_gate_conv[b][kk];
            }
        buf_gate[b] = sum / FREQ_LEN + w_gate_bias[b];
        if (b == 0 || buf_gate[b] > top) top = buf_gate[b];
    }
    for (b = 0; b < NUM_BANDS; b++) { buf_gate[b] = f_exp(buf_gate[b] - top); total += buf_gate[b]; }
    for (b = 0; b < NUM_BANDS; b++) buf_gate[b] /= total;
}

/* depthwise filter of buf_xproj with zero padding -> buf_band */
static void band_conv(const float *w, int stride, int K, const float *bias) {
    int t, d, k;
    for (t = 0; t < SEQ_LEN; t++)
        for (d = 0; d < D_MODEL; d++) {
            float sum = bias[d];
            for (k = 0; k < K; k++) {
                int idx = t + k - K / 2;
                if (idx >= 0 && idx < SEQ_LEN) sum += buf_xproj[idx][d] * w[d * stride + k];
            }
            buf_band[t][d] = sum;
        }
}

/* average pooling by 4, then linear interpolation back to SEQ_LEN (align_corners = False) -> buf_band */
static void band_low(void) {
    int t, d, n = SEQ_LEN / 4;
    for (t = 0; t < n; t++)
        for (d = 0; d < D_MODEL; d++)
            buf_low[t][d] = 0.25f * (buf_xproj[4 * t][d] + buf_xproj[4 * t + 1][d]
                                     + buf_xproj[4 * t + 2][d] + buf_xproj[4 * t + 3][d]);
    for (t = 0; t < SEQ_LEN; t++) {
        float src = ((float)t + 0.5f) * 0.25f - 0.5f;
        if (src < 0.0f) src = 0.0f;
        int i0 = (int)src, i1 = i0 + 1 < n ? i0 + 1 : n - 1;
        float lam = src - (float)i0;
        for (d = 0; d < D_MODEL; d++)
            buf_band[t][d] = (1.0f - lam) * buf_low[i0][d] + lam * buf_low[i1][d];
    }
}

/* buf_band -> buf_temp: in_proj, causal depthwise conv (padding K - 1, first SEQ_LEN outputs), out_proj */
static void dense_temporal_kernel(void) {
    int t, s, d, k;
    for (t = 0; t < SEQ_LEN; t++)
        for (s = 0; s < D_STATE; s++) {
            float sum = 0.0f;
            for (d = 0; d < D_MODEL; d++) sum += buf_band[t][d] * w_in_proj[s][d];
            buf_proj[t][s] = sum;
        }
    for (t = 0; t < SEQ_LEN; t++)
        for (s = 0; s < D_STATE; s++) {
            float sum = 0.0f;
            for (k = 0; k < KERNEL_SIZE; k++) {
                int idx = t + k - (KERNEL_SIZE - 1);
                if (idx >= 0) sum += buf_proj[idx][s] * w_kernel[s][k];
            }
            buf_conv[t][s] = sum;
        }
    for (t = 0; t < SEQ_LEN; t++)
        for (d = 0; d < D_MODEL; d++) {
            float sum = 0.0f;
            for (s = 0; s < D_STATE; s++) sum += buf_conv[t][s] * w_out_proj[d][s];
            buf_temp[t][d] = sum;
        }
}

static void add_band(int b) {
    int t, d;
    dense_temporal_kernel();
    for (t = 0; t < SEQ_LEN; t++)
        for (d = 0; d < D_MODEL; d++)
            buf_hidden[t][d] += buf_gate[b] * buf_temp[t][d];
}

static void sparse_period_kernel(float output[PRED_LEN][D_MODEL]) {
    int t, d, k, n, m, phase;
    for (t = 0; t < SEQ_LEN; t++)
        for (d = 0; d < D_MODEL; d++) {
            float sum = buf_hidden[t][d];
            for (k = 0; k < AGG_K; k++) {
                int idx = t + k - AGG_K / 2;
                if (idx >= 0 && idx < SEQ_LEN) sum += buf_hidden[idx][d] * w_agg_conv[d][k];
            }
            buf_agg[t][d] = sum;
        }
    for (d = 0; d < D_MODEL; d++)
        for (phase = 0; phase < PERIOD; phase++)
            for (m = 0; m < N_PERIODS_OUT; m++) {
                float sum = 0.0f;
                for (n = 0; n < N_PERIODS_IN; n++) sum += buf_agg[n * PERIOD + phase][d] * w_backbone[m][n];
                output[m * PERIOD + phase][d] = sum * stdev[d] + means[d];
            }
}

void feather_forward(const float input[SEQ_LEN][D_MODEL],
                     float output[PRED_LEN][D_MODEL]) {
    int t, d, j, b = 0;

    instance_norm(input);
    fft_gate();

    for (t = 0; t < SEQ_LEN; t++)
        for (d = 0; d < D_MODEL; d++) {
            float sum = b_in[d];
            for (j = 0; j < D_MODEL; j++) sum += buf_norm[t][j] * w_in[d][j];
            buf_xproj[t][d] = sum;
            buf_hidden[t][d] = 0.0f;
        }

    band_conv(w_point, 1, 1, b_point); add_band(b++);              /* POINT */
#if NUM_BANDS == 4
    band_conv(&w_high[0][0], 3, 3, b_high); add_band(b++);         /* HIGH */
#endif
#if NUM_BANDS >= 3
    band_conv(&w_mid[0][0], 5, 5, b_mid); add_band(b++);           /* MID */
#endif
    band_low(); add_band(b++);                                     /* LOW */

    sparse_period_kernel(output);
}

uint32_t feather_get_weights_size(void) {
    return sizeof(w_in) + sizeof(b_in) + sizeof(w_point) + sizeof(b_point)
#if NUM_BANDS == 4
         + sizeof(w_high) + sizeof(b_high)
#endif
#if NUM_BANDS >= 3
         + sizeof(w_mid) + sizeof(b_mid)
#endif
         + sizeof(w_in_proj) + sizeof(w_out_proj) + sizeof(w_kernel)
         + sizeof(w_gate_conv) + sizeof(w_gate_bias) + sizeof(w_agg_conv) + sizeof(w_backbone);
}

uint32_t feather_get_working_memory(void) {
    return sizeof(buf_norm) + sizeof(buf_xproj) + sizeof(buf_band) + sizeof(buf_low)
         + sizeof(buf_proj) + sizeof(buf_conv) + sizeof(buf_temp) + sizeof(buf_hidden) + sizeof(buf_agg)
         + sizeof(buf_dft_mag) + sizeof(buf_gate) + sizeof(means) + sizeof(stdev);
}
