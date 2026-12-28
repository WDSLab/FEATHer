/* DiPE-Linear forward (timeprophet/models/DiPE.py, eval mode, router temperature 1), written like the other ports
 * here: float32, weights in RAM, one static buffer per intermediate tensor, direct O(N^2) DFT. */
#include "dipe.h"
#include "../../common/fmath.h"

/* Weights (complex = real + imaginary array) */
static float w_freq[NUM_EXPERTS][FW_LEN];
static float w_time[NUM_EXPERTS][SEQ_LEN];
static float w_exp_re[NUM_EXPERTS][FREQ_LEN];
static float w_exp_im[NUM_EXPERTS][FREQ_LEN];
static float b_exp_re[NUM_EXPERTS][FREQ_LEN];
static float b_exp_im[NUM_EXPERTS][FREQ_LEN];
#if NUM_EXPERTS > 1
static float w_route[NUM_EXPERTS][D_MODEL];
#endif

/* Working memory */
#if USE_REVIN
static float buf_norm[SEQ_LEN][D_MODEL];
static float means[D_MODEL];
static float stdev[D_MODEL];
#endif
static float spec_re[FW_LEN][D_MODEL];
static float spec_im[FW_LEN][D_MODEL];
static float buf_filt[SEQ_LEN][D_MODEL];
static float buf_pad[TIME_LEN][D_MODEL];
static float conv_re[FREQ_LEN][D_MODEL];
static float conv_im[FREQ_LEN][D_MODEL];
static float buf_conv[TIME_LEN][D_MODEL];
#if NUM_EXPERTS > 1
static float rank[NUM_EXPERTS][D_MODEL];
static float mix_freq[FW_LEN][D_MODEL];
static float mix_time[SEQ_LEN][D_MODEL];
static float mix_w_re[FREQ_LEN][D_MODEL];
static float mix_w_im[FREQ_LEN][D_MODEL];
static float mix_b_re[FREQ_LEN][D_MODEL];
static float mix_b_im[FREQ_LEN][D_MODEL];
#endif

/* Random init (the ports here measure memory, not accuracy) */
static uint32_t rand_state = 24680;
static float rand_float(void) {
    rand_state = rand_state * 1103515245u + 12345u;
    return ((float)(rand_state & 0x7FFF) / 32768.0f - 0.5f) * 0.1f;
}

void dipe_init(void) {
    int e, i;
    for (e = 0; e < NUM_EXPERTS; e++) {
        for (i = 0; i < FW_LEN; i++) w_freq[e][i] = 1.0f + rand_float();
        for (i = 0; i < SEQ_LEN; i++) w_time[e][i] = 1.0f + rand_float();
        for (i = 0; i < FREQ_LEN; i++) w_exp_re[e][i] = rand_float();
        for (i = 0; i < FREQ_LEN; i++) w_exp_im[e][i] = rand_float();
        for (i = 0; i < FREQ_LEN; i++) b_exp_re[e][i] = rand_float();
        for (i = 0; i < FREQ_LEN; i++) b_exp_im[e][i] = rand_float();
    }
#if NUM_EXPERTS > 1
    for (e = 0; e < NUM_EXPERTS; e++)
        for (i = 0; i < D_MODEL; i++) w_route[e][i] = rand_float() * 20.0f;
#endif
}

void dipe_forward(const float input[SEQ_LEN][D_MODEL],
                  float output[PRED_LEN][D_MODEL]) {
    int t, d, k;

#if USE_REVIN
    for (d = 0; d < D_MODEL; d++) {
        float sum = 0.0f, sq = 0.0f;
        for (t = 0; t < SEQ_LEN; t++) sum += input[t][d];
        means[d] = sum / SEQ_LEN;
        for (t = 0; t < SEQ_LEN; t++) {
            float diff = input[t][d] - means[d];
            sq += diff * diff;
        }
        stdev[d] = f_sqrt(sq / (SEQ_LEN - 1));
        if (stdev[d] < 1e-7f) stdev[d] = 1e-7f;
        for (t = 0; t < SEQ_LEN; t++) buf_norm[t][d] = (input[t][d] - means[d]) / stdev[d];
    }
    const float (*x)[D_MODEL] = buf_norm;
#else
    const float (*x)[D_MODEL] = input;
#endif

#if NUM_EXPERTS > 1
    /* router: softmax over the experts, then one mixed weight set per channel */
    for (d = 0; d < D_MODEL; d++) {
        float top = w_route[0][d], total = 0.0f;
        for (k = 1; k < NUM_EXPERTS; k++) if (w_route[k][d] > top) top = w_route[k][d];
        for (k = 0; k < NUM_EXPERTS; k++) { rank[k][d] = f_exp(w_route[k][d] - top); total += rank[k][d]; }
        for (k = 0; k < NUM_EXPERTS; k++) rank[k][d] /= total;
        for (t = 0; t < FW_LEN; t++) {
            float s = 0.0f;
            for (k = 0; k < NUM_EXPERTS; k++) s += w_freq[k][t] * rank[k][d];
            mix_freq[t][d] = s;
        }
        for (t = 0; t < SEQ_LEN; t++) {
            float s = 0.0f;
            for (k = 0; k < NUM_EXPERTS; k++) s += w_time[k][t] * rank[k][d];
            mix_time[t][d] = s;
        }
        for (t = 0; t < FREQ_LEN; t++) {
            float wr = 0.0f, wi = 0.0f, br = 0.0f, bi = 0.0f;
            for (k = 0; k < NUM_EXPERTS; k++) {
                wr += w_exp_re[k][t] * rank[k][d]; wi += w_exp_im[k][t] * rank[k][d];
                br += b_exp_re[k][t] * rank[k][d]; bi += b_exp_im[k][t] * rank[k][d];
            }
            mix_w_re[t][d] = wr; mix_w_im[t][d] = wi; mix_b_re[t][d] = br; mix_b_im[t][d] = bi;
        }
    }
#define W_FREQ(k, d)  mix_freq[k][d]
#define W_TIME(t, d)  mix_time[t][d]
#define W_RE(k, d)    mix_w_re[k][d]
#define W_IM(k, d)    mix_w_im[k][d]
#define B_RE(k, d)    mix_b_re[k][d]
#define B_IM(k, d)    mix_b_im[k][d]
#else
#define W_FREQ(k, d)  w_freq[0][k]
#define W_TIME(t, d)  w_time[0][t]
#define W_RE(k, d)    w_exp_re[0][k]
#define W_IM(k, d)    w_exp_im[0][k]
#define B_RE(k, d)    b_exp_re[0][k]
#define B_IM(k, d)    b_exp_im[0][k]
#endif

    /* static frequency weight: rfft -> weight -> irfft (length SEQ_LEN) */
    for (d = 0; d < D_MODEL; d++)
        for (k = 0; k < FW_LEN; k++) {
            float re = 0.0f, im = 0.0f;
            for (t = 0; t < SEQ_LEN; t++) {
                float a = f_angle(k, t, SEQ_LEN);
                re += x[t][d] * f_cos(a);
                im -= x[t][d] * f_sin(a);
            }
            spec_re[k][d] = re * W_FREQ(k, d);
            spec_im[k][d] = im * W_FREQ(k, d);
        }
    for (d = 0; d < D_MODEL; d++)
        for (t = 0; t < SEQ_LEN; t++) {
            float sum = spec_re[0][d] + ((t & 1) ? -spec_re[FW_LEN - 1][d] : spec_re[FW_LEN - 1][d]);
            for (k = 1; k < FW_LEN - 1; k++) {
                float a = f_angle(k, t, SEQ_LEN);
                sum += 2.0f * (spec_re[k][d] * f_cos(a) - spec_im[k][d] * f_sin(a));
            }
            /* static time weight */
            buf_filt[t][d] = sum / SEQ_LEN * W_TIME(t, d);
        }

    /* expert: zero-pad to TIME_LEN, rfft, weight and bias, irfft, keep the forecast part */
    for (d = 0; d < D_MODEL; d++)
        for (t = 0; t < TIME_LEN; t++)
            buf_pad[t][d] = (t >= PAD_LEN && t < PAD_LEN + SEQ_LEN) ? buf_filt[t - PAD_LEN][d] : 0.0f;
    for (d = 0; d < D_MODEL; d++)
        for (k = 0; k < FREQ_LEN; k++) {
            float re = 0.0f, im = 0.0f;
            for (t = PAD_LEN; t < PAD_LEN + SEQ_LEN; t++) {
                float a = f_angle(k, t, TIME_LEN);
                re += buf_pad[t][d] * f_cos(a);
                im -= buf_pad[t][d] * f_sin(a);
            }
            conv_re[k][d] = re * W_RE(k, d) - im * W_IM(k, d) + B_RE(k, d);
            conv_im[k][d] = re * W_IM(k, d) + im * W_RE(k, d) + B_IM(k, d);
        }
    for (d = 0; d < D_MODEL; d++)
        for (t = 0; t < TIME_LEN; t++) {                 /* TIME_LEN is odd: no Nyquist bin */
            float sum = conv_re[0][d];
            for (k = 1; k < FREQ_LEN; k++) {
                float a = f_angle(k, t, TIME_LEN);
                sum += 2.0f * (conv_re[k][d] * f_cos(a) - conv_im[k][d] * f_sin(a));
            }
            buf_conv[t][d] = sum / TIME_LEN;
        }

    for (t = 0; t < PRED_LEN; t++)
        for (d = 0; d < D_MODEL; d++) {
            float y = buf_conv[TIME_LEN - PAD_LEN - PRED_LEN + t][d];
#if USE_REVIN
            y = y * stdev[d] + means[d];
#endif
            output[t][d] = y;
        }
}

uint32_t dipe_get_weights_size(void) {
    return sizeof(w_freq) + sizeof(w_time) + sizeof(w_exp_re) + sizeof(w_exp_im)
         + sizeof(b_exp_re) + sizeof(b_exp_im)
#if NUM_EXPERTS > 1
         + sizeof(w_route)
#endif
         ;
}

uint32_t dipe_get_working_memory(void) {
    return sizeof(spec_re) + sizeof(spec_im) + sizeof(buf_filt) + sizeof(buf_pad)
         + sizeof(conv_re) + sizeof(conv_im) + sizeof(buf_conv)
#if USE_REVIN
         + sizeof(buf_norm) + sizeof(means) + sizeof(stdev)
#endif
#if NUM_EXPERTS > 1
         + sizeof(rank) + sizeof(mix_freq) + sizeof(mix_time)
         + sizeof(mix_w_re) + sizeof(mix_w_im) + sizeof(mix_b_re) + sizeof(mix_b_im)
#endif
         ;
}
