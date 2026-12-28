#include "fits.h"
#include "../../common/fmath.h"

/* FITS (FITS-main/models/FITS.py): RIN -> rfft, keep CUT_FREQ bins -> complex Linear(CUT_FREQ, UP_FREQ) with bias
   (one per channel when INDIVIDUAL) -> zero padding -> irfft of length L + H -> last H steps */

#if INDIVIDUAL
#define N_LAYERS D_MODEL
#else
#define N_LAYERS 1
#endif

/* Weights */
static float w_real[N_LAYERS][UP_FREQ][CUT_FREQ];
static float w_imag[N_LAYERS][UP_FREQ][CUT_FREQ];
static float b_real[N_LAYERS][UP_FREQ];
static float b_imag[N_LAYERS][UP_FREQ];

/* Working memory */
static float buf_norm[SEQ_LEN][D_MODEL];
static float spec_real[CUT_FREQ][D_MODEL];
static float spec_imag[CUT_FREQ][D_MODEL];
static float out_real[UP_FREQ][D_MODEL];
static float out_imag[UP_FREQ][D_MODEL];
static float buf_full_real[OUT_FREQ_LEN][D_MODEL];
static float buf_full_imag[OUT_FREQ_LEN][D_MODEL];
static float buf_output[OUT_LEN][D_MODEL];
static float means[D_MODEL];
static float stdev[D_MODEL];

static uint32_t rand_state = 77777;
static float rand_float(void) {
    rand_state = rand_state * 1103515245 + 12345;
    return ((float)(rand_state & 0x7FFF) / 32768.0f - 0.5f) * 0.1f;
}

void fits_init(void) {
    int l, o, i;
    for (l = 0; l < N_LAYERS; l++) {
        for (o = 0; o < UP_FREQ; o++)
            for (i = 0; i < CUT_FREQ; i++) {
                w_real[l][o][i] = rand_float();
                w_imag[l][o][i] = rand_float();
            }
        for (o = 0; o < UP_FREQ; o++) {
            b_real[l][o] = rand_float();
            b_imag[l][o] = rand_float();
        }
    }
}

void fits_forward(const float input[SEQ_LEN][D_MODEL],
                  float output[PRED_LEN][D_MODEL]) {
    int t, d, k, o, i;

    /* 1. RIN (unbiased variance + 1e-5) */
    for (d = 0; d < D_MODEL; d++) {
        float sum = 0.0f, sq = 0.0f;
        for (t = 0; t < SEQ_LEN; t++) sum += input[t][d];
        means[d] = sum / SEQ_LEN;
        for (t = 0; t < SEQ_LEN; t++) {
            float diff = input[t][d] - means[d];
            sq += diff * diff;
        }
        stdev[d] = f_sqrt(sq / (SEQ_LEN - 1) + 1e-5f);
    }
    for (t = 0; t < SEQ_LEN; t++)
        for (d = 0; d < D_MODEL; d++)
            buf_norm[t][d] = (input[t][d] - means[d]) / stdev[d];

    /* 2. rfft, the first CUT_FREQ bins */
    for (k = 0; k < CUT_FREQ; k++)
        for (d = 0; d < D_MODEL; d++) {
            float re = 0.0f, im = 0.0f;
            for (t = 0; t < SEQ_LEN; t++) {
                float a = f_angle(k, t, SEQ_LEN);
                re += buf_norm[t][d] * f_cos(a);
                im -= buf_norm[t][d] * f_sin(a);
            }
            spec_real[k][d] = re;
            spec_imag[k][d] = im;
        }

    /* 3. complex linear */
    for (d = 0; d < D_MODEL; d++) {
        int l = INDIVIDUAL ? d : 0;
        for (o = 0; o < UP_FREQ; o++) {
            float re = b_real[l][o], im = b_imag[l][o];
            for (i = 0; i < CUT_FREQ; i++) {
                re += spec_real[i][d] * w_real[l][o][i] - spec_imag[i][d] * w_imag[l][o][i];
                im += spec_real[i][d] * w_imag[l][o][i] + spec_imag[i][d] * w_real[l][o][i];
            }
            out_real[o][d] = re;
            out_imag[o][d] = im;
        }
    }

    /* 4. zero padding to the bins of a length L + H series */
    for (k = 0; k < OUT_FREQ_LEN; k++)
        for (d = 0; d < D_MODEL; d++) {
            buf_full_real[k][d] = k < UP_FREQ ? out_real[k][d] : 0.0f;
            buf_full_imag[k][d] = k < UP_FREQ ? out_imag[k][d] : 0.0f;
        }

    /* 5. irfft, n = L + H */
    for (t = 0; t < OUT_LEN; t++)
        for (d = 0; d < D_MODEL; d++) {
            float sum = buf_full_real[0][d];
            for (k = 1; k < OUT_FREQ_LEN - 1; k++) {
                float a = f_angle(k, t, OUT_LEN);
                sum += 2.0f * (buf_full_real[k][d] * f_cos(a) - buf_full_imag[k][d] * f_sin(a));
            }
            sum += (t % 2 ? -1.0f : 1.0f) * buf_full_real[OUT_FREQ_LEN - 1][d];
            buf_output[t][d] = sum / OUT_LEN;
        }

    /* 6. energy compensation, reverse RIN, last H steps */
    for (t = 0; t < PRED_LEN; t++)
        for (d = 0; d < D_MODEL; d++)
            output[t][d] = buf_output[SEQ_LEN + t][d] * LENGTH_RATIO * stdev[d] + means[d];
}

uint32_t fits_get_weights_size(void) {
    return sizeof(w_real) + sizeof(w_imag) + sizeof(b_real) + sizeof(b_imag);
}

uint32_t fits_get_working_memory(void) {
    return sizeof(buf_norm) + sizeof(spec_real) + sizeof(spec_imag)
         + sizeof(out_real) + sizeof(out_imag)
         + sizeof(buf_full_real) + sizeof(buf_full_imag)
         + sizeof(buf_output) + sizeof(means) + sizeof(stdev);
}
