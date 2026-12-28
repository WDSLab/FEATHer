#include "sparsetsf.h"

/* SparseTSF, MLP head (SparseTSF-main/models/SparseTSF.py, model_type = 'mlp'); the hidden layer is computed
   one segment at a time, as in the 2026-01 port */

/* Weights */
static float w_conv[CONV_K];
static float w_mlp1[HIDDEN_DIM][SEG_NUM_X];
static float b_mlp1[HIDDEN_DIM];
static float w_mlp2[SEG_NUM_Y][HIDDEN_DIM];
static float b_mlp2[SEG_NUM_Y];

/* Working memory */
static float buf_norm[SEQ_LEN][D_MODEL];
static float buf_conv[SEQ_LEN][D_MODEL];
static float buf_hidden[HIDDEN_DIM];
static float seq_mean[D_MODEL];

static uint32_t rand_state = 54321;
static float rand_float(void) {
    rand_state = rand_state * 1103515245 + 12345;
    return ((float)(rand_state & 0x7FFF) / 32768.0f - 0.5f) * 0.6f;
}

void sparsetsf_init(void) {
    int i, j;
    for (i = 0; i < CONV_K; i++)
        w_conv[i] = rand_float();
    for (i = 0; i < HIDDEN_DIM; i++)
        for (j = 0; j < SEG_NUM_X; j++)
            w_mlp1[i][j] = rand_float();
    for (i = 0; i < HIDDEN_DIM; i++)
        b_mlp1[i] = rand_float();
    for (i = 0; i < SEG_NUM_Y; i++)
        for (j = 0; j < HIDDEN_DIM; j++)
            w_mlp2[i][j] = rand_float();
    for (i = 0; i < SEG_NUM_Y; i++)
        b_mlp2[i] = rand_float();
}

void sparsetsf_forward(const float input[SEQ_LEN][D_MODEL],
                       float output[PRED_LEN][D_MODEL]) {
    int t, d, k, p, m, n, h;
    int half_k = CONV_K / 2;

    /* 1. subtract the mean of the window */
    for (d = 0; d < D_MODEL; d++) {
        float sum = 0.0f;
        for (t = 0; t < SEQ_LEN; t++) sum += input[t][d];
        seq_mean[d] = sum / SEQ_LEN;
    }
    for (t = 0; t < SEQ_LEN; t++)
        for (d = 0; d < D_MODEL; d++)
            buf_norm[t][d] = input[t][d] - seq_mean[d];

    /* 2. Conv1d (one shared kernel, zero padding, no bias) + residual */
    for (d = 0; d < D_MODEL; d++) {
        for (t = 0; t < SEQ_LEN; t++) {
            float sum = 0.0f;
            for (k = 0; k < CONV_K; k++) {
                int idx = t + k - half_k;
                if (idx >= 0 && idx < SEQ_LEN)
                    sum += buf_norm[idx][d] * w_conv[k];
            }
            buf_conv[t][d] = sum + buf_norm[t][d];
        }
    }

    /* 3. one shared MLP n -> HIDDEN_DIM -> m (ReLU) per phase of the period */
    for (d = 0; d < D_MODEL; d++) {
        for (p = 0; p < PERIOD_LEN; p++) {
            for (h = 0; h < HIDDEN_DIM; h++) {
                float sum = b_mlp1[h];
                for (n = 0; n < SEG_NUM_X; n++)
                    sum += buf_conv[n * PERIOD_LEN + p][d] * w_mlp1[h][n];
                buf_hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            for (m = 0; m < SEG_NUM_Y; m++) {
                float sum = b_mlp2[m];
                for (h = 0; h < HIDDEN_DIM; h++)
                    sum += buf_hidden[h] * w_mlp2[m][h];
                output[m * PERIOD_LEN + p][d] = sum + seq_mean[d];
            }
        }
    }
}

uint32_t sparsetsf_get_weights_size(void) {
    return sizeof(w_conv) + sizeof(w_mlp1) + sizeof(b_mlp1) + sizeof(w_mlp2) + sizeof(b_mlp2);
}

uint32_t sparsetsf_get_working_memory(void) {
    return sizeof(buf_norm) + sizeof(buf_conv) + sizeof(buf_hidden) + sizeof(seq_mean);
}
