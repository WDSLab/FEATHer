#include "dlinear.h"
#include "../../common/common.h"

/* DLinear: Linear_Seasonal + Linear_Trend */
/* Weights: [PRED_LEN][SEQ_LEN] × 2 = 96×96×2 = 18,432 floats = 73,728 bytes */
static float w_seasonal[PRED_LEN][SEQ_LEN];
static float w_trend[PRED_LEN][SEQ_LEN];

/* Working memory */
static float buf_seasonal[SEQ_LEN][D_MODEL];
static float buf_trend[SEQ_LEN][D_MODEL];
static float means[D_MODEL];

static uint32_t rand_state = 11111;
static float rand_float(void) {
    rand_state = rand_state * 1103515245 + 12345;
    return ((float)(rand_state & 0x7FFF) / 32768.0f - 0.5f) * 0.01f;
}

void dlinear_init(void) {
    int i, j;
    for (i = 0; i < PRED_LEN; i++)
        for (j = 0; j < SEQ_LEN; j++) {
            w_seasonal[i][j] = rand_float();
            w_trend[i][j] = rand_float();
        }
}

/* Moving average decomposition */
static void decompose(const float input[SEQ_LEN][D_MODEL]) {
    int t, d, k;
    int half_k = KERNEL_SIZE / 2;
    
    for (t = 0; t < SEQ_LEN; t++) {
        for (d = 0; d < D_MODEL; d++) {
            float sum = 0.0f;
            int count = 0;
            for (k = -half_k; k <= half_k; k++) {
                int idx = t + k;
                if (idx >= 0 && idx < SEQ_LEN) {
                    sum += input[idx][d];
                    count++;
                }
            }
            buf_trend[t][d] = sum / count;
            buf_seasonal[t][d] = input[t][d] - buf_trend[t][d];
        }
    }
}

void dlinear_forward(const float input[SEQ_LEN][D_MODEL],
                     float output[PRED_LEN][D_MODEL]) {
    int t, d, i;
    
    decompose(input);
    
    for (d = 0; d < D_MODEL; d++) {
        for (t = 0; t < PRED_LEN; t++) {
            float sum_s = 0.0f, sum_t = 0.0f;
            for (i = 0; i < SEQ_LEN; i++) {
                sum_s += buf_seasonal[i][d] * w_seasonal[t][i];
                sum_t += buf_trend[i][d] * w_trend[t][i];
            }
            output[t][d] = sum_s + sum_t;
        }
    }
}

uint32_t dlinear_get_weights_size(void) {
    return sizeof(w_seasonal) + sizeof(w_trend);
}

uint32_t dlinear_get_working_memory(void) {
    return sizeof(buf_seasonal) + sizeof(buf_trend) + sizeof(means);
}
