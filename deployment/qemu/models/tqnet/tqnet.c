#include "tqnet.h"
#include "../../common/common.h"

/* Weights */
/* Temporal Query: [CYCLE_LEN][D_MODEL] */
static float w_temporal_query[CYCLE_LEN][D_MODEL];

/* MultiheadAttention weights (simplified: Q, K, V projections) */
/* embed_dim = SEQ_LEN, so weights are [SEQ_LEN][SEQ_LEN] */
static float w_attn_q[SEQ_LEN][SEQ_LEN];
static float w_attn_k[SEQ_LEN][SEQ_LEN];
static float w_attn_v[SEQ_LEN][SEQ_LEN];
static float w_attn_out[SEQ_LEN][SEQ_LEN];

/* MLP weights */
static float w_input_proj[SEQ_LEN][HIDDEN_DIM];
static float w_mlp1[HIDDEN_DIM][HIDDEN_DIM];
static float w_mlp2[HIDDEN_DIM][HIDDEN_DIM];
static float w_output_proj[HIDDEN_DIM][PRED_LEN];

/* Working memory */
static float buf_norm[SEQ_LEN][D_MODEL];
static float buf_query[D_MODEL][SEQ_LEN];
static float buf_key[D_MODEL][SEQ_LEN];
static float buf_value[D_MODEL][SEQ_LEN];
static float buf_attn[D_MODEL][SEQ_LEN];
static float buf_proj[D_MODEL][HIDDEN_DIM];
static float buf_mlp[D_MODEL][HIDDEN_DIM];
static float buf_out[D_MODEL][PRED_LEN];
static float means[D_MODEL];
static float vars[D_MODEL];

static uint32_t rand_state = 99999;
static float rand_float(void) {
    rand_state = rand_state * 1103515245 + 12345;
    return ((float)(rand_state & 0x7FFF) / 32768.0f - 0.5f) * 0.02f;
}

void tqnet_init(void) {
    int i, j;
    for (i = 0; i < CYCLE_LEN; i++)
        for (j = 0; j < D_MODEL; j++)
            w_temporal_query[i][j] = rand_float();
    
    for (i = 0; i < SEQ_LEN; i++)
        for (j = 0; j < SEQ_LEN; j++) {
            w_attn_q[i][j] = rand_float();
            w_attn_k[i][j] = rand_float();
            w_attn_v[i][j] = rand_float();
            w_attn_out[i][j] = rand_float();
        }
    
    for (i = 0; i < SEQ_LEN; i++)
        for (j = 0; j < HIDDEN_DIM; j++)
            w_input_proj[i][j] = rand_float();
    
    for (i = 0; i < HIDDEN_DIM; i++)
        for (j = 0; j < HIDDEN_DIM; j++) {
            w_mlp1[i][j] = rand_float();
            w_mlp2[i][j] = rand_float();
        }
    
    for (i = 0; i < HIDDEN_DIM; i++)
        for (j = 0; j < PRED_LEN; j++)
            w_output_proj[i][j] = rand_float();
}

/* GELU approximation */
static float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

static float tanhf(float x) {
    if (x > 5.0f) return 1.0f;
    if (x < -5.0f) return -1.0f;
    float e2x = my_expf(2.0f * x);
    return (e2x - 1.0f) / (e2x + 1.0f);
}

/* Simplified attention (single head for memory) */
static void attention(const float query[D_MODEL][SEQ_LEN],
                      const float key[D_MODEL][SEQ_LEN],
                      const float value[D_MODEL][SEQ_LEN],
                      float output[D_MODEL][SEQ_LEN]) {
    int d, i, j;
    float scale = 1.0f / my_sqrtf((float)SEQ_LEN);
    
    for (d = 0; d < D_MODEL; d++) {
        /* Q * K^T -> attention scores */
        float scores[SEQ_LEN];
        float max_score = -1e9f;
        
        for (i = 0; i < SEQ_LEN; i++) {
            float sum = 0.0f;
            for (j = 0; j < SEQ_LEN; j++) {
                sum += query[d][j] * key[d][j];
            }
            scores[i] = sum * scale;
            if (scores[i] > max_score) max_score = scores[i];
        }
        
        /* Softmax */
        float sum_exp = 0.0f;
        for (i = 0; i < SEQ_LEN; i++) {
            scores[i] = my_expf(scores[i] - max_score);
            sum_exp += scores[i];
        }
        for (i = 0; i < SEQ_LEN; i++) {
            scores[i] /= sum_exp;
        }
        
        /* Attention * V */
        for (i = 0; i < SEQ_LEN; i++) {
            output[d][i] = 0.0f;
            for (j = 0; j < SEQ_LEN; j++) {
                output[d][i] += scores[j] * value[d][j];
            }
        }
    }
}

void tqnet_forward(const float input[SEQ_LEN][D_MODEL],
                   float output[PRED_LEN][D_MODEL]) {
    int t, d, i, j;
    
    /* 1. RevIN */
    for (d = 0; d < D_MODEL; d++) {
        float sum = 0.0f;
        for (t = 0; t < SEQ_LEN; t++) sum += input[t][d];
        means[d] = sum / SEQ_LEN;
        
        float sq_sum = 0.0f;
        for (t = 0; t < SEQ_LEN; t++) {
            float diff = input[t][d] - means[d];
            sq_sum += diff * diff;
        }
        vars[d] = sq_sum / SEQ_LEN + 1e-5f;
    }
    for (t = 0; t < SEQ_LEN; t++)
        for (d = 0; d < D_MODEL; d++)
            buf_norm[t][d] = (input[t][d] - means[d]) / my_sqrtf(vars[d]);
    
    /* 2. Transpose: (SEQ, D) -> (D, SEQ) */
    float x_input[D_MODEL][SEQ_LEN];
    for (t = 0; t < SEQ_LEN; t++)
        for (d = 0; d < D_MODEL; d++)
            x_input[d][t] = buf_norm[t][d];
    
    /* 3. Temporal Query */
    float query_input[D_MODEL][SEQ_LEN];
    for (d = 0; d < D_MODEL; d++)
        for (t = 0; t < SEQ_LEN; t++)
            query_input[d][t] = w_temporal_query[t % CYCLE_LEN][d];
    
    /* 4. Simplified Channel Attention */
    attention(query_input, x_input, x_input, buf_attn);
    
    /* 5. Add attention result to input */
    for (d = 0; d < D_MODEL; d++)
        for (t = 0; t < SEQ_LEN; t++)
            x_input[d][t] += buf_attn[d][t];
    
    /* 6. Input projection: (D, SEQ) @ (SEQ, HIDDEN) -> (D, HIDDEN) */
    for (d = 0; d < D_MODEL; d++) {
        for (j = 0; j < HIDDEN_DIM; j++) {
            float sum = 0.0f;
            for (i = 0; i < SEQ_LEN; i++)
                sum += x_input[d][i] * w_input_proj[i][j];
            buf_proj[d][j] = sum;
        }
    }
    
    /* 7. MLP layer 1 + GELU */
    for (d = 0; d < D_MODEL; d++) {
        for (j = 0; j < HIDDEN_DIM; j++) {
            float sum = 0.0f;
            for (i = 0; i < HIDDEN_DIM; i++)
                sum += buf_proj[d][i] * w_mlp1[i][j];
            buf_mlp[d][j] = gelu(sum);
        }
    }
    
    /* 8. MLP layer 2 + GELU */
    for (d = 0; d < D_MODEL; d++) {
        for (j = 0; j < HIDDEN_DIM; j++) {
            float sum = 0.0f;
            for (i = 0; i < HIDDEN_DIM; i++)
                sum += buf_mlp[d][i] * w_mlp2[i][j];
            buf_proj[d][j] = gelu(sum);
        }
    }
    
    /* 9. Residual + Output projection */
    for (d = 0; d < D_MODEL; d++) {
        for (j = 0; j < PRED_LEN; j++) {
            float sum = 0.0f;
            for (i = 0; i < HIDDEN_DIM; i++)
                sum += buf_proj[d][i] * w_output_proj[i][j];
            buf_out[d][j] = sum;
        }
    }
    
    /* 10. Transpose + Reverse RevIN */
    for (t = 0; t < PRED_LEN; t++)
        for (d = 0; d < D_MODEL; d++)
            output[t][d] = buf_out[d][t] * my_sqrtf(vars[d]) + means[d];
}

uint32_t tqnet_get_weights_size(void) {
    return sizeof(w_temporal_query)
         + sizeof(w_attn_q) + sizeof(w_attn_k) + sizeof(w_attn_v) + sizeof(w_attn_out)
         + sizeof(w_input_proj) + sizeof(w_mlp1) + sizeof(w_mlp2) + sizeof(w_output_proj);
}

uint32_t tqnet_get_working_memory(void) {
    return sizeof(buf_norm) + sizeof(buf_query) + sizeof(buf_key) + sizeof(buf_value)
         + sizeof(buf_attn) + sizeof(buf_proj) + sizeof(buf_mlp) + sizeof(buf_out)
         + sizeof(means) + sizeof(vars);
}
