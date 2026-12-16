#ifndef CONFIG_H
#define CONFIG_H

/* the setting of the reported ETTh1 H = 96 accuracy (tools/paper/complexity.py FEATHER): 419 parameters */
#define DATASET_NAME "ETTh1"
#define SEQ_LEN     96
#define PRED_LEN    96
#define D_MODEL     7
#define D_STATE     5
#define PERIOD      12
#define KERNEL_SIZE 6
#define NUM_BANDS   4
#define FREQ_LEN    (SEQ_LEN / 2 + 1)
#define GATE_CONV_K 5
#define AGG_K       (2 * (PERIOD / 2) + 1)
#define N_PERIODS_IN   (SEQ_LEN / PERIOD)
#define N_PERIODS_OUT  (PRED_LEN / PERIOD)

#endif
