#ifndef CONFIG_H
#define CONFIG_H

/* the setting of the reported Weather H = 96 accuracy (scripts/train.py FEATHER): 1,861 parameters */
#define DATASET_NAME "Weather"
#define SEQ_LEN     96
#define PRED_LEN    96
#define D_MODEL     21
#define D_STATE     15
#define PERIOD      6
#define KERNEL_SIZE 6
#define NUM_BANDS   4
#define FREQ_LEN    (SEQ_LEN / 2 + 1)
#define GATE_CONV_K 5
#define AGG_K       (2 * (PERIOD / 2) + 1)
#define N_PERIODS_IN   (SEQ_LEN / PERIOD)
#define N_PERIODS_OUT  (PRED_LEN / PERIOD)

#endif
