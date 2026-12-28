#ifndef CONFIG_H
#define CONFIG_H

/* configs/SparseTSF.yaml ETTh1 (MLP head, period 24, width 128): 1,181 parameters */
#define DATASET_NAME "ETTh1"
#define SEQ_LEN     96
#define PRED_LEN    96
#define D_MODEL     7
#define PERIOD_LEN  24
#define SEG_NUM_X   (SEQ_LEN / PERIOD_LEN)
#define SEG_NUM_Y   (PRED_LEN / PERIOD_LEN)
#define CONV_K      (1 + 2 * (PERIOD_LEN / 2))
#define HIDDEN_DIM  128

#endif
