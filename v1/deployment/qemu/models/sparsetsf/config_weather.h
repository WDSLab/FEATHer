#ifndef CONFIG_H
#define CONFIG_H

/* configs/SparseTSF.yaml Weather (MLP head, period 4, width 128): 6,301 parameters */
#define DATASET_NAME "Weather"
#define SEQ_LEN     96
#define PRED_LEN    96
#define D_MODEL     21
#define PERIOD_LEN  4
#define SEG_NUM_X   (SEQ_LEN / PERIOD_LEN)
#define SEG_NUM_Y   (PRED_LEN / PERIOD_LEN)
#define CONV_K      (1 + 2 * (PERIOD_LEN / 2))
#define HIDDEN_DIM  128

#endif
