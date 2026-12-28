#ifndef CONFIG_H
#define CONFIG_H

/* configs/DiPE_Linear.yaml: ETTh1 = 1 expert, instance normalisation on */
#define DATASET_NAME "ETTh1"
#define SEQ_LEN     96
#define PRED_LEN    96
#define D_MODEL     7
#define NUM_EXPERTS 1
#define USE_REVIN   1
#define FW_LEN      (SEQ_LEN / 2 + 1)
#define PAD_LEN     1                                   /* max(1, (SEQ_LEN + PRED_LEN - 1) / 100) */
#define TIME_LEN    (SEQ_LEN + PRED_LEN - 1 + 2 * PAD_LEN)
#define FREQ_LEN    (TIME_LEN / 2 + 1)

#endif
