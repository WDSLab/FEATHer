#ifndef CONFIG_H
#define CONFIG_H

/* configs/DiPE_Linear.yaml: Weather = 4 experts, instance normalisation off */
#define DATASET_NAME "Weather"
#define SEQ_LEN     96
#define PRED_LEN    96
#define D_MODEL     21
#define NUM_EXPERTS 4
#define USE_REVIN   0
#define FW_LEN      (SEQ_LEN / 2 + 1)
#define PAD_LEN     1                                   /* max(1, (SEQ_LEN + PRED_LEN - 1) / 100) */
#define TIME_LEN    (SEQ_LEN + PRED_LEN - 1 + 2 * PAD_LEN)
#define FREQ_LEN    (TIME_LEN / 2 + 1)

#endif
