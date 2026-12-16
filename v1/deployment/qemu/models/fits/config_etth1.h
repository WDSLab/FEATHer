#ifndef CONFIG_H
#define CONFIG_H

/* configs/FITS.yaml ETTh1 (base_T 24, H_order 6 -> cut_freq (96 / 24 + 1) * 6 + 10 = 40, shared): 3,280 complex parameters */
#define DATASET_NAME "ETTh1"
#define SEQ_LEN     96
#define PRED_LEN    96
#define D_MODEL     7
#define CUT_FREQ    40
#define INDIVIDUAL  0
#define LENGTH_RATIO 2.0f
#define UP_FREQ     (CUT_FREQ * 2)
#define OUT_LEN     (SEQ_LEN + PRED_LEN)
#define OUT_FREQ_LEN (OUT_LEN / 2 + 1)

#endif
