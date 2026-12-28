#ifndef CONFIG_H
#define CONFIG_H

/* configs/FITS.yaml Weather H = 96 (base_T 144, H_order 12 -> cut_freq (96 / 144 + 1) * 12 + 10 = 22, one layer per channel): 21,252 complex parameters */
#define DATASET_NAME "Weather"
#define SEQ_LEN     96
#define PRED_LEN    96
#define D_MODEL     21
#define CUT_FREQ    22
#define INDIVIDUAL  1
#define LENGTH_RATIO 2.0f
#define UP_FREQ     (CUT_FREQ * 2)
#define OUT_LEN     (SEQ_LEN + PRED_LEN)
#define OUT_FREQ_LEN (OUT_LEN / 2 + 1)

#endif
