/*
 * FEATHer v1 (arXiv 2601.11350) float32 inference - the earlier model as a baseline.
 * Model: baselines/FEATHer_v1/FEATHer.py (the v1 model file, unchanged).
 *
 * period, d_state, kernel_size, num_bands and use_norm differ between settings, so the export
 * writes them into golden/feather_v1_weights.h (FV1_P / FV1_S / FV1_K / FV1_NB / FV1_NORM) with
 * the weights.  Only horizon, input length and width are build-time geometry.
 *
 * The model mixes channels (input projection, temporal kernel, gate), so the part up to the
 * temporal kernel runs once for all channels: at channel 0.  Call the channels in order from 0.
 */
#ifndef FEATHER_V1_INFER_H
#define FEATHER_V1_INFER_H

#include "mcu_emit.h"

#if defined(__has_include)
#if __has_include("board_cfg.h")
#include "board_cfg.h"
#endif
#endif

#ifndef FV1_L
#define FV1_L 96
#endif
#ifndef FV1_H
#define FV1_H 96
#endif
#ifndef FV1_D
#define FV1_D 7
#endif

/* x: (FV1_L, FV1_D) time-major -> y: (FV1_H, FV1_D) time-major */
void feather_v1_forward(const float *x, float *y);
/* one channel d -> yc[0..H-1]; d = 0 first (it runs the part shared by all channels) */
void feather_v1_forward_ch(const float *x, int d, float *yc);
/* one channel d, each value to emit(d, t, v) as it is final; d = 0 first */
void feather_v1_forward_emit(const float *x, int d, mcu_emit_fn emit);

#ifdef FV1_CAPTURE_STAGES
#include "feather_v1_weights.h"
extern float fv1_st_gate[FV1_NB];
extern float fv1_st_hid[FV1_D * FV1_L];        /* gated sum of the bands, channel-major */
extern float fv1_st_hagg[FV1_D * FV1_L];       /* after the head's aggregation, channel-major */
#endif

#endif /* FEATHER_V1_INFER_H */
