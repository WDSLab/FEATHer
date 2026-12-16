/*
 * x86 golden-vector test for the FEATHer v1 port.
 * Same mixed tolerance as the other ports (atol=1e-5, rtol=1e-4).
 */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "feather_v1_infer.h"
#include "feather_v1_vectors.h"

#define ATOL 1e-5f
#define RTOL 1e-4f

static int g_fail = 0;

static void check(const char *name, const float *got, const float *ref, int n)
{
    int bad = 0, bad_idx = -1;
    float max_abs = 0.0f, max_rel = 0.0f;
    for (int i = 0; i < n; ++i) {
        float ad = fabsf(got[i] - ref[i]);
        float rd = ad / (fabsf(ref[i]) + 1e-12f);
        if (ad > max_abs) max_abs = ad;
        if (rd > max_rel) max_rel = rd;
        if (!(ad <= ATOL + RTOL * fabsf(ref[i]))) {
            if (!bad) bad_idx = i;
            ++bad;
        }
    }
    if (bad) {
        ++g_fail;
        printf("FAIL  %-6s n=%d bad=%d first@%d got=%.6e ref=%.6e\n",
               name, n, bad, bad_idx, (double)got[bad_idx], (double)ref[bad_idx]);
    } else {
        printf("PASS  %-6s n=%d max_abs=%.2e max_rel=%.2e\n", name, n, (double)max_abs, (double)max_rel);
    }
}

/* the per-value emit API must hand out exactly the buffered values (bit for bit), each (d, t) once */
static float g_ye[FV1_H * FV1_D];
static int g_cnt[FV1_H * FV1_D];
static void emit_sink(int d, int t, float v)
{
    g_ye[t * FV1_D + d] = v;
    g_cnt[t * FV1_D + d]++;
}

static int check_emit(const float *y)
{
    for (int d = 0; d < FV1_D; ++d)
        feather_v1_forward_emit(V1G_X, d, emit_sink);
    for (int i = 0; i < FV1_H * FV1_D; ++i)
        if (g_cnt[i] != 1) {
            printf("FAIL  emit   cell %d emitted %d times\n", i, g_cnt[i]);
            return 1;
        }
    if (memcmp(g_ye, y, sizeof g_ye) != 0) {
        printf("FAIL  emit   values differ from the buffered forward\n");
        return 1;
    }
    printf("PASS  emit   n=%d bit-identical to the buffered forward\n", FV1_H * FV1_D);
    return 0;
}

int main(void)
{
    static float y[FV1_H * FV1_D];
    printf("FEATHer v1 golden test  (L=%d H=%d D=%d P=%d S=%d K=%d bands=%d norm=%d)\n",
           FV1_L, FV1_H, FV1_D, FV1_P, FV1_S, FV1_K, FV1_NB, FV1_NORM);
    feather_v1_forward(V1G_X, y);
    g_fail += check_emit(y);

    check("gate", fv1_st_gate, V1G_GATE, FV1_NB);
    check("hid",  fv1_st_hid,  V1G_HID,  FV1_D * FV1_L);
    check("hagg", fv1_st_hagg, V1G_HAGG, FV1_D * FV1_L);
    check("y",    y,           V1G_Y,    FV1_H * FV1_D);

    if (g_fail) {
        printf("\n%d stage(s) FAILED\n", g_fail);
        return 1;
    }
    printf("\nFEATHer v1 ALL STAGES PASS (atol=%.0e rtol=%.0e)\n", (double)ATOL, (double)RTOL);
    return 0;
}
