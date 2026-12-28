#ifndef FMATH_H
#define FMATH_H

/* float32 math without libm, accurate to about 1e-7 (the 2026-12 ports: dipe, feather) */
#define TWO_PI 6.28318530717958647692f

static inline float f_sin(float x) {               /* x in [0, 2 pi) */
    if (x > TWO_PI / 2) x -= TWO_PI;
    if (x > TWO_PI / 4) x = TWO_PI / 2 - x;
    if (x < -TWO_PI / 4) x = -TWO_PI / 2 - x;
    float x2 = x * x;
    return x * (1.0f + x2 * (-1.0f / 6 + x2 * (1.0f / 120 + x2 * (-1.0f / 5040
           + x2 * (1.0f / 362880 + x2 * (-1.0f / 39916800))))));
}

static inline float f_cos(float x) {
    x += TWO_PI / 4;
    if (x >= TWO_PI) x -= TWO_PI;
    return f_sin(x);
}

static inline float f_angle(int k, int t, int n) {  /* 2 pi k t / n, reduced */
    return TWO_PI * (float)((k * t) % n) / (float)n;
}

static inline float f_sqrt(float x) {
    if (x <= 0.0f) return 0.0f;
    float g = x > 1.0f ? x : 1.0f;
    for (int i = 0; i < 40; i++) g = 0.5f * (g + x / g);
    return g;
}

static inline float f_exp(float x) {                /* x <= 0 */
    if (x < -80.0f) return 0.0f;
    float y = x / 256.0f;
    float e = 1.0f + y * (1.0f + y * (0.5f + y * (1.0f / 6 + y * (1.0f / 24))));
    for (int i = 0; i < 8; i++) e *= e;
    return e;
}

#endif
