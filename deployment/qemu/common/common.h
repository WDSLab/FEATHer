#ifndef COMMON_H
#define COMMON_H

#include <stdint.h>

/* UART */
#define UART0_DR  (*((volatile uint32_t *)0x4000C000))
#define UART0_FR  (*((volatile uint32_t *)0x4000C018))

static inline void uart_putc(char c) { 
    while (UART0_FR & 0x20); 
    UART0_DR = c; 
}

static inline void uart_puts(const char *s) { 
    while (*s) uart_putc(*s++); 
}

static inline void uart_putnum(uint32_t n) {
    char buf[12]; 
    int i = 0;
    if (n == 0) { uart_putc('0'); return; }
    while (n > 0) { buf[i++] = '0' + (n % 10); n /= 10; }
    while (i > 0) uart_putc(buf[--i]);
}

/* raw float32 bits, one per line (run_check.sh compares them with PyTorch) */
static inline void uart_putfloats(const float *x, int n) {
    for (int i = 0; i < n; i++) {
        union { float f; uint32_t u; } v = { x[i] };
        uart_putnum(v.u); uart_puts("\r\n");
    }
}

/* Math */
#define PI 3.14159265358979f

static inline float my_sqrtf(float x) {
    if (x <= 0.0f) return 0.0f;
    float guess = x / 2.0f;
    for (int i = 0; i < 10; i++) guess = (guess + x / guess) / 2.0f;
    return guess;
}

static inline float my_cosf(float x) {
    while (x > PI) x -= 2*PI;
    while (x < -PI) x += 2*PI;
    float x2 = x * x;
    return 1.0f - x2/2.0f + x2*x2/24.0f - x2*x2*x2/720.0f;
}

static inline float my_sinf(float x) {
    return my_cosf(x - PI/2.0f);
}

static inline float my_expf(float x) {
    if (x > 10.0f) x = 10.0f;
    if (x < -10.0f) x = -10.0f;
    return 1.0f + x + x*x/2.0f + x*x*x/6.0f + x*x*x*x/24.0f;
}

#endif
