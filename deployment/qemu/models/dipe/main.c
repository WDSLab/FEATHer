#include "config.h"
#include "dipe.h"
#ifdef HOST_TEST
#include <stdio.h>
#else
#include "../../common/common.h"
#endif

static float test_input[SEQ_LEN][D_MODEL];
static float test_output[PRED_LEN][D_MODEL];

void generate_test_input(void) {
    for (int t = 0; t < SEQ_LEN; t++)
        for (int d = 0; d < D_MODEL; d++)
            test_input[t][d] = (float)(t + d) * 0.01f;
}

#ifdef HOST_TEST
/* x86 check against PyTorch (test_dipe.py): prints the forecast */
int main(void) {
    dipe_init();
    generate_test_input();
    dipe_forward(test_input, test_output);
    for (int t = 0; t < PRED_LEN; t++)
        for (int d = 0; d < D_MODEL; d++)
            printf("%.9g\n", test_output[t][d]);
    return 0;
}
#else
int main(void) {
    uart_puts("\r\n========================================\r\n");
    uart_puts("  DiPE-Linear - "); uart_puts(DATASET_NAME); uart_puts("\r\n");
    uart_puts("========================================\r\n\r\n");

    uart_puts("[Config]\r\n");
    uart_puts("  seq_len:  "); uart_putnum(SEQ_LEN); uart_puts("\r\n");
    uart_puts("  pred_len: "); uart_putnum(PRED_LEN); uart_puts("\r\n");
    uart_puts("  d_model:  "); uart_putnum(D_MODEL); uart_puts("\r\n");
    uart_puts("  experts:  "); uart_putnum(NUM_EXPERTS); uart_puts("\r\n\r\n");

    uart_puts("[Init] Loading weights...\r\n");
    dipe_init();

    uart_puts("[Memory]\r\n");
    uart_puts("  Weights: "); uart_putnum(dipe_get_weights_size()); uart_puts(" bytes\r\n");
    uart_puts("  Working: "); uart_putnum(dipe_get_working_memory()); uart_puts(" bytes\r\n");
    uart_puts("  Total:   "); uart_putnum(dipe_get_weights_size() + dipe_get_working_memory()); uart_puts(" bytes\r\n\r\n");

    uart_puts("[Test] Running inference...\r\n");
    generate_test_input();
    dipe_forward(test_input, test_output);
    uart_puts("[Test] Done!\r\n\r\n");
#ifdef PRINT_OUTPUT
    uart_puts("[Output]\r\n");
    uart_putfloats(&test_output[0][0], PRED_LEN * D_MODEL);
#endif

    uart_puts("========================================\r\n");
    uart_puts("  SUCCESS!\r\n");
    uart_puts("========================================\r\n");

    while(1);
    return 0;
}
#endif
