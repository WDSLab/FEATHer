#ifndef DLINEAR_H
#define DLINEAR_H

#include <stdint.h>
#include "config.h"

void dlinear_init(void);
void dlinear_forward(const float input[SEQ_LEN][D_MODEL],
                     float output[PRED_LEN][D_MODEL]);
uint32_t dlinear_get_weights_size(void);
uint32_t dlinear_get_working_memory(void);

#endif
