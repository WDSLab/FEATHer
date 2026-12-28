#ifndef DIPE_H
#define DIPE_H

#include <stdint.h>
#include "config.h"

void dipe_init(void);
void dipe_forward(const float input[SEQ_LEN][D_MODEL],
                  float output[PRED_LEN][D_MODEL]);
uint32_t dipe_get_weights_size(void);
uint32_t dipe_get_working_memory(void);

#endif
