#ifndef FEATHER_H
#define FEATHER_H

#include <stdint.h>
#include "config.h"

void feather_init(void);
void feather_forward(const float input[SEQ_LEN][D_MODEL],
                     float output[PRED_LEN][D_MODEL]);
uint32_t feather_get_weights_size(void);
uint32_t feather_get_working_memory(void);

#endif
