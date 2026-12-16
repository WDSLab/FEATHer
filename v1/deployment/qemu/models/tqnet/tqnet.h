#ifndef TQNET_H
#define TQNET_H

#include <stdint.h>
#include "config.h"

void tqnet_init(void);
void tqnet_forward(const float input[SEQ_LEN][D_MODEL],
                   float output[PRED_LEN][D_MODEL]);
uint32_t tqnet_get_weights_size(void);
uint32_t tqnet_get_working_memory(void);

#endif
