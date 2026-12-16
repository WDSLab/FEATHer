#ifndef SPARSETSF_H
#define SPARSETSF_H

#include <stdint.h>
#include "config.h"

void sparsetsf_init(void);
void sparsetsf_forward(const float input[SEQ_LEN][D_MODEL],
                       float output[PRED_LEN][D_MODEL]);
uint32_t sparsetsf_get_weights_size(void);
uint32_t sparsetsf_get_working_memory(void);

#endif
