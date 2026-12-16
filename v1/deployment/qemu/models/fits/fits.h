#ifndef FITS_H
#define FITS_H

#include <stdint.h>
#include "config.h"

void fits_init(void);
void fits_forward(const float input[SEQ_LEN][D_MODEL],
                  float output[PRED_LEN][D_MODEL]);
uint32_t fits_get_weights_size(void);
uint32_t fits_get_working_memory(void);

#endif
