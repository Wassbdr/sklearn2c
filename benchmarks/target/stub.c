/* Baseline: an empty predictor. Its flash, RAM, stack and loop instructions are
 * subtracted from every measured model. */
#include <stdint.h>
uint32_t bench_predict(const float *x) { (void)x; return 0; }
