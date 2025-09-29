#ifndef COMMON_H
#define COMMON_H

#include "global.h"

// Text helpers
void rstrip(char* s);
int  parse_date(const char* s, YMD* out);

// Dates & times
time_t ymd_to_time(YMD ymd);
int    cmp_time_row(const void* a, const void* b);

// Weekday helper
int weekday_to_idx(int wd);

// Feature builder
Dataset make_dataset(Row* R, int nrows);

// Scaler utils
void compute_scaler(Scaler* sc, const float* X, int n);
void apply_scaler_inplace(const Scaler* sc, float* X, int n);
void copy_and_scale(const float* Xsrc, int n, float* Xdst, const Scaler* sc);

// Activations & forward pass for CPU (used by predict)
float activate(float x);
Node* find_node_by_id(Genome* g, int id);
void   genome_forward_cpu_multi(Genome* g, const float* x, float* z_out /*size OUTPUT_SIZE*/);

// RNG
float frand_normal(void);

#endif // COMMON_H
