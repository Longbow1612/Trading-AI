#ifndef GLOBAL_H
#define GLOBAL_H

// --------- Standard & platform ---------
#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <errno.h>

#ifdef _WIN32
#include <direct.h>
#define getcwd _getcwd
#endif

#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ---------------- Config ----------------
#define MAX_ROWS            300000   // safety ceiling for big CSVs
#define INPUT_SIZE          11       // features
#define OUTPUT_SIZE         3        // yhat, position_u8, leverage_i8
#define WINDOW_WARMUP       10       // need up to 10 days for r10

// Evolution
#define POP_SIZE            2000
#define GENERATIONS         1000
#define ELITE_COUNT         8
#define WEIGHT_MUT_RATE     0.85f
#define WEIGHT_MUT_SIGMA0   1.0f
#define WEIGHT_MUT_SIGMA1   0.5f
#define NEW_CONN_RATE       2.00f
#define NEW_NODE_RATE       1.00f
#define DISABLE_PROB        0.05f
#define MAX_NODES           512
#define MAX_CONNS           4096     // dense fan-out to 3 outputs

// Output bound (max |daily log-return| predicted)
#define OUTPUT_BOUND_L      0.02f    // ±2% in log-return units

// Skip/Hold band for *processed accuracy only*
#define SKIP_BAND_LOG       0.01f    // ~ log(1.01)

// Regularization
#define WEIGHT_CLIP         1.5f

// ---------------- Selection & Accuracy Tunables ----------------
// Winner decision:
//   0 = money (final capital / risk-adjusted fitness)  [default]
//   1 = processed accuracy
//   2 = real accuracy
#define SELECTION_MODE      0

// Processed accuracy parameters
#define HOLD_ACC_BASE       0.60f
#define HOLD_DECAY_DIV      0.50f
#define TRADE_TAU           0.05f
#define SIGN_PENALTY        0.30f

// Position & Leverage tunables
#define MAX_LEVERAGE        2.0f     // int8 ±127 maps to ±MAX_LEVERAGE
#define MIN_TRADE_SIZE_U8   0        // minimum u8 steps for trade count (0..255)

// --- Bagging & Splits ---
#define K_SUBWINS           4        // bags per generation
#define START_CAPITAL       10000.0f

// --- Trading frictions ---
#define TRADE_COST_PCT      0.005f    // 1% proportional per turnover unit
#define TRADE_COST_FIXED    0.0f     // $5 per exposure change

// ---------------- User-tunable training scope ----------------
// End-of-train cutoff year: rows with date.year < TRAIN_END_YEAR are training,
// rows with date.year >= TRAIN_END_YEAR are OOS.
extern int TRAIN_END_YEAR;

// Calendar-day size of each training block (not trading days).
// The data up to TRAIN_END_YEAR is partitioned into consecutive, non-overlapping
// blocks of this many calendar days. E.g., 365 = ~1-year blocks.
extern int TRAIN_BLOCK_DAYS;

// ---------------- Data structures ----------------
typedef struct { int y, m, d; } YMD;

typedef struct {
    YMD   date;
    int   weekday; // 1..7
    double open, high, low, volume, close, adjclose;
    time_t t;
} Row;

typedef struct { float mean[INPUT_SIZE]; float std[INPUT_SIZE]; } Scaler;

typedef enum { NT_INPUT = 0, NT_HIDDEN = 1, NT_OUTPUT = 2, NT_BIAS = 3 } NodeType;

typedef struct { int id; NodeType type; int layer; float value; } Node;
typedef struct { int in_id, out_id; float weight; int enabled; int innov; } Conn;

typedef struct {
    Node  nodes[MAX_NODES]; int node_count;
    Conn  conns[MAX_CONNS]; int conn_count;
    int   in_ids[INPUT_SIZE + 1]; // +1 bias
    int   out_ids[OUTPUT_SIZE];   // three outputs
} Genome;

typedef struct {
    float final_capital;     // (training) risk-adjusted fitness (device)
    float acc_proc;          // (training) processed accuracy (not currently used to sort)
    float acc_real;          // (training) real accuracy
    Genome g;
} Individual;

typedef struct {
    float* X;           // [n * INPUT_SIZE]  (raw features, later scaled)
    float* factor_true; // [n] true next-day factor: adj[t+1]/adj[t]
    int n;
    double* adj;        // copy of adjclose for predict
    Row* R;             // pointer back to rows (for date splits)
    int nrows;
} Dataset;

// Generic slice over sample-index space (m-start / m-len)
typedef struct { int m_start; int m_len; } Slice;

// ---------------- Handy macros ----------------
static inline float frand01(void) { return (float)rand() / (float)RAND_MAX; }
static inline float frand_sym(void) { return frand01() * 2.0f - 1.0f; }

#endif // GLOBAL_H
