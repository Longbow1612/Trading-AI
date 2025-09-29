// generalCL.h
#ifndef GENERALCL_H
#define GENERALCL_H
#include "global.h"

typedef struct {
    cl_platform_id platform;
    cl_device_id device;
    cl_context ctx;
    cl_command_queue q;
    cl_program prog;
    cl_kernel kern;

    cl_mem dX, dF;
    cl_mem dNT, dNL, dCI, dCO, dCW, dCE;
    cl_mem dNC, dEC, dNO, dEO;
    cl_mem dO0, dO1, dO2;
    cl_mem dCap, dProc, dReal;

    int cap_nodes;
    int cap_conns;
    int cap_days;
} CL;

int  cl_init(CL* C);
void cl_free(CL* C);

typedef struct {
    int node_count;
    int conn_count;
    int nodes_offset;
    int conns_offset;
    int out_index[OUTPUT_SIZE];
} PackedMeta;

typedef struct {
    int* node_type;
    int* node_layer;
    int* conn_in;
    int* conn_out;
    float* conn_w;
    int* conn_en;
    PackedMeta meta[POP_SIZE];
    int sum_nodes, sum_conns;
} PackBuf;



int eval_population_CL(
    CL* C, PackBuf* P,
    float* X, int n_days, float* factors,
    float out_L, float* out_cap, float* out_acc_proc, float* out_acc_real);

void pack_reset(PackBuf* P);
void pack_population(Individual* pop, int n, PackBuf* P);

#endif
