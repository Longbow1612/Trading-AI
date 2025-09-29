// generalCL.c
#include "global.h"
#include "generalCL.h"

// ===== Device packing (moved from monolith) =====
typedef struct { int in, out, en; float w; } EdgeTmp;

static int id_to_index(Genome* g, int id) {
    for (int i = 0; i < g->node_count; i++) if (g->nodes[i].id == id) return i;
    return -1;
}

static int edge_cmp(const void* A, const void* B) {
    const EdgeTmp* a = (const EdgeTmp*)A;
    const EdgeTmp* b = (const EdgeTmp*)B;
    if (a->in != b->in)  return (a->in < b->in) ? -1 : 1;
    if (a->out != b->out) return (a->out < b->out) ? -1 : 1;
    return 0;
}

void pack_reset(PackBuf* P) {
    if (!P) return;
    free(P->node_type); P->node_type = NULL;
    free(P->node_layer); P->node_layer = NULL;
    free(P->conn_in); P->conn_in = NULL;
    free(P->conn_out); P->conn_out = NULL;
    free(P->conn_w); P->conn_w = NULL;
    free(P->conn_en); P->conn_en = NULL;
    memset(P->meta, 0, sizeof(P->meta));
    P->sum_nodes = 0;
    P->sum_conns = 0;
}

void pack_population(Individual* pop, int n, PackBuf* P) {
    pack_reset(P);
    if (!pop || !P || n <= 0) return;

    int sn = 0, sc = 0;
    for (int i = 0; i < n; i++) { sn += pop[i].g.node_count; sc += pop[i].g.conn_count; }
    P->sum_nodes = sn; P->sum_conns = sc;

    P->node_type = (int*)malloc(sizeof(int) * sn);
    P->node_layer = (int*)malloc(sizeof(int) * sn);
    P->conn_in = (int*)malloc(sizeof(int) * sc);
    P->conn_out = (int*)malloc(sizeof(int) * sc);
    P->conn_w = (float*)malloc(sizeof(float) * sc);
    P->conn_en = (int*)malloc(sizeof(int) * sc);

    int nbase = 0, cbase = 0;
    for (int i = 0; i < n; i++) {
        Genome* g = &pop[i].g;
        PackedMeta* m = &P->meta[i];
        m->node_count = g->node_count;
        m->conn_count = g->conn_count;
        m->nodes_offset = nbase;
        m->conns_offset = cbase;

        for (int k = 0; k < OUTPUT_SIZE; ++k) {
            int oi = id_to_index(g, g->out_ids[k]);
            m->out_index[k] = (oi < 0 ? 0 : oi);
        }

        for (int j = 0; j < g->node_count; j++) {
            P->node_type[nbase + j] = (int)g->nodes[j].type;
            P->node_layer[nbase + j] = g->nodes[j].layer;
        }

        if (g->conn_count > 0) {
            EdgeTmp* tmp = (EdgeTmp*)malloc(sizeof(EdgeTmp) * g->conn_count);
            for (int j = 0; j < g->conn_count; j++) {
                int ii = id_to_index(g, g->conns[j].in_id);
                int oo = id_to_index(g, g->conns[j].out_id);
                if (ii < 0) ii = 0; if (oo < 0) oo = 0;
                tmp[j].in = ii; tmp[j].out = oo;
                tmp[j].w = g->conns[j].weight;
                tmp[j].en = g->conns[j].enabled;
            }
            qsort(tmp, g->conn_count, sizeof(EdgeTmp), edge_cmp);
            for (int j = 0; j < g->conn_count; j++) {
                P->conn_in[cbase + j] = tmp[j].in;
                P->conn_out[cbase + j] = tmp[j].out;
                P->conn_w[cbase + j] = tmp[j].w;
                P->conn_en[cbase + j] = tmp[j].en;
            }
            free(tmp);
        }

        nbase += g->node_count;
        cbase += g->conn_count;
    }
}

// ---------------- OpenCL kernel ----------------
static const char* KERNEL_SRC =
"__kernel void eval_agents(\n"
"  __global const float* X, const int n_days, const int input_size,\n"
"  __global const float* factors,\n"
"  const float out_L,\n"
"  const float skip_band,\n"
"  const float tau_trade,\n"
"  const float hold_decay_div,\n"
"  const float sign_penalty,\n"
"  const float hold_acc_base,\n"
"  const float max_leverage,\n"
"  const int   min_trade_size_u8,\n"
"  const float trade_cost_pct,\n"
"  const float trade_cost_fixed,\n"
"  const float start_capital,\n"
"  __global const int* node_type,\n"
"  __global const int* node_layer,\n"
"  __global const int* conn_in,\n"
"  __global const int* conn_out,\n"
"  __global const float* conn_w,\n"
"  __global const int* conn_en,\n"
"  __global const int* meta_node_count,\n"
"  __global const int* meta_conn_count,\n"
"  __global const int* meta_nodes_off,\n"
"  __global const int* meta_conns_off,\n"
"  __global const int* meta_out0,\n"
"  __global const int* meta_out1,\n"
"  __global const int* meta_out2,\n"
"  __global float* capitals,\n"
"  __global float* acc_proc,\n"
"  __global float* acc_real)\n"
"{\n"
"  const int gid = get_global_id(0);\n"
"  const int nN = meta_node_count[gid];\n"
"  const int nC = meta_conn_count[gid];\n"
"  const int nb = meta_nodes_off[gid];\n"
"  const int cb = meta_conns_off[gid];\n"
"  const int out0 = meta_out0[gid];\n"
"  const int out1 = meta_out1[gid];\n"
"  const int out2 = meta_out2[gid];\n"
"\n"
"  float cap = start_capital;\n"
"  float log_cap = log(start_capital);\n"
"  float peak_log = log_cap;\n"
"\n"
"  float prev_expo = 0.0f;\n"
"  float sum_proc = 0.0f;\n"
"  float sum_real = 0.0f;\n"
"  int   considered = 0;\n"
"\n"
"#define MAXN 512\n"
"  float vals[MAXN];\n"
"  if (nN > MAXN) { capitals[gid]=0.0f; acc_proc[gid]=0.0f; acc_real[gid]=0.0f; return; }\n"
"\n"
"  for (int t = 0; t < n_days; ++t) {\n"
"    for (int i = 0; i < nN; ++i) { vals[i] = (node_type[nb + i] == 3) ? 1.0f : 0.0f; }\n"
"    int i_input = 0;\n"
"    for (int i = 0; i < nN && i_input < input_size; ++i)\n"
"      if (node_type[nb + i] == 0) vals[i] = X[t * input_size + i_input++];\n"
"    for (int pass = 0; pass < 3; ++pass) {\n"
"      for (int e = 0; e < nC; ++e) {\n"
"        if (!conn_en[cb + e]) continue;\n"
"        const int ii = conn_in [cb + e];\n"
"        const int oo = conn_out[cb + e];\n"
"        const int ti = node_type[nb + ii];\n"
"        const float src = (ti == 0 || ti == 3) ? vals[ii] : tanh(vals[ii]);\n"
"        vals[oo] += src * conn_w[cb + e];\n"
"      }\n"
"    }\n"
"\n"
"    const float z0 = vals[out0];\n"
"    const float z1 = vals[out1];\n"
"    const float z2 = vals[out2];\n"
"    if (!isfinite(z0) || !isfinite(z1) || !isfinite(z2)) { capitals[gid]=0.0f; acc_proc[gid]=0.0f; acc_real[gid]=0.0f; return; }\n"
"\n"
"    const float yhat  = out_L * tanh(z0);\n"
"    const float ftrue = factors[t];\n"
"    const float rtrue = log(ftrue);\n"
"\n"
"    float pos01 = 0.5f * (tanh(z1) + 1.0f);\n"
"    int   pos_u8 = (int)rint(pos01 * 255.0f);\n"
"    if (pos_u8 < 0) pos_u8 = 0; if (pos_u8 > 255) pos_u8 = 255;\n"
"    const float pfrac = (float)pos_u8 / 255.0f;\n"
"\n"
"    int   lev_i8 = (int)rint(tanh(z2) * 127.0f);\n"
"    if (lev_i8 < -127) lev_i8 = -127; if (lev_i8 > 127) lev_i8 = 127;\n"
"    const float lev = ((float)lev_i8 / 127.0f) * max_leverage;\n"
"\n"
"    const int   is_trade = (pos_u8 > min_trade_size_u8) && (lev_i8 != 0);\n"
"    const float expo = pfrac * lev; // signed exposure\n"
"\n"
"    float prev_log_cap = log_cap;\n"
"    if (is_trade) cap *= exp(expo * rtrue);\n"
"\n"
"    // Frictions on exposure change\n"
"    const float d_expo = fabs(expo - prev_expo);\n"
"    if (d_expo > 1e-6f) {\n"
"      cap -= cap * trade_cost_pct * d_expo;\n"
"      cap -= trade_cost_fixed;\n"
"      if (cap < 1e-6f) cap = 1e-6f;\n"
"    }\n"
"    prev_expo = expo;\n"
"\n"
"    log_cap = log(cap);\n"
"\n"
"    // Accuracies\n"
"    float day_proc = 0.0f, day_real = 0.0f;\n"
"    const float ar = fabs(rtrue);\n"
"    if (fabs(yhat) < skip_band) {\n"
"      if (ar <= skip_band) day_proc = hold_acc_base;\n"
"      else { const float over = ar - skip_band; const float decay_scale = hold_decay_div * fmax(skip_band, 1e-6f);\n"
"             day_proc = hold_acc_base * exp(-over / decay_scale); if (day_proc < 0.0f) day_proc = 0.0f; }\n"
"    } else {\n"
"      const float delta2 = fabs(yhat - rtrue);\n"
"      day_proc = fmax(0.0f, 1.0f - (delta2 / fmax(tau_trade, 1e-6f)));\n"
"      const int sign_match = ((yhat >= 0.0f && rtrue >= 0.0f) || (yhat < 0.0f && rtrue < 0.0f)); if (!sign_match) day_proc *= sign_penalty;\n"
"    }\n"
"    if (!is_trade) day_real = 0.5f; else { const int match = ((lev_i8>0 && rtrue>0.0f) || (lev_i8<0 && rtrue<0.0f)); day_real = match ? 1.0f : 0.0f; }\n"
"\n"
"    sum_proc += day_proc; sum_real += day_real; ++considered;\n"
"  }\n"
"\n"
"  // Score: RAW ending capital (no Sharpe/DD adjustment)\n"
"  const float fit = exp(log_cap);\n"
"  capitals[gid] = fit;\n"
"  acc_proc[gid] = (considered > 0) ? (sum_proc / (float)considered) : 0.0f;\n"
"  acc_real[gid] = (considered > 0) ? (sum_real / (float)considered) : 0.0f;\n"
"}\n";

// ---------------- OpenCL helpers ----------------
static int cl_ok(cl_int err, const char* where) {
    if (err != CL_SUCCESS) { fprintf(stderr, "[OpenCL] %s error %d\n", where, err); return 0; }
    return 1;
}

int cl_init(CL* C) {
    memset(C, 0, sizeof(*C));
    cl_int err;
    cl_uint nplat = 0; err = clGetPlatformIDs(0, NULL, &nplat); if (!cl_ok(err, "clGetPlatformIDs")) return 0;
    if (nplat == 0) { fprintf(stderr, "[OpenCL] no platforms\n"); return 0; }
    cl_platform_id plats[8]; if (nplat > 8) nplat = 8;
    clGetPlatformIDs(nplat, plats, NULL);

    for (cl_uint pi = 0; pi < nplat && !C->device; ++pi) {
        cl_uint ndev = 0;
        if (clGetDeviceIDs(plats[pi], CL_DEVICE_TYPE_GPU, 1, &C->device, &ndev) == CL_SUCCESS && ndev) { C->platform = plats[pi]; break; }
    }
    for (cl_uint pi = 0; pi < nplat && !C->device; ++pi) {
        cl_uint ndev = 0;
        if (clGetDeviceIDs(plats[pi], CL_DEVICE_TYPE_CPU, 1, &C->device, &ndev) == CL_SUCCESS && ndev) { C->platform = plats[pi]; break; }
    }
    if (!C->device) { clGetDeviceIDs(plats[0], CL_DEVICE_TYPE_ALL, 1, &C->device, NULL); C->platform = plats[0]; }

    C->ctx = clCreateContext(NULL, 1, &C->device, NULL, NULL, &err); if (!cl_ok(err, "clCreateContext")) return 0;
#if defined(CL_VERSION_2_0)
    C->q = clCreateCommandQueueWithProperties(C->ctx, C->device, NULL, &err);
#else
    C->q = clCreateCommandQueue(C->ctx, C->device, 0, &err);
#endif
    if (!cl_ok(err, "clCreateCommandQueue")) return 0;

    const char* src = KERNEL_SRC;
    size_t len = strlen(src);
    C->prog = clCreateProgramWithSource(C->ctx, 1, &src, &len, &err); if (!cl_ok(err, "clCreateProgramWithSource")) return 0;

    const char* opts = "-cl-fast-relaxed-math -cl-mad-enable";
    err = clBuildProgram(C->prog, 1, &C->device, opts, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t logsz = 0; clGetProgramBuildInfo(C->prog, C->device, CL_PROGRAM_BUILD_LOG, 0, NULL, &logsz);
        char* log = (char*)malloc(logsz + 1); clGetProgramBuildInfo(C->prog, C->device, CL_PROGRAM_BUILD_LOG, logsz, log, NULL); log[logsz] = 0;
        fprintf(stderr, "[OpenCL] build log:\n%s\n", log); free(log);
        return 0;
    }
    C->kern = clCreateKernel(C->prog, "eval_agents", &err); if (!cl_ok(err, "clCreateKernel")) return 0;

    C->cap_nodes = 0; C->cap_conns = 0; C->cap_days = 0;
    return 1;
}

void cl_free(CL* C) {
    if (C->dX)  clReleaseMemObject(C->dX);
    if (C->dF)  clReleaseMemObject(C->dF);
    if (C->dNT) clReleaseMemObject(C->dNT);
    if (C->dNL) clReleaseMemObject(C->dNL);
    if (C->dCI) clReleaseMemObject(C->dCI);
    if (C->dCO) clReleaseMemObject(C->dCO);
    if (C->dCW) clReleaseMemObject(C->dCW);
    if (C->dCE) clReleaseMemObject(C->dCE);
    if (C->dNC) clReleaseMemObject(C->dNC);
    if (C->dEC) clReleaseMemObject(C->dEC);
    if (C->dNO) clReleaseMemObject(C->dNO);
    if (C->dEO) clReleaseMemObject(C->dEO);
    if (C->dO0) clReleaseMemObject(C->dO0);
    if (C->dO1) clReleaseMemObject(C->dO1);
    if (C->dO2) clReleaseMemObject(C->dO2);
    if (C->dCap) clReleaseMemObject(C->dCap);
    if (C->dProc) clReleaseMemObject(C->dProc);
    if (C->dReal) clReleaseMemObject(C->dReal);
    if (C->kern) clReleaseKernel(C->kern);
    if (C->prog) clReleaseProgram(C->prog);
#if defined(CL_VERSION_2_0)
    if (C->q)    clReleaseCommandQueue(C->q);
#else
    if (C->q)    clReleaseCommandQueue(C->q);
#endif
    if (C->ctx)  clReleaseContext(C->ctx);
    memset(C, 0, sizeof(*C));
}

static int cl_alloc_buffers(CL* C, int n_days, int sum_nodes, int sum_conns) {
    cl_int err;

    if (sum_nodes > C->cap_nodes || sum_conns > C->cap_conns) {
        if (C->dNT) { clReleaseMemObject(C->dNT); C->dNT = NULL; }
        if (C->dNL) { clReleaseMemObject(C->dNL); C->dNL = NULL; }
        if (C->dCI) { clReleaseMemObject(C->dCI); C->dCI = NULL; }
        if (C->dCO) { clReleaseMemObject(C->dCO); C->dCO = NULL; }
        if (C->dCW) { clReleaseMemObject(C->dCW); C->dCW = NULL; }
        if (C->dCE) { clReleaseMemObject(C->dCE); C->dCE = NULL; }
        C->dNT = clCreateBuffer(C->ctx, CL_MEM_READ_ONLY, sizeof(int) * sum_nodes, NULL, &err); if (!cl_ok(err, "buf node_type")) return 0;
        C->dNL = clCreateBuffer(C->ctx, CL_MEM_READ_ONLY, sizeof(int) * sum_nodes, NULL, &err); if (!cl_ok(err, "buf node_layer")) return 0;
        C->dCI = clCreateBuffer(C->ctx, CL_MEM_READ_ONLY, sizeof(int) * sum_conns, NULL, &err); if (!cl_ok(err, "buf conn_in")) return 0;
        C->dCO = clCreateBuffer(C->ctx, CL_MEM_READ_ONLY, sizeof(int) * sum_conns, NULL, &err); if (!cl_ok(err, "buf conn_out")) return 0;
        C->dCW = clCreateBuffer(C->ctx, CL_MEM_READ_ONLY, sizeof(float) * sum_conns, NULL, &err); if (!cl_ok(err, "buf conn_w")) return 0;
        C->dCE = clCreateBuffer(C->ctx, CL_MEM_READ_ONLY, sizeof(int) * sum_conns, NULL, &err); if (!cl_ok(err, "buf conn_en")) return 0;

        C->cap_nodes = sum_nodes;
        C->cap_conns = sum_conns;
    }

    if (!C->dNC) {
        C->dNC = clCreateBuffer(C->ctx, CL_MEM_READ_ONLY, sizeof(int) * POP_SIZE, NULL, &err); if (!cl_ok(err, "buf meta nc")) return 0;
        C->dEC = clCreateBuffer(C->ctx, CL_MEM_READ_ONLY, sizeof(int) * POP_SIZE, NULL, &err); if (!cl_ok(err, "buf meta ec")) return 0;
        C->dNO = clCreateBuffer(C->ctx, CL_MEM_READ_ONLY, sizeof(int) * POP_SIZE, NULL, &err); if (!cl_ok(err, "buf meta no")) return 0;
        C->dEO = clCreateBuffer(C->ctx, CL_MEM_READ_ONLY, sizeof(int) * POP_SIZE, NULL, &err); if (!cl_ok(err, "buf meta eo")) return 0;

        C->dO0 = clCreateBuffer(C->ctx, CL_MEM_READ_ONLY, sizeof(int) * POP_SIZE, NULL, &err); if (!cl_ok(err, "buf out0")) return 0;
        C->dO1 = clCreateBuffer(C->ctx, CL_MEM_READ_ONLY, sizeof(int) * POP_SIZE, NULL, &err); if (!cl_ok(err, "buf out1")) return 0;
        C->dO2 = clCreateBuffer(C->ctx, CL_MEM_READ_ONLY, sizeof(int) * POP_SIZE, NULL, &err); if (!cl_ok(err, "buf out2")) return 0;

        C->dCap = clCreateBuffer(C->ctx, CL_MEM_WRITE_ONLY, sizeof(float) * POP_SIZE, NULL, &err); if (!cl_ok(err, "buf capitals")) return 0;
        C->dProc = clCreateBuffer(C->ctx, CL_MEM_WRITE_ONLY, sizeof(float) * POP_SIZE, NULL, &err); if (!cl_ok(err, "buf acc_proc")) return 0;
        C->dReal = clCreateBuffer(C->ctx, CL_MEM_WRITE_ONLY, sizeof(float) * POP_SIZE, NULL, &err); if (!cl_ok(err, "buf acc_real")) return 0;
    }

    if (n_days > C->cap_days) {
        if (C->dX) { clReleaseMemObject(C->dX); C->dX = NULL; }
        if (C->dF) { clReleaseMemObject(C->dF); C->dF = NULL; }
        C->dX = clCreateBuffer(C->ctx, CL_MEM_READ_ONLY, sizeof(float) * n_days * INPUT_SIZE, NULL, &err); if (!cl_ok(err, "buf X")) return 0;
        C->dF = clCreateBuffer(C->ctx, CL_MEM_READ_ONLY, sizeof(float) * n_days, NULL, &err); if (!cl_ok(err, "buf F")) return 0;
        C->cap_days = n_days;
    }
    else if (!C->dX || !C->dF) {
        if (C->dX) clReleaseMemObject(C->dX);
        if (C->dF) clReleaseMemObject(C->dF);
        C->dX = clCreateBuffer(C->ctx, CL_MEM_READ_ONLY, sizeof(float) * C->cap_days * INPUT_SIZE, NULL, &err); if (!cl_ok(err, "buf X(init)")) return 0;
        C->dF = clCreateBuffer(C->ctx, CL_MEM_READ_ONLY, sizeof(float) * C->cap_days, NULL, &err); if (!cl_ok(err, "buf F(init)")) return 0;
    }
    return 1;
}

int eval_population_CL(
    CL* C, PackBuf* P,
    float* X, int n_days, float* factors,
    float out_L, float* out_cap, float* out_acc_proc, float* out_acc_real)
{
    if (!cl_alloc_buffers(C, n_days, P->sum_nodes, P->sum_conns)) return 0;

    int h_nc[POP_SIZE], h_ec[POP_SIZE], h_no[POP_SIZE], h_eo[POP_SIZE];
    int h_o0[POP_SIZE], h_o1[POP_SIZE], h_o2[POP_SIZE];
    for (int i = 0; i < POP_SIZE; i++) {
        h_nc[i] = P->meta[i].node_count;
        h_ec[i] = P->meta[i].conn_count;
        h_no[i] = P->meta[i].nodes_offset;
        h_eo[i] = P->meta[i].conns_offset;
        h_o0[i] = P->meta[i].out_index[0];
        h_o1[i] = P->meta[i].out_index[1];
        h_o2[i] = P->meta[i].out_index[2];
    }

    cl_int err = 0;
    err |= clEnqueueWriteBuffer(C->q, C->dX, CL_FALSE, 0, sizeof(float) * n_days * INPUT_SIZE, X, 0, NULL, NULL);
    err |= clEnqueueWriteBuffer(C->q, C->dF, CL_FALSE, 0, sizeof(float) * n_days, factors, 0, NULL, NULL);

    err |= clEnqueueWriteBuffer(C->q, C->dNT, CL_FALSE, 0, sizeof(int) * P->sum_nodes, P->node_type, 0, NULL, NULL);
    err |= clEnqueueWriteBuffer(C->q, C->dNL, CL_FALSE, 0, sizeof(int) * P->sum_nodes, P->node_layer, 0, NULL, NULL);
    err |= clEnqueueWriteBuffer(C->q, C->dCI, CL_FALSE, 0, sizeof(int) * P->sum_conns, P->conn_in, 0, NULL, NULL);
    err |= clEnqueueWriteBuffer(C->q, C->dCO, CL_FALSE, 0, sizeof(int) * P->sum_conns, P->conn_out, 0, NULL, NULL);
    err |= clEnqueueWriteBuffer(C->q, C->dCW, CL_FALSE, 0, sizeof(float) * P->sum_conns, P->conn_w, 0, NULL, NULL);
    err |= clEnqueueWriteBuffer(C->q, C->dCE, CL_FALSE, 0, sizeof(int) * P->sum_conns, P->conn_en, 0, NULL, NULL);

    err |= clEnqueueWriteBuffer(C->q, C->dNC, CL_FALSE, 0, sizeof(int) * POP_SIZE, h_nc, 0, NULL, NULL);
    err |= clEnqueueWriteBuffer(C->q, C->dEC, CL_FALSE, 0, sizeof(int) * POP_SIZE, h_ec, 0, NULL, NULL);
    err |= clEnqueueWriteBuffer(C->q, C->dNO, CL_FALSE, 0, sizeof(int) * POP_SIZE, h_no, 0, NULL, NULL);
    err |= clEnqueueWriteBuffer(C->q, C->dEO, CL_FALSE, 0, sizeof(int) * POP_SIZE, h_eo, 0, NULL, NULL);
    err |= clEnqueueWriteBuffer(C->q, C->dO0, CL_FALSE, 0, sizeof(int) * POP_SIZE, h_o0, 0, NULL, NULL);
    err |= clEnqueueWriteBuffer(C->q, C->dO1, CL_FALSE, 0, sizeof(int) * POP_SIZE, h_o1, 0, NULL, NULL);
    err |= clEnqueueWriteBuffer(C->q, C->dO2, CL_FALSE, 0, sizeof(int) * POP_SIZE, h_o2, 0, NULL, NULL);
    if (!cl_ok(err, "enqueue writes")) return 0;

    int   input_size = INPUT_SIZE;
    float outL = OUTPUT_BOUND_L;
    float skipBand = SKIP_BAND_LOG;
    float tau_trade = TRADE_TAU;
    float hold_decay_div = HOLD_DECAY_DIV;
    float sign_penalty = SIGN_PENALTY;
    float hold_acc_base = HOLD_ACC_BASE;
    float max_lev = MAX_LEVERAGE;
    int   min_trade = MIN_TRADE_SIZE_U8;
    float tc_pct = TRADE_COST_PCT;
    float tc_fix = TRADE_COST_FIXED;
    float start_cap = START_CAPITAL;

    int arg = 0;
    err = clSetKernelArg(C->kern, arg++, sizeof(cl_mem), &C->dX);
    err |= clSetKernelArg(C->kern, arg++, sizeof(int), &n_days);
    err |= clSetKernelArg(C->kern, arg++, sizeof(int), &input_size);
    err |= clSetKernelArg(C->kern, arg++, sizeof(cl_mem), &C->dF);
    err |= clSetKernelArg(C->kern, arg++, sizeof(float), &outL);
    err |= clSetKernelArg(C->kern, arg++, sizeof(float), &skipBand);
    err |= clSetKernelArg(C->kern, arg++, sizeof(float), &tau_trade);
    err |= clSetKernelArg(C->kern, arg++, sizeof(float), &hold_decay_div);
    err |= clSetKernelArg(C->kern, arg++, sizeof(float), &sign_penalty);
    err |= clSetKernelArg(C->kern, arg++, sizeof(float), &hold_acc_base);
    err |= clSetKernelArg(C->kern, arg++, sizeof(float), &max_lev);
    err |= clSetKernelArg(C->kern, arg++, sizeof(int), &min_trade);
    err |= clSetKernelArg(C->kern, arg++, sizeof(float), &tc_pct);
    err |= clSetKernelArg(C->kern, arg++, sizeof(float), &tc_fix);
    err |= clSetKernelArg(C->kern, arg++, sizeof(float), &start_cap);   // <— NEW
    err |= clSetKernelArg(C->kern, arg++, sizeof(cl_mem), &C->dNT);
    err |= clSetKernelArg(C->kern, arg++, sizeof(cl_mem), &C->dNL);
    err |= clSetKernelArg(C->kern, arg++, sizeof(cl_mem), &C->dCI);
    err |= clSetKernelArg(C->kern, arg++, sizeof(cl_mem), &C->dCO);
    err |= clSetKernelArg(C->kern, arg++, sizeof(cl_mem), &C->dCW);
    err |= clSetKernelArg(C->kern, arg++, sizeof(cl_mem), &C->dCE);
    err |= clSetKernelArg(C->kern, arg++, sizeof(cl_mem), &C->dNC);
    err |= clSetKernelArg(C->kern, arg++, sizeof(cl_mem), &C->dEC);
    err |= clSetKernelArg(C->kern, arg++, sizeof(cl_mem), &C->dNO);
    err |= clSetKernelArg(C->kern, arg++, sizeof(cl_mem), &C->dEO);
    err |= clSetKernelArg(C->kern, arg++, sizeof(cl_mem), &C->dO0);
    err |= clSetKernelArg(C->kern, arg++, sizeof(cl_mem), &C->dO1);
    err |= clSetKernelArg(C->kern, arg++, sizeof(cl_mem), &C->dO2);
    err |= clSetKernelArg(C->kern, arg++, sizeof(cl_mem), &C->dCap);
    err |= clSetKernelArg(C->kern, arg++, sizeof(cl_mem), &C->dProc);
    err |= clSetKernelArg(C->kern, arg++, sizeof(cl_mem), &C->dReal);
    if (!cl_ok(err, "set args")) return 0;

    size_t gsz = (size_t)POP_SIZE;
    err = clEnqueueNDRangeKernel(C->q, C->kern, 1, NULL, &gsz, NULL, 0, NULL, NULL);
    if (!cl_ok(err, "enqueue")) return 0;

    err = clEnqueueReadBuffer(C->q, C->dCap, CL_TRUE, 0, sizeof(float) * POP_SIZE, out_cap, 0, NULL, NULL);
    err |= clEnqueueReadBuffer(C->q, C->dProc, CL_TRUE, 0, sizeof(float) * POP_SIZE, out_acc_proc, 0, NULL, NULL);
    err |= clEnqueueReadBuffer(C->q, C->dReal, CL_TRUE, 0, sizeof(float) * POP_SIZE, out_acc_real, 0, NULL, NULL);
    if (!cl_ok(err, "read buffers")) return 0;

    return 1;
}
