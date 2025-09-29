#include "common.h"

// RNG
float frand_normal(void) { float s = 0.f; for (int i = 0; i < 6; i++) s += frand01(); return (s - 3.f) * 0.5f; }

// String trim
void rstrip(char* s) {
    size_t n = strlen(s);
    while (n && (s[n - 1] == '\n' || s[n - 1] == '\r' || s[n - 1] == ' ' || s[n - 1] == '\t')) s[--n] = 0;
}

int parse_date(const char* s, YMD* out) { return sscanf(s, "%d-%d-%d", &out->y, &out->m, &out->d) == 3; }

time_t ymd_to_time(YMD ymd) {
    struct tm tmv; memset(&tmv, 0, sizeof(tmv));
    tmv.tm_year = ymd.y - 1900; tmv.tm_mon = ymd.m - 1; tmv.tm_mday = ymd.d; tmv.tm_hour = 12;
    return mktime(&tmv);
}

int cmp_time_row(const void* a, const void* b) {
    const Row* ra = (const Row*)a; const Row* rb = (const Row*)b;
    if (ra->t < rb->t) return -1; if (ra->t > rb->t) return 1; return 0;
}

int weekday_to_idx(int wd) {
    if (wd <= 0) wd = 5;
    if (wd >= 6) wd = 5;
    if (wd < 1) wd = 1;
    if (wd > 5) wd = 5;
    return wd; // 1..5
}

// ---------- Features ----------
Dataset make_dataset(Row* R, int nrows) {
    Dataset D = (Dataset){ 0 };
    if (nrows <= WINDOW_WARMUP + 1) return D;

    int n = nrows - 1 - WINDOW_WARMUP;
    D.X = (float*)malloc(sizeof(float) * n * INPUT_SIZE);
    D.factor_true = (float*)malloc(sizeof(float) * n);
    D.adj = (double*)malloc(sizeof(double) * nrows);
    if (!D.X || !D.factor_true || !D.adj) { free(D.X); free(D.factor_true); free(D.adj); return (Dataset) { 0 }; }

    for (int i = 0; i < nrows; i++) D.adj[i] = R[i].adjclose;

    int m = 0;
    for (int t = WINDOW_WARMUP; t < nrows - 1; ++t) {
        int base = m * INPUT_SIZE;
        double ct = R[t].close, ct1 = R[t - 1].close, ct2 = R[t - 2].close, ct5 = R[t - 5].close, ct10 = R[t - 10].close;
        double ot = R[t].open, ht = R[t].high, lt = R[t].low, vt = R[t].volume, vt1 = R[t - 1].volume;
        float r1 = (float)log(ct / ct1);
        float r2 = (float)log(ct / ct2);
        float r5 = (float)log(ct / ct5);
        float r10 = (float)log(ct / ct10);
        float range = (float)((ht - lt) / fmax(ct, 1e-8));
        float ro = (float)log(ct / fmax(ot, 1e-8));
        float vchg = (float)log(fmax(vt, 1e-8) / fmax(vt1, 1e-8));
        int wd = weekday_to_idx(R[t].weekday); // 1..5

        D.X[base + 0] = r1; D.X[base + 1] = r2; D.X[base + 2] = r5; D.X[base + 3] = r10;
        D.X[base + 4] = range; D.X[base + 5] = ro; D.X[base + 6] = vchg;
        D.X[base + 7] = (wd == 1) ? 1.f : 0.f;
        D.X[base + 8] = (wd == 2) ? 1.f : 0.f;
        D.X[base + 9] = (wd == 3) ? 1.f : 0.f;
        D.X[base + 10] = (wd == 4) ? 1.f : 0.f;

        double a0 = R[t].adjclose, a1 = R[t + 1].adjclose;
        float ftrue = (float)(a1 / fmax(a0, 1e-12));
        D.factor_true[m] = ftrue;
        m++;
    }
    D.n = m;
    D.R = R;
    D.nrows = nrows;
    return D;
}

// ---------- Scaler ----------
void compute_scaler(Scaler* sc, const float* X, int n) {
    for (int j = 0; j < INPUT_SIZE; j++) {
        double sum = 0.0; for (int i = 0; i < n; i++) sum += X[i * INPUT_SIZE + j];
        sc->mean[j] = (float)(sum / (double)n);
    }
    for (int j = 0; j < INPUT_SIZE; j++) {
        double ss = 0.0, mu = sc->mean[j];
        for (int i = 0; i < n; i++) { double d = X[i * INPUT_SIZE + j] - mu; ss += d * d; }
        double var = ss / (double)n;
        sc->std[j] = (float)(var > 1e-12 ? sqrt(var) : 1.0);
    }
}

void apply_scaler_inplace(const Scaler* sc, float* X, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < INPUT_SIZE; j++)
            X[i * INPUT_SIZE + j] = (X[i * INPUT_SIZE + j] - sc->mean[j]) / sc->std[j];
}

void copy_and_scale(const float* Xsrc, int n, float* Xdst, const Scaler* sc) {
    memcpy(Xdst, Xsrc, sizeof(float) * n * INPUT_SIZE);
    apply_scaler_inplace(sc, Xdst, n);
}

// ---------- CPU forward ----------
float activate(float x) { float e = expf(2.f * x); return (e - 1.f) / (e + 1.f); } // tanh

Node* find_node_by_id(Genome* g, int id) {
    for (int i = 0; i < g->node_count; i++) if (g->nodes[i].id == id) return &g->nodes[i];
    return NULL;
}

void genome_forward_cpu_multi(Genome* g, const float* x, float* z_out /*OUTPUT_SIZE*/) {
    for (int i = 0; i < g->node_count; i++) {
        if (g->nodes[i].type == NT_BIAS) g->nodes[i].value = 1.f;
        else g->nodes[i].value = 0.f;
    }
    int set = 0;
    for (int i = 0; i < g->node_count && set < INPUT_SIZE; i++)
        if (g->nodes[i].type == NT_INPUT) g->nodes[i].value = x[set++];

    for (int pass = 0; pass < 3; ++pass) {
        for (int c = 0; c < g->conn_count; c++) {
            Conn* co = &g->conns[c]; if (!co->enabled) continue;
            Node* a = find_node_by_id(g, co->in_id); Node* b = find_node_by_id(g, co->out_id);
            if (!a || !b) continue;
            float src = (a->type == NT_INPUT || a->type == NT_BIAS) ? a->value : activate(a->value);
            b->value += src * co->weight;
        }
    }
    for (int k = 0; k < OUTPUT_SIZE; ++k) {
        Node* o = find_node_by_id(g, g->out_ids[k]);
        z_out[k] = o ? o->value : 0.f;
    }
}
