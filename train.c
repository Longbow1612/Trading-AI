#include "train.h"
#include "common.h"
#include "io.h"
#include "generalCL.h"

// ---------------- NEAT-lite ----------------
static int GLOBAL_INNOV = 1;

static Genome genome_init_minimal(void) {
    Genome g; memset(&g, 0, sizeof(g));
    int idseq = 1;
    for (int i = 0; i < INPUT_SIZE; i++) {
        g.nodes[g.node_count] = (Node){ idseq++, NT_INPUT, 0, 0.f };
        g.in_ids[i] = g.nodes[g.node_count].id; g.node_count++;
    }
    g.nodes[g.node_count] = (Node){ idseq++, NT_BIAS, 0, 1.f };
    g.in_ids[INPUT_SIZE] = g.nodes[g.node_count].id; g.node_count++;

    // three outputs on layer 2
    for (int k = 0; k < OUTPUT_SIZE; ++k) {
        g.nodes[g.node_count] = (Node){ idseq++, NT_OUTPUT, 2, 0.f };
        g.out_ids[k] = g.nodes[g.node_count].id; g.node_count++;
    }

    // fully connect inputs+bias to all outputs initially (small weights)
    for (int k = 0; k < OUTPUT_SIZE; ++k) {
        for (int i = 0; i < INPUT_SIZE + 1; i++) {
            if (g.conn_count >= MAX_CONNS) break;
            g.conns[g.conn_count++] = (Conn){ g.in_ids[i], g.out_ids[k], frand_sym() * 0.1f, 1, GLOBAL_INNOV++ };
        }
    }
    return g;
}

static void mut_perturb_weights(Genome* g, float sigma) {
    for (int i = 0; i < g->conn_count; i++) {
        if (frand01() < WEIGHT_MUT_RATE) g->conns[i].weight += frand_normal() * sigma;
        if (g->conns[i].weight > WEIGHT_CLIP) g->conns[i].weight = WEIGHT_CLIP;
        if (g->conns[i].weight < -WEIGHT_CLIP) g->conns[i].weight = -WEIGHT_CLIP;
        if (frand01() < DISABLE_PROB) g->conns[i].enabled = (rand() % 100) < 95;
    }
}

static Node* find_node_local(Genome* g, int id) {
    for (int i = 0; i < g->node_count; i++) if (g->nodes[i].id == id) return &g->nodes[i];
    return NULL;
}

static int can_connect(Node* a, Node* b) { return a->layer < b->layer; }

static void mut_add_connection(Genome* g) {
    for (int tries = 0; tries < 64; tries++) {
        int ia = rand() % g->node_count, ib = rand() % g->node_count;
        Node* a = &g->nodes[ia], * b = &g->nodes[ib];
        if (a->type == NT_OUTPUT) continue;
        if (b->type == NT_INPUT || b->type == NT_BIAS) continue;
        if (!can_connect(a, b)) continue;
        // check if exists
        int exists = 0;
        for (int i = 0; i < g->conn_count; i++) {
            Conn* c = &g->conns[i];
            if (c->enabled && c->in_id == a->id && c->out_id == b->id) { exists = 1; break; }
        }
        if (exists) continue;
        if (g->conn_count >= MAX_CONNS) return;
        float w = frand_sym() * 0.5f;
        if (w > WEIGHT_CLIP) w = WEIGHT_CLIP; if (w < -WEIGHT_CLIP) w = -WEIGHT_CLIP;
        g->conns[g->conn_count++] = (Conn){ a->id, b->id, w, 1, GLOBAL_INNOV++ };
        return;
    }
}

static void mut_add_node(Genome* g) {
    int candidates = 0; for (int i = 0; i < g->conn_count; i++) if (g->conns[i].enabled) candidates++;
    if (candidates == 0 || g->node_count >= MAX_NODES) return;
    int pick = rand() % candidates, idx = -1;
    for (int i = 0; i < g->conn_count; i++) if (g->conns[i].enabled) { if (pick-- == 0) { idx = i; break; } }
    if (idx < 0) return;
    Conn old = g->conns[idx]; g->conns[idx].enabled = 0;

    int new_id = g->nodes[g->node_count - 1].id + 1;
    Node* na = find_node_local(g, old.in_id); Node* nb = find_node_local(g, old.out_id);
    int la = na ? na->layer : 0, lb = nb ? nb->layer : la + 1;
    g->nodes[g->node_count] = (Node){ new_id, NT_HIDDEN, (la + lb) / 2, 0.f };
    g->node_count++;

    if (g->conn_count + 2 >= MAX_CONNS) return;
    g->conns[g->conn_count++] = (Conn){ old.in_id, new_id, 1.0f, 1, GLOBAL_INNOV++ };
    g->conns[g->conn_count++] = (Conn){ new_id, old.out_id, old.weight, 1, GLOBAL_INNOV++ };
}

static Genome genome_clone(const Genome* src) { Genome g = *src; return g; }

// ---------------- Selection helpers ----------------
static int cmp_fitness(const void* A, const void* B) {
    const Individual* a = (const Individual*)A;
    const Individual* b = (const Individual*)B;
#if SELECTION_MODE == 0
    if (a->final_capital > b->final_capital) return -1;
    if (a->final_capital < b->final_capital) return  1;
    if (a->acc_proc > b->acc_proc) return -1;
    if (a->acc_proc < b->acc_proc) return  1;
    if (a->acc_real > b->acc_real) return -1;
    if (a->acc_real < b->acc_real) return  1;
#elif SELECTION_MODE == 2
    if (a->acc_real > b->acc_real) return -1;
    if (a->acc_real < b->acc_real) return  1;
    if (a->final_capital > b->final_capital) return -1;
    if (a->final_capital < b->final_capital) return  1;
    if (a->acc_proc > b->acc_proc) return -1;
    if (a->acc_proc < b->acc_proc) return  1;
#else
    if (a->acc_proc > b->acc_proc) return -1;
    if (a->acc_proc < b->acc_proc) return  1;
    if (a->final_capital > b->final_capital) return -1;
    if (a->final_capital < b->final_capital) return  1;
    if (a->acc_real > b->acc_real) return -1;
    if (a->acc_real < b->acc_real) return  1;
#endif
    return 0;
}

// ---------------- Splitting helpers ----------------

// Find m-index split where rows become >= TRAIN_END_YEAR
static int find_split_m_for_cutoff_year(const Dataset* D) {
    const int start_t = WINDOW_WARMUP;
    const int end_t = D->nrows - 1;
    for (int t = start_t; t < end_t; ++t) {
        YMD y = D->R[t].date;
        if (y.y >= TRAIN_END_YEAR) {
            int m = t - WINDOW_WARMUP;
            if (m < 0) m = 0;
            if (m > D->n) m = D->n;
            return m;
        }
    }
    return D->n;
}

// Build sequential non-overlapping calendar-day blocks up to TRAIN_END_YEAR.
// Each block spans TRAIN_BLOCK_DAYS calendar days and is converted to an m-slice.
static Slice* build_day_blocks(const Dataset* D, int* out_count) {
    const time_t ONE_DAY = 86400;
    int cap = 64, cnt = 0;
    Slice* bs = (Slice*)malloc(sizeof(Slice) * cap);
    if (!bs) { *out_count = 0; return NULL; }

    // t runs over rows; valid feature rows are WINDOW_WARMUP..nrows-2 (since we lookahead 1 day)
    int t0 = WINDOW_WARMUP;
    // find first t where year >= TRAIN_END_YEAR to cap training
    int t_end = D->nrows - 1;
    for (int t = WINDOW_WARMUP; t < D->nrows - 1; ++t) { if (D->R[t].date.y >= TRAIN_END_YEAR) { t_end = t; break; } }

    while (t0 < t_end) {
        time_t start_ts = D->R[t0].t;
        time_t stop_ts = start_ts + (time_t)TRAIN_BLOCK_DAYS * ONE_DAY;

        int t1 = t0;
        while (t1 < t_end && D->R[t1].t < stop_ts) t1++;

        int m_start = t0 - WINDOW_WARMUP;
        int m_len = (t1 - t0);
        if (m_len > 0) {
            if (cnt >= cap) { cap *= 2; bs = (Slice*)realloc(bs, sizeof(Slice) * cap); }
            bs[cnt++] = (Slice){ m_start, m_len };
        }
        t0 = t1; // next block
    }

    *out_count = cnt;
    return bs;
}

// Sample up to K distinct indices without replacement
static int sample_indices(int total, int K, int* out_idx) {
    if (total <= 0 || K <= 0) return 0;
    if (K > total) K = total;
    int* idx = (int*)malloc(sizeof(int) * total);
    for (int i = 0; i < total; ++i) idx[i] = i;
    for (int i = total - 1; i > 0; --i) {
        int j = rand() % (i + 1);
        int tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp;
    }
    for (int i = 0; i < K; ++i) out_idx[i] = idx[i];
    free(idx);
    return K;
}

// ---------------- Train (bagging over calendar-day blocks) ----------------
int cmd_train(const char* csv, const char* out_model) {
    srand(42);

    Row* rows = (Row*)malloc(sizeof(Row) * MAX_ROWS);
    int nrows = load_csv(csv, rows, MAX_ROWS);
    if (nrows <= 0) { fprintf(stderr, "[train] no rows\n"); free(rows); return 1; }

    Dataset D = make_dataset(rows, nrows);
    if (D.n < 200) { fprintf(stderr, "[train] too few samples after warmup: %d\n", D.n); free(D.X); free(D.factor_true); free(D.adj); free(rows); return 1; }

    // Split for OOS at TRAIN_END_YEAR
    int m_split = find_split_m_for_cutoff_year(&D);
    int n_pool = m_split;                   // training pool size (< TRAIN_END_YEAR)
    int n_oos = D.n - m_split;            // TRAIN_END_YEAR+ length
    float* X_oos_raw = D.X + m_split * INPUT_SIZE;
    float* F_oos = D.factor_true + m_split;

    if (n_pool <= 0) fprintf(stderr, "[warn] No samples before %d; training will be degenerate.\n", TRAIN_END_YEAR);
    if (n_oos <= 0)  fprintf(stderr, "[warn] No OOS samples from %d->now; OOS reporting disabled.\n", TRAIN_END_YEAR);

    // Build calendar-day blocks < TRAIN_END_YEAR
    int bcnt = 0;
    Slice* blocks = build_day_blocks(&D, &bcnt);
    if (bcnt == 0) {
        fprintf(stderr, "[train] No blocks < %d found with TRAIN_BLOCK_DAYS=%d.\n", TRAIN_END_YEAR, TRAIN_BLOCK_DAYS);
        free(D.X); free(D.factor_true); free(D.adj); free(rows); return 1;
    }

    // init population
    Individual* pop = (Individual*)calloc(POP_SIZE, sizeof(Individual));
    for (int i = 0; i < POP_SIZE; i++) {
        pop[i].g = genome_init_minimal();
        mut_perturb_weights(&pop[i].g, WEIGHT_MUT_SIGMA0);
    }

    // OpenCL init
    CL C; if (!cl_init(&C)) {
        fprintf(stderr, "[train] OpenCL init failed\n");
        free(blocks); free(pop); free(D.X); free(D.factor_true); free(D.adj); free(rows); return 1;
    }

    const int baseline_nodes = INPUT_SIZE + 1 /*bias*/ + OUTPUT_SIZE /*outs*/;
    const int baseline_conns = (INPUT_SIZE + 1) * OUTPUT_SIZE;

    printf("[config] SELECTION_MODE=%d  MAX_LEVERAGE=%.2f  MIN_TRADE_SIZE_U8=%d  K_SUBWINS=%d  Costs: 1%% + $5/trade\n",
        SELECTION_MODE, (double)MAX_LEVERAGE, MIN_TRADE_SIZE_U8, K_SUBWINS);
    printf("[config] TRAIN_END_YEAR=%d  TRAIN_BLOCK_DAYS=%d  blocks=%d\n", TRAIN_END_YEAR, TRAIN_BLOCK_DAYS, bcnt);

    for (int gen = 1; gen <= GENERATIONS; ++gen) {
        float sigma = WEIGHT_MUT_SIGMA0 + (WEIGHT_MUT_SIGMA1 - WEIGHT_MUT_SIGMA0) * ((float)gen / (float)GENERATIONS);

        // sample K random blocks
        int idxs[K_SUBWINS]; int K = sample_indices(bcnt, K_SUBWINS, idxs);

        PackBuf P = { 0 }; pack_population(pop, POP_SIZE, &P);

        // accumulators across bags for selection and logging
        double sum_cap_tr = 0.0, sum_real_tr = 0.0;
        double sum_cap_os = 0.0, sum_real_os = 0.0;
        float  best_cap_tr = -1e30f, best_cap_os = -1e30f;
        float  best_real_tr = 0.f, best_real_os = 0.f;

        // scratch arrays per bag
        float* cap_tr = (float*)malloc(sizeof(float) * POP_SIZE);
        float* accp_tr = (float*)malloc(sizeof(float) * POP_SIZE);
        float* accr_tr = (float*)malloc(sizeof(float) * POP_SIZE);
        float* cap_os = (float*)malloc(sizeof(float) * POP_SIZE);
        float* accp_os = (float*)malloc(sizeof(float) * POP_SIZE);
        float* accr_os = (float*)malloc(sizeof(float) * POP_SIZE);
        // accumulators per individual across bags
        double* agg_tr = (double*)calloc(POP_SIZE, sizeof(double));
        double* agg_os = (double*)calloc(POP_SIZE, sizeof(double));
        double* agg_ar = (double*)calloc(POP_SIZE, sizeof(double)); // real acc (train) just for tie-break/log

        // Logging helpers
        YMD y1 = (YMD){ 0 }, y2 = (YMD){ 0 };
        int have_y1 = 0;
        int block_len_for_log = 0;

        for (int bi = 0; bi < K; ++bi) {
            Slice sl = blocks[idxs[bi]];
            int sw_start_m = sl.m_start;
            int sw_len_m = sl.m_len;

            // Train raw windows
            const float* X_train_raw = D.X + sw_start_m * INPUT_SIZE;
            const float* F_train = D.factor_true + sw_start_m;
            int n_train = sw_len_m;

            // Train-only scaler
            Scaler sc_bag = { 0 };
            compute_scaler(&sc_bag, X_train_raw, n_train);

            // Copy & scale train and OOS using THIS bag's scaler
            float* X_train = (float*)malloc(sizeof(float) * n_train * INPUT_SIZE);
            copy_and_scale(X_train_raw, n_train, X_train, &sc_bag);

            float* X_oos = NULL;
            if (n_oos > 0) {
                X_oos = (float*)malloc(sizeof(float) * n_oos * INPUT_SIZE);
                copy_and_scale(X_oos_raw, n_oos, X_oos, &sc_bag);
            }

            // logging: infer calendar start/end dates of this block
            if (!have_y1) {
                int t_first = WINDOW_WARMUP + sw_start_m;
                int t_last = t_first + (sw_len_m - 1);
                if (t_last >= D.nrows - 1) t_last = D.nrows - 2;
                y1 = D.R[t_first].date;
                y2 = D.R[t_last].date;
                block_len_for_log = TRAIN_BLOCK_DAYS;
                have_y1 = 1;
            }

            // evaluate this bag
            if (n_train > 0) {
                if (!eval_population_CL(&C, &P, X_train, n_train, (float*)F_train, OUTPUT_BOUND_L, cap_tr, accp_tr, accr_tr)) {
                    fprintf(stderr, "[train] device eval failed (train)\n");
                    free(X_train); if (X_oos) free(X_oos);
                    free(cap_tr); free(accp_tr); free(accr_tr);
                    free(cap_os); free(accp_os); free(accr_os);
                    free(agg_tr); free(agg_os); free(agg_ar);
                    pack_reset(&P); cl_free(&C); free(blocks); free(pop);
                    free(D.X); free(D.factor_true); free(D.adj); free(rows); return 1;
                }
            }
            else {
                for (int i = 0; i < POP_SIZE; ++i) { cap_tr[i] = START_CAPITAL; accp_tr[i] = 0.f; accr_tr[i] = 0.5f; }
            }

            if (n_oos > 0) {
                if (!eval_population_CL(&C, &P, X_oos, n_oos, F_oos, OUTPUT_BOUND_L, cap_os, accp_os, accr_os)) {
                    fprintf(stderr, "[train] device eval failed (oos)\n");
                    free(X_train); if (X_oos) free(X_oos);
                    free(cap_tr); free(accp_tr); free(accr_tr);
                    free(cap_os); free(accp_os); free(accr_os);
                    free(agg_tr); free(agg_os); free(agg_ar);
                    pack_reset(&P); cl_free(&C); free(blocks); free(pop);
                    free(D.X); free(D.factor_true); free(D.adj); free(rows); return 1;
                }
            }
            else {
                for (int i = 0; i < POP_SIZE; ++i) { cap_os[i] = START_CAPITAL; accp_os[i] = 0.f; accr_os[i] = 0.5f; }
            }

            // aggregate across bags
            for (int i = 0; i < POP_SIZE; ++i) {
                agg_tr[i] += (double)cap_tr[i];
                agg_os[i] += (double)cap_os[i];
                agg_ar[i] += (double)accr_tr[i];
            }

            // logging accumulators
            double sc1 = 0.0, sc2 = 0.0, so1 = 0.0, so2 = 0.0;
            for (int i = 0; i < POP_SIZE; ++i) {
                sc1 += cap_tr[i]; sc2 += accr_tr[i];
                so1 += cap_os[i]; so2 += accr_os[i];
                if (cap_tr[i] > best_cap_tr) { best_cap_tr = cap_tr[i]; best_real_tr = accr_tr[i]; }
                if (cap_os[i] > best_cap_os) { best_cap_os = cap_os[i]; best_real_os = accr_os[i]; }
            }
            sum_cap_tr += (sc1 / (double)POP_SIZE);
            sum_real_tr += (sc2 / (double)POP_SIZE);
            sum_cap_os += (so1 / (double)POP_SIZE);
            sum_real_os += (so2 / (double)POP_SIZE);

            free(X_train); if (X_oos) free(X_oos);
        }

        // attach averaged training fitness to individuals for selection
        for (int i = 0; i < POP_SIZE; ++i) {
            pop[i].final_capital = (float)(agg_tr[i] / (double)K);
            pop[i].acc_real = (float)(agg_ar[i] / (double)K);
            pop[i].acc_proc = 0.0f;
        }

        double avg_cap_tr = sum_cap_tr / (double)K;
        double avg_real_tr = sum_real_tr / (double)K;
        double avg_cap_os = sum_cap_os / (double)K;
        double avg_real_os = sum_real_os / (double)K;

        free(cap_tr); free(accp_tr); free(accr_tr);
        free(cap_os); free(accp_os); free(accr_os);
        free(agg_tr); free(agg_os); free(agg_ar);
        pack_reset(&P);

        // sort by TRAINING fitness only
        qsort(pop, POP_SIZE, sizeof(Individual), cmp_fitness);

        Genome* bg = &pop[0].g;
        int added_nodes = bg->node_count - (INPUT_SIZE + 1 + OUTPUT_SIZE); if (added_nodes < 0) added_nodes = 0;
        int added_conns = bg->conn_count - ((INPUT_SIZE + 1) * OUTPUT_SIZE); if (added_conns < 0) added_conns = 0;

        printf("[gen=%d/%d] TRAIN[%04d-%02d-%02d..%04d-%02d-%02d, ~%d cal.days, K=%d blocks]: "
            "best_fit=$%.2f  acc_real=%.4f  avg_fit=$%.2f  avg_acc_real=%.4f  "
            "OOS(%d+): best_fit=$%.2f  acc_real=%.4f  avg_fit=$%.2f  avg_acc_real=%.4f  "
            "nodes=%d  conns=%d  (+nodes=%d, +conns=%d)\n",
            gen, GENERATIONS, y1.y, y1.m, y1.d, y2.y, y2.m, y2.d, block_len_for_log, K,
            best_cap_tr, best_real_tr, avg_cap_tr, avg_real_tr,
            TRAIN_END_YEAR, best_cap_os, best_real_os, avg_cap_os, avg_real_os,
            bg->node_count, bg->conn_count, added_nodes, added_conns);

        // next generation
        Individual* next = (Individual*)calloc(POP_SIZE, sizeof(Individual));
        int idx = 0; int elites = (ELITE_COUNT < POP_SIZE ? ELITE_COUNT : POP_SIZE);
        for (int e = 0; e < elites && idx < POP_SIZE; e++) next[idx++] = pop[e];
        for (int e = 0; idx < POP_SIZE; e = (e + 1) % elites) {
            next[idx].g = genome_clone(&pop[e].g);
            if (frand01() < NEW_NODE_RATE) mut_add_node(&next[idx].g);
            if (frand01() < NEW_CONN_RATE) mut_add_connection(&next[idx].g);
            mut_perturb_weights(&next[idx].g, sigma);
            idx++;
        }
        free(pop); pop = next;
    }

    // ----- save best with a *pre-cutoff scaler* to avoid leakage -----
    Scaler sc_save = { 0 };
    if (n_pool > 0) compute_scaler(&sc_save, D.X, n_pool);
    else compute_scaler(&sc_save, D.X, D.n);
    if (!save_model(out_model, &pop[0].g, &sc_save)) {
        fprintf(stderr, "[train] save failed: %s\n", out_model);
    }
    else {
        printf("[train] saved model to %s\n", out_model);
    }

    cl_free(&C);
    free(blocks);
    free(pop);
    free(D.X); free(D.factor_true); free(D.adj); free(rows);
    return 0;
}
