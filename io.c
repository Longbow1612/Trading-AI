#include "io.h"

// small cross-platform wrapper for strtok
#if defined(_WIN32)
static char* tok_next(char* str, const char* delim, char** ctx) { return strtok_s(str, delim, ctx); }
#else
static char* tok_next(char* str, const char* delim, char** ctx) { return strtok_r(str, delim, ctx); }
#endif

// -------- CSV --------
int load_csv(const char* path, Row* rows, int maxrows) {
    FILE* f = fopen(path, "r");
    if (!f) { fprintf(stderr, "[csv] open %s: %s\n", path, strerror(errno)); return -1; }

    char line[2048];
    int count = 0;

    // header
    if (!fgets(line, sizeof(line), f)) { fclose(f); return -1; }

    while (fgets(line, sizeof(line), f)) {
        rstrip(line);
        if (!line[0]) continue;

        char* ctx = NULL;
        char* tok = NULL;

        // date
        tok = tok_next(line, ",", &ctx);
        if (!tok) continue;
        YMD ymd;
        if (!parse_date(tok, &ymd)) continue;

        // weekday
        tok = tok_next(NULL, ",", &ctx);
        if (!tok) continue;
        int weekday = atoi(tok);

        // open, high, low, volume, close, adjclose
        tok = tok_next(NULL, ",", &ctx); if (!tok) continue; double open = atof(tok);
        tok = tok_next(NULL, ",", &ctx); if (!tok) continue; double high = atof(tok);
        tok = tok_next(NULL, ",", &ctx); if (!tok) continue; double low = atof(tok);
        tok = tok_next(NULL, ",", &ctx); if (!tok) continue; double vol = atof(tok);
        tok = tok_next(NULL, ",", &ctx); if (!tok) continue; double close = atof(tok);
        tok = tok_next(NULL, ",", &ctx); if (!tok) continue; double adjc = atof(tok);

        if (count >= maxrows) break;

        rows[count].date = ymd;
        rows[count].weekday = weekday;
        rows[count].open = open;
        rows[count].high = high;
        rows[count].low = low;
        rows[count].volume = vol;
        rows[count].close = close;
        rows[count].adjclose = adjc;
        rows[count].t = ymd_to_time(ymd);
        count++;
    }
    fclose(f);

    qsort(rows, count, sizeof(Row), cmp_time_row);
    return count;
}

// -------- Model save/load --------
int save_model(const char* path, const Genome* g, const Scaler* sc) {
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "[save] %s: %s\n", path, strerror(errno)); return 0; }
    int32_t magic = 0x4E544C43; // 'NTLC'
    fwrite(&magic, 4, 1, f);
    fwrite(sc->mean, sizeof(float), INPUT_SIZE, f);
    fwrite(sc->std, sizeof(float), INPUT_SIZE, f);
    int32_t nc = g->node_count, ec = g->conn_count;
    fwrite(&nc, 4, 1, f); fwrite(&ec, 4, 1, f);
    for (int i = 0; i < g->node_count; i++) {
        fwrite(&g->nodes[i].id, 4, 1, f);
        fwrite(&g->nodes[i].type, 4, 1, f);
        fwrite(&g->nodes[i].layer, 4, 1, f);
    }
    for (int i = 0; i < g->conn_count; i++) {
        fwrite(&g->conns[i].in_id, 4, 1, f);
        fwrite(&g->conns[i].out_id, 4, 1, f);
        fwrite(&g->conns[i].weight, sizeof(float), 1, f);
        fwrite(&g->conns[i].enabled, 4, 1, f);
        fwrite(&g->conns[i].innov, 4, 1, f);
    }
    fclose(f);
    return 1;
}

int load_model(const char* path, Genome* g, Scaler* sc) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[load] %s: %s\n", path, strerror(errno)); return 0; }
    int32_t magic = 0; fread(&magic, 4, 1, f);
    if (magic != 0x4E544C43) { fclose(f); return 0; }

    fread(sc->mean, sizeof(float), INPUT_SIZE, f);
    fread(sc->std, sizeof(float), INPUT_SIZE, f);

    int32_t nc = 0, ec = 0; fread(&nc, 4, 1, f); fread(&ec, 4, 1, f);

    memset(g, 0, sizeof(*g));
    for (int i = 0; i < nc; i++) {
        fread(&g->nodes[i].id, 4, 1, f);
        fread(&g->nodes[i].type, 4, 1, f);
        fread(&g->nodes[i].layer, 4, 1, f);
        g->nodes[i].value = 0.f;
    }
    g->node_count = nc;

    for (int i = 0; i < ec; i++) {
        fread(&g->conns[i].in_id, 4, 1, f);
        fread(&g->conns[i].out_id, 4, 1, f);
        fread(&g->conns[i].weight, sizeof(float), 1, f);
        fread(&g->conns[i].enabled, 4, 1, f);
        fread(&g->conns[i].innov, 4, 1, f);
    }
    g->conn_count = ec;

    int inidx = 0, outidx = 0;
    for (int i = 0; i < g->node_count; i++) {
        if (g->nodes[i].type == NT_INPUT) {
            if (inidx < INPUT_SIZE) g->in_ids[inidx++] = g->nodes[i].id;
        }
        else if (g->nodes[i].type == NT_OUTPUT) {
            if (outidx < OUTPUT_SIZE) g->out_ids[outidx++] = g->nodes[i].id;
        }
    }
    for (int i = 0; i < g->node_count; i++)
        if (g->nodes[i].type == NT_BIAS) { g->in_ids[INPUT_SIZE] = g->nodes[i].id; break; }

    fclose(f);
    return 1;
}
