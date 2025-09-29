#include "predict.h"
#include "common.h"
#include "io.h"

int cmd_predict(const char* csv, const char* model_path) {
    Row* rows = (Row*)malloc(sizeof(Row) * MAX_ROWS);
    int nrows = load_csv(csv, rows, MAX_ROWS);
    if (nrows <= 0) { fprintf(stderr, "[predict] no rows\n"); free(rows); return 1; }

    Dataset D = make_dataset(rows, nrows);
    if (D.n < 1) { fprintf(stderr, "[predict] no samples after warmup\n"); free(rows); free(D.X); free(D.factor_true); free(D.adj); return 1; }

    Genome g; Scaler sc;
    if (!load_model(model_path, &g, &sc)) { fprintf(stderr, "[predict] load failed\n"); free(rows); free(D.X); free(D.factor_true); free(D.adj); return 1; }

    // scale using saved scaler — no leakage
    apply_scaler_inplace(&sc, D.X, D.n);

    const int i = D.n - 1;
    float z[OUTPUT_SIZE] = { 0 };
    genome_forward_cpu_multi(&g, &D.X[i * INPUT_SIZE], z);

    // decode
    float yhat = OUTPUT_BOUND_L * tanhf(z[0]);
    float factor = expf(yhat);

    float pos01 = 0.5f * (tanhf(z[1]) + 1.0f);
    int   pos_u8 = (int)lrintf(pos01 * 255.0f); if (pos_u8 < 0) pos_u8 = 0; if (pos_u8 > 255) pos_u8 = 255;
    float pfrac = (float)pos_u8 / 255.0f;

    int   lev_i8 = (int)lrintf(tanhf(z[2]) * 127.0f); if (lev_i8 < -127) lev_i8 = -127; if (lev_i8 > 127) lev_i8 = 127;
    float lev = ((float)lev_i8 / 127.0f) * MAX_LEVERAGE;

    int   is_trade = (pos_u8 > MIN_TRADE_SIZE_U8) && (lev_i8 != 0);
    const char* side = (!is_trade) ? "HOLD" : (lev_i8 > 0 ? "LONG" : "SHORT");

    double current_adj = (nrows >= 1 ? rows[nrows - 1].adjclose : 0.0);
    double implied_next_adj = current_adj * (double)factor;
    double abs_change_implied = implied_next_adj - current_adj;
    double pct_change_implied = (factor - 1.f) * 100.0f;

    printf("=== PREDICT ===\n");
    printf("Signal (from leverage sign & size): %s\n", side);
    printf("Size (uint8): %d  -> %.1f%% of equity\n", pos_u8, pfrac * 100.0f);
    printf("Leverage (int8): %d  -> %.2fx effective\n", lev_i8, (double)fabs(lev));
    printf("yhat_log=%.6f   bound=±%.3f   skip_band=±%.3f\n", (double)yhat, (double)OUTPUT_BOUND_L, (double)SKIP_BAND_LOG);
    printf("pred_factor = *%.6f  (%+6.3f%%)\n", (double)factor, pct_change_implied);
    printf("current_adj = %.6f\n", current_adj);

    if (!is_trade) {
        printf("Action: HOLD (size==0 or lev==0)\n");
        printf("Implied next_adj (no-trade): %.6f  (?=%.6f, %+6.3f%%)\n", implied_next_adj, abs_change_implied, pct_change_implied);
    }
    else if (lev_i8 > 0) {
        printf("Action: LONG  size=%.1f%%  lev=+%.2fx\n", pfrac * 100.0, (double)lev);
        printf("Predicted next_adj: %.6f (unlevered)\n", implied_next_adj);
    }
    else {
        printf("Action: SHORT size=%.1f%%  lev=%.2fx\n", pfrac * 100.0, (double)lev);
        double short_ret_factor_unlev = 1.0 / (double)factor;
        printf("Implied short return (unlevered): *%.6f  (%+6.3f%%)\n",
            short_ret_factor_unlev, (short_ret_factor_unlev - 1.0) * 100.0);
    }

    free(D.X); free(D.factor_true); free(D.adj); free(rows);
    return 0;
}
