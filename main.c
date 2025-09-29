#include "global.h"
#include "train.h"
#include "predict.h"

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage:\n  %s train   <data.csv> <out_model.bin>\n  %s predict <data.csv> <model.bin>\n", argv[0], argv[0]);
        fprintf(stderr, "Edit tunables in global.c: TRAIN_END_YEAR=%d, TRAIN_BLOCK_DAYS=%d\n", TRAIN_END_YEAR, TRAIN_BLOCK_DAYS);
        return 1;
    }
    const char* cmd = argv[1];
    const char* csv = argv[2];
    const char* model = argv[3];

    if (strcmp(cmd, "train") == 0)   return cmd_train(csv, model);
    if (strcmp(cmd, "predict") == 0) return cmd_predict(csv, model);
    fprintf(stderr, "Unknown command: %s\n", cmd);
    return 1;
}
