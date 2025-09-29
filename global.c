#include "global.h"

// Default tunables (edit these to change behavior without touching other code)
int TRAIN_END_YEAR = 2023; // everything before this year is training; this year+ is OOS
int TRAIN_BLOCK_DAYS = 700;  // calendar-day block size for training subwindows
