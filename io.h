#ifndef IO_H
#define IO_H

#include "global.h"
#include "common.h"

// CSV
int load_csv(const char* path, Row* rows, int maxrows);

// Model I/O
int save_model(const char* path, const Genome* g, const Scaler* sc);
int load_model(const char* path, Genome* g, Scaler* sc);

#endif // IO_H
