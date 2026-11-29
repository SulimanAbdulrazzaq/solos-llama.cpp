#pragma once

// llama-solos-verify check: the SOLOS weights of a LOADED model against their own dense decode, in one process.
//
// For every SOLOS weight of the model (llama-solos.h):
//   - table consistency: each tensor of each tile has the byte size its mode and parameters say; the members of a
//     fused weight tile its rows; the expert map sends every expert to one slot of one group;
//   - the packed kernels: y = W x on a random x through the same builders the model's graph uses (build_mm,
//     build_mm_id, build_rows), computed by the backends, against W = ggml_solos_decode_dense(tile) times x.
//     W is built a block of rows at a time on n_threads threads (a row mode: any rows; EXL3: 128 rows, the span of
//     its output Hadamard) with the reference decoders, so no out x in matrix is held; a tile of up to 2^22 weights
//     is also decoded whole and the two must agree bit for bit.
// Progress goes to stderr (a line at most once a second). Nothing here reads the file: it checks what the loader built.

#include "llama.h"

#include <string>

struct solos_check_report {
    bool        solos_file   = false; // the model was loaded from a SOLOS GGUF
    int         weights      = 0;     // SOLOS weights checked
    int         tiles        = 0;     // tiles decoded densely
    int         table_errors = 0;
    int         over         = 0;     // weights whose error is above the tolerance (or not finite)
    double      worst        = 0.0;   // the largest max|packed - dense| / max|dense| of a weight
    std::string worst_name;
};

// n_threads: of the CPU backend and of the dense side.
// n_gpu_layers > 0: the GPU backends take part in the computation, as they do for the model's own graph.
// Needs no llama_context: call it before the first decode, which would read past a tensor the table is wrong about.
// Returns false if a graph could not be computed (the report is then incomplete).
bool solos_check_model(const llama_model * model, int n_threads, int n_gpu_layers, double tolerance, solos_check_report & report);
