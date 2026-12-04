// The SOLOS kernels of the CPU backend, vectorized (AVX2 + FMA + F16C). ggml-solos.c holds the reference kernels:
// they DEFINE each codec's arithmetic, and every kernel here states how its result relates to the reference's.
//
//   decoded weights          the same float32 operations per element: bit-identical to ggml_solos_decode_row /
//                            ggml_solos_exl3_tile
//   row modes, W x           the weights are bit-identical; the dot product uses 8-wide FMA accumulators where
//                            the reference adds four scalar partial sums, so W x differs by rounding
//   NanoQuant, W x           the sign dots add 8 values at a time where the reference adds one at a time: rounding
//   EXL3, the rotated input  the same butterflies and products: bit-identical to ggml_solos_trellis_rotate_in
//   EXL3, W x                the products of a tile are added in stream order with 8-wide FMA accumulators where the
//                            reference adds one product at a time: rounding (any column count)
//
// Columns are passed as pointers, so one call serves a batch (x + c * in) and the routed tokens of one expert.
// Without the instruction set ggml_solos_simd_available() is false and nothing else here may be called: the backend
// then runs the reference kernels (solos-ops.cpp).

#pragma once

#include "ggml-backend.h"
#include "ggml-solos.h"

#ifdef __cplusplus
extern "C" {
#endif

bool ggml_solos_simd_available(void);

// floats of scratch ONE thread needs for any kernel below on this tile (independent of the column count)
size_t ggml_solos_simd_scratch(const struct ggml_solos_tile * tile);

// Row r of a row mode, `in` floats.
void ggml_solos_simd_decode_row(const struct ggml_solos_tile * tile, int64_t r, float * dst);

// Row modes: y[c][r] = sum_j W[r, j] x[c][j] for r in [r0, r1).
void ggml_solos_simd_rows(
        const struct ggml_solos_tile * tile,
        const float * const * x, float * const * y, int64_t n_cols,
        int64_t r0, int64_t r1,
        float * scratch);

// NanoQuant, stage 1: z[c * zs + k] for k in [k0, k1) of both factor pairs, zs = ggml_solos_sign_z_size(tile).
void ggml_solos_simd_sign_stage1(
        const struct ggml_solos_tile * tile,
        const float * const * x, int64_t n_cols,
        float * z, int64_t k0, int64_t k1,
        float * scratch);
// NanoQuant, stage 2: y[c][r] for r in [r0, r1) from z.
void ggml_solos_simd_sign_stage2(
        const struct ggml_solos_tile * tile,
        const float * z, int64_t n_cols,
        float * const * y,
        int64_t r0, int64_t r1,
        float * scratch);

// EXL3, stage 1: the rotated input H (suh * x) of the blocks [j0, j1) of 128 inputs, for every column, in the layout
// stage 2 reads. xs: ggml_solos_simd_trellis_x_size(tile, n_cols) floats; the layout depends on n_cols, so both
// stages must be called with the same columns. Up to GGML_SOLOS_SIMD_TRELLIS_STREAM_COLS columns the buffer is small
// enough for every thread to fill its own (ggml_solos_simd_scratch covers it): no thread then waits for another
// between the stages.
#define GGML_SOLOS_SIMD_TRELLIS_STREAM_COLS 8
size_t ggml_solos_simd_trellis_x_size(const struct ggml_solos_tile * tile, int64_t n_cols);
void ggml_solos_simd_trellis_rotate(
        const struct ggml_solos_tile * tile,
        const float * const * x, int64_t n_cols,
        float * xs, int64_t j0, int64_t j1);
// EXL3, stage 2: output blocks [b0, b1) of 128 rows each from xs: the trellis product, the output Hadamard and svh.
void ggml_solos_simd_trellis(
        const struct ggml_solos_tile * tile,
        const float * xs, float * const * y, int64_t n_cols,
        int64_t b0, int64_t b1);

// The 256 values of the EXL3 tile `index` (input tile * (out / 16) + output tile) as the vector decoder reads them,
// in the layout of ggml_solos_exl3_tile: for the tools that prove the two decoders equal. False: no table for this K.
GGML_BACKEND_API bool ggml_solos_simd_exl3_tile(const struct ggml_solos_tile * tile, int64_t index, float * dst);

#ifdef __cplusplus
}
#endif
