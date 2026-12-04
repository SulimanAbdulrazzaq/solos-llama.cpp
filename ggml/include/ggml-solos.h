// SOLOS codecs in ggml: the packed tile view, the reference kernels and the three graph operations.
//
// A SOLOS GGUF (solos/export/gguf_solos.py in the SOLOS repository; docs/future/GGUF_FULL_SUPPORT_SPEC.md) stores each
// compressed weight as the bytes its codec wrote: packed k-bit codes, packed sign bits, trellis words, with the scales
// beside them. Nothing here ever builds the dense out x in weight to compute: every kernel reads the packed bytes.
//
//   GGML_OP_SOLOS_MUL_MAT      y = W x            for one tile
//   GGML_OP_SOLOS_MUL_MAT_ID   y = W[id] x        for one codec group of a layer's experts
//   GGML_OP_SOLOS_GET_ROWS     rows of W          for an embedding table
//
// The functions named ggml_solos_* below the builders are the reference kernels in plain C (ggml-solos.c). The CPU
// backend calls them (ggml-cpu/solos-ops.cpp); a tool or a test can call them directly.

#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// The kernel mode of a tile. The values are written in the file (solos.tile.mode): never renumber.
enum ggml_solos_mode {
    GGML_SOLOS_NATIVE         = 0,   // a mainline ggml type (fp, i-quants): rows through the type's own to_float
    GGML_SOLOS_AFFINE         = 1,   // int_affine: w = scale * (code - zero); p0 = bits; scales f32 [2, out]
    GGML_SOLOS_CODEBOOK       = 2,   // nl4: w = scale * codebook[code]; p0 = bits; scales f16 [out]; extra = i8 codebook
    GGML_SOLOS_TERNARY        = 3,   // ternary_dict as stored (entropy-coded): transcoded to ROWLUT at load, never run
    GGML_SOLOS_SIGN           = 4,   // NanoQuant: sign(U), sign(V) and four scale vectors; p0 = rank, p1 = residual
    GGML_SOLOS_TRELLIS        = 5,   // EXL3: p0 = 2 K, p1 = codebook (0 3inst, 1 mcg, 2 mul1); scales f16 = suh, svh
    GGML_SOLOS_AFFINE_GROUPED = 6,   // int_affine_grouped: p0 = bits, p1 = group size; scales f16 (out, groups, 2)
    GGML_SOLOS_TCQ            = 7,   // trellis@1: w = codebook[state] * row scale; scales f32 [out]; extra = f32 codebook
    GGML_SOLOS_ROWLUT         = 8,   // resident ternary: 2-bit symbols, w = (0, min, max)[symbol]; scales f32 [2, out]
    GGML_SOLOS_MIXED_ROWS     = 9,   // int_rows_mixed (a token embedding, rows of 1 to 3 code widths): payload[0] = the
                                     // slot map u32 [out], payload[1 + c] = class c's rows; p0 = rows of class 0,
                                     // p1 = bits_0 | bits_1 << 4 | bits_2 << 8 | classes << 12, p2 = rows of class 1;
                                     // scales f32 [2, out] by ROW id: w = scale * (code - zero)
    GGML_SOLOS_FTRELLIS       = 10,  // ftrellis (the Factored Trellis): W = A B, B (rank x in) and A (out x rank) each an
                                     // EXL3 matrix (GGML_SOLOS_TRELLIS layout). p0 = rank, p1 = 2 K_A | codebook_A << 8,
                                     // p2 = 2 K_B | codebook_B << 8. Tile view: payload[0] = B's trellis, payload[1] = A's,
                                     // payload[2] = A's scales f16 (suh rank, svh out); scales = B's f16 (suh in, svh rank).
                                     // No graph node has this mode: the graph runs it as TWO TRELLIS nodes, y = A (B x)
                                     // (ggml_solos_ftrellis_factor), the rank-wide vector between them an F32 tensor.
    // Three FILE modes made of plain EXL3 matrices (2026-12-04). No graph node has modes 11 or 12: the loader turns a
    // tile into one TRELLIS unit per stored matrix plus index tensors (llama-solos.cpp), so every product is a TRELLIS
    // node. Slots: `weight` = matrix 0's trellis, `solos.t<g>` = matrix g's, `solos.s<g>` = matrix g's f16 scales.
    GGML_SOLOS_TRELLIS_ROWS   = 11,  // exl3_rows: the weight's rows in G groups (stored order), each an EXL3 matrix,
                                     // then `solos.pos` = the stored position of every row (u16 / u32; absent: none).
                                     // p0 = G, p1 = position bytes (0, 2, 4), p2 = codebook of group g at bits 2g
    GGML_SOLOS_TRELLIS_PARTS  = 12,  // exl3_parts: kept rows (p0 bit 8 = 0) or columns (= 1) in parts, each an EXL3
                                     // matrix; `solos.index` = the row / column of W of every stored unit (u16 / u32);
                                     // every other row / column of W is zero. p0 = parts | axis << 8, p1 = index bytes,
                                     // p2 = codebooks as for 11
    GGML_SOLOS_TRELLIS_TABLE  = 13,  // exl3_table: a lookup table in up to 8 classes by row usage, class c's rows an EXL3
                                     // matrix coded in chunks (`solos.s<c>` = its chunks' suh, then its svh), then
                                     // `solos.map` = the class of every row (u8). File: p0 = classes, p1 = chunk rows,
                                     // p2 = codebooks as for 11. A GRAPH node of this mode is one class, lookups only:
                                     // out = the class's stored rows, p0 = 2 K, p1 = codebook | class << 4 | (chunk / 128)
                                     // << 8, p2 = the table's rows; payload[0] = the class's trellis, [1] = the row map
                                     // (u8, p2 bytes), [2] = the rank index (u32 [8, ceil(p2 / GGML_SOLOS_RANK_WINDOW)]:
                                     // the rows of each class before each window); scales = the class's suh then svh
    GGML_SOLOS_REFERENCE      = 250, // no packed kernel: refused, or decoded once at load under the reference flag
};

#define GGML_SOLOS_MAX_PAYLOAD 4
#define GGML_SOLOS_RANK_WINDOW 1024   // GGML_SOLOS_TRELLIS_TABLE: rows a rank-index entry spans
#define GGML_SOLOS_MAX_PARTS   8      // modes 11 to 13: the most EXL3 matrices one tile holds

// Stored in the node's op_params (16 x int32).
struct ggml_solos_params {
    int32_t mode;
    int32_t out;         // output features of ONE tile
    int32_t in;          // input features
    int32_t p0;
    int32_t p1;
    int32_t p2;
    int32_t n_payload;   // payload sources
    int32_t has_scales;
    int32_t has_extra;
    int32_t group;       // SOLOS_MUL_MAT_ID: the codec group this node computes
    int32_t n_tiles;     // tiles stacked along the last dimension of every source (1 for SOLOS_MUL_MAT)
};

// One tile's packed operands: pointers into tensor data, nothing owned.
struct ggml_solos_tile {
    int32_t mode;
    int32_t out;
    int32_t in;
    int32_t p0;
    int32_t p1;
    int32_t p2;
    const uint8_t * payload[GGML_SOLOS_MAX_PAYLOAD];
    const uint8_t * scales;
    const uint8_t * extra;
    enum ggml_type  native_type;   // GGML_SOLOS_NATIVE
};

// ---- graph builders ------------------------------------------------------------------------------------------------

// x: [in, ...]; result: F32 [out, x->ne[1], x->ne[2], x->ne[3]]
GGML_API struct ggml_tensor * ggml_solos_mul_mat(
        struct ggml_context           * ctx,
        const struct ggml_solos_params * params,
        struct ggml_tensor           ** payload,
        struct ggml_tensor            * scales,   // may be NULL
        struct ggml_tensor            * extra,    // may be NULL
        struct ggml_tensor            * x);

// x: [in, n_expert_used, n_tokens] (n_expert_used may be 1 and is then broadcast); ids: I32 [n_expert_used, n_tokens];
// map: I32 [2, n_expert] = (group, slot) of every expert. Result: F32 [out, n_expert_used, n_tokens], zero where the
// routed expert belongs to another group.
GGML_API struct ggml_tensor * ggml_solos_mul_mat_id(
        struct ggml_context           * ctx,
        const struct ggml_solos_params * params,
        struct ggml_tensor           ** payload,
        struct ggml_tensor            * scales,
        struct ggml_tensor            * extra,
        struct ggml_tensor            * x,
        struct ggml_tensor            * ids,
        struct ggml_tensor            * map);

// ids: I32 [n]; result: F32 [in, n], row ids[i] of the tile
GGML_API struct ggml_tensor * ggml_solos_get_rows(
        struct ggml_context           * ctx,
        const struct ggml_solos_params * params,
        struct ggml_tensor           ** payload,
        struct ggml_tensor            * scales,
        struct ggml_tensor            * extra,
        struct ggml_tensor            * ids);

GGML_API void ggml_solos_get_params(const struct ggml_tensor * node, struct ggml_solos_params * params);

// A card's copy of a SOLOS product node under tensor parallelism (ggml-backend-meta.cpp): its parameters take the
// card's output rows (the node's ne[0]) and input features (its activation's ne[0]). Lookups are left as they are.
GGML_API void ggml_solos_localize_params(struct ggml_tensor * node);

// The tile view of a node's sources; `slot` selects one tile of a stacked group (0 for a single tile).
// first_src: the index of the first payload source (1 for SOLOS_MUL_MAT and SOLOS_GET_ROWS, 3 for SOLOS_MUL_MAT_ID).
GGML_API void ggml_solos_tile_of(const struct ggml_tensor * node, int first_src, int64_t slot, struct ggml_solos_tile * tile);

// the storage types' to_float: the raw codes as floats (the weights need the tile's scales)
GGML_API void ggml_solos_to_float_b1(const void * x, float * y, int64_t n);
GGML_API void ggml_solos_to_float_u2(const void * x, float * y, int64_t n);
GGML_API void ggml_solos_to_float_u3(const void * x, float * y, int64_t n);
GGML_API void ggml_solos_to_float_u4(const void * x, float * y, int64_t n);
GGML_API void ggml_solos_to_float_u5(const void * x, float * y, int64_t n);
GGML_API void ggml_solos_to_float_u6(const void * x, float * y, int64_t n);
GGML_API void ggml_solos_to_float_u7(const void * x, float * y, int64_t n);
GGML_API void ggml_solos_to_float_u8(const void * x, float * y, int64_t n);

GGML_API bool ggml_solos_is_type(enum ggml_type type);   // one of the SOLOS storage types
GGML_API bool ggml_solos_is_op(enum ggml_op op);
GGML_API const char * ggml_solos_mode_name(int mode);
GGML_API bool ggml_solos_mode_is_row(int mode);          // one row decodes on its own (every mode but SIGN / TRELLIS)
// GGML_SOLOS_MIXED_ROWS: the class count of a tile's parameters (0: no valid table), each class's bits, rows and
// first storage slot
GGML_API int ggml_solos_mixed_classes(const struct ggml_solos_tile * t, int bits[3], int64_t rows[3], int64_t first[3]);
GGML_API int ggml_solos_mixed_classes_of(int64_t out, int32_t p0, int32_t p1, int32_t p2, int bits[3], int64_t rows[3],
                                         int64_t first[3]);

// GGML_SOLOS_TRELLIS: row r of W (out x in), `in` floats, from its 128-row block (EXL3's output rotation spans it);
// r < 0 gives a zero row. GGML_SOLOS_TRELLIS_TABLE (a graph node's tile): table row r if its class is the node's, else
// zeros. The two lookups GGML_OP_SOLOS_GET_ROWS runs for EXL3 (a token embedding, an n-gram table).
GGML_API void ggml_solos_trellis_decode_row(const struct ggml_solos_tile * t, int64_t r, float * dst);
GGML_API void ggml_solos_table_decode_row(const struct ggml_solos_tile * t, int64_t r, float * dst);
// GGML_SOLOS_TRELLIS_TABLE: the rank index of a row map (`rows` bytes, one class each) into `rank` (u32 [8, windows])
GGML_API void ggml_solos_table_rank(const uint8_t * map, int64_t rows, uint32_t * rank);
GGML_API int64_t ggml_solos_table_windows(int64_t rows);

// GGML_SOLOS_FTRELLIS: one factor of a Factored Trellis tile as a GGML_SOLOS_TRELLIS tile (which = 0: B, rank x in;
// which = 1: A, out x rank), from the tile's parameters (or a tile view; the params form leaves the operands unset).
// Returns false for parameters no tile has (a rank that is not a positive multiple of 128 within min(out, in), a K or
// a codebook EXL3 does not have, out or in not multiples of 128).
GGML_API bool ggml_solos_ftrellis_factor_params(const struct ggml_solos_params * p, int which, struct ggml_solos_params * factor);
GGML_API bool ggml_solos_ftrellis_factor(const struct ggml_solos_tile * t, int which, struct ggml_solos_tile * factor);

// ---- reference kernels (plain C; float32 accumulation, in the order the usbrt kernels use) -------------------------

GGML_API int64_t ggml_solos_code_row_bytes(int64_t in, int bits);

// The bytes ONE tile's tensors must hold for its mode and parameters: payload[i] for each payload tensor of the mode
// (0 where the mode has none) and the scales. `native_type`: the payload's type, read for GGML_SOLOS_NATIVE only.
// Returns false for a mode with no size rule. A loader checks these before any kernel reads the tensors.
GGML_API bool ggml_solos_tile_bytes(const struct ggml_solos_params * p, enum ggml_type native_type,
                                    int64_t payload[GGML_SOLOS_MAX_PAYLOAD], int64_t * scales);

// Row r of the dense weight, `in` floats. Row modes only.
GGML_API void ggml_solos_decode_row(const struct ggml_solos_tile * tile, int64_t r, float * dst);

// y[c * y_stride + r] = sum_j W[r, j] x[c * x_stride + j] for r in [r0, r1), c in [0, n_cols). Row modes only.
// rowbuf: `in` floats of scratch.
GGML_API void ggml_solos_rows_matmul(
        const struct ggml_solos_tile * tile,
        const float * x, int64_t x_stride, int64_t n_cols,
        float * y, int64_t y_stride,
        int64_t r0, int64_t r1,
        float * rowbuf);

// NanoQuant, stage 1: z[c * zs + k] for k in [k0, k1), with zs = ggml_solos_sign_z_size(tile) floats per column.
GGML_API int64_t ggml_solos_sign_z_size(const struct ggml_solos_tile * tile);
GGML_API void ggml_solos_sign_stage1(
        const struct ggml_solos_tile * tile,
        const float * x, int64_t x_stride, int64_t n_cols,
        float * z, int64_t k0, int64_t k1,
        float * colbuf);                                   // `in` floats of scratch
// NanoQuant, stage 2: y rows [r0, r1) from z.
GGML_API void ggml_solos_sign_stage2(
        const struct ggml_solos_tile * tile,
        const float * z, int64_t n_cols,
        float * y, int64_t y_stride,
        int64_t r0, int64_t r1);

// EXL3, stage 1: xr[c * in + j] = H(suh * x) for columns [c0, c1).
GGML_API void ggml_solos_trellis_rotate_in(
        const struct ggml_solos_tile * tile,
        const float * x, int64_t x_stride,
        float * xr, int64_t c0, int64_t c1);
// EXL3, stage 2: output blocks [b0, b1) of 128 rows each: the trellis matmul, the output Hadamard and svh.
GGML_API void ggml_solos_trellis_blocks(
        const struct ggml_solos_tile * tile,
        const float * xr, int64_t n_cols,
        float * y, int64_t y_stride,
        int64_t b0, int64_t b1);

// The whole forward of one tile on one thread, any executable mode. scratch: ggml_solos_scratch_size() floats.
GGML_API int64_t ggml_solos_scratch_size(const struct ggml_solos_tile * tile, int64_t n_cols);
GGML_API void ggml_solos_forward(
        const struct ggml_solos_tile * tile,
        const float * x, int64_t x_stride, int64_t n_cols,
        float * y, int64_t y_stride,
        float * scratch);

// The dense out x in weight (row-major, W[r * in + j]): the reference for tests, tools and the reference flag.
// Returns false for a mode with no decoder here.
GGML_API bool ggml_solos_decode_dense(const struct ggml_solos_tile * tile, float * w);

// The 256 fp16 values of one EXL3 tile as floats, tile[r * 16 + c] (r on the input side).
GGML_API void ggml_solos_exl3_tile(const uint16_t * words, int k2, int codebook, float * tile);

// ternary_dict -> resident 2-bit symbols (GGML_SOLOS_ROWLUT). row_off: out + 1 offsets into `codewords`;
// dict_sym / dict_off: the materialized dictionary (solos.dict.<id>.sym / .off), n_codewords entries.
// dst: out * ceil(in / 4) bytes, zeroed by the caller. Returns false on a malformed stream.
GGML_API bool ggml_solos_ternary_transcode(
        const int32_t * row_off, const uint16_t * codewords, int64_t n_words,
        const int8_t * dict_sym, const int32_t * dict_off, int64_t n_codewords,
        int64_t out, int64_t in, uint8_t * dst);

// The count of SOLOS operations a backend other than the weight's own had to run (expected 0 on CUDA; spec 8.4).
GGML_API void    ggml_solos_fallback_add(int64_t n);
GGML_API int64_t ggml_solos_fallback_count(void);

#ifdef __cplusplus
}
#endif
