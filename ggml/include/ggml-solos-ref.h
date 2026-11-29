// SOLOS codecs with no packed kernel in this build: reference decoders (the dense out x in float32 weight), and the
// packed forward of the two nested codecs.
//
// Families (unified_format/codecs/*.py in the SOLOS repository): residual_binary, trellis_qtip, vptq (versions 1 and 2),
// binary_cluster, orthogonal_affine, sparse_residual, region_mixed. A tile of one of them has the mode
// GGML_SOLOS_REFERENCE in the file. It is refused at load, or, under the reference flag, decoded ONCE to a dense tensor
// (spec section 8.6): ggml_solos_ref_decode is that decoder. Each decoder computes what the Python codec's
// `decode_dense` computes, in the same float32 operations where the codec's own are (the source file states the two
// exceptions and their tolerance).
//
// THE DESCRIPTOR. A codec's parameters are JSON in the container; nothing here parses JSON. The SOLOS writer turns
// them into a small binary tree (solos/export/gguf_solos_layout.py, `descriptor_of`), stored as the I8 tensor
// `<base>.solos.desc`. All integers little-endian:
//
//   descriptor := "SLRD"  u32 version (1)  u32 total_bytes  u32 n_nodes   node
//   node       := u32 codec  u32 out  u32 in  u32 n_int  u32 n_child  u32 node_bytes
//                 i64 ints[n_int]
//                 node[n_child]                       (its children, in order)
//   node_bytes  = 24 + 8 n_int + the node_bytes of its children
//
// `codec` is a ggml_solos_mode value (0 to 8) for a node the kernels of ggml-solos.c decode, or a ggml_solos_ref_codec
// value. A node's bytes are a range of its parent's bytes: the whole tile for the root; the ranges of a child are
// fixed by the parent's own framing (sparse_residual's header, orthogonal_affine's base length) or listed in the
// parent's ints (region_mixed). `ints` per codec:
//
//   GGML_SOLOS_NATIVE          [ggml type id]                       fp (F16) and the i-quants
//   GGML_SOLOS_AFFINE          [bits]
//   GGML_SOLOS_CODEBOOK        [bits, 16 codebook values]           nl4
//   GGML_SOLOS_TERNARY         [dictionary resource id]             needs the materialized dictionary (`shared`)
//   GGML_SOLOS_SIGN            [rank, residual]
//   GGML_SOLOS_TRELLIS         [2 K, codebook]                      exl3
//   GGML_SOLOS_AFFINE_GROUPED  [bits, group size]
//   GGML_SOLOS_TCQ             [resource id, 16 float32 bit patterns]
//   RESIDUAL_BINARY            []
//   TRELLIS_QTIP               [2 rate]                             3, 4 or 5
//   VPTQ1                      [v, K, Kr]
//   VPTQ2                      [v, K, Kr, groups, edges[groups + 1]]
//   BINARY_CLUSTER             [v, K]
//   ORTHOGONAL                 [block size, base payload bytes]     one child: int_affine or int_affine_grouped
//   SPARSE_RESIDUAL            [nnz, index coding (0 flat32, 1 rowdelta16)]   one child: the base
//   REGION_MIXED               [n_regions, then per region: row_start, row_stop, col_start, col_stop,
//                               payload_offset, payload_bytes, scales_offset, scales_bytes]   one child per region
//
// residual_binary, trellis_qtip and binary_cluster need no stored descriptor: their parameters fit the tile table's
// p1 and p2 (ggml_solos_ref_desc_from_params builds the one-node descriptor).

#pragma once

#include "ggml-solos.h"

#ifdef __cplusplus
extern "C" {
#endif

// The codec of a reference tile. Written in the file (solos.tile.p0 of a GGML_SOLOS_REFERENCE tile, and in
// descriptors): never renumber. Values below 32 are ggml_solos_mode values.
enum ggml_solos_ref_codec {
    GGML_SOLOS_REF_RESIDUAL_BINARY = 32,
    GGML_SOLOS_REF_TRELLIS_QTIP    = 33,
    GGML_SOLOS_REF_VPTQ1           = 34,
    GGML_SOLOS_REF_VPTQ2           = 35,
    GGML_SOLOS_REF_BINARY_CLUSTER  = 36,
    GGML_SOLOS_REF_ORTHOGONAL      = 37,
    GGML_SOLOS_REF_SPARSE_RESIDUAL = 38,
    GGML_SOLOS_REF_REGION_MIXED    = 39,
};

#define GGML_SOLOS_REF_DESC_VERSION 1
#define GGML_SOLOS_REF_DESC_HEADER  16     // bytes before the root node
#define GGML_SOLOS_REF_NODE_HEADER  24

// A materialized ternary dictionary (the tensors solos.dict.<id>.sym / .off): what a ternary_dict region decodes with.
struct ggml_solos_ref_shared {
    int64_t         id;
    const int8_t  * sym;
    const int32_t * off;
    int64_t         n_codewords;   // `off` holds n_codewords + 1 values
};

// One tile: its descriptor and its stored bytes (payload and scales as the container holds them).
struct ggml_solos_ref_tile {
    const uint8_t * desc;
    size_t          desc_size;
    const uint8_t * payload;
    size_t          payload_size;
    const uint8_t * scales;
    size_t          scales_size;
    const struct ggml_solos_ref_shared * shared;
    int             n_shared;
};

GGML_API const char * ggml_solos_ref_codec_name(int codec);

// The bytes of the descriptor that starts at `desc` (several may be concatenated: one per stacked expert).
// 0 if `desc` does not start a well-formed descriptor header within `size` bytes.
GGML_API size_t ggml_solos_ref_desc_size(const uint8_t * desc, size_t size);

// The root node's codec, out and in. false for a malformed descriptor.
GGML_API bool ggml_solos_ref_desc_root(const uint8_t * desc, size_t size, int * codec, int64_t * out, int64_t * in);

// The one-node descriptor of a codec whose parameters are (p1, p2) of the tile table. Returns its bytes written to
// `dst` (at most `cap`), or 0 when the codec needs a stored descriptor.
GGML_API size_t ggml_solos_ref_desc_from_params(int codec, int64_t out, int64_t in, int32_t p1, int32_t p2, uint8_t * dst, size_t cap);

// The ternary dictionary resource ids the descriptor's nodes name, without repeats. Returns their count (at most
// `cap` are written), or -1 for a malformed descriptor.
GGML_API int ggml_solos_ref_shared_ids(const uint8_t * desc, size_t size, int64_t * ids, int cap);

// The dense out x in weight, row-major (w[r * in + j]), `out` and `in` those of the descriptor's root.
// Returns false and writes the reason to `err` for a malformed tile or descriptor; never reads outside the buffers.
GGML_API bool ggml_solos_ref_decode(const struct ggml_solos_ref_tile * tile, float * w, char * err, size_t err_size);

// ---- the packed forward of the nested codecs (sparse_residual, region_mixed) -------------------------------------------
// y = W x computed as usbrt does (usbrt/kernels/sparse_residual.py, region_mixed.py): every child through its own packed
// kernel of ggml-solos.c, composed; the dense weight of the tile is never built.
//   sparse_residual: y = base(x), then y[r] += value * x[c] for each stored correction (r, c)
//   region_mixed:    y[row_start:row_stop] += child(x[col_start:col_stop]) for each region
// Returns false (with the reason) when the root is not one of the two, or a child has no packed kernel here (a
// reference codec nested as a base).
GGML_API bool ggml_solos_ref_nested_forward(
        const struct ggml_solos_ref_tile * tile,
        const float * x, int64_t x_stride, int64_t n_cols,
        float * y, int64_t y_stride,
        char * err, size_t err_size);

#ifdef __cplusplus
}
#endif
