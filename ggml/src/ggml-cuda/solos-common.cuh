#pragma once

// The SOLOS operations on CUDA (ggml-solos.h): GGML_OP_SOLOS_MUL_MAT, GGML_OP_SOLOS_MUL_MAT_ID, GGML_OP_SOLOS_GET_ROWS.
//
// THE DEFINITION of every codec's arithmetic is the reference in ggml-solos.c. Each kernel here names the reference
// function it mirrors and computes every weight with the same operations in the same order; only the order of a
// sum over the contraction dimension differs where a thread block reduces in parallel.
//
// The rule of these kernels (SOLOS eligibility rule): the packed bytes are the operand. A weight is decoded in
// registers and multiplied; no dense weight, whole or in blocks, is written to memory. The only memory a call takes
// beside its output is activation-sized scratch from the pool (NanoQuant: rank floats per column, EXL3: the rotated
// input).
//
//   solos-scalar.cu   y = W x for every codec whose weight (row, column) decodes on its own: int_affine, nl4, resident
//                     ternary, int_affine_grouped, trellis@1 (TCQ), float rows, and the EXL3 trellis between its rotations
//   solos-sign.cu     NanoQuant: two sign-matrix products
//   solos-exl3.cu     EXL3: the two Hadamard rotations around the trellis product
//   solos-exl3-tile.cu  EXL3 for a few tokens (generation): a warp decodes a 16 x 16 tile from its ring words
//   solos-lookup.cu   GGML_OP_SOLOS_GET_ROWS
//   solos-moe.cu      the tile view of a node, what this backend supports, and the two matmul operations (the expert
//                     routing of GGML_OP_SOLOS_MUL_MAT_ID is read on the device: no host synchronization)

#include "common.cuh"
#include "convert.cuh"
#include "ggml-solos.h"

#include <limits>

// threads of a block in the matmul kernels (a power of two: the reduction halves it)
#ifndef SOLOS_CUDA_NT
#define SOLOS_CUDA_NT 256
#endif

// up to this many tokens a thread block computes ONE output of one column (as MMVQ_MAX_BATCH_SIZE); above it a thread
// computes one output row of a tile of columns
#define SOLOS_CUDA_VEC_MAX_TOKENS 8

// columns of a tile and contraction steps per staging round of the many-column kernel
#define SOLOS_CUDA_MAT_TM 32
#define SOLOS_CUDA_MAT_BK 128

#define SOLOS_INV_SQRT_128 0.08838834764831845f

static constexpr float SOLOS_CUDA_NAN = std::numeric_limits<float>::quiet_NaN();

// how one weight is decoded: a compile-time parameter of the kernels
enum solos_kmode : int {
    SOLOS_K_NONE = -1,
    SOLOS_K_AFFINE = 0,     // GGML_SOLOS_AFFINE
    SOLOS_K_CODEBOOK,       // GGML_SOLOS_CODEBOOK
    SOLOS_K_ROWLUT,         // GGML_SOLOS_ROWLUT
    SOLOS_K_GROUPED,        // GGML_SOLOS_AFFINE_GROUPED
    SOLOS_K_TCQ,            // GGML_SOLOS_TCQ
    SOLOS_K_F32,            // GGML_SOLOS_NATIVE, float rows
    SOLOS_K_F16,
    SOLOS_K_BF16,
    SOLOS_K_EXL3_3INST,     // GGML_SOLOS_TRELLIS between its rotations, by codebook
    SOLOS_K_EXL3_MCG,
    SOLOS_K_EXL3_MUL1,
};

// ---- device: the columns of a matmul ------------------------------------------------------------------------------------
// Column p of the result reads the activations x(p) and one tile of the node's stacked tiles.
//   GGML_OP_SOLOS_MUL_MAT:    x is [in, n_cols]; every column reads tile 0.
//   GGML_OP_SOLOS_MUL_MAT_ID: p = token * n_ids + e; the tile is the slot of the routed expert ids[e, token] when that
//                             expert belongs to this node's group. ids and map are read here, on the device.

#define SOLOS_SLOT_OTHER (-1)   // the routed expert belongs to another group: this node contributes zero
#define SOLOS_SLOT_BAD   (-2)   // the map names a slot the group does not have: the result is NaN (the CPU aborts)

struct solos_cols {
    const float   * x;
    int64_t         x_n0;      // columns per step of x's last dimension: n_ids, or 1 for a plain [in, n_cols] array
    int64_t         x_ne1;     // x->ne[1] when x_n0 > 1 (1: one activation per token, read by all of its experts)
    int64_t         x_s1;      // floats between two activations along dimension 1
    int64_t         x_s2;      // floats between two activations along the last dimension
    const int32_t * ids;       // null for GGML_OP_SOLOS_MUL_MAT
    int64_t         ids_s0;    // int32 between two ids of a token
    int64_t         ids_s1;    // int32 between two tokens
    int64_t         n_ids;     // routed experts per token
    const int32_t * map;       // (group, slot) of every expert
    int32_t         n_expert;
    int32_t         group;
    int32_t         n_tiles;
    int64_t         n_cols;
};

static __device__ __forceinline__ int solos_cols_slot(const solos_cols & cols, const int64_t p) {
    if (cols.ids == nullptr) {
        return 0;
    }
    const int64_t t  = p / cols.n_ids;
    const int64_t e  = p - t * cols.n_ids;
    const int32_t id = cols.ids[t * cols.ids_s1 + e * cols.ids_s0];
    if (id < 0 || id >= cols.n_expert || cols.map[2 * id] != cols.group) {
        return SOLOS_SLOT_OTHER;
    }
    const int32_t slot = cols.map[2 * id + 1];
    return slot >= 0 && slot < cols.n_tiles ? slot : SOLOS_SLOT_BAD;
}

static __device__ __forceinline__ const float * solos_cols_x(const solos_cols & cols, const int64_t p) {
    if (cols.x_n0 == 1) {
        return cols.x + p * cols.x_s2;
    }
    const int64_t t = p / cols.x_n0;
    const int64_t e = p - t * cols.x_n0;
    return cols.x + (e % cols.x_ne1) * cols.x_s1 + t * cols.x_s2;
}

// ---- device: readers (ggml-solos.c: solos_f16, solos_f32, solos_code, solos_sign_bit) ---------------------------------------

static __device__ __forceinline__ float solos_f16(const uint8_t * p, const int64_t i) {
    return __half2float(((const half *) p)[i]);
}

static __device__ __forceinline__ float solos_f32(const uint8_t * p, const int64_t i) {
    return ((const float *) p)[i];
}

// the fp16 value with these 16 bits
static __device__ __forceinline__ float solos_fp16_bits(const uint32_t bits) {
    const uint16_t u = (uint16_t) bits;
    return __half2float(*((const half *) &u));
}

// code j of a row of k-bit codes, least significant bit first; a code never crosses the end of its row
static __device__ __forceinline__ uint32_t solos_code(const uint8_t * row, const int64_t j, const int bits) {
    const int64_t bit = j * bits;
    const int64_t b   = bit >> 3;
    const int     sh  = (int) (bit & 7);
    uint32_t v = row[b];
    if (sh + bits > 8) {
        v |= (uint32_t) row[b + 1] << 8;
    }
    return (v >> sh) & ((1u << bits) - 1u);
}

// bit i of a sign stream, most significant bit first; 1 means +1
static __device__ __forceinline__ int solos_sign_bit(const uint8_t * bits, const int64_t i) {
    return (bits[i >> 3] >> (7 - (int) (i & 7))) & 1;
}

// ---- device: EXL3 (ggml-solos.c: solos_exl3_value, ggml_solos_exl3_tile) ----------------------------------------------------

template <int CODEBOOK>   // 0 3inst, 1 mcg, 2 mul1
static __device__ __forceinline__ float solos_exl3_value(uint32_t x) {
    x &= 0xFFFFu;
    if (CODEBOOK == 2) {
        // mul1: (1024 + bytesum) * fp16(0x1EEE) + fp16(0xC931): exact in float32 (with or without a fused multiply-add),
        // then one rounding to fp16
        x *= 0x83DCD12Du;
        const uint32_t bsum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
        const float v = (float) (1024u + bsum) * solos_fp16_bits(0x1EEEu) + solos_fp16_bits(0xC931u);
        return __half2float(__float2half(v));
    }
    if (CODEBOOK == 0) {
        x = x * 89226354u + 64248484u;        // 3inst
    } else {
        x = x * 0xCBAC1FEDu;                  // mcg
    }
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const float lo = solos_fp16_bits(x & 0xFFFFu);
    const float hi = solos_fp16_bits(x >> 16);
    return __half2float(__float2half(lo + hi));
}

// The 16-bit window of tile element (r, c), r on the input side. The reference walks the tile's ring of 128 * k2 bits
// in ring order and keeps the last 16 bits read; here the window of one element is addressed directly:
//   ring position i of (r, c)  = the inverse of the reference's i -> (r, c)
//   bits read through i        = (i + 1) * (k2 / 2), plus one for every odd position up to i when k2 is odd
static __device__ __forceinline__ uint32_t solos_exl3_window(const uint16_t * tile, const int k2, const int r, const int c) {
    const int t = ((c & 7) << 2) | ((r & 7) >> 1);
    const int j = (r & 1) | ((r >> 3) << 1) | ((c >> 3) << 2);
    const int i = t * 8 + j;

    int end = (i + 1) * (k2 >> 1);
    if (k2 & 1) {
        end += (i >> 4) * 8 + (((i & 15) + 1) >> 1);
    }
    const int ring  = 128 * k2;
    const int start = end >= 16 ? end - 16 : end - 16 + ring;   // the window wraps: the ring is tail-biting
    const int n_u32 = 4 * k2;
    const int w0    = start >> 5;
    const int w1    = w0 + 1 == n_u32 ? 0 : w0 + 1;

    // ring bit q is bit (31 - q % 32) of 32-bit word q / 32; a word is two uint16, low half first
    const uint64_t a = (uint32_t) tile[2 * w0] | ((uint32_t) tile[2 * w0 + 1] << 16);
    const uint64_t b = (uint32_t) tile[2 * w1] | ((uint32_t) tile[2 * w1 + 1] << 16);
    return (uint32_t) ((((a << 32) | b) >> (48 - (start & 31))) & 0xFFFFu);
}

// SOLOS_EXL3_PAIR 1: the tile kernels decode two EXL3 values per fp16 pair operation (half2 intrinsics and __dp4a, as
// ExLlamaV3's codebook.cuh). 0: one value at a time through solos_exl3_value, with the intrinsics of the plain kernels
// only (the way out if a compiler rejects the pair form: -DSOLOS_EXL3_PAIR=0). The values are the same bits either way.
#ifndef SOLOS_EXL3_PAIR
#define SOLOS_EXL3_PAIR 1
#endif

#if SOLOS_EXL3_PAIR

// the fp16 value with these 16 bits, as a half
static __device__ __forceinline__ half solos_half_bits(const uint32_t bits) {
    const uint16_t u = (uint16_t) bits;
    return *((const half *) &u);
}

// c + the sum of the four bytes of x
static __device__ __forceinline__ uint32_t solos_bytesum(const uint32_t x, const uint32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __dp4a(x, 0x01010101u, c);
#else
    return c + (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
#endif
}

// Two EXL3 values from two windows, as ExLlamaV3's decode_3inst_2 (codebook.cuh).
//   3inst (0), mcg (1): the two halves of a mixed word are fp16 bit patterns and their sum is ONE fp16 addition.
//   mul1 (2):           fp16(1024 + bytesum) * fp16(0x1EEE) + fp16(0xC931) as ONE fp16 multiply-add; the fp16 with the
//                       bits 0x6400 + s is 1024 + s.
// These are the reference's values: solos_exl3_value computes the same sum, or the same multiply-add, in float32, where
// it is exact, and rounds it to fp16 once.
template <int CODEBOOK>
static __device__ __forceinline__ half2 solos_exl3_value2(uint32_t x0, uint32_t x1) {
    x0 &= 0xFFFFu;
    x1 &= 0xFFFFu;
    if (CODEBOOK == 2) {
        const half2 n = __halves2half2(
            solos_half_bits(solos_bytesum(x0 * 0x83DCD12Du, 0x6400u)), solos_half_bits(solos_bytesum(x1 * 0x83DCD12Du, 0x6400u)));
        return __hfma2(n, __half2half2(solos_half_bits(0x1EEEu)), __half2half2(solos_half_bits(0xC931u)));
    }
    if (CODEBOOK == 0) {
        x0 = x0 * 89226354u + 64248484u;      // 3inst
        x1 = x1 * 89226354u + 64248484u;
    } else {
        x0 = x0 * 0xCBAC1FEDu;                // mcg
        x1 = x1 * 0xCBAC1FEDu;
    }
    x0 = (x0 & 0x8FFF8FFFu) ^ 0x3B603B60u;
    x1 = (x1 & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const half2 lo = __halves2half2(solos_half_bits(x0), solos_half_bits(x1));
    const half2 hi = __halves2half2(solos_half_bits(x0 >> 16), solos_half_bits(x1 >> 16));
    return __hadd2(lo, hi);
}

#endif // SOLOS_EXL3_PAIR

// ring bits a lane has consumed through its position j (0..7): a position takes K bits, or floor(K) and one more at odd
// positions for a half rate (k2 = 2 K)
static constexpr __device__ int solos_exl3_cum(const int k2, const int j) {
    return (j + 1) * (k2 >> 1) + (k2 & 1) * ((j + 1) >> 1);
}

// 64 ring bits of a tile from ring bit 32 * w0 + off, the first one in bit 63. `words` are the tile's 32-bit ring words
// (a word is two of the tile's uint16, low half first: a little-endian uint32), n_u32 = 4 * k2 of them; the ring wraps.
static __device__ __forceinline__ uint64_t solos_exl3_bits64(const uint32_t * words, const int n_u32, const int w0, const int off) {
    const int      w1 = w0 + 1 == n_u32 ? 0 : w0 + 1;
    const int      w2 = w1 + 1 == n_u32 ? 0 : w1 + 1;
    const uint64_t hi = ((uint64_t) words[w0] << 32) | (uint64_t) words[w1];
    return (hi << off) | ((uint64_t) words[w2] >> (32 - off));   // off == 0: a 64-bit shift by 32 leaves nothing of word 2
}

// the two rotations of an EXL3 weight (solos-exl3.cu, solos-exl3-tile.cu)
struct solos_exl3_rot {
    const uint8_t * scales;         // f16: suh(in) then svh(out); tile slot 0
    int64_t         scales_stride;
    int32_t         out;
    int32_t         in;
};

// The unnormalized 128-point Walsh-Hadamard transform of one warp's values: element e = i * warp_size + lane.
// Stages in the reference's order (solos_fwht128: len = 1, 2, 4, ...): inside the warp by shuffles, above it between
// the registers of a thread.
template <int EL_W>
static __device__ __forceinline__ void solos_fwht128_warp(float * reg, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int i = 0; i < EL_W; ++i) {
            const float val  = reg[i];
            const float val2 = __shfl_xor_sync(0xFFFFFFFF, val, h, warp_size);
            reg[i] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = warp_size; h < 128; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int i = 0; i < EL_W; i += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float a = reg[i + k];
                const float b = reg[i + k + step];
                reg[i + k]        = a + b;
                reg[i + k + step] = a - b;
            }
        }
    }
}

// ---- device: one weight of a row (ggml-solos.c: ggml_solos_decode_row; EXL3: ggml_solos_trellis_blocks) ---------------------
// "Row" r is the OUTPUT index of the weight and j the input index, for every mode.

struct solos_rows {
    const uint8_t * payload;          // tile slot 0
    int64_t         payload_stride;   // bytes from one stacked tile to the next
    const uint8_t * scales;
    int64_t         scales_stride;
    const uint8_t * extra;            // a codebook: one for every tile of the node
    int64_t         row_bytes;        // bytes of one packed row
    int32_t         out;
    int32_t         in;
    int32_t         bits;             // code width; EXL3: 2 K
    int32_t         group_size;       // int_affine_grouped
};

struct solos_row {
    const uint8_t * codes;            // the packed row; EXL3: the tile slot's trellis
    const uint8_t * aux;              // int_affine_grouped: the row's (scale, zero) pairs
    float           a;
    float           b;
    int32_t         i0;               // EXL3: the output tile of the row
    int32_t         i1;               // EXL3: the column of the row inside its tile
};

template <int MODE>
static __device__ __forceinline__ solos_row solos_row_load(const solos_rows & rows, const int slot, const int64_t r) {
    solos_row row;
    row.codes = rows.payload + slot * rows.payload_stride + r * rows.row_bytes;
    row.aux   = nullptr;
    row.a     = 0.0f;
    row.b     = 0.0f;
    row.i0    = 0;
    row.i1    = 0;
    if (MODE == SOLOS_K_AFFINE || MODE == SOLOS_K_ROWLUT) {
        // int_affine: (scale, zero); resident ternary: (min, max), the values of symbols 1 and 2
        const uint8_t * scales = rows.scales + slot * rows.scales_stride;
        row.a = solos_f32(scales, 2 * r);
        row.b = solos_f32(scales, 2 * r + 1);
    } else if (MODE == SOLOS_K_CODEBOOK) {
        row.a = solos_f16(rows.scales + slot * rows.scales_stride, r);
    } else if (MODE == SOLOS_K_TCQ) {
        row.a = solos_f32(rows.scales + slot * rows.scales_stride, r);
    } else if (MODE == SOLOS_K_GROUPED) {
        const int64_t n_groups = (rows.in + rows.group_size - 1) / rows.group_size;
        row.aux = rows.scales + slot * rows.scales_stride + r * n_groups * 2 * (int64_t) sizeof(half);
    } else if (MODE == SOLOS_K_EXL3_3INST || MODE == SOLOS_K_EXL3_MCG || MODE == SOLOS_K_EXL3_MUL1) {
        row.codes = rows.payload + slot * rows.payload_stride;
        row.i0    = (int32_t) (r >> 4);
        row.i1    = (int32_t) (r & 15);
    }
    return row;
}

template <int MODE>
static __device__ __forceinline__ float solos_row_weight(const solos_rows & rows, const solos_row & row, const int64_t j) {
    if (MODE == SOLOS_K_AFFINE) {
        // int_affine: scale * (code - zero)
        return row.a * ((float) solos_code(row.codes, j, rows.bits) - row.b);
    }
    if (MODE == SOLOS_K_CODEBOOK) {
        // nl4: scale * codebook[code], the codebook 16 int8
        return row.a * (float) ((const int8_t *) rows.extra)[solos_code(row.codes, j, rows.bits)];
    }
    if (MODE == SOLOS_K_ROWLUT) {
        // resident ternary: (0, min, max, 0)[symbol]
        const uint32_t s = solos_code(row.codes, j, 2);
        return s == 1 ? row.a : (s == 2 ? row.b : 0.0f);
    }
    if (MODE == SOLOS_K_GROUPED) {
        // int_affine_grouped: scale[r, j / g] * (code - zero[r, j / g])
        const int64_t g = j / rows.group_size;
        return solos_f16(row.aux, 2 * g) * ((float) solos_code(row.codes, j, rows.bits) - solos_f16(row.aux, 2 * g + 1));
    }
    if (MODE == SOLOS_K_TCQ) {
        // trellis@1: codebook[state] * row scale, the codebook 16 float32
        return solos_f32(rows.extra, solos_code(row.codes, j, 4)) * row.a;
    }
    if (MODE == SOLOS_K_F32) {
        return ((const float *) row.codes)[j];
    }
    if (MODE == SOLOS_K_F16) {
        return __half2float(((const half *) row.codes)[j]);
    }
    if (MODE == SOLOS_K_BF16) {
        return ggml_cuda_cast<float>(((const nv_bfloat16 *) row.codes)[j]);
    }
    // EXL3: W_hat[j, r], tile (j / 16, r / 16) of in / 16 x out / 16 tiles of 16 K uint16 each
    const uint16_t * tile = (const uint16_t *) row.codes + ((j >> 4) * (int64_t) (rows.out >> 4) + row.i0) * (8 * (int64_t) rows.bits);
    const uint32_t window = solos_exl3_window(tile, rows.bits, (int) (j & 15), row.i1);
    if (MODE == SOLOS_K_EXL3_3INST) {
        return solos_exl3_value<0>(window);
    }
    if (MODE == SOLOS_K_EXL3_MCG) {
        return solos_exl3_value<1>(window);
    }
    return solos_exl3_value<2>(window);
}

// ---- host ---------------------------------------------------------------------------------------------------------------

// The tile view of a node's sources on the device (ggml_solos_tile_of, with the byte stride between stacked tiles).
struct ggml_cuda_solos_view {
    ggml_solos_params p;
    const uint8_t *   payload[GGML_SOLOS_MAX_PAYLOAD];
    int64_t           payload_stride[GGML_SOLOS_MAX_PAYLOAD];
    const uint8_t *   scales;
    int64_t           scales_stride;
    const uint8_t *   extra;
    ggml_type         native_type;
};

// first_src: the index of the first payload source (1 for SOLOS_MUL_MAT and SOLOS_GET_ROWS, 3 for SOLOS_MUL_MAT_ID)
ggml_cuda_solos_view ggml_cuda_solos_view_of(const ggml_tensor * node, int first_src);

// The row operands of a view and how its weights decode; SOLOS_K_NONE when no kernel here decodes that view.
int ggml_cuda_solos_rows_of(const ggml_cuda_solos_view & view, solos_rows & rows);

// true only for what the kernels here implement, with every packed operand resident on this device, or, when
// host_operands_ok (a batch the scheduler offloads: --op-offload), in a host buffer the scheduler copies to the device
bool ggml_cuda_solos_supports_op(int device, const ggml_tensor * op, bool host_operands_ok = false);

// the batch of a SOLOS node as get_op_batch_size counts a mainline node: columns of a product, tokens of an expert
// product, none for a lookup (a table stays where it is)
int64_t ggml_cuda_solos_op_batch(const ggml_tensor * op);

void ggml_cuda_op_solos_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_solos_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_solos_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// dst[p * out + r] = sum_j W(tile of column p)[r, j] x(p)[j], for the columns of `cols`; dst is [out, n_cols]

// solos-scalar.cu: kmode is a solos_kmode
void ggml_cuda_solos_rows_mul_mat(
        ggml_backend_cuda_context & ctx, int kmode, const solos_rows & rows, const solos_cols & cols, float * dst);

// solos-sign.cu: GGML_SOLOS_SIGN
void ggml_cuda_solos_sign_mul_mat(
        ggml_backend_cuda_context & ctx, const ggml_cuda_solos_view & view, const solos_cols & cols, float * dst);

// solos-exl3.cu: GGML_SOLOS_TRELLIS
void ggml_cuda_solos_trellis_mul_mat(
        ggml_backend_cuda_context & ctx, const ggml_cuda_solos_view & view, const solos_cols & cols, float * dst);

// solos-exl3-tile.cu: GGML_SOLOS_TRELLIS for a few tokens (generation), a warp per 16 x 16 tile: 2 launches.
// GGML_SOLOS_EXL3_TILE=0 turns the path off (the three plain launches of solos-exl3.cu then run every call).
bool ggml_cuda_solos_trellis_tile_enabled();
// the checks set GGML_SOLOS_EXL3_COLS / GGML_SOLOS_EXL3_SHFL here (0 / 1; -1: the environment)
void ggml_cuda_solos_trellis_tile_force(int cols, int shfl);
void ggml_cuda_solos_trellis_tile_mul_mat(
        ggml_backend_cuda_context & ctx, const ggml_cuda_solos_view & view, const solos_cols & cols, float * dst);
// the tile kernels' output stage: dst(p) = H(sum over the k-splits of zp(p)) * svh, zp[(p * n_ksplit + ks) * out + n]
void ggml_cuda_solos_trellis_tile_rotate_out(ggml_backend_cuda_context & ctx, const ggml_cuda_solos_view & view,
        const solos_cols & cols, int n_ksplit, const float * zp, float * dst);

// solos-exl3-mma.cu: GGML_SOLOS_TRELLIS prefill on the tensor cores (sm_80+). False: not served here (another card,
// GGML_SOLOS_EXL3_MMA=0, a layout it does not take); the caller then runs the plain kernels.
bool ggml_cuda_solos_trellis_mma_mul_mat(
        ggml_backend_cuda_context & ctx, const ggml_cuda_solos_view & view, const solos_cols & cols, float * dst);
