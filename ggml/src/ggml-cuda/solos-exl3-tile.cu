// EXL3 on CUDA for a few tokens (generation): y = (H (xr @ W_hat)) * svh with xr = H (suh * x), in TWO launches, each
// weight decoded once per column and each packed word read where it is used.
//
// Why this file exists beside solos-exl3.cu. The plain path there asks solos-scalar.cu for one weight at a time: every
// weight recomputes its window address in the ring, reads four uint16 (8 bytes for K bits of weight), and one block
// owns one OUTPUT, so the 16 x 16 tile a weight lives in is re-read by sixteen blocks. That is correct and slow, and
// generation runs it once per token for every EXL3 matrix. Here the unit of work is EXL3's own: a warp owns one 16 x 16
// tile at a time and lane t owns the tile's ring positions 8 t .. 8 t + 7, which are consecutive in the bitstream. The
// lane's eight windows come out of one or two 64-bit registers by constant shifts (the rate is a template parameter: no
// per-weight address), two values are decoded per fp16 pair addition, and the eight weights are two outputs times four
// inputs, accumulated in two float32 registers. This is the tile decomposition and the pair decode of ExLlamaV3's own
// kernels (exl3_dq.cuh: dq8; codebook.cuh: decode_3inst_2; exl3_gemv_kernel.cuh: warps split the contraction and do
// not synchronize in the main loop; MIT, Copyright (c) turboderp), written with plain float32 multiply-adds instead of
// tensor-core instructions with fp16 accumulation, so that the result is the reference's to float32 rounding and the
// kernel can be executed against the reference on a CPU (llama_solos/cuda_emu). The weights are decoded in registers
// and never written to memory.
//
//   launch 1  solos_exl3_tile_product     grid (out / 16 / W, columns, k-splits), W warps a block, one n-tile a warp.
//                                         The block first rotates ITS chunk of the input into shared memory (kb
//                                         128-blocks: activations, not weights), then every warp walks the chunk's
//                                         k-slices of its n-tile. Partial outputs per k-split go to pool scratch.
//   launch 2  solos_exl3_tile_rotate_out  one warp per (column, 128-block of outputs): sums the k-splits, rotates,
//                                         multiplies by svh.
//
// Every value is the reference's (solos_exl3_value: one rounding to fp16); only the order of the sum over the
// contraction differs from ggml_solos_trellis_blocks.

#include "solos-common.cuh"

// n-tiles (= warps) of a product block; a power of two up to 8, so a block's outputs stay inside one 128-block
#ifndef SOLOS_EXL3_TILE_W
#define SOLOS_EXL3_TILE_W 8
#endif

// 128-blocks of the input a product block rotates into shared memory (32 -> 4096 activations, 16 KiB)
#define SOLOS_EXL3_TILE_KB_MAX 32

// warps the product launch aims for when it splits the contraction (GGML_SOLOS_EXL3_WARPS overrides it). A guess until
// a card measures it: about 20 resident warps per multiprocessor of a 188-multiprocessor card.
#define SOLOS_EXL3_TILE_WARPS 4096

static_assert(SOLOS_EXL3_TILE_W == 1 || SOLOS_EXL3_TILE_W == 2 || SOLOS_EXL3_TILE_W == 4 || SOLOS_EXL3_TILE_W == 8,
    "a product block holds 1, 2, 4 or 8 n-tiles");

struct solos_exl3_tile {
    const uint8_t * trellis;          // tile slot 0: in / 16 x out / 16 tiles of 4 * k2 ring words (uint32) each
    int64_t         trellis_stride;   // bytes from one stacked tile slot to the next
    const uint8_t * scales;           // f16: suh(in) then svh(out); tile slot 0
    int64_t         scales_stride;
    int32_t         out;
    int32_t         in;
    int32_t         kb;               // 128-blocks of the input per k-split
    int32_t         n_ksplit;
};

// acc += W(window a) * xa + W(window b) * xb, in that order
template <int CODEBOOK>
static __device__ __forceinline__ void solos_exl3_tile_pair(
        const uint32_t wa, const uint32_t wb, const float xa, const float xb, float & acc) {
#if SOLOS_EXL3_PAIR
    const half2 w = solos_exl3_value2<CODEBOOK>(wa, wb);
    acc += __low2float(w) * xa;
    acc += __high2float(w) * xb;
#else
    acc += solos_exl3_value<CODEBOOK>(wa) * xa;
    acc += solos_exl3_value<CODEBOOK>(wb) * xb;
#endif
}

// zp[(p * n_ksplit + ks) * out + n] = sum over the k-split's inputs j of xr(p)[j] * W_hat[j, n]. K2 = 2 K.
template <int CODEBOOK, int K2>
static __global__ void solos_exl3_tile_product(const solos_exl3_tile tile, const solos_cols cols, float * zp) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int el_w      = 128 / warp_size;
    constexpr int n_u32     = 4 * K2;   // ring words of a tile

    ggml_cuda_pdl_sync();

    __shared__ float xs[SOLOS_EXL3_TILE_KB_MAX * 128];

    const int64_t p    = blockIdx.y;
    const int     ks   = blockIdx.z;
    const int     slot = solos_cols_slot(cols, p);
    if (slot < 0) {
        return;   // a column of another group (or a bad slot): the output stage writes its zero (or NaN)
    }

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    // ---- the rotated input of this k-split: xs[b * 128 + e] = H(suh * x)[e] / sqrt(128) for its 128-blocks b ----------
    const int b0   = ks * tile.kb;
    const int left = tile.in / 128 - b0;
    const int n_b  = left < tile.kb ? left : tile.kb;
    {
        const float *   x   = solos_cols_x(cols, p);
        const uint8_t * suh = tile.scales + slot * tile.scales_stride;
        for (int b = warp; b < n_b; b += SOLOS_EXL3_TILE_W) {
            const int64_t at = (int64_t) (b0 + b) * 128;
            float reg[el_w];
#pragma unroll
            for (int i = 0; i < el_w; ++i) {
                const int64_t e = at + i * warp_size + lane;
                reg[i] = solos_f16(suh, e) * x[e];
            }
            solos_fwht128_warp<el_w>(reg, lane);
#pragma unroll
            for (int i = 0; i < el_w; ++i) {
                xs[b * 128 + i * warp_size + lane] = reg[i] * SOLOS_INV_SQRT_128;
            }
        }
    }
    __syncthreads();

    // ---- the tiles of this warp's n-tile ---------------------------------------------------------------------------------
    // Ring position i = 8 * lane + j of a tile is the weight (r, c), r on the input side (ggml_solos_exl3_tile):
    //   r = (lane & 3) * 2 + (j & 1) + 8 * ((j >> 1) & 1)        c = (lane >> 2) + 8 * (j >> 2)
    // so positions j = 0..3 feed output c = lane >> 2 and j = 4..7 feed output c + 8, each from inputs r0, r0 + 1,
    // r0 + 8, r0 + 9 with r0 = (lane & 3) * 2.
    // The window of position j is the 16 ring bits that end solos_exl3_cum(K2, j) bits after ring bit 4 * lane * K2.
    // Read as 64 ring bits from 16 bits before the lane's first position, that window is bits [cum, cum + 16) of the
    // register: a shift by 48 - cum. Up to K = 6 the lane's 16 + 4 * K2 bits fit one register; above, the two groups of
    // four positions (16 + 2 * K2 <= 48 bits each) take one register each.
    const int64_t tn_count = tile.out >> 4;
    const int64_t tn       = (int64_t) blockIdx.x * SOLOS_EXL3_TILE_W + warp;

    int s0 = 4 * lane * K2 - 16;
    if (s0 < 0) {
        s0 += 128 * K2;   // lane 0: the 16 bits before position 0 are the ring's last 16 (tail-biting)
    }
    // the second group of four positions; used above K = 6, where it is never negative
    [[maybe_unused]] const int s1 = 4 * lane * K2 + 2 * K2 - 16;

    const int64_t    step  = tn_count * n_u32;   // ring words from a tile to the same n-tile of the next k-slice
    const uint32_t * words = (const uint32_t *) (tile.trellis + slot * tile.trellis_stride) + ((int64_t) b0 * 8 * tn_count + tn) * n_u32;
    const float *    xa    = xs + ((lane & 3) << 1);

    float acc_lo = 0.0f;
    float acc_hi = 0.0f;
    for (int tk = 0; tk < n_b * 8; ++tk) {
        const float x0 = xa[0];
        const float x1 = xa[1];
        const float x8 = xa[8];
        const float x9 = xa[9];

        if constexpr (K2 <= 12) {
            const uint64_t v = solos_exl3_bits64(words, n_u32, s0 >> 5, s0 & 31);
            solos_exl3_tile_pair<CODEBOOK>(
                (uint32_t) (v >> (48 - solos_exl3_cum(K2, 0))), (uint32_t) (v >> (48 - solos_exl3_cum(K2, 1))), x0, x1, acc_lo);
            solos_exl3_tile_pair<CODEBOOK>(
                (uint32_t) (v >> (48 - solos_exl3_cum(K2, 2))), (uint32_t) (v >> (48 - solos_exl3_cum(K2, 3))), x8, x9, acc_lo);
            solos_exl3_tile_pair<CODEBOOK>(
                (uint32_t) (v >> (48 - solos_exl3_cum(K2, 4))), (uint32_t) (v >> (48 - solos_exl3_cum(K2, 5))), x0, x1, acc_hi);
            solos_exl3_tile_pair<CODEBOOK>(
                (uint32_t) (v >> (48 - solos_exl3_cum(K2, 6))), (uint32_t) (v >> (48 - solos_exl3_cum(K2, 7))), x8, x9, acc_hi);
        } else {
            const uint64_t v0 = solos_exl3_bits64(words, n_u32, s0 >> 5, s0 & 31);
            solos_exl3_tile_pair<CODEBOOK>(
                (uint32_t) (v0 >> (48 - solos_exl3_cum(K2, 0))), (uint32_t) (v0 >> (48 - solos_exl3_cum(K2, 1))), x0, x1, acc_lo);
            solos_exl3_tile_pair<CODEBOOK>(
                (uint32_t) (v0 >> (48 - solos_exl3_cum(K2, 2))), (uint32_t) (v0 >> (48 - solos_exl3_cum(K2, 3))), x8, x9, acc_lo);
            const uint64_t v1 = solos_exl3_bits64(words, n_u32, s1 >> 5, s1 & 31);
            solos_exl3_tile_pair<CODEBOOK>(
                (uint32_t) (v1 >> (48 - solos_exl3_cum(K2, 0))), (uint32_t) (v1 >> (48 - solos_exl3_cum(K2, 1))), x0, x1, acc_hi);
            solos_exl3_tile_pair<CODEBOOK>(
                (uint32_t) (v1 >> (48 - solos_exl3_cum(K2, 2))), (uint32_t) (v1 >> (48 - solos_exl3_cum(K2, 3))), x8, x9, acc_hi);
        }

        words += step;
        xa    += 16;
    }

    // the four lanes of an output (lane & 3 = 0..3) hold its four input pairs
    acc_lo += __shfl_xor_sync(0xFFFFFFFF, acc_lo, 1, warp_size);
    acc_hi += __shfl_xor_sync(0xFFFFFFFF, acc_hi, 1, warp_size);
    acc_lo += __shfl_xor_sync(0xFFFFFFFF, acc_lo, 2, warp_size);
    acc_hi += __shfl_xor_sync(0xFFFFFFFF, acc_hi, 2, warp_size);

    if ((lane & 3) == 0) {
        float * z = zp + (p * tile.n_ksplit + ks) * (int64_t) tile.out + tn * 16 + (lane >> 2);
        z[0] = acc_lo;
        z[8] = acc_hi;
    }
}

// ---- the same product for C columns a block, and with one word load a lane -----------------------------------------------
// BOTH ON BY DEFAULT since 2026-11-16 (owner's decision after the card's identity checks: 587 kernel cases, the dumps of
// the four settings byte-identical, the real model against its host run; their SPEED was not measured on a card).
// GGML_SOLOS_EXL3_COLS=0 / GGML_SOLOS_EXL3_SHFL=0 give the kernel above.
// GGML_SOLOS_EXL3_COLS=1: a block of a plain product (GGML_OP_SOLOS_MUL_MAT: every column reads tile 0) takes up to C
//   columns. Each weight is decoded ONCE and multiplied with the C rotated inputs of the block, where the kernel above
//   decodes it again in every column's block. This is what a window of a few tokens needs (a draft verified in one pass,
//   a short prompt): the decode is most of a weight's cost.
// GGML_SOLOS_EXL3_SHFL=1 (up to K = 4, where a tile has at most 32 ring words): lane j loads ring word j, ONE coalesced
//   load a lane, and every lane takes its three words from the warp by shuffles, where the kernel above loads three words
//   a lane (ExLlamaV3's register form, exl3_dq.cuh).
// Per column the operations and their order are the kernel's above (the same rotation, the same windows, the same
// multiply-adds into the same two accumulators, the same k-split), so a column's result is that kernel's bits: the
// emulation compares them bit for bit (llama_solos/cuda_emu). Only where the block's shared memory holds the C inputs:
// C * kb <= SOLOS_EXL3_TILE_XS_BLOCKS, else the launch takes fewer columns a block (down to the kernel above).

// 128-blocks of rotated input in a block's shared memory, over its columns (64 -> 32 KiB)
#define SOLOS_EXL3_TILE_XS_BLOCKS 64

// the two values of solos_exl3_tile_pair, as floats
template <int CODEBOOK>
static __device__ __forceinline__ void solos_exl3_tile_pair_w(const uint32_t wa, const uint32_t wb, float & fa, float & fb) {
#if SOLOS_EXL3_PAIR
    const half2 w = solos_exl3_value2<CODEBOOK>(wa, wb);
    fa = __low2float(w);
    fb = __high2float(w);
#else
    fa = solos_exl3_value<CODEBOOK>(wa);
    fb = solos_exl3_value<CODEBOOK>(wb);
#endif
}

// zp as solos_exl3_tile_product writes it, for the columns blockIdx.y * C .. + C - 1
template <int CODEBOOK, int K2, int C, bool SHFL>
static __global__ void solos_exl3_tile_product_cols(const solos_exl3_tile tile, const solos_cols cols, float * zp) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int el_w      = 128 / warp_size;
    constexpr int n_u32     = 4 * K2;   // ring words of a tile
    static_assert(!SHFL || K2 <= 8, "one word load a lane needs a tile of at most 32 ring words");

    ggml_cuda_pdl_sync();

    __shared__ float xs[SOLOS_EXL3_TILE_XS_BLOCKS * 128];

    const int64_t p0   = (int64_t) blockIdx.y * C;   // the block's first column
    const int     ks   = blockIdx.z;
    const int64_t rest = cols.n_cols - p0;
    const int     n_c  = rest < C ? (int) rest : C;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    // ---- the rotated inputs of this k-split: xs[(c * kb + b) * 128 + e], zero for a column the block does not have -----
    const int b0   = ks * tile.kb;
    const int left = tile.in / 128 - b0;
    const int n_b  = left < tile.kb ? left : tile.kb;
    for (int q = warp; q < C * n_b; q += SOLOS_EXL3_TILE_W) {
        const int c = q / n_b;
        const int b = q - c * n_b;
        float reg[el_w];
        if (c < n_c) {
            const float * x  = solos_cols_x(cols, p0 + c);
            const int64_t at = (int64_t) (b0 + b) * 128;
#pragma unroll
            for (int i = 0; i < el_w; ++i) {
                const int64_t e = at + i * warp_size + lane;
                reg[i] = solos_f16(tile.scales, e) * x[e];
            }
            solos_fwht128_warp<el_w>(reg, lane);
#pragma unroll
            for (int i = 0; i < el_w; ++i) {
                reg[i] *= SOLOS_INV_SQRT_128;
            }
        } else {
#pragma unroll
            for (int i = 0; i < el_w; ++i) {
                reg[i] = 0.0f;
            }
        }
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            xs[(c * tile.kb + b) * 128 + i * warp_size + lane] = reg[i];
        }
    }
    __syncthreads();

    // ---- the tiles of this warp's n-tile: ring positions, windows and registers as in solos_exl3_tile_product ----------
    const int64_t tn_count = tile.out >> 4;
    const int64_t tn       = (int64_t) blockIdx.x * SOLOS_EXL3_TILE_W + warp;

    int s0 = 4 * lane * K2 - 16;
    if (s0 < 0) {
        s0 += 128 * K2;
    }
    [[maybe_unused]] const int s1 = 4 * lane * K2 + 2 * K2 - 16;

    // one word load a lane: the ring words of the lane's 64 bits, as solos_exl3_bits64 takes them
    [[maybe_unused]] const int w0  = s0 >> 5;
    [[maybe_unused]] const int w1  = w0 + 1 == n_u32 ? 0 : w0 + 1;
    [[maybe_unused]] const int w2  = w1 + 1 == n_u32 ? 0 : w1 + 1;
    [[maybe_unused]] const int off = s0 & 31;

    const int64_t    step  = tn_count * n_u32;
    const uint32_t * words = (const uint32_t *) tile.trellis + ((int64_t) b0 * 8 * tn_count + tn) * n_u32;
    const float *    xa    = xs + ((lane & 3) << 1);
    const int        xc    = tile.kb * 128;   // floats from a column's rotated input to the next column's

    float acc_lo[C];
    float acc_hi[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        acc_lo[c] = 0.0f;
        acc_hi[c] = 0.0f;
    }

    for (int tk = 0; tk < n_b * 8; ++tk) {
        float w[8];   // the lane's eight weights of this tile: 0..3 feed output lane >> 2, 4..7 output (lane >> 2) + 8
        if constexpr (K2 <= 12) {
            uint64_t v;
            if constexpr (SHFL) {
                const uint32_t mine = lane < n_u32 ? words[lane] : 0u;
                const uint64_t hi   = ((uint64_t) __shfl_sync(0xFFFFFFFF, mine, w0, warp_size) << 32)
                                    | (uint64_t) __shfl_sync(0xFFFFFFFF, mine, w1, warp_size);
                v = (hi << off) | ((uint64_t) __shfl_sync(0xFFFFFFFF, mine, w2, warp_size) >> (32 - off));
            } else {
                v = solos_exl3_bits64(words, n_u32, s0 >> 5, s0 & 31);
            }
            solos_exl3_tile_pair_w<CODEBOOK>(
                (uint32_t) (v >> (48 - solos_exl3_cum(K2, 0))), (uint32_t) (v >> (48 - solos_exl3_cum(K2, 1))), w[0], w[1]);
            solos_exl3_tile_pair_w<CODEBOOK>(
                (uint32_t) (v >> (48 - solos_exl3_cum(K2, 2))), (uint32_t) (v >> (48 - solos_exl3_cum(K2, 3))), w[2], w[3]);
            solos_exl3_tile_pair_w<CODEBOOK>(
                (uint32_t) (v >> (48 - solos_exl3_cum(K2, 4))), (uint32_t) (v >> (48 - solos_exl3_cum(K2, 5))), w[4], w[5]);
            solos_exl3_tile_pair_w<CODEBOOK>(
                (uint32_t) (v >> (48 - solos_exl3_cum(K2, 6))), (uint32_t) (v >> (48 - solos_exl3_cum(K2, 7))), w[6], w[7]);
        } else {
            const uint64_t v0 = solos_exl3_bits64(words, n_u32, s0 >> 5, s0 & 31);
            solos_exl3_tile_pair_w<CODEBOOK>(
                (uint32_t) (v0 >> (48 - solos_exl3_cum(K2, 0))), (uint32_t) (v0 >> (48 - solos_exl3_cum(K2, 1))), w[0], w[1]);
            solos_exl3_tile_pair_w<CODEBOOK>(
                (uint32_t) (v0 >> (48 - solos_exl3_cum(K2, 2))), (uint32_t) (v0 >> (48 - solos_exl3_cum(K2, 3))), w[2], w[3]);
            const uint64_t v1 = solos_exl3_bits64(words, n_u32, s1 >> 5, s1 & 31);
            solos_exl3_tile_pair_w<CODEBOOK>(
                (uint32_t) (v1 >> (48 - solos_exl3_cum(K2, 0))), (uint32_t) (v1 >> (48 - solos_exl3_cum(K2, 1))), w[4], w[5]);
            solos_exl3_tile_pair_w<CODEBOOK>(
                (uint32_t) (v1 >> (48 - solos_exl3_cum(K2, 2))), (uint32_t) (v1 >> (48 - solos_exl3_cum(K2, 3))), w[6], w[7]);
        }

#pragma unroll
        for (int c = 0; c < C; ++c) {
            const float * x = xa + c * xc;
            acc_lo[c] += w[0] * x[0];
            acc_lo[c] += w[1] * x[1];
            acc_lo[c] += w[2] * x[8];
            acc_lo[c] += w[3] * x[9];
            acc_hi[c] += w[4] * x[0];
            acc_hi[c] += w[5] * x[1];
            acc_hi[c] += w[6] * x[8];
            acc_hi[c] += w[7] * x[9];
        }

        words += step;
        xa    += 16;
    }

#pragma unroll
    for (int c = 0; c < C; ++c) {
        acc_lo[c] += __shfl_xor_sync(0xFFFFFFFF, acc_lo[c], 1, warp_size);
        acc_hi[c] += __shfl_xor_sync(0xFFFFFFFF, acc_hi[c], 1, warp_size);
        acc_lo[c] += __shfl_xor_sync(0xFFFFFFFF, acc_lo[c], 2, warp_size);
        acc_hi[c] += __shfl_xor_sync(0xFFFFFFFF, acc_hi[c], 2, warp_size);
    }

    if ((lane & 3) == 0) {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            if (c < n_c) {
                float * z = zp + ((p0 + c) * tile.n_ksplit + ks) * (int64_t) tile.out + tn * 16 + (lane >> 2);
                z[0] = acc_lo[c];
                z[8] = acc_hi[c];
            }
        }
    }
}

// dst[p * out + n] = H(sum over the k-splits of zp(p))[n] * (svh[n] / sqrt(128)). One warp per (column, 128-block).
static __global__ void solos_exl3_tile_rotate_out(
        const solos_exl3_rot rot, const solos_cols cols, const int n_ksplit, const float * zp, float * dst) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int el_w      = 128 / warp_size;

    ggml_cuda_pdl_sync();

    const int64_t n_blocks = rot.out / 128;
    const int64_t g        = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (g >= cols.n_cols * n_blocks) {
        return;
    }
    const int64_t p    = g / n_blocks;
    const int64_t b    = g - p * n_blocks;
    const int     slot = solos_cols_slot(cols, p);
    float *       y    = dst + p * rot.out + b * 128;
    const int     lane = threadIdx.x;

    if (slot < 0) {
        // another group's column is exactly zero; a slot the group does not have is NaN
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            y[i * warp_size + lane] = slot == SOLOS_SLOT_BAD ? SOLOS_CUDA_NAN : 0.0f;
        }
        return;
    }

    const uint8_t * svh = rot.scales + slot * rot.scales_stride + ((int64_t) rot.in + b * 128) * (int64_t) sizeof(half);
    const float *   z   = zp + p * n_ksplit * (int64_t) rot.out + b * 128;

    float reg[el_w];
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = z[i * warp_size + lane];
    }
    for (int ks = 1; ks < n_ksplit; ++ks) {
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            reg[i] += z[ks * (int64_t) rot.out + i * warp_size + lane];
        }
    }
    solos_fwht128_warp<el_w>(reg, lane);
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const int e = i * warp_size + lane;
        y[e] = reg[i] * (SOLOS_INV_SQRT_128 * solos_f16(svh, e));
    }
}

bool ggml_cuda_solos_trellis_tile_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_SOLOS_EXL3_TILE");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

// the warps the product launch aims for
static int64_t solos_exl3_tile_target_warps() {
    static const int64_t target = [] {
        const char * env   = getenv("GGML_SOLOS_EXL3_WARPS");
        const int    value = env == nullptr ? 0 : atoi(env);
        return (int64_t) (value > 0 ? value : SOLOS_EXL3_TILE_WARPS);
    }();
    return target;
}

// the product kernel of a rate: one instance per K2 = 2 K, from K = 1 to 8 in halves
template <int CODEBOOK>
static void solos_exl3_tile_product_launch(
        const int k2, const solos_exl3_tile & tile, const solos_cols & cols, float * zp, const dim3 & block_nums,
        const dim3 & block_dims, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
    switch (k2) {
        case 2:  ggml_cuda_kernel_launch(solos_exl3_tile_product<CODEBOOK, 2>,  launch_params, tile, cols, zp); break;
        case 3:  ggml_cuda_kernel_launch(solos_exl3_tile_product<CODEBOOK, 3>,  launch_params, tile, cols, zp); break;
        case 4:  ggml_cuda_kernel_launch(solos_exl3_tile_product<CODEBOOK, 4>,  launch_params, tile, cols, zp); break;
        case 5:  ggml_cuda_kernel_launch(solos_exl3_tile_product<CODEBOOK, 5>,  launch_params, tile, cols, zp); break;
        case 6:  ggml_cuda_kernel_launch(solos_exl3_tile_product<CODEBOOK, 6>,  launch_params, tile, cols, zp); break;
        case 7:  ggml_cuda_kernel_launch(solos_exl3_tile_product<CODEBOOK, 7>,  launch_params, tile, cols, zp); break;
        case 8:  ggml_cuda_kernel_launch(solos_exl3_tile_product<CODEBOOK, 8>,  launch_params, tile, cols, zp); break;
        case 9:  ggml_cuda_kernel_launch(solos_exl3_tile_product<CODEBOOK, 9>,  launch_params, tile, cols, zp); break;
        case 10: ggml_cuda_kernel_launch(solos_exl3_tile_product<CODEBOOK, 10>, launch_params, tile, cols, zp); break;
        case 11: ggml_cuda_kernel_launch(solos_exl3_tile_product<CODEBOOK, 11>, launch_params, tile, cols, zp); break;
        case 12: ggml_cuda_kernel_launch(solos_exl3_tile_product<CODEBOOK, 12>, launch_params, tile, cols, zp); break;
        case 13: ggml_cuda_kernel_launch(solos_exl3_tile_product<CODEBOOK, 13>, launch_params, tile, cols, zp); break;
        case 14: ggml_cuda_kernel_launch(solos_exl3_tile_product<CODEBOOK, 14>, launch_params, tile, cols, zp); break;
        case 15: ggml_cuda_kernel_launch(solos_exl3_tile_product<CODEBOOK, 15>, launch_params, tile, cols, zp); break;
        case 16: ggml_cuda_kernel_launch(solos_exl3_tile_product<CODEBOOK, 16>, launch_params, tile, cols, zp); break;
        default:
            GGML_ABORT("%s: no EXL3 tile kernel for 2 K = %d", __func__, k2);
    }
}

// The two switches of solos_exl3_tile_product_cols: read once from the environment, or set by a check (-1: the environment).
static int solos_exl3_tile_forced[2] = { -1, -1 };

void ggml_cuda_solos_trellis_tile_force(const int cols, const int shfl) {
    solos_exl3_tile_forced[0] = cols;
    solos_exl3_tile_forced[1] = shfl;
}

static bool solos_exl3_tile_cols_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_SOLOS_EXL3_COLS");
        return env == nullptr || atoi(env) != 0;   // on unless set to 0
    }();
    return solos_exl3_tile_forced[0] < 0 ? enabled : solos_exl3_tile_forced[0] != 0;
}

static bool solos_exl3_tile_shfl_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_SOLOS_EXL3_SHFL");
        return env == nullptr || atoi(env) != 0;   // on unless set to 0
    }();
    return solos_exl3_tile_forced[1] < 0 ? enabled : solos_exl3_tile_forced[1] != 0;
}

// the many-column product of a rate; SHFL only up to 2 K = 8
#define SOLOS_EXL3_TILE_COLS_CASE(k2) \
    case k2: ggml_cuda_kernel_launch(solos_exl3_tile_product_cols<CODEBOOK, k2, C, SHFL>, launch_params, tile, cols, zp); break;

template <int CODEBOOK, int C, bool SHFL>
static void solos_exl3_tile_product_cols_launch(
        const int k2, const solos_exl3_tile & tile, const solos_cols & cols, float * zp, const dim3 & block_nums,
        const dim3 & block_dims, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
    if constexpr (SHFL) {
        switch (k2) {
            SOLOS_EXL3_TILE_COLS_CASE(2) SOLOS_EXL3_TILE_COLS_CASE(3) SOLOS_EXL3_TILE_COLS_CASE(4) SOLOS_EXL3_TILE_COLS_CASE(5)
            SOLOS_EXL3_TILE_COLS_CASE(6) SOLOS_EXL3_TILE_COLS_CASE(7) SOLOS_EXL3_TILE_COLS_CASE(8)
            default:
                GGML_ABORT("%s: no one-load EXL3 tile kernel for 2 K = %d", __func__, k2);
        }
    } else {
        switch (k2) {
            SOLOS_EXL3_TILE_COLS_CASE(2)  SOLOS_EXL3_TILE_COLS_CASE(3)  SOLOS_EXL3_TILE_COLS_CASE(4)  SOLOS_EXL3_TILE_COLS_CASE(5)
            SOLOS_EXL3_TILE_COLS_CASE(6)  SOLOS_EXL3_TILE_COLS_CASE(7)  SOLOS_EXL3_TILE_COLS_CASE(8)  SOLOS_EXL3_TILE_COLS_CASE(9)
            SOLOS_EXL3_TILE_COLS_CASE(10) SOLOS_EXL3_TILE_COLS_CASE(11) SOLOS_EXL3_TILE_COLS_CASE(12) SOLOS_EXL3_TILE_COLS_CASE(13)
            SOLOS_EXL3_TILE_COLS_CASE(14) SOLOS_EXL3_TILE_COLS_CASE(15) SOLOS_EXL3_TILE_COLS_CASE(16)
            default:
                GGML_ABORT("%s: no EXL3 tile kernel for 2 K = %d", __func__, k2);
        }
    }
}

// columns a block, then the codebook
template <int C, bool SHFL>
static void solos_exl3_tile_product_cols_codebook(
        const int codebook, const int k2, const solos_exl3_tile & tile, const solos_cols & cols, float * zp,
        const dim3 & block_nums, const dim3 & block_dims, cudaStream_t stream) {
    switch (codebook) {
        case 0:  solos_exl3_tile_product_cols_launch<0, C, SHFL>(k2, tile, cols, zp, block_nums, block_dims, stream); break;
        case 1:  solos_exl3_tile_product_cols_launch<1, C, SHFL>(k2, tile, cols, zp, block_nums, block_dims, stream); break;
        default: solos_exl3_tile_product_cols_launch<2, C, SHFL>(k2, tile, cols, zp, block_nums, block_dims, stream); break;
    }
}

template <bool SHFL>
static void solos_exl3_tile_product_cols_any(
        const int c, const int codebook, const int k2, const solos_exl3_tile & tile, const solos_cols & cols, float * zp,
        const dim3 & block_nums, const dim3 & block_dims, cudaStream_t stream) {
    switch (c) {
        case 1:   // one column a block: only the one-load form (the three-load form is solos_exl3_tile_product)
            if constexpr (SHFL) {
                solos_exl3_tile_product_cols_codebook<1, true>(codebook, k2, tile, cols, zp, block_nums, block_dims, stream);
            } else {
                GGML_ABORT("%s: one column a block is solos_exl3_tile_product", __func__);
            }
            break;
        case 2:  solos_exl3_tile_product_cols_codebook<2, SHFL>(codebook, k2, tile, cols, zp, block_nums, block_dims, stream); break;
        case 4:  solos_exl3_tile_product_cols_codebook<4, SHFL>(codebook, k2, tile, cols, zp, block_nums, block_dims, stream); break;
        default: solos_exl3_tile_product_cols_codebook<8, SHFL>(codebook, k2, tile, cols, zp, block_nums, block_dims, stream); break;
    }
}

void ggml_cuda_solos_trellis_tile_mul_mat(
        ggml_backend_cuda_context & ctx, const ggml_cuda_solos_view & view, const solos_cols & cols, float * dst) {
    const ggml_solos_params & p = view.p;
    GGML_ASSERT(p.mode == GGML_SOLOS_TRELLIS && view.scales != nullptr);
    GGML_ASSERT(p.in % 128 == 0 && p.out % 128 == 0 && p.p0 >= 2 && p.p0 <= 16 && p.p1 >= 0 && p.p1 <= 2);
    GGML_ASSERT(cols.n_cols <= UINT16_MAX);
    // the ring words are read as uint32
    GGML_ASSERT((uintptr_t) view.payload[0] % sizeof(uint32_t) == 0 && view.payload_stride[0] % (int64_t) sizeof(uint32_t) == 0);
    if (cols.n_cols == 0) {
        return;
    }

    // Split the contraction so the launch has about the target number of warps (a block lives on one multiprocessor: a
    // wide-input, narrow-output matrix would otherwise occupy a few of them), in chunks that fit shared memory.
    const int64_t n_in_blocks = p.in / 128;
    const int64_t tn_count    = p.out / 16;
    int64_t n_ksplit = (solos_exl3_tile_target_warps() + tn_count - 1) / tn_count;
    n_ksplit = MAX(n_ksplit, (n_in_blocks + SOLOS_EXL3_TILE_KB_MAX - 1) / SOLOS_EXL3_TILE_KB_MAX);
    n_ksplit = MIN(n_ksplit, n_in_blocks);
    const int64_t kb = (n_in_blocks + n_ksplit - 1) / n_ksplit;
    n_ksplit = (n_in_blocks + kb - 1) / kb;
    GGML_ASSERT(kb >= 1 && kb <= SOLOS_EXL3_TILE_KB_MAX && n_ksplit <= UINT16_MAX);

    solos_exl3_tile tile = {};
    tile.trellis        = view.payload[0];
    tile.trellis_stride = view.payload_stride[0];
    tile.scales         = view.scales;
    tile.scales_stride  = view.scales_stride;
    tile.out            = p.out;
    tile.in             = p.in;
    tile.kb             = (int32_t) kb;
    tile.n_ksplit       = (int32_t) n_ksplit;

    cudaStream_t stream    = ctx.stream();
    const int    warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    // activation-sized scratch: the partial outputs of every k-split
    ggml_cuda_pool_alloc<float> zp(ctx.pool(), (size_t) (cols.n_cols * n_ksplit * p.out));

    // Columns a product block: 1 (the kernel as before), or with GGML_SOLOS_EXL3_COLS the smallest of 2 / 4 / 8 that
    // holds the plain product's columns and fits the block's shared memory. A routed product keeps one column a block
    // (its columns read different tiles), and so does the one-load form above K = 4 (it has no instance there).
    const bool shfl = solos_exl3_tile_shfl_enabled() && p.p0 <= 8 && warp_size == 32;
    int        n_c  = 1;
    if (solos_exl3_tile_cols_enabled() && cols.ids == nullptr && cols.n_cols > 1) {
        for (n_c = 8; n_c > 1 && (n_c / 2 >= cols.n_cols || n_c * kb > SOLOS_EXL3_TILE_XS_BLOCKS); n_c /= 2) {
        }
    }
    if (cols.ids == nullptr && (n_c > 1 || shfl)) {
        const dim3 block_nums(
            (unsigned int) (tn_count / SOLOS_EXL3_TILE_W), (unsigned int) ((cols.n_cols + n_c - 1) / n_c), (unsigned int) n_ksplit);
        const dim3 block_dims(warp_size, SOLOS_EXL3_TILE_W, 1);
        if (shfl) {
            solos_exl3_tile_product_cols_any<true>(n_c, p.p1, p.p0, tile, cols, zp.ptr, block_nums, block_dims, stream);
        } else {
            solos_exl3_tile_product_cols_any<false>(n_c, p.p1, p.p0, tile, cols, zp.ptr, block_nums, block_dims, stream);
        }
    } else {
        const dim3 block_nums((unsigned int) (tn_count / SOLOS_EXL3_TILE_W), (unsigned int) cols.n_cols, (unsigned int) n_ksplit);
        const dim3 block_dims(warp_size, SOLOS_EXL3_TILE_W, 1);
        switch (p.p1) {
            case 0:  solos_exl3_tile_product_launch<0>(p.p0, tile, cols, zp.ptr, block_nums, block_dims, stream); break;
            case 1:  solos_exl3_tile_product_launch<1>(p.p0, tile, cols, zp.ptr, block_nums, block_dims, stream); break;
            default: solos_exl3_tile_product_launch<2>(p.p0, tile, cols, zp.ptr, block_nums, block_dims, stream); break;
        }
    }

    ggml_cuda_solos_trellis_tile_rotate_out(ctx, view, cols, (int) n_ksplit, zp.ptr, dst);
}

void ggml_cuda_solos_trellis_tile_rotate_out(ggml_backend_cuda_context & ctx, const ggml_cuda_solos_view & view,
        const solos_cols & cols, const int n_ksplit, const float * zp, float * dst) {
    solos_exl3_rot rot = {};
    rot.scales        = view.scales;
    rot.scales_stride = view.scales_stride;
    rot.out           = view.p.out;
    rot.in            = view.p.in;

    const int     warp_size      = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int     rows_per_block = 4;
    const int64_t n = cols.n_cols * (view.p.out / 128);
    const dim3    block_nums((unsigned int) ((n + rows_per_block - 1) / rows_per_block), 1, 1);
    const dim3    block_dims(warp_size, rows_per_block, 1);
    ggml_cuda_kernel_launch(solos_exl3_tile_rotate_out, ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, ctx.stream()),
        rot, cols, n_ksplit, zp, dst);
}
