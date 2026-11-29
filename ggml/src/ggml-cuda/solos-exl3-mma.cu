// EXL3 prefill on the tensor cores (owner 2026-11-28): y = (H (xr @ W_hat)) * svh with xr = H (suh * x), for more than
// SOLOS_CUDA_VEC_MAX_TOKENS tokens, on NVIDIA cards from sm_80 (mma.sync m16n8k16 and cp.async).
//
// The design is cuda-exl3's M-tiled GEMM (https://github.com/Zeuss5/cuda-exl3, csrc/gemm.cu at 6a1ffc34, MIT,
// Copyright (c) 2026 cuda-exl3 contributors), itself built on ExLlamaV3's fragment layout (MIT, Copyright (c) turboderp):
//   - a block owns BM rows (tokens) x 128 outputs and reads its slice of the trellis ONCE for all BM rows: ExLlamaV3's
//     exl3_gemm re-reads every weight for each 16 rows;
//   - one warp per 16-wide n-tile, so each 16 x 16 trellis tile is decoded exactly once a block, straight into the
//     mma B fragment in registers (a lane's ring positions 8 t .. 8 t + 7 ARE its two n8 fragments);
//   - cp.async staging in a 3- or 4-stage pipeline; the A tile's row stride padded to 80 bytes so ldmatrix's eight rows
//     land on eight bank groups; rows of no column zero-filled by the copy itself (no load);
//   - split-k when the grid is narrower than the card, so a down projection keeps every multiprocessor busy;
//   - a routed (MoE) product sorts its columns by expert on the device and pads each expert's run to a whole row block,
//     so every block reads one expert's trellis; the grid depends on shapes only (no sync, CUDA-graph safe).
// SOLOS's own parts: the ring decode of solos-exl3-tile.cu (every rate, half rates included, which ExLlamaV3's dq8 does
// not have), a per-column power-of-two scale on the fp16 activations (exact; no fp16 overflow whatever the activation
// size), and deterministic split-k: partials go to scratch by split and solos-exl3-tile.cu's output stage sums them in a
// fixed order (cuda-exl3 uses fp32 atomics there).
//
// Precision: the weights are the reference's fp16 values exactly; the activations are rounded to fp16 once (2^-11
// relative); the products accumulate in float32. GGML_SOLOS_EXL3_MMA=0 turns the path off (solos-exl3.cu's plain
// kernels then serve prefill, as before).

#include "solos-common.cuh"

#define SOLOS_EXL3_MMA_BN       128   // outputs a block: one 128-block of the output rotation
#define SOLOS_EXL3_MMA_BK       32    // inputs a pipeline stage: two k16 steps
#define SOLOS_EXL3_MMA_WARPS    8     // one warp per 16-wide n-tile
#define SOLOS_EXL3_MMA_A_STRIDE 5     // int4 a row of the A tile in shared memory: 4 + 1 of padding (80 B)
#define SOLOS_EXL3_MMA_MAX_TILES 1024 // experts of a group the device sort holds in shared memory

struct solos_exl3_mma {
    const uint8_t * trellis;          // tile slot 0
    int64_t         trellis_stride;   // bytes from one tile slot to the next
    const half    * a;                // [n_rows, in]: s(p) * H(suh * x(p)) / sqrt(128), rounded to fp16
    const float   * inv_scale;        // [n_cols]: 1 / s(p), a power of two
    const int32_t * rowcol;           // routed: the column of every row (-1: padding); null: row = column
    const int32_t * block_slot;       // routed: the tile slot of every row block (-1: none); null: slot 0
    int32_t         n_rows;
    int32_t         in;
    int32_t         out;
    int32_t         kt_per_split;     // BK steps of a k-split
    int32_t         n_ksplit;
};

#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)

static __device__ __forceinline__ void solos_mma_16816(const uint32_t (&a)[4], const uint32_t (&b)[2], float (&c)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

static __device__ __forceinline__ void solos_ldsm4(uint32_t (&a)[4], const void * smem) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(s));
}

// a 16-byte copy; when `pred` is false the destination is zero-filled and nothing is read
static __device__ __forceinline__ void solos_cp_async16(void * smem, const void * glob, const bool pred) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(glob), "r"(pred ? 16 : 0));
}

static __device__ __forceinline__ void solos_cp_async_fence() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
static __device__ __forceinline__ void solos_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

static __device__ __forceinline__ uint32_t solos_h2_bits(const half2 h) {
    return *((const uint32_t *) &h);
}

// The lane's two n8 B fragments of one 16 x 16 tile: ring positions 8 lane + j, j = 0..3 output (lane >> 2) and
// j = 4..7 output (lane >> 2) + 8, inputs r0, r0 + 1 then r0 + 8, r0 + 9 (r0 = 2 (lane & 3)), which is the mma B layout.
// The windows are solos-exl3-tile.cu's (the same shifts of the same 64 ring bits).
template <int CODEBOOK, int K2>
static __device__ __forceinline__ void solos_exl3_mma_frag_b(const uint32_t * words, const int s0, const int s1,
                                                             uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    constexpr int n_u32 = 4 * K2;
    if constexpr (K2 <= 12) {
        const uint64_t v = solos_exl3_bits64(words, n_u32, s0 >> 5, s0 & 31);
        b0[0] = solos_h2_bits(solos_exl3_value2<CODEBOOK>((uint32_t) (v >> (48 - solos_exl3_cum(K2, 0))), (uint32_t) (v >> (48 - solos_exl3_cum(K2, 1)))));
        b0[1] = solos_h2_bits(solos_exl3_value2<CODEBOOK>((uint32_t) (v >> (48 - solos_exl3_cum(K2, 2))), (uint32_t) (v >> (48 - solos_exl3_cum(K2, 3)))));
        b1[0] = solos_h2_bits(solos_exl3_value2<CODEBOOK>((uint32_t) (v >> (48 - solos_exl3_cum(K2, 4))), (uint32_t) (v >> (48 - solos_exl3_cum(K2, 5)))));
        b1[1] = solos_h2_bits(solos_exl3_value2<CODEBOOK>((uint32_t) (v >> (48 - solos_exl3_cum(K2, 6))), (uint32_t) (v >> (48 - solos_exl3_cum(K2, 7)))));
    } else {
        const uint64_t v0 = solos_exl3_bits64(words, n_u32, s0 >> 5, s0 & 31);
        const uint64_t v1 = solos_exl3_bits64(words, n_u32, s1 >> 5, s1 & 31);
        b0[0] = solos_h2_bits(solos_exl3_value2<CODEBOOK>((uint32_t) (v0 >> (48 - solos_exl3_cum(K2, 0))), (uint32_t) (v0 >> (48 - solos_exl3_cum(K2, 1)))));
        b0[1] = solos_h2_bits(solos_exl3_value2<CODEBOOK>((uint32_t) (v0 >> (48 - solos_exl3_cum(K2, 2))), (uint32_t) (v0 >> (48 - solos_exl3_cum(K2, 3)))));
        b1[0] = solos_h2_bits(solos_exl3_value2<CODEBOOK>((uint32_t) (v1 >> (48 - solos_exl3_cum(K2, 0))), (uint32_t) (v1 >> (48 - solos_exl3_cum(K2, 1)))));
        b1[1] = solos_h2_bits(solos_exl3_value2<CODEBOOK>((uint32_t) (v1 >> (48 - solos_exl3_cum(K2, 2))), (uint32_t) (v1 >> (48 - solos_exl3_cum(K2, 3)))));
    }
}

#endif // AMPERE_MMA_AVAILABLE && CP_ASYNC_AVAILABLE

// zp[(p * n_ksplit + ks) * out + n] = sum over the k-split's inputs j of xr(p)[j] * W_hat[j, n].
// Grid (out / 128, row blocks, k-splits), 8 warps.
template <int CODEBOOK, int K2, int BM, int STAGES>
static __global__ void __launch_bounds__(SOLOS_EXL3_MMA_WARPS * 32)
solos_exl3_mma_product(const solos_exl3_mma mm, float * zp) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    constexpr int NT          = SOLOS_EXL3_MMA_WARPS * 32;
    constexpr int MBLK        = BM / 16;
    constexpr int A_COLS      = SOLOS_EXL3_MMA_BK / 8;                 // int4 an A row of a stage
    constexpr int SH_A_I4     = BM * SOLOS_EXL3_MMA_A_STRIDE;
    constexpr int SH_B_I4     = (SOLOS_EXL3_MMA_BK / 16) * 8 * K2;     // k16 steps x 8 n-tiles x K2 int4 a tile
    constexpr int SH_STAGE_I4 = SH_A_I4 + SH_B_I4;
    constexpr int A_ELEMS     = (BM * A_COLS + NT - 1) / NT;

    extern __shared__ int4 solos_exl3_mma_smem[];

    const int t    = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;

    const int n0 = blockIdx.x * SOLOS_EXL3_MMA_BN;
    const int m0 = blockIdx.y * BM;
    const int ks = blockIdx.z;

    int slot = 0;
    if (mm.block_slot) {
        slot = mm.block_slot[blockIdx.y];
        if (slot < 0) {
            return;   // a block of no expert (the sort's padding)
        }
    }

    const int kt_total = mm.in / SOLOS_EXL3_MMA_BK;
    const int kt_begin = ks * mm.kt_per_split;
    const int kt_end   = min(kt_begin + mm.kt_per_split, kt_total);

    const int    tn_count = mm.out / 16;
    const int4 * B        = (const int4 *) (mm.trellis + slot * mm.trellis_stride);
    const int4 * A        = (const int4 *) mm.a;

    // which of this thread's A rows hold a column, once (the staging loop draws the same rows every stage)
    bool real_row[A_ELEMS];
#pragma unroll
    for (int j = 0; j < A_ELEMS; ++j) {
        const int i   = t + j * NT;
        const int row = m0 + i / A_COLS;
        real_row[j]   = i < BM * A_COLS && row < mm.n_rows && (mm.rowcol == nullptr || mm.rowcol[row] >= 0);
    }

    auto load_stage = [&](const int stage, const int k0) {
        int4 * sh_a = solos_exl3_mma_smem + stage * SH_STAGE_I4;
        int4 * sh_b = sh_a + SH_A_I4;
#pragma unroll
        for (int j = 0; j < A_ELEMS; ++j) {
            const int i = t + j * NT;
            if (i < BM * A_COLS) {
                const int row = i / A_COLS;
                const int c   = i % A_COLS;
                const int4 * src = real_row[j] ? A + (int64_t) (m0 + row) * (mm.in / 8) + k0 / 8 + c : A;
                solos_cp_async16(sh_a + row * SOLOS_EXL3_MMA_A_STRIDE + c, src, real_row[j]);
            }
        }
#pragma unroll
        for (int i = t; i < SH_B_I4; i += NT) {
            const int chunk = i % K2;
            const int tile  = i / K2;
            const int kk    = tile / 8;
            const int nt    = tile % 8;
            const int4 * src = B + ((int64_t) (k0 / 16 + kk) * tn_count + n0 / 16 + nt) * K2 + chunk;
            solos_cp_async16(sh_b + tile * K2 + chunk, src, true);
        }
    };

    float acc[MBLK][2][4];
#pragma unroll
    for (int mb = 0; mb < MBLK; ++mb) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[mb][0][i] = 0.0f;
            acc[mb][1][i] = 0.0f;
        }
    }

    // the lane's ring offsets in a tile (solos-exl3-tile.cu): 16 bits before its first position, tail-biting for lane 0
    int s0 = 4 * lane * K2 - 16;
    if (s0 < 0) {
        s0 += 128 * K2;
    }
    const int s1 = 4 * lane * K2 + 2 * K2 - 16;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (kt_begin + s < kt_end) {
            load_stage(s, (kt_begin + s) * SOLOS_EXL3_MMA_BK);
        }
        solos_cp_async_fence();
    }

    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const int stage = (kt - kt_begin) % STAGES;
        solos_cp_async_wait<STAGES - 2>();
        __syncthreads();

        // refill the buffer iteration kt - 1 retired
        const int next = kt + STAGES - 1;
        if (next < kt_end) {
            load_stage((next - kt_begin) % STAGES, next * SOLOS_EXL3_MMA_BK);
        }
        solos_cp_async_fence();

        const int4 *     sh_a = solos_exl3_mma_smem + stage * SH_STAGE_I4;
        const uint32_t * sh_b = (const uint32_t *) (sh_a + SH_A_I4);

#pragma unroll
        for (int kk = 0; kk < SOLOS_EXL3_MMA_BK / 16; ++kk) {
            uint32_t b0[2], b1[2];
            solos_exl3_mma_frag_b<CODEBOOK, K2>(sh_b + (kk * 8 + warp) * 4 * K2, s0, s1, b0, b1);
#pragma unroll
            for (int mb = 0; mb < MBLK; ++mb) {
                uint32_t a[4];
                const int r = mb * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
                const int c = kk * 2 + (lane >> 4);
                solos_ldsm4(a, sh_a + r * SOLOS_EXL3_MMA_A_STRIDE + c);
                solos_mma_16816(a, b0, acc[mb][0]);
                solos_mma_16816(a, b1, acc[mb][1]);
            }
        }
    }

    // C fragment: c0, c1 at (row lane >> 2, outputs 2 (lane & 3) + 0, 1); c2, c3 eight rows below
#pragma unroll
    for (int mb = 0; mb < MBLK; ++mb) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = m0 + mb * 16 + (lane >> 2) + 8 * h;
            if (row >= mm.n_rows) {
                continue;
            }
            const int p = mm.rowcol ? mm.rowcol[row] : row;
            if (p < 0) {
                continue;
            }
            const float inv = mm.inv_scale[p];
            float *     z   = zp + ((int64_t) p * mm.n_ksplit + ks) * mm.out + n0 + warp * 16 + 2 * (lane & 3);
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                *((float2 *) (z + nb * 8)) = make_float2(acc[mb][nb][2 * h] * inv, acc[mb][nb][2 * h + 1] * inv);
            }
        }
    }
#else
    GGML_UNUSED(mm);
    GGML_UNUSED(zp);
    NO_DEVICE_CODE;
#endif // AMPERE_MMA_AVAILABLE && CP_ASYNC_AVAILABLE
}

// a[row * in + j] = s(p) * H(suh * x(p))[j] / sqrt(128) in fp16, with s(p) the power of two that keeps every value under
// 2^15 (|H v| / sqrt(128) <= sqrt(128) max |v| over a 128-block); inv_scale[p] = 1 / s(p). One block per row, 4 warps.
static __global__ void solos_exl3_mma_rotate_in(const solos_exl3_rot rot, const solos_cols cols, const int32_t * rowcol,
                                                half * a, float * inv_scale) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int el_w      = 128 / warp_size;

    ggml_cuda_pdl_sync();

    const int64_t row = blockIdx.x;
    const int64_t p   = rowcol ? rowcol[row] : row;
    if (p < 0) {
        return;   // padding: the product's copy zero-fills it
    }
    const int slot = solos_cols_slot(cols, p);
    if (slot < 0) {
        return;   // not routed to this group (never in rowcol); the output stage writes its zero or NaN
    }

    const float *   x    = solos_cols_x(cols, p);
    const uint8_t * suh  = rot.scales + slot * rot.scales_stride;
    const int       lane = threadIdx.x;
    const int       warp = threadIdx.y;
    const int       nt   = blockDim.x * blockDim.y;

    __shared__ float red[32];
    float m = 0.0f;
    for (int e = warp * warp_size + lane; e < rot.in; e += nt) {
        m = fmaxf(m, fabsf(solos_f16(suh, e) * x[e]));
    }
    m = warp_reduce_max<warp_size>(m);
    if (lane == 0) {
        red[warp] = m;
    }
    __syncthreads();
    m = 0.0f;
    for (int w = 0; w < (int) blockDim.y; ++w) {
        m = fmaxf(m, red[w]);
    }

    int ex = 0;
    const float bound = 11.3138f * m;   // > sqrt(128) m
    if (m > 0.0f && isfinite(bound)) {
        frexpf(bound, &ex);             // bound < 2^ex
    }
    ex = min(max(15 - ex, -60), 60);
    const float s = ldexpf(1.0f, ex);
    if (warp == 0 && lane == 0) {
        inv_scale[p] = ldexpf(1.0f, -ex);
    }

    half * y = a + row * rot.in;
    for (int b = warp; b < rot.in / 128; b += blockDim.y) {
        float reg[el_w];
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            const int64_t e = (int64_t) b * 128 + i * warp_size + lane;
            reg[i] = s * solos_f16(suh, e) * x[e];
        }
        solos_fwht128_warp<el_w>(reg, lane);
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            y[(int64_t) b * 128 + i * warp_size + lane] = __float2half(reg[i] * SOLOS_INV_SQRT_128);
        }
    }
}

// A routed product's rows: every expert's columns in one run, padded to a whole row block of bm rows. One block of 1024
// threads; shared memory 2 n_tiles int32. The order inside a run is the atomics' and does not matter: a row's result
// depends on its own column only.
static __global__ void solos_exl3_mma_sort(const solos_cols cols, const int bm, const int n_rows, int32_t * rowcol,
                                           int32_t * block_slot) {
    extern __shared__ int32_t solos_exl3_mma_sort_smem[];
    int32_t * count = solos_exl3_mma_sort_smem;
    int32_t * off   = count + cols.n_tiles;

    const int t  = threadIdx.x;
    const int nt = blockDim.x;

    for (int s = t; s < cols.n_tiles; s += nt) {
        count[s] = 0;
    }
    for (int r = t; r < n_rows; r += nt) {
        rowcol[r] = -1;
    }
    for (int b = t; b < n_rows / bm; b += nt) {
        block_slot[b] = -1;
    }
    __syncthreads();
    for (int64_t p = t; p < cols.n_cols; p += nt) {
        const int slot = solos_cols_slot(cols, p);
        if (slot >= 0) {
            atomicAdd(&count[slot], 1);
        }
    }
    __syncthreads();
    if (t == 0) {
        int run = 0;
        for (int s = 0; s < cols.n_tiles; ++s) {
            off[s] = run;
            run += (count[s] + bm - 1) / bm * bm;
        }
    }
    __syncthreads();
    for (int s = t; s < cols.n_tiles; s += nt) {
        const int b0 = off[s] / bm;
        const int nb = (count[s] + bm - 1) / bm;
        for (int i = 0; i < nb; ++i) {
            block_slot[b0 + i] = s;
        }
        count[s] = 0;   // from here on: the next free row of the run
    }
    __syncthreads();
    for (int64_t p = t; p < cols.n_cols; p += nt) {
        const int slot = solos_cols_slot(cols, p);
        if (slot >= 0) {
            rowcol[off[slot] + atomicAdd(&count[slot], 1)] = (int32_t) p;
        }
    }
}

static bool solos_exl3_mma_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_SOLOS_EXL3_MMA");
        return env == nullptr || atoi(env) != 0;   // on unless set to 0
    }();
    return enabled;
}

template <int CODEBOOK, int K2, int BM>
static void solos_exl3_mma_launch_bm(const solos_exl3_mma & mm, float * zp, const dim3 & grid, cudaStream_t stream) {
    constexpr int STAGES = BM >= 128 ? 3 : 4;
    constexpr int smem   = STAGES * (BM * SOLOS_EXL3_MMA_A_STRIDE + (SOLOS_EXL3_MMA_BK / 16) * 8 * K2) * 16;
    static_assert(smem <= 48 * 1024, "the product's stages fit the default shared memory");
    solos_exl3_mma_product<CODEBOOK, K2, BM, STAGES><<<grid, SOLOS_EXL3_MMA_WARPS * 32, smem, stream>>>(mm, zp);
}

template <int CODEBOOK, int K2>
static void solos_exl3_mma_launch_k2(const int bm, const solos_exl3_mma & mm, float * zp, const dim3 & grid, cudaStream_t stream) {
    switch (bm) {
        case 16:  solos_exl3_mma_launch_bm<CODEBOOK, K2, 16>(mm, zp, grid, stream);  break;
        case 64:  solos_exl3_mma_launch_bm<CODEBOOK, K2, 64>(mm, zp, grid, stream);  break;
        default:  solos_exl3_mma_launch_bm<CODEBOOK, K2, 128>(mm, zp, grid, stream); break;
    }
}

#define SOLOS_EXL3_MMA_CASE(k2) case k2: solos_exl3_mma_launch_k2<CODEBOOK, k2>(bm, mm, zp, grid, stream); break;

template <int CODEBOOK>
static void solos_exl3_mma_launch(const int k2, const int bm, const solos_exl3_mma & mm, float * zp, const dim3 & grid,
                                  cudaStream_t stream) {
    switch (k2) {
        SOLOS_EXL3_MMA_CASE(2)  SOLOS_EXL3_MMA_CASE(3)  SOLOS_EXL3_MMA_CASE(4)  SOLOS_EXL3_MMA_CASE(5)
        SOLOS_EXL3_MMA_CASE(6)  SOLOS_EXL3_MMA_CASE(7)  SOLOS_EXL3_MMA_CASE(8)  SOLOS_EXL3_MMA_CASE(9)
        SOLOS_EXL3_MMA_CASE(10) SOLOS_EXL3_MMA_CASE(11) SOLOS_EXL3_MMA_CASE(12) SOLOS_EXL3_MMA_CASE(13)
        SOLOS_EXL3_MMA_CASE(14) SOLOS_EXL3_MMA_CASE(15) SOLOS_EXL3_MMA_CASE(16)
        default:
            GGML_ABORT("%s: no EXL3 tensor-core kernel for 2 K = %d", __func__, k2);
    }
}

bool ggml_cuda_solos_trellis_mma_mul_mat(
        ggml_backend_cuda_context & ctx, const ggml_cuda_solos_view & view, const solos_cols & cols, float * dst) {
    const ggml_solos_params & p = view.p;
    const int  device = ggml_cuda_get_device();
    const auto & info = ggml_cuda_info().devices[device];
    if (!solos_exl3_mma_enabled() || !GGML_CUDA_CC_IS_NVIDIA(info.cc) || !ampere_mma_available(info.cc) ||
        !cp_async_available(info.cc) || info.warp_size != 32 || p.p0 < 2 || p.p0 > 16 || p.p1 < 0 || p.p1 > 2) {
        return false;
    }
    const bool routed = cols.ids != nullptr;
    if (routed && cols.n_tiles > SOLOS_EXL3_MMA_MAX_TILES) {
        return false;
    }
    // cp.async moves 16 bytes: the tile slots must start on 16 bytes (a tile is 16 K2 bytes)
    if ((uintptr_t) view.payload[0] % 16 != 0 || view.payload_stride[0] % 16 != 0) {
        return false;
    }

    // rows a block: the smallest of 16 / 64 / 128 that covers a plain product's columns; a routed product's rows are
    // spread over its experts, so its block follows the columns an expert gets on average
    int bm;
    if (routed) {
        const int64_t per_tile = (cols.n_cols + cols.n_tiles - 1) / cols.n_tiles;
        bm = per_tile <= 16 ? 16 : 64;
    } else {
        bm = cols.n_cols <= 16 ? 16 : cols.n_cols <= 64 ? 64 : 128;
    }
    const int64_t n_rows = routed ? (cols.n_cols + (int64_t) cols.n_tiles * (bm - 1) + bm - 1) / bm * bm : cols.n_cols;
    if (n_rows > INT32_MAX / 2 || n_rows / bm > 65535) {
        return false;
    }

    // split the contraction when the grid has fewer than two blocks a multiprocessor (deterministic: by split in
    // scratch); a routed product has a block per expert run already and keeps one split
    const int     kt_total = p.in / SOLOS_EXL3_MMA_BK;
    const int64_t n_blocks = (int64_t) (p.out / SOLOS_EXL3_MMA_BN) * (n_rows / bm + (n_rows % bm != 0));
    int64_t       n_ksplit = 1;
    if (!routed && n_blocks < 2 * (int64_t) info.nsm) {
        n_ksplit = MIN((2 * (int64_t) info.nsm + n_blocks - 1) / n_blocks, (int64_t) MAX(kt_total / 4, 1));
    }
    const int kt_per_split = (int) ((kt_total + n_ksplit - 1) / n_ksplit);
    n_ksplit = (kt_total + kt_per_split - 1) / kt_per_split;

    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<half>    a(ctx.pool(), (size_t) (n_rows * p.in));
    ggml_cuda_pool_alloc<float>   inv_scale(ctx.pool(), (size_t) cols.n_cols);
    ggml_cuda_pool_alloc<float>   zp(ctx.pool(), (size_t) (cols.n_cols * n_ksplit * p.out));
    ggml_cuda_pool_alloc<int32_t> rowcol(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> block_slot(ctx.pool());

    if (routed) {
        rowcol.alloc((size_t) n_rows);
        block_slot.alloc((size_t) (n_rows / bm));
        solos_exl3_mma_sort<<<1, 1024, 2 * cols.n_tiles * sizeof(int32_t), stream>>>(
            cols, bm, (int) n_rows, rowcol.ptr, block_slot.ptr);
    }

    solos_exl3_rot rot = {};
    rot.scales        = view.scales;
    rot.scales_stride = view.scales_stride;
    rot.out           = p.out;
    rot.in            = p.in;

    solos_exl3_mma_rotate_in<<<(unsigned int) n_rows, dim3(32, 4, 1), 0, stream>>>(
        rot, cols, routed ? rowcol.ptr : nullptr, a.ptr, inv_scale.ptr);

    solos_exl3_mma mm = {};
    mm.trellis        = view.payload[0];
    mm.trellis_stride = view.payload_stride[0];
    mm.a              = a.ptr;
    mm.inv_scale      = inv_scale.ptr;
    mm.rowcol         = routed ? rowcol.ptr : nullptr;
    mm.block_slot     = routed ? block_slot.ptr : nullptr;
    mm.n_rows         = (int32_t) n_rows;
    mm.in             = p.in;
    mm.out            = p.out;
    mm.kt_per_split   = kt_per_split;
    mm.n_ksplit       = (int32_t) n_ksplit;

    const dim3 grid((unsigned int) (p.out / SOLOS_EXL3_MMA_BN), (unsigned int) ((n_rows + bm - 1) / bm), (unsigned int) n_ksplit);
    switch (p.p1) {
        case 0:  solos_exl3_mma_launch<0>(p.p0, bm, mm, zp.ptr, grid, stream); break;
        case 1:  solos_exl3_mma_launch<1>(p.p0, bm, mm, zp.ptr, grid, stream); break;
        default: solos_exl3_mma_launch<2>(p.p0, bm, mm, zp.ptr, grid, stream); break;
    }
    CUDA_CHECK(cudaGetLastError());

    // the k-splits summed in order, the output rotation and svh; zero / NaN for columns of no tile of this group
    ggml_cuda_solos_trellis_tile_rotate_out(ctx, view, cols, (int) n_ksplit, zp.ptr, dst);
    return true;
}
