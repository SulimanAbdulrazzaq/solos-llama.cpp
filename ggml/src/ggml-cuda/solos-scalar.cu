// y = W x from the packed bytes, for every SOLOS codec whose weight (row, column) decodes on its own.
//
// Ported from the SOLOS packed runtime's scalar kernels (usbrt/kernels/packed_scalar_cuda.cu: one bit reader, the
// dequantization chosen at compile time, a block per output for a few columns and a thread per output row for many),
// with three changes: the code width is any of 2 to 8 bits, a weight is formed exactly as the reference forms it
// (ggml-solos.c: scale * (code - zero), then the product), and a column may read its own tile of a stacked group
// (GGML_OP_SOLOS_MUL_MAT_ID, routed on the device).

#include "solos-common.cuh"

// A few columns (decode): one block per (output row, column). The threads sweep the packed row once, each keeping a
// partial sum; the block reduces them in shared memory.
template <int MODE>
static __global__ void solos_rows_vec(const solos_rows rows, const solos_cols cols, float * dst) {
    ggml_cuda_pdl_sync();

    __shared__ float partial[SOLOS_CUDA_NT];

    const int64_t r    = blockIdx.x;
    const int64_t p    = blockIdx.y;
    const int     slot = solos_cols_slot(cols, p);

    float acc = 0.0f;
    if (slot >= 0) {
        const solos_row row = solos_row_load<MODE>(rows, slot, r);
        const float *   x   = solos_cols_x(cols, p);
        for (int64_t j = threadIdx.x; j < rows.in; j += SOLOS_CUDA_NT) {
            acc += solos_row_weight<MODE>(rows, row, j) * x[j];
        }
    }

    partial[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = SOLOS_CUDA_NT >> 1; stride > 0; stride >>= 1) {
        if ((int) threadIdx.x < stride) {
            partial[threadIdx.x] += partial[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        dst[p * rows.out + r] = slot == SOLOS_SLOT_BAD ? SOLOS_CUDA_NAN : partial[0];
    }
}

// Many columns (prefill): a block owns SOLOS_CUDA_NT consecutive output rows, one per thread, and TM columns. Per step
// of the contraction the activations of the tile of columns are staged in shared memory (activations only); a thread
// decodes its row's weights in registers and accumulates TM outputs, in the order of the columns of the weight.
//   TM > 1: GGML_OP_SOLOS_MUL_MAT (every column reads tile 0)
//   TM = 1: GGML_OP_SOLOS_MUL_MAT_ID (the block's column reads the tile of its routed expert)
template <int MODE, int TM>
static __global__ void solos_rows_mat(const solos_rows rows, const solos_cols cols, float * dst) {
    constexpr int BK = SOLOS_CUDA_MAT_BK;

    ggml_cuda_pdl_sync();

    __shared__ float xs[TM][BK];

    const int64_t r    = (int64_t) blockIdx.y * SOLOS_CUDA_NT + threadIdx.x;
    const int64_t p0   = (int64_t) blockIdx.x * TM;
    const int     slot = solos_cols_slot(cols, p0);
    const bool    live = r < rows.out && slot >= 0;

    const float * x0   = solos_cols_x(cols, p0);

    solos_row row = {};
    if (live) {
        row = solos_row_load<MODE>(rows, slot, r);
    }

    float acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) {
        acc[m] = 0.0f;
    }

    for (int64_t k0 = 0; k0 < rows.in; k0 += BK) {
        for (int i = threadIdx.x; i < TM * BK; i += SOLOS_CUDA_NT) {
            const int     m  = i / BK;
            const int     kk = i - m * BK;
            const int64_t p  = p0 + m;
            const int64_t k  = k0 + kk;
            if (p < cols.n_cols && k < rows.in) {
                xs[m][kk] = (TM == 1 ? x0 : solos_cols_x(cols, p))[k];
            } else {
                xs[m][kk] = 0.0f;
            }
        }
        __syncthreads();
        if (live) {
            for (int kk = 0; kk < BK && k0 + kk < rows.in; ++kk) {
                const float w = solos_row_weight<MODE>(rows, row, k0 + kk);
#pragma unroll
                for (int m = 0; m < TM; ++m) {
                    acc[m] += w * xs[m][kk];
                }
            }
        }
        __syncthreads();
    }

    if (r < rows.out) {
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            const int64_t p = p0 + m;
            if (p < cols.n_cols) {
                dst[p * rows.out + r] = slot == SOLOS_SLOT_BAD ? SOLOS_CUDA_NAN : acc[m];
            }
        }
    }
}

template <int MODE>
static void solos_rows_launch(
        ggml_backend_cuda_context & ctx, const solos_rows & rows, const solos_cols & cols, float * dst) {
    cudaStream_t  stream   = ctx.stream();
    const int64_t n_tokens = cols.ids ? cols.n_cols / cols.n_ids : cols.n_cols;
    const dim3    block_dims(SOLOS_CUDA_NT, 1, 1);

    if (n_tokens <= SOLOS_CUDA_VEC_MAX_TOKENS && cols.n_cols <= UINT16_MAX) {
        const dim3 block_nums((unsigned int) rows.out, (unsigned int) cols.n_cols, 1);
        ggml_cuda_kernel_launch(solos_rows_vec<MODE>, ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream),
            rows, cols, dst);
        return;
    }

    const int64_t n_chunks = (rows.out + SOLOS_CUDA_NT - 1) / SOLOS_CUDA_NT;
    GGML_ASSERT(n_chunks <= UINT16_MAX);
    if (cols.ids) {
        GGML_ASSERT(cols.n_cols <= INT32_MAX);
        const dim3 block_nums((unsigned int) cols.n_cols, (unsigned int) n_chunks, 1);
        ggml_cuda_kernel_launch(solos_rows_mat<MODE, 1>, ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream),
            rows, cols, dst);
    } else {
        const int64_t n_tiles = (cols.n_cols + SOLOS_CUDA_MAT_TM - 1) / SOLOS_CUDA_MAT_TM;
        GGML_ASSERT(n_tiles <= INT32_MAX);
        const dim3 block_nums((unsigned int) n_tiles, (unsigned int) n_chunks, 1);
        ggml_cuda_kernel_launch(solos_rows_mat<MODE, SOLOS_CUDA_MAT_TM>,
            ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream), rows, cols, dst);
    }
}

void ggml_cuda_solos_rows_mul_mat(
        ggml_backend_cuda_context & ctx, const int kmode, const solos_rows & rows, const solos_cols & cols, float * dst) {
    if (cols.n_cols == 0 || rows.out == 0) {
        return;
    }
    switch (kmode) {
        case SOLOS_K_AFFINE:     solos_rows_launch<SOLOS_K_AFFINE>    (ctx, rows, cols, dst); break;
        case SOLOS_K_CODEBOOK:   solos_rows_launch<SOLOS_K_CODEBOOK>  (ctx, rows, cols, dst); break;
        case SOLOS_K_ROWLUT:     solos_rows_launch<SOLOS_K_ROWLUT>    (ctx, rows, cols, dst); break;
        case SOLOS_K_GROUPED:    solos_rows_launch<SOLOS_K_GROUPED>   (ctx, rows, cols, dst); break;
        case SOLOS_K_TCQ:        solos_rows_launch<SOLOS_K_TCQ>       (ctx, rows, cols, dst); break;
        case SOLOS_K_F32:        solos_rows_launch<SOLOS_K_F32>       (ctx, rows, cols, dst); break;
        case SOLOS_K_F16:        solos_rows_launch<SOLOS_K_F16>       (ctx, rows, cols, dst); break;
        case SOLOS_K_BF16:       solos_rows_launch<SOLOS_K_BF16>      (ctx, rows, cols, dst); break;
        case SOLOS_K_EXL3_3INST: solos_rows_launch<SOLOS_K_EXL3_3INST>(ctx, rows, cols, dst); break;
        case SOLOS_K_EXL3_MCG:   solos_rows_launch<SOLOS_K_EXL3_MCG>  (ctx, rows, cols, dst); break;
        case SOLOS_K_EXL3_MUL1:  solos_rows_launch<SOLOS_K_EXL3_MUL1> (ctx, rows, cols, dst); break;
        default:
            GGML_ABORT("%s: no kernel for the row mode %d", __func__, kmode);
    }
}
