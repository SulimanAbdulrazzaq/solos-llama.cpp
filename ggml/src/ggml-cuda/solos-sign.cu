// NanoQuant (lowrank_binary) on CUDA: y = U' V' x, read straight from the sign bits. The out x in weight is never formed.
//
//   stage 1   z[k] = (sum_j sign(V)[k, j] * (v2[j] * x[j])) * (v1[k] * u2[k])       rank values per column
//   stage 2   y[r] = sum over the factor pairs of u1[r] * (sum_k sign(U)[r, k] * z[k])
//
// These are ggml_solos_sign_stage1 / ggml_solos_sign_stage2 (ggml-solos.c), term for term. The kernel shape is the SOLOS
// packed runtime's sign_matmul_kernel (usbrt/kernels/nq_sign_cuda.cu): one block per (output, column), the threads stride
// over the contraction and reduce in shared memory, the scale vectors read inside the kernel. Both factor pairs of a
// tile with a residual are computed by the same launch, and a column may read its own tile of a stacked group
// (GGML_OP_SOLOS_MUL_MAT_ID). The tensor-core prefill path of the packed runtime (tc_prefill.py) is not ported.

#include "solos-common.cuh"

struct solos_sign {
    const uint8_t * sv[2];          // sign(V), rank x in bits: the factor pair, then the residual pair; tile slot 0
    const uint8_t * su[2];          // sign(U), out x rank bits
    int64_t         sv_stride[2];   // bytes from one stacked tile to the next
    int64_t         su_stride[2];
    const uint8_t * scales;         // f16, per factor pair: u1(out), u2(rank), v1(rank), v2(in)
    int64_t         scales_stride;
    int32_t         out;
    int32_t         in;
    int32_t         rank;
    int32_t         n_sets;         // 1, or 2 with a residual
};

// the f16 scales of factor pair s of a tile slot
static __device__ __forceinline__ const uint8_t * solos_sign_scales(const solos_sign & sign, const int slot, const int s) {
    const int64_t set_size = (int64_t) sign.out + 2 * (int64_t) sign.rank + sign.in;
    return sign.scales + slot * sign.scales_stride + s * set_size * (int64_t) sizeof(half);
}

// the block's partial sums -> partial[0]
static __device__ __forceinline__ void solos_block_reduce(float * partial) {
    __syncthreads();
    for (int stride = SOLOS_CUDA_NT >> 1; stride > 0; stride >>= 1) {
        if ((int) threadIdx.x < stride) {
            partial[threadIdx.x] += partial[threadIdx.x + stride];
        }
        __syncthreads();
    }
}

// z[p * zs + s * rank + k], zs = rank * n_sets. One block per (k, column).
static __global__ void solos_sign_stage1(const solos_sign sign, const solos_cols cols, float * z) {
    ggml_cuda_pdl_sync();

    __shared__ float partial[SOLOS_CUDA_NT];

    const int64_t k  = blockIdx.x;
    const int64_t zs = (int64_t) sign.rank * sign.n_sets;

    for (int64_t p = blockIdx.y; p < cols.n_cols; p += gridDim.y) {
        const int     slot = solos_cols_slot(cols, p);
        const float * x    = solos_cols_x(cols, p);

        for (int s = 0; s < sign.n_sets; ++s) {
            float acc = 0.0f;
            if (slot >= 0) {
                const uint8_t * sv = sign.sv[s] + slot * sign.sv_stride[s];
                const uint8_t * v2 = solos_sign_scales(sign, slot, s) + ((int64_t) sign.out + 2 * (int64_t) sign.rank) * (int64_t) sizeof(half);
                for (int64_t j = threadIdx.x; j < sign.in; j += SOLOS_CUDA_NT) {
                    const float v = solos_f16(v2, j) * x[j];
                    acc += solos_sign_bit(sv, k * sign.in + j) ? v : -v;
                }
            }
            partial[threadIdx.x] = acc;
            solos_block_reduce(partial);
            if (threadIdx.x == 0) {
                float value = 0.0f;
                if (slot >= 0) {
                    const uint8_t * scales = solos_sign_scales(sign, slot, s);
                    const float u2 = solos_f16(scales, (int64_t) sign.out + k);
                    const float v1 = solos_f16(scales, (int64_t) sign.out + sign.rank + k);
                    value = partial[0] * (v1 * u2);
                }
                z[p * zs + s * sign.rank + k] = value;
            }
            __syncthreads();   // partial is written again by the next pair or column
        }
    }
}

// dst[p * out + r]. One block per (r, column).
static __global__ void solos_sign_stage2(const solos_sign sign, const solos_cols cols, const float * z, float * dst) {
    ggml_cuda_pdl_sync();

    __shared__ float partial[SOLOS_CUDA_NT];

    const int64_t r  = blockIdx.x;
    const int64_t zs = (int64_t) sign.rank * sign.n_sets;

    for (int64_t p = blockIdx.y; p < cols.n_cols; p += gridDim.y) {
        const int slot = solos_cols_slot(cols, p);

        float total = 0.0f;   // thread 0: the sum over the factor pairs
        for (int s = 0; s < sign.n_sets; ++s) {
            float acc = 0.0f;
            if (slot >= 0) {
                const uint8_t * su = sign.su[s] + slot * sign.su_stride[s];
                const float *   zc = z + p * zs + s * sign.rank;
                for (int64_t k = threadIdx.x; k < sign.rank; k += SOLOS_CUDA_NT) {
                    acc += solos_sign_bit(su, r * sign.rank + k) ? zc[k] : -zc[k];
                }
            }
            partial[threadIdx.x] = acc;
            solos_block_reduce(partial);
            if (threadIdx.x == 0 && slot >= 0) {
                total += solos_f16(solos_sign_scales(sign, slot, s), r) * partial[0];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            dst[p * sign.out + r] = slot == SOLOS_SLOT_BAD ? SOLOS_CUDA_NAN : total;
        }
    }
}

void ggml_cuda_solos_sign_mul_mat(
        ggml_backend_cuda_context & ctx, const ggml_cuda_solos_view & view, const solos_cols & cols, float * dst) {
    const ggml_solos_params & p = view.p;
    GGML_ASSERT(p.mode == GGML_SOLOS_SIGN && p.p0 > 0);
    GGML_ASSERT(p.n_payload == (p.p1 ? 4 : 2) && view.scales != nullptr);
    if (cols.n_cols == 0) {
        return;
    }

    solos_sign sign = {};
    sign.n_sets = p.p1 ? 2 : 1;
    for (int s = 0; s < sign.n_sets; ++s) {
        // payload 0 / 1 = sign(V) / sign(U) of the factor pair, 2 / 3 = of the residual pair (ggml-solos.c)
        sign.sv[s]        = view.payload[2 * s];
        sign.sv_stride[s] = view.payload_stride[2 * s];
        sign.su[s]        = view.payload[2 * s + 1];
        sign.su_stride[s] = view.payload_stride[2 * s + 1];
    }
    sign.scales        = view.scales;
    sign.scales_stride = view.scales_stride;
    sign.out           = p.out;
    sign.in            = p.in;
    sign.rank          = p.p0;

    cudaStream_t  stream = ctx.stream();
    const int64_t zs     = (int64_t) sign.rank * sign.n_sets;

    // activation-sized scratch: rank values per column and factor pair
    ggml_cuda_pool_alloc<float> z(ctx.pool(), (size_t) (cols.n_cols * zs));

    const dim3         block_dims(SOLOS_CUDA_NT, 1, 1);
    const unsigned int n_y = (unsigned int) MIN(cols.n_cols, (int64_t) UINT16_MAX);

    const dim3 block_nums_1((unsigned int) sign.rank, n_y, 1);
    ggml_cuda_kernel_launch(solos_sign_stage1, ggml_cuda_kernel_launch_params(block_nums_1, block_dims, 0, stream),
        sign, cols, z.ptr);

    const dim3 block_nums_2((unsigned int) sign.out, n_y, 1);
    ggml_cuda_kernel_launch(solos_sign_stage2, ggml_cuda_kernel_launch_params(block_nums_2, block_dims, 0, stream),
        sign, cols, (const float *) z.ptr, dst);
}
