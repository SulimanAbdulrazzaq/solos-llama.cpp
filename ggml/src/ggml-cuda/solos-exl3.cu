// EXL3 (ExLlamaV3's trellis code) on CUDA: W = diag(suh) H W_hat H diag(svh), H the 128-point Sylvester Hadamard
// divided by sqrt(128) per block, so for one column
//
//   xr = H (suh * x)            ggml_solos_trellis_rotate_in
//   z  = xr @ W_hat             ggml_solos_trellis_blocks: the trellis product
//   y  = (H z) * svh            ggml_solos_trellis_blocks: the output rotation
//
// The trellis product runs in solos-scalar.cu: W_hat's values are decoded in registers from the packed tail-biting
// bitstream (solos-common.cuh: solos_exl3_window, solos_exl3_value), never written to memory. The two rotations are
// here. A butterfly stage adds or subtracts two values, in the reference's stage order, so a rotation returns the
// reference's bits.
//
// The decode is a port of ExLlamaV3's reference (tests/testlib/trellis.py, MIT, Copyright (c) turboderp) through
// ggml-solos.c. This is a plain kernel, correct first. Generation (up to SOLOS_CUDA_VEC_MAX_TOKENS tokens) takes
// solos-exl3-tile.cu; prefill on an sm_80+ card takes the tensor cores (solos-exl3-mma.cu); this path serves the rest
// (older cards, GGML_SOLOS_EXL3_MMA=0).

#include "solos-common.cuh"

// xr[p * in + j] = H(suh * x(p))[j] / sqrt(128). One warp per (column, 128-block).
static __global__ void solos_exl3_rotate_in(const solos_exl3_rot rot, const solos_cols cols, float * xr) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int el_w      = 128 / warp_size;

    ggml_cuda_pdl_sync();

    const int64_t n_blocks = rot.in / 128;
    const int64_t g        = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (g >= cols.n_cols * n_blocks) {
        return;
    }
    const int64_t p    = g / n_blocks;
    const int64_t b    = g - p * n_blocks;
    const int     slot = solos_cols_slot(cols, p);
    if (slot < 0) {
        return;   // a column of another group: the trellis product does not read it
    }

    const float *   x    = solos_cols_x(cols, p) + b * 128;
    const uint8_t * suh  = rot.scales + slot * rot.scales_stride + b * 128 * (int64_t) sizeof(half);
    float *         y    = xr + p * rot.in + b * 128;
    const int       lane = threadIdx.x;

    float reg[el_w];
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const int e = i * warp_size + lane;
        reg[i] = solos_f16(suh, e) * x[e];
    }
    solos_fwht128_warp<el_w>(reg, lane);
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        y[i * warp_size + lane] = reg[i] * SOLOS_INV_SQRT_128;
    }
}

// dst[p * out + n] = H(dst(p))[n] * (svh[n] / sqrt(128)), in place. One warp per (column, 128-block).
static __global__ void solos_exl3_rotate_out(const solos_exl3_rot rot, const solos_cols cols, float * dst) {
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

    float reg[el_w];
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = y[i * warp_size + lane];
    }
    solos_fwht128_warp<el_w>(reg, lane);
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const int e = i * warp_size + lane;
        y[e] = reg[i] * (SOLOS_INV_SQRT_128 * solos_f16(svh, e));
    }
}

void ggml_cuda_solos_trellis_mul_mat(
        ggml_backend_cuda_context & ctx, const ggml_cuda_solos_view & view, const solos_cols & cols, float * dst) {
    const ggml_solos_params & p = view.p;
    GGML_ASSERT(p.mode == GGML_SOLOS_TRELLIS && view.scales != nullptr);
    GGML_ASSERT(p.in % 128 == 0 && p.out % 128 == 0);
    if (cols.n_cols == 0) {
        return;
    }

    // a few tokens (generation): the tile kernels, two launches (solos-exl3-tile.cu)
    const int64_t n_tokens = cols.ids ? cols.n_cols / cols.n_ids : cols.n_cols;
    if (n_tokens <= SOLOS_CUDA_VEC_MAX_TOKENS && cols.n_cols <= UINT16_MAX && ggml_cuda_solos_trellis_tile_enabled()) {
        ggml_cuda_solos_trellis_tile_mul_mat(ctx, view, cols, dst);
        return;
    }

    // more tokens (prefill) on an sm_80+ card: the tensor cores (solos-exl3-mma.cu)
    if (ggml_cuda_solos_trellis_mma_mul_mat(ctx, view, cols, dst)) {
        return;
    }

    solos_rows rows;
    const int kmode = ggml_cuda_solos_rows_of(view, rows);
    GGML_ASSERT(kmode == SOLOS_K_EXL3_3INST || kmode == SOLOS_K_EXL3_MCG || kmode == SOLOS_K_EXL3_MUL1);

    solos_exl3_rot rot = {};
    rot.scales        = view.scales;
    rot.scales_stride = view.scales_stride;
    rot.out           = p.out;
    rot.in            = p.in;

    cudaStream_t stream         = ctx.stream();
    const int    warp_size      = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int    rows_per_block = 4;
    const dim3   block_dims(warp_size, rows_per_block, 1);

    // activation-sized scratch: the rotated input
    ggml_cuda_pool_alloc<float> xr(ctx.pool(), (size_t) (cols.n_cols * p.in));

    {
        const int64_t n = cols.n_cols * (p.in / 128);
        const dim3    block_nums((unsigned int) ((n + rows_per_block - 1) / rows_per_block), 1, 1);
        ggml_cuda_kernel_launch(solos_exl3_rotate_in, ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream),
            rot, cols, xr.ptr);
    }

    // the trellis product reads the rotated input, a plain [in, n_cols] array, with the routing of `cols`
    solos_cols inner = cols;
    inner.x     = xr.ptr;
    inner.x_n0  = 1;
    inner.x_ne1 = 1;
    inner.x_s1  = 0;
    inner.x_s2  = p.in;
    ggml_cuda_solos_rows_mul_mat(ctx, kmode, rows, inner, dst);

    {
        const int64_t n = cols.n_cols * (p.out / 128);
        const dim3    block_nums((unsigned int) ((n + rows_per_block - 1) / rows_per_block), 1, 1);
        ggml_cuda_kernel_launch(solos_exl3_rotate_out, ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream),
            rot, cols, dst);
    }
}
