// GGML_OP_SOLOS_GET_ROWS on CUDA: the requested rows of a packed table, dequantized in registers.
//
// This is the lookup of the SOLOS packed runtime (usbrt/kernels/int8_lookup_cuda.cu for row-int8 and
// usbrt/kernels/int4_lookup.py for row-int4, both scale * (code - zero) in float32 in the codec's order), written once
// over every code width and every codec that decodes by row: one block per requested id, the threads sweep the row's
// columns, only the requested rows are read and the only memory written is the output. Each value is one decode with no
// sum, so the output equals ggml_solos_decode_row bit for bit.
//
// An id outside the table gives a row of NaN (the CPU reference aborts; a kernel cannot).
// Not ported: int8_lookup_cuda.cu's 8-codes-per-load variant. llama.cpp keeps the token embedding on the host (the input
// layer), so this lookup runs only for a table a graph places on a device.

#include "solos-common.cuh"

template <int MODE>
static __global__ void solos_get_rows(
        const solos_rows rows, const int32_t * ids, const int64_t ids_stride, float * dst) {
    ggml_cuda_pdl_sync();

    const int64_t i   = blockIdx.x;
    const int64_t r   = ids[i * ids_stride];
    float *       out = dst + i * rows.in;

    if (r < 0 || r >= rows.out) {
        for (int64_t j = threadIdx.x; j < rows.in; j += blockDim.x) {
            out[j] = SOLOS_CUDA_NAN;
        }
        return;
    }

    const solos_row row = solos_row_load<MODE>(rows, 0, r);
    for (int64_t j = threadIdx.x; j < rows.in; j += blockDim.x) {
        out[j] = solos_row_weight<MODE>(rows, row, j);
    }
}

template <int MODE>
static void solos_get_rows_launch(
        const solos_rows & rows, const int32_t * ids, const int64_t ids_stride, const int64_t n_ids, float * dst,
        cudaStream_t stream) {
    const dim3 block_nums((unsigned int) n_ids, 1, 1);
    const dim3 block_dims(SOLOS_CUDA_NT, 1, 1);
    ggml_cuda_kernel_launch(solos_get_rows<MODE>, ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream),
        rows, ids, ids_stride, dst);
}

// int_rows_mixed (GGML_SOLOS_MIXED_ROWS; ggml-solos.c's decode is the definition): the row's slot, its class by the
// slot, the codes in that class's block, the (scale, zero) pair by ROW id; one decode per value, no sum, so the
// output equals the reference bit for bit. WRITTEN WITHOUT A COMPILER (L3 2026-11-22): llama_solos/CUDA_UNVERIFIED.md.
struct solos_mixed_rows {
    const uint32_t * slots;
    const uint8_t * block[3];
    const float * sz;
    int64_t first[3];
    int64_t row_bytes[3];
    int32_t bits[3];
    int32_t n;
    int32_t out;
    int32_t in;
};

static __global__ void solos_get_rows_mixed(const solos_mixed_rows t, const int32_t * ids, const int64_t ids_stride,
                                            float * dst) {
    ggml_cuda_pdl_sync();
    const int64_t i   = blockIdx.x;
    const int64_t r   = ids[i * ids_stride];
    float *       out = dst + i * t.in;
    if (r < 0 || r >= t.out) {
        for (int64_t j = threadIdx.x; j < t.in; j += blockDim.x) {
            out[j] = SOLOS_CUDA_NAN;
        }
        return;
    }
    const int64_t slot = t.slots[r];
    int c = 0;
    while (c + 1 < t.n && slot >= t.first[c + 1]) {
        ++c;
    }
    const uint8_t * row  = t.block[c] + (slot - t.first[c]) * t.row_bytes[c];
    const float     sc   = t.sz[2 * r];
    const float     zero = t.sz[2 * r + 1];
    for (int64_t j = threadIdx.x; j < t.in; j += blockDim.x) {
        const float q = __fsub_rn((float) solos_code(row, j, t.bits[c]), zero);
        out[j] = __fmul_rn(sc, q);
    }
}

void ggml_cuda_op_solos_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids = dst->src[0];
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->nb[0] % sizeof(int32_t) == 0 && ggml_is_contiguous(dst));

    const ggml_cuda_solos_view view = ggml_cuda_solos_view_of(dst, 1);

    if (view.p.mode == GGML_SOLOS_MIXED_ROWS) {
        solos_mixed_rows t = {};
        int bits[3];
        int64_t rows_c[3];
        t.n = ggml_solos_mixed_classes_of(view.p.out, view.p.p0, view.p.p1, view.p.p2, bits, rows_c, t.first);
        GGML_ASSERT(t.n > 0 && view.p.n_payload == 1 + t.n);
        t.slots = (const uint32_t *) view.payload[0];
        t.sz = (const float *) view.scales;
        t.out = view.p.out;
        t.in = view.p.in;
        for (int c = 0; c < t.n; ++c) {
            t.block[c] = view.payload[1 + c];
            t.bits[c] = bits[c];
            t.row_bytes[c] = ggml_solos_code_row_bytes(view.p.in, bits[c]);
        }
        const int64_t n_mixed = ids->ne[0];
        if (n_mixed == 0) {
            return;
        }
        const dim3 block_nums((unsigned int) n_mixed, 1, 1);
        const dim3 block_dims(SOLOS_CUDA_NT, 1, 1);
        ggml_cuda_kernel_launch(solos_get_rows_mixed,
            ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, ctx.stream()),
            t, (const int32_t *) ids->data, (int64_t) (ids->nb[0] / sizeof(int32_t)), (float *) dst->data);
        return;
    }

    solos_rows rows;
    const int  kmode = ggml_cuda_solos_rows_of(view, rows);

    const int32_t * ids_d      = (const int32_t *) ids->data;
    const int64_t   ids_stride = ids->nb[0] / sizeof(int32_t);
    const int64_t   n_ids      = ids->ne[0];
    float *         dst_d      = (float *) dst->data;
    cudaStream_t    stream     = ctx.stream();

    GGML_ASSERT(n_ids <= INT32_MAX);
    if (n_ids == 0) {
        return;
    }

    switch (kmode) {
        case SOLOS_K_AFFINE:   solos_get_rows_launch<SOLOS_K_AFFINE>  (rows, ids_d, ids_stride, n_ids, dst_d, stream); break;
        case SOLOS_K_CODEBOOK: solos_get_rows_launch<SOLOS_K_CODEBOOK>(rows, ids_d, ids_stride, n_ids, dst_d, stream); break;
        case SOLOS_K_ROWLUT:   solos_get_rows_launch<SOLOS_K_ROWLUT>  (rows, ids_d, ids_stride, n_ids, dst_d, stream); break;
        case SOLOS_K_GROUPED:  solos_get_rows_launch<SOLOS_K_GROUPED> (rows, ids_d, ids_stride, n_ids, dst_d, stream); break;
        case SOLOS_K_TCQ:      solos_get_rows_launch<SOLOS_K_TCQ>     (rows, ids_d, ids_stride, n_ids, dst_d, stream); break;
        case SOLOS_K_F32:      solos_get_rows_launch<SOLOS_K_F32>     (rows, ids_d, ids_stride, n_ids, dst_d, stream); break;
        case SOLOS_K_F16:      solos_get_rows_launch<SOLOS_K_F16>     (rows, ids_d, ids_stride, n_ids, dst_d, stream); break;
        case SOLOS_K_BF16:     solos_get_rows_launch<SOLOS_K_BF16>    (rows, ids_d, ids_stride, n_ids, dst_d, stream); break;
        default:
            GGML_ABORT("%s: the mode %s does not decode by row", __func__, ggml_solos_mode_name(view.p.mode));
    }
}
