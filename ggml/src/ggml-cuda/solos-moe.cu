// The SOLOS matmul operations on CUDA: the tile view of a node, what this backend supports, GGML_OP_SOLOS_MUL_MAT and
// GGML_OP_SOLOS_MUL_MAT_ID.
//
// GGML_OP_SOLOS_MUL_MAT_ID computes one codec group of a layer's experts (ggml-solos.h). Following the grouped expert
// design of the SOLOS packed runtime (solos_vllm/grouped.py), the routing never leaves the device: every kernel reads
// the routed ids and the (group, slot) map itself and picks the tile of its column, a column whose expert belongs to
// another group is written as zero, and the grid depends on shapes only. So the operation takes a fixed number of
// launches per group (1 for the row codecs, 2 for NanoQuant, 3 for EXL3), never synchronizes the stream, and can be
// captured in a CUDA graph.

#include "solos-common.cuh"
#include "ggml-backend-impl.h"

ggml_cuda_solos_view ggml_cuda_solos_view_of(const ggml_tensor * node, const int first_src) {
    ggml_cuda_solos_view view = {};
    ggml_solos_get_params(node, &view.p);
    GGML_ASSERT(view.p.n_tiles >= 1 && view.p.n_payload >= 1 && view.p.n_payload <= GGML_SOLOS_MAX_PAYLOAD);

    int n = first_src;
    for (int i = 0; i < view.p.n_payload; ++i) {
        const ggml_tensor * t = node->src[n++];
        GGML_ASSERT(t != nullptr);
        view.payload[i]        = (const uint8_t *) t->data;
        view.payload_stride[i] = (int64_t) (ggml_nbytes(t) / view.p.n_tiles);
        if (i == 0) {
            view.native_type = t->type;
        }
    }
    if (view.p.has_scales) {
        const ggml_tensor * t = node->src[n++];
        GGML_ASSERT(t != nullptr);
        view.scales        = (const uint8_t *) t->data;
        view.scales_stride = (int64_t) (ggml_nbytes(t) / view.p.n_tiles);
    }
    if (view.p.has_extra) {
        const ggml_tensor * t = node->src[n++];
        GGML_ASSERT(t != nullptr);
        view.extra = (const uint8_t *) t->data;   // a codebook: one for every tile of the node
    }
    return view;
}

// how a NATIVE payload type decodes here: float rows only (see ggml_cuda_solos_supports_op)
static int solos_native_kmode(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  return SOLOS_K_F32;
        case GGML_TYPE_F16:  return SOLOS_K_F16;
        case GGML_TYPE_BF16: return SOLOS_K_BF16;
        default:             return SOLOS_K_NONE;
    }
}

int ggml_cuda_solos_rows_of(const ggml_cuda_solos_view & view, solos_rows & rows) {
    const ggml_solos_params & p = view.p;

    rows = {};
    rows.payload        = view.payload[0];
    rows.payload_stride = view.payload_stride[0];
    rows.scales         = view.scales;
    rows.scales_stride  = view.scales_stride;
    rows.extra          = view.extra;
    rows.out            = p.out;
    rows.in             = p.in;

    switch (p.mode) {
        case GGML_SOLOS_AFFINE:
            rows.bits      = p.p0;
            rows.row_bytes = ggml_solos_code_row_bytes(p.in, p.p0);
            return SOLOS_K_AFFINE;
        case GGML_SOLOS_CODEBOOK:
            rows.bits      = p.p0;
            rows.row_bytes = ggml_solos_code_row_bytes(p.in, p.p0);
            return SOLOS_K_CODEBOOK;
        case GGML_SOLOS_ROWLUT:
            rows.bits      = 2;
            rows.row_bytes = ggml_solos_code_row_bytes(p.in, 2);
            return SOLOS_K_ROWLUT;
        case GGML_SOLOS_AFFINE_GROUPED:
            rows.bits       = p.p0;
            rows.group_size = p.p1;
            rows.row_bytes  = ggml_solos_code_row_bytes(p.in, p.p0);
            return SOLOS_K_GROUPED;
        case GGML_SOLOS_TCQ:
            rows.bits      = 4;
            rows.row_bytes = ggml_solos_code_row_bytes(p.in, 4);
            return SOLOS_K_TCQ;
        case GGML_SOLOS_NATIVE: {
            const int kmode = solos_native_kmode(view.native_type);
            if (kmode != SOLOS_K_NONE) {
                rows.row_bytes = (int64_t) ggml_row_size(view.native_type, p.in);
            }
            return kmode;
        }
        case GGML_SOLOS_TRELLIS:
            rows.bits = p.p0;   // 2 K
            switch (p.p1) {
                case 0:  return SOLOS_K_EXL3_3INST;
                case 1:  return SOLOS_K_EXL3_MCG;
                case 2:  return SOLOS_K_EXL3_MUL1;
                default: return SOLOS_K_NONE;
            }
        default:
            return SOLOS_K_NONE;
    }
}

int64_t ggml_cuda_solos_op_batch(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_SOLOS_MUL_MAT:    return op->ne[1] * op->ne[2] * op->ne[3];
        case GGML_OP_SOLOS_MUL_MAT_ID: return op->ne[2];
        default:                       return 0;
    }
}

bool ggml_cuda_solos_supports_op(const int device, const ggml_tensor * op, const bool host_operands_ok) {
    const bool is_id   = op->op == GGML_OP_SOLOS_MUL_MAT_ID;
    const bool is_rows = op->op == GGML_OP_SOLOS_GET_ROWS;
    const int  first   = is_id ? 3 : 1;   // the first payload source (ggml-solos.h: source order)

    ggml_solos_params p;
    ggml_solos_get_params(op, &p);

    if (op->type != GGML_TYPE_F32 || p.out <= 0 || p.in <= 0) {
        return false;
    }

    // The packed operands, and the expert map, must be resident on THIS device: llama.cpp places a weight and its
    // sidecar tensors together, and a weight kept on the host is computed by the host's kernels. The one exception
    // is a large batch the scheduler offloads (--op-offload, as mainline offloads a host weight's MUL_MAT): operands
    // in a HOST buffer are then copied to this device for the node (packed bytes: a few bits a weight). A source
    // without a buffer is a placement probe, built before the tensors exist.
    for (int i = is_id ? 2 : 1; i < GGML_MAX_SRC; ++i) {
        const ggml_tensor * src = op->src[i];
        if (src == nullptr) {
            continue;
        }
        const ggml_backend_buffer_t buf = src->view_src ? src->view_src->buffer : src->buffer;
        // the expert map (I32 [2, n_expert]) may also sit on the host: the scheduler copies it (the LRU MoE cache's
        // device map is a host weight rewritten for each ubatch, llama-solos-lru.h)
        const bool host_map_ok = is_id && i == 2;
        // a meta buffer (-sm tensor, LLAMA_SOLOS_TENSOR_SPLIT=1): each card computes from its own slice
        if (buf != nullptr && ggml_backend_buffer_is_meta(buf)) {
            continue;
        }
        if (buf != nullptr && ggml_backend_buffer_get_type(buf) != ggml_backend_cuda_buffer_type(device) &&
                !((host_operands_ok || host_map_ok) && ggml_backend_buffer_is_host(buf))) {
            return false;
        }
    }

    // the activations and the ids, as the kernels address them
    if (is_rows) {
        const ggml_tensor * ids = op->src[0];
        if (ids == nullptr || ids->type != GGML_TYPE_I32 || ids->nb[0] % sizeof(int32_t) != 0) {
            return false;
        }
    } else {
        const ggml_tensor * x = op->src[0];
        if (x == nullptr || x->type != GGML_TYPE_F32) {
            return false;
        }
        if (!is_id && !ggml_is_contiguous(x)) {
            return false;
        }
        if (is_id) {
            const ggml_tensor * ids = op->src[1];
            const ggml_tensor * map = op->src[2];
            if (x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) != 0 || x->nb[2] % sizeof(float) != 0) {
                return false;
            }
            if (ids == nullptr || ids->type != GGML_TYPE_I32 ||
                    ids->nb[0] % sizeof(int32_t) != 0 || ids->nb[1] % sizeof(int32_t) != 0) {
                return false;
            }
            if (map != nullptr && (map->type != GGML_TYPE_I32 || !ggml_is_contiguous(map))) {
                return false;
            }
        }
    }

    switch (p.mode) {
        case GGML_SOLOS_AFFINE:
            return p.p0 >= 2 && p.p0 <= 8;
        case GGML_SOLOS_CODEBOOK:
            return p.p0 == 4;   // nl4: a 16-value codebook
        case GGML_SOLOS_ROWLUT:
        case GGML_SOLOS_TCQ:
            return true;
        case GGML_SOLOS_MIXED_ROWS:
            return is_rows;   // a token embedding: its lookup only (solos-lookup.cu)
        case GGML_SOLOS_AFFINE_GROUPED:
            return p.p0 >= 2 && p.p0 <= 8 && p.p1 > 0;
        case GGML_SOLOS_NATIVE: {
            // A mainline type inside a SOLOS weight (a mixed expert layer, a fused member). Float rows are decoded
            // here. A quantized mainline type (the i-quants) is NOT implemented in these kernels: the node is left to
            // the host backend, which decodes each row with the type's own to_float.
            const ggml_tensor * payload = op->src[first];
            return payload != nullptr && solos_native_kmode(payload->type) != SOLOS_K_NONE;
        }
        case GGML_SOLOS_SIGN:
            return !is_rows && p.p0 > 0;
        case GGML_SOLOS_TRELLIS:
            // K from 1 to 8 in halves; both dimensions in whole 128-blocks (EXL3's own rule)
            return !is_rows && p.in % 128 == 0 && p.out % 128 == 0 && p.p0 >= 2 && p.p0 <= 16 && p.p1 >= 0 && p.p1 <= 2;
        default:
            return false;   // TERNARY and REFERENCE never reach a graph; an unknown mode is not ours
    }
}

static void solos_mul_mat_cols(
        ggml_backend_cuda_context & ctx, const ggml_cuda_solos_view & view, const solos_cols & cols, float * dst) {
    switch (view.p.mode) {
        case GGML_SOLOS_SIGN:
            ggml_cuda_solos_sign_mul_mat(ctx, view, cols, dst);
            break;
        case GGML_SOLOS_TRELLIS:
            ggml_cuda_solos_trellis_mul_mat(ctx, view, cols, dst);
            break;
        default: {
            solos_rows rows;
            const int  kmode = ggml_cuda_solos_rows_of(view, rows);
            GGML_ASSERT(kmode != SOLOS_K_NONE && "a SOLOS mode this backend reported as unsupported");
            ggml_cuda_solos_rows_mul_mat(ctx, kmode, rows, cols, dst);
        } break;
    }
}

void ggml_cuda_op_solos_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(dst));

    const ggml_cuda_solos_view view = ggml_cuda_solos_view_of(dst, 1);
    GGML_ASSERT(view.p.n_tiles == 1 && x->ne[0] == view.p.in && dst->ne[0] == view.p.out);

    solos_cols cols = {};
    cols.x       = (const float *) x->data;
    cols.x_n0    = 1;
    cols.x_ne1   = 1;
    cols.x_s2    = view.p.in;
    cols.n_ids   = 1;
    cols.n_tiles = 1;
    cols.n_cols  = x->ne[1] * x->ne[2] * x->ne[3];

    solos_mul_mat_cols(ctx, view, cols, (float *) dst->data);
}

void ggml_cuda_op_solos_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x   = dst->src[0];
    const ggml_tensor * ids = dst->src[1];
    const ggml_tensor * map = dst->src[2];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && map->type == GGML_TYPE_I32);
    GGML_ASSERT(x->nb[0] == sizeof(float) && x->nb[1] % sizeof(float) == 0 && x->nb[2] % sizeof(float) == 0);
    GGML_ASSERT(ids->nb[0] % sizeof(int32_t) == 0 && ids->nb[1] % sizeof(int32_t) == 0);
    GGML_ASSERT(ggml_is_contiguous(map) && ggml_is_contiguous(dst));

    const ggml_cuda_solos_view view = ggml_cuda_solos_view_of(dst, 3);

    const int64_t n_ids    = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    GGML_ASSERT(x->ne[0] == view.p.in && dst->ne[0] == view.p.out);
    GGML_ASSERT(dst->ne[1] == n_ids && dst->ne[2] == n_tokens && x->ne[2] == n_tokens);
    GGML_ASSERT(map->ne[0] == 2 && map->ne[1] <= INT32_MAX);

    // column p = token * n_ids + e reads x[:, e % x->ne[1], token] and the tile of expert ids[e, token]
    solos_cols cols = {};
    cols.x        = (const float *) x->data;
    cols.x_n0     = n_ids;
    cols.x_ne1    = x->ne[1];
    cols.x_s1     = x->nb[1] / sizeof(float);
    cols.x_s2     = x->nb[2] / sizeof(float);
    cols.ids      = (const int32_t *) ids->data;
    cols.ids_s0   = ids->nb[0] / sizeof(int32_t);
    cols.ids_s1   = ids->nb[1] / sizeof(int32_t);
    cols.n_ids    = n_ids;
    cols.map      = (const int32_t *) map->data;
    cols.n_expert = (int32_t) map->ne[1];
    cols.group    = view.p.group;
    cols.n_tiles  = view.p.n_tiles;
    cols.n_cols   = n_ids * n_tokens;

    solos_mul_mat_cols(ctx, view, cols, (float *) dst->data);
}
