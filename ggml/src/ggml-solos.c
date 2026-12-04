// SOLOS codecs in ggml: graph builders and the reference kernels (see ggml-solos.h).
//
// Byte layouts are the SOLOS container's own (unified_format/codecs/*.py in the SOLOS repository); each kernel names the
// Python function it mirrors. The EXL3 decode is ported from ExLlamaV3's reference, tests/testlib/trellis.py (MIT).

#include "ggml-solos.h"
#include "ggml-impl.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

// ---- small readers -------------------------------------------------------------------------------------------------

static inline float solos_f16(const uint8_t * p, int64_t i) {
    ggml_fp16_t h;
    memcpy(&h, p + 2 * i, sizeof(h));
    return ggml_fp16_to_fp32(h);
}

static inline float solos_f32(const uint8_t * p, int64_t i) {
    float f;
    memcpy(&f, p + 4 * i, sizeof(f));
    return f;
}

// code j of a row of k-bit codes, least significant bit first (int_affine._pack_codes)
static inline uint32_t solos_code(const uint8_t * row, int64_t j, int bits, int64_t row_bytes) {
    const int64_t bit = j * bits;
    const int64_t b   = bit >> 3;
    uint32_t v = row[b];
    if (b + 1 < row_bytes) {
        v |= (uint32_t) row[b + 1] << 8;
    }
    return (v >> (bit & 7)) & ((1u << bits) - 1u);
}

// bit i of a sign stream, most significant bit first (numpy.packbits); 1 means +1
static inline int solos_sign_bit(const uint8_t * bits, int64_t i) {
    return (bits[i >> 3] >> (7 - (i & 7))) & 1;
}

int64_t ggml_solos_code_row_bytes(int64_t in, int bits) {
    return (in * bits + 7) / 8;
}

// ---- the storage types' to_float (the raw codes as floats; NOT the weights: those need the tile's scales) -------------

void ggml_solos_to_float_b1(const void * x, float * y, int64_t n) {
    const uint8_t * bits = (const uint8_t *) x;
    for (int64_t i = 0; i < n; ++i) {
        y[i] = solos_sign_bit(bits, i) ? 1.0f : -1.0f;
    }
}

#define SOLOS_TO_FLOAT_U(K)                                                             \
    void ggml_solos_to_float_u##K(const void * x, float * y, int64_t n) {               \
        const uint8_t * row = (const uint8_t *) x;                                      \
        const int64_t row_bytes = ggml_solos_code_row_bytes(n, K);                      \
        for (int64_t i = 0; i < n; ++i) {                                               \
            y[i] = (float) solos_code(row, i, K, row_bytes);                            \
        }                                                                               \
    }

SOLOS_TO_FLOAT_U(2)
SOLOS_TO_FLOAT_U(3)
SOLOS_TO_FLOAT_U(4)
SOLOS_TO_FLOAT_U(5)
SOLOS_TO_FLOAT_U(6)
SOLOS_TO_FLOAT_U(7)
SOLOS_TO_FLOAT_U(8)

bool ggml_solos_is_type(enum ggml_type type) {
    return type >= GGML_TYPE_SOLOS_B1 && type <= GGML_TYPE_SOLOS_U8;
}

bool ggml_solos_is_op(enum ggml_op op) {
    return op == GGML_OP_SOLOS_MUL_MAT || op == GGML_OP_SOLOS_MUL_MAT_ID || op == GGML_OP_SOLOS_GET_ROWS;
}

const char * ggml_solos_mode_name(int mode) {
    switch (mode) {
        case GGML_SOLOS_NATIVE:         return "native";
        case GGML_SOLOS_AFFINE:         return "int_affine";
        case GGML_SOLOS_CODEBOOK:       return "nl4";
        case GGML_SOLOS_TERNARY:        return "ternary_dict";
        case GGML_SOLOS_SIGN:           return "lowrank_binary";
        case GGML_SOLOS_TRELLIS:        return "exl3";
        case GGML_SOLOS_AFFINE_GROUPED: return "int_affine_grouped";
        case GGML_SOLOS_TCQ:            return "trellis";
        case GGML_SOLOS_ROWLUT:         return "ternary (resident)";
        case GGML_SOLOS_MIXED_ROWS:     return "int_rows_mixed";
        case GGML_SOLOS_FTRELLIS:       return "ftrellis";
        case GGML_SOLOS_TRELLIS_ROWS:   return "exl3_rows";
        case GGML_SOLOS_TRELLIS_PARTS:  return "exl3_parts";
        case GGML_SOLOS_TRELLIS_TABLE:  return "exl3_table";
        case GGML_SOLOS_REFERENCE:      return "reference-only";
        default:                        return "unknown";
    }
}

bool ggml_solos_mode_is_row(int mode) {
    switch (mode) {
        case GGML_SOLOS_NATIVE:
        case GGML_SOLOS_AFFINE:
        case GGML_SOLOS_CODEBOOK:
        case GGML_SOLOS_AFFINE_GROUPED:
        case GGML_SOLOS_TCQ:
        case GGML_SOLOS_ROWLUT:
        case GGML_SOLOS_MIXED_ROWS:
            return true;
        default:
            return false;
    }
}

// int_rows_mixed (GGML_SOLOS_MIXED_ROWS): the classes of a tile from its parameters. Returns the class count (0 for
// parameters no table has): bits[c], rows[c] and first[c] = the first storage slot of class c.
int ggml_solos_mixed_classes(const struct ggml_solos_tile * t, int bits[3], int64_t rows[3], int64_t first[3]) {
    return ggml_solos_mixed_classes_of(t->out, t->p0, t->p1, t->p2, bits, rows, first);
}

int ggml_solos_mixed_classes_of(int64_t out, int32_t p0, int32_t p1, int32_t p2, int bits[3], int64_t rows[3],
                                int64_t first[3]) {
    const int n = (p1 >> 12) & 0xF;
    if (n < 1 || n > 3) {
        return 0;
    }
    int64_t left = out;
    for (int c = 0; c < n; ++c) {
        bits[c]  = (p1 >> (4 * c)) & 0xF;
        rows[c]  = c == n - 1 ? left : (c == 0 ? p0 : p2);
        first[c] = out - left;
        if (bits[c] < 2 || bits[c] > 8 || rows[c] < 1 || rows[c] > left) {
            return 0;
        }
        left -= rows[c];
    }
    return left == 0 ? n : 0;
}

// ---- the Factored Trellis (GGML_SOLOS_FTRELLIS): its two EXL3 factors -------------------------------------------------
// unified_format/codecs/ftrellis.py in the SOLOS repository: W = A B, B (rank x in) then A (out x rank), each an exl3@1
// matrix byte for byte. p0 = rank, p1 = 2 K_A | codebook_A << 8, p2 = 2 K_B | codebook_B << 8.

static bool solos_ftrellis_rate_ok(int32_t packed) {
    const int k2 = packed & 0xFF, codebook = (packed >> 8) & 0xFF;
    return k2 >= 2 && k2 <= 16 && codebook <= 2 && (packed >> 16) == 0 && ((k2 & 1) == 0 || codebook == 2);
}

bool ggml_solos_ftrellis_factor_params(const struct ggml_solos_params * p, int which, struct ggml_solos_params * factor) {
    const int64_t rank = p->p0;
    if (p->mode != GGML_SOLOS_FTRELLIS || p->out % 128 != 0 || p->in % 128 != 0 || rank < 128 || rank % 128 != 0
            || rank > p->out || rank > p->in || !solos_ftrellis_rate_ok(p->p1) || !solos_ftrellis_rate_ok(p->p2)
            || (which != 0 && which != 1)) {
        return false;
    }
    const int32_t rate = which == 0 ? p->p2 : p->p1;
    *factor = *p;
    factor->mode       = GGML_SOLOS_TRELLIS;
    factor->out        = which == 0 ? (int32_t) rank : p->out;
    factor->in         = which == 0 ? p->in : (int32_t) rank;
    factor->p0         = rate & 0xFF;
    factor->p1         = (rate >> 8) & 0xFF;
    factor->p2         = 0;
    factor->n_payload  = 1;
    factor->has_scales = 1;
    factor->has_extra  = 0;
    return true;
}

bool ggml_solos_ftrellis_factor(const struct ggml_solos_tile * t, int which, struct ggml_solos_tile * factor) {
    struct ggml_solos_params p;
    struct ggml_solos_params f;
    memset(&p, 0, sizeof(p));
    p.mode = t->mode; p.out = t->out; p.in = t->in; p.p0 = t->p0; p.p1 = t->p1; p.p2 = t->p2; p.n_tiles = 1;
    if (!ggml_solos_ftrellis_factor_params(&p, which, &f)) {
        return false;
    }
    memset(factor, 0, sizeof(*factor));
    factor->mode       = f.mode;
    factor->out        = f.out;
    factor->in         = f.in;
    factor->p0         = f.p0;
    factor->p1         = f.p1;
    factor->payload[0] = t->payload[which == 0 ? 0 : 1];
    factor->scales     = which == 0 ? t->scales : t->payload[2];
    return true;
}

// ---- graph builders ------------------------------------------------------------------------------------------------

static void solos_check_params(const struct ggml_solos_params * p) {
    GGML_ASSERT(p->out > 0 && p->in > 0);
    GGML_ASSERT(p->n_payload >= 1 && p->n_payload <= GGML_SOLOS_MAX_PAYLOAD);
    GGML_ASSERT(p->n_tiles >= 1);
    GGML_ASSERT(p->mode != GGML_SOLOS_TERNARY && p->mode != GGML_SOLOS_REFERENCE);
    GGML_ASSERT(p->mode != GGML_SOLOS_FTRELLIS);   // runs as two TRELLIS nodes (ggml_solos_ftrellis_factor_params)
    GGML_ASSERT(p->mode != GGML_SOLOS_TRELLIS_ROWS && p->mode != GGML_SOLOS_TRELLIS_PARTS);   // file modes: TRELLIS units
}

static void solos_set_sources(
        struct ggml_tensor * node, int first, const struct ggml_solos_params * p,
        struct ggml_tensor ** payload, struct ggml_tensor * scales, struct ggml_tensor * extra) {
    int n = first;
    for (int i = 0; i < p->n_payload; ++i) {
        GGML_ASSERT(payload[i] != NULL);
        node->src[n++] = payload[i];
    }
    GGML_ASSERT((scales != NULL) == (p->has_scales != 0));
    GGML_ASSERT((extra  != NULL) == (p->has_extra  != 0));
    if (scales) {
        node->src[n++] = scales;
    }
    if (extra) {
        node->src[n++] = extra;
    }
    GGML_ASSERT(n <= GGML_MAX_SRC);
    GGML_ASSERT(sizeof(*p) <= sizeof(node->op_params));
    memcpy(node->op_params, p, sizeof(*p));
}

struct ggml_tensor * ggml_solos_mul_mat(
        struct ggml_context * ctx, const struct ggml_solos_params * params,
        struct ggml_tensor ** payload, struct ggml_tensor * scales, struct ggml_tensor * extra,
        struct ggml_tensor * x) {
    solos_check_params(params);
    GGML_ASSERT(params->n_tiles == 1);
    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(x->ne[0] == params->in);

    const int64_t ne[4] = { params->out, x->ne[1], x->ne[2], x->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    result->op     = GGML_OP_SOLOS_MUL_MAT;
    result->src[0] = x;
    solos_set_sources(result, 1, params, payload, scales, extra);
    return result;
}

struct ggml_tensor * ggml_solos_mul_mat_id(
        struct ggml_context * ctx, const struct ggml_solos_params * params,
        struct ggml_tensor ** payload, struct ggml_tensor * scales, struct ggml_tensor * extra,
        struct ggml_tensor * x, struct ggml_tensor * ids, struct ggml_tensor * map) {
    solos_check_params(params);
    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && map->type == GGML_TYPE_I32);
    GGML_ASSERT(x->ne[0] == params->in && x->ne[3] == 1);
    GGML_ASSERT(ids->ne[2] == 1 && ids->ne[3] == 1);
    GGML_ASSERT(ids->ne[1] == x->ne[2]);
    GGML_ASSERT(ids->ne[0] % x->ne[1] == 0);
    GGML_ASSERT(map->ne[0] == 2);

    const int64_t ne[4] = { params->out, ids->ne[0], x->ne[2], 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    result->op     = GGML_OP_SOLOS_MUL_MAT_ID;
    result->src[0] = x;
    result->src[1] = ids;
    result->src[2] = map;
    solos_set_sources(result, 3, params, payload, scales, extra);
    return result;
}

struct ggml_tensor * ggml_solos_get_rows(
        struct ggml_context * ctx, const struct ggml_solos_params * params,
        struct ggml_tensor ** payload, struct ggml_tensor * scales, struct ggml_tensor * extra,
        struct ggml_tensor * ids) {
    solos_check_params(params);
    GGML_ASSERT(params->n_tiles == 1);
    GGML_ASSERT(ggml_solos_mode_is_row(params->mode) || params->mode == GGML_SOLOS_TRELLIS ||
                params->mode == GGML_SOLOS_TRELLIS_TABLE);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);
    GGML_ASSERT(ids->ne[1] == 1 && ids->ne[2] == 1 && ids->ne[3] == 1);

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, params->in, ids->ne[0]);

    result->op     = GGML_OP_SOLOS_GET_ROWS;
    result->src[0] = ids;
    solos_set_sources(result, 1, params, payload, scales, extra);
    return result;
}

void ggml_solos_localize_params(struct ggml_tensor * node) {
    if (node->op != GGML_OP_SOLOS_MUL_MAT && node->op != GGML_OP_SOLOS_MUL_MAT_ID) {
        return;
    }
    struct ggml_solos_params p;
    memcpy(&p, node->op_params, sizeof(p));
    p.out = (int32_t) node->ne[0];
    if (node->src[0] != NULL) {
        p.in = (int32_t) node->src[0]->ne[0];
    }
    memcpy(node->op_params, &p, sizeof(p));
}

void ggml_solos_get_params(const struct ggml_tensor * node, struct ggml_solos_params * params) {
    memcpy(params, node->op_params, sizeof(*params));
}

void ggml_solos_tile_of(const struct ggml_tensor * node, int first_src, int64_t slot, struct ggml_solos_tile * tile) {
    struct ggml_solos_params p;
    ggml_solos_get_params(node, &p);
    GGML_ASSERT(slot >= 0 && slot < p.n_tiles);

    memset(tile, 0, sizeof(*tile));
    tile->mode = p.mode;
    tile->out  = p.out;
    tile->in   = p.in;
    tile->p0   = p.p0;
    tile->p1   = p.p1;
    tile->p2   = p.p2;

    int n = first_src;
    for (int i = 0; i < p.n_payload; ++i) {
        const struct ggml_tensor * t = node->src[n++];
        tile->payload[i] = (const uint8_t *) t->data + slot * (ggml_nbytes(t) / p.n_tiles);
        if (i == 0) {
            tile->native_type = t->type;
        }
    }
    if (p.has_scales) {
        const struct ggml_tensor * t = node->src[n++];
        tile->scales = (const uint8_t *) t->data + slot * (ggml_nbytes(t) / p.n_tiles);
    }
    if (p.has_extra) {
        tile->extra = (const uint8_t *) node->src[n++]->data;   // a codebook: one for every tile of the node
    }
}

// ---- row modes -----------------------------------------------------------------------------------------------------

void ggml_solos_decode_row(const struct ggml_solos_tile * t, int64_t r, float * dst) {
    const int64_t in = t->in;
    switch (t->mode) {
        case GGML_SOLOS_NATIVE: {
            const struct ggml_type_traits * traits = ggml_get_type_traits(t->native_type);
            const uint8_t * row = t->payload[0] + r * ggml_row_size(t->native_type, in);
            if (t->native_type == GGML_TYPE_F32) {
                memcpy(dst, row, in * sizeof(float));
            } else {
                GGML_ASSERT(traits->to_float != NULL);
                traits->to_float(row, dst, in);
            }
        } break;
        case GGML_SOLOS_AFFINE: {
            // int_affine.reconstruct: scale * (q - zero), float32
            const int bits = t->p0;
            const int64_t rb = ggml_solos_code_row_bytes(in, bits);
            const uint8_t * row = t->payload[0] + r * rb;
            const float scale = solos_f32(t->scales, 2 * r);
            const float zero  = solos_f32(t->scales, 2 * r + 1);
            for (int64_t j = 0; j < in; ++j) {
                dst[j] = scale * ((float) solos_code(row, j, bits, rb) - zero);
            }
        } break;
        case GGML_SOLOS_CODEBOOK: {
            // nl4: scale * CODEBOOK[code]; the codebook is 16 int8 values
            const int bits = t->p0;
            const int64_t rb = ggml_solos_code_row_bytes(in, bits);
            const uint8_t * row = t->payload[0] + r * rb;
            const int8_t * cb = (const int8_t *) t->extra;
            const float scale = solos_f16(t->scales, r);
            for (int64_t j = 0; j < in; ++j) {
                dst[j] = scale * (float) cb[solos_code(row, j, bits, rb)];
            }
        } break;
        case GGML_SOLOS_ROWLUT: {
            // ternary_dict.reconstruct: lut = (0, min, max) per row
            const int64_t rb = ggml_solos_code_row_bytes(in, 2);
            const uint8_t * row = t->payload[0] + r * rb;
            const float lut[4] = { 0.0f, solos_f32(t->scales, 2 * r), solos_f32(t->scales, 2 * r + 1), 0.0f };
            for (int64_t j = 0; j < in; ++j) {
                dst[j] = lut[solos_code(row, j, 2, rb)];
            }
        } break;
        case GGML_SOLOS_AFFINE_GROUPED: {
            // int_affine_grouped.reconstruct: scale[r, j / g] * (q - zero[r, j / g]); scales f16 (out, groups, 2)
            const int bits = t->p0;
            const int64_t g = t->p1;
            const int64_t n_groups = (in + g - 1) / g;
            const int64_t rb = ggml_solos_code_row_bytes(in, bits);
            const uint8_t * row = t->payload[0] + r * rb;
            for (int64_t j = 0; j < in; ++j) {
                const int64_t s = (r * n_groups + j / g) * 2;
                dst[j] = solos_f16(t->scales, s) * ((float) solos_code(row, j, bits, rb) - solos_f16(t->scales, s + 1));
            }
        } break;
        case GGML_SOLOS_MIXED_ROWS: {
            // int_rows_mixed: the row's slot, its class by the slot, the row's codes in that class's block; the
            // (scale, zero) pair is indexed by the ROW id. scale * (code - zero) in float32, no fused multiply-add
            // (unified_format/codecs/int_rows_mixed.py; tests/fixtures/int_rows_mixed_vectors.json)
            int bits[3];
            int64_t rows[3], first[3];
            const int n = ggml_solos_mixed_classes(t, bits, rows, first);
            GGML_ASSERT(n > 0);
            const uint32_t slot = ((const uint32_t *) t->payload[0])[r];
            int c = 0;
            while (c + 1 < n && (int64_t) slot >= first[c + 1]) {
                ++c;
            }
            const int64_t rb = ggml_solos_code_row_bytes(in, bits[c]);
            const uint8_t * row = t->payload[1 + c] + ((int64_t) slot - first[c]) * rb;
            const float scale = solos_f32(t->scales, 2 * r);
            const float zero  = solos_f32(t->scales, 2 * r + 1);
            for (int64_t j = 0; j < in; ++j) {
                const float q = (float) solos_code(row, j, bits[c], rb) - zero;
                dst[j] = scale * q;
            }
        } break;
        case GGML_SOLOS_TCQ: {
            // trellis@1: codebook[state] * s_row, float32; the codebook is 16 float32 values
            const int64_t rb = ggml_solos_code_row_bytes(in, 4);
            const uint8_t * row = t->payload[0] + r * rb;
            const float s = solos_f32(t->scales, r);
            for (int64_t j = 0; j < in; ++j) {
                dst[j] = solos_f32(t->extra, solos_code(row, j, 4, rb)) * s;
            }
        } break;
        default:
            GGML_ABORT("ggml_solos_decode_row: mode %d does not decode by row", t->mode);
    }
}

static inline float solos_dot(const float * a, const float * b, int64_t n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i]     * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; ++i) {
        s0 += a[i] * b[i];
    }
    return (s0 + s1) + (s2 + s3);
}

void ggml_solos_rows_matmul(
        const struct ggml_solos_tile * t,
        const float * x, int64_t x_stride, int64_t n_cols,
        float * y, int64_t y_stride,
        int64_t r0, int64_t r1,
        float * rowbuf) {
    for (int64_t r = r0; r < r1; ++r) {
        ggml_solos_decode_row(t, r, rowbuf);
        for (int64_t c = 0; c < n_cols; ++c) {
            y[c * y_stride + r] = solos_dot(rowbuf, x + c * x_stride, t->in);
        }
    }
}

// ---- NanoQuant (lowrank_binary) ------------------------------------------------------------------------------------
// payload[0] = sign(V) (rank x in), payload[1] = sign(U) (out x rank), payload[2] / [3] = the residual's V / U.
// scales (f16) = u1(out), u2(rank), v1(rank), v2(in), then the residual's four (lowrank_binary.reconstruct).

int64_t ggml_solos_sign_z_size(const struct ggml_solos_tile * t) {
    return (int64_t) t->p0 * (t->p1 ? 2 : 1);
}

// sum of v[j] for set bits minus the sum for clear bits, over `n` bits starting at bit0
static float solos_sign_dot(const uint8_t * bits, int64_t bit0, int64_t n, const float * v) {
    float acc = 0.0f;
    for (int64_t j = 0; j < n; ++j) {
        acc += solos_sign_bit(bits, bit0 + j) ? v[j] : -v[j];
    }
    return acc;
}

void ggml_solos_sign_stage1(
        const struct ggml_solos_tile * t,
        const float * x, int64_t x_stride, int64_t n_cols,
        float * z, int64_t k0, int64_t k1,
        float * colbuf) {
    const int64_t out = t->out, in = t->in, rank = t->p0;
    const int64_t zs = ggml_solos_sign_z_size(t);
    const int64_t set_size = out + 2 * rank + in;          // f16 values per factor pair
    const int n_sets = t->p1 ? 2 : 1;
    for (int s = 0; s < n_sets; ++s) {
        const uint8_t * sv = t->payload[s == 0 ? 0 : 2];
        const int64_t base = s * set_size;
        for (int64_t c = 0; c < n_cols; ++c) {
            const float * xc = x + c * x_stride;
            for (int64_t j = 0; j < in; ++j) {
                colbuf[j] = solos_f16(t->scales, base + out + 2 * rank + j) * xc[j];      // v2 * x
            }
            for (int64_t k = k0; k < k1; ++k) {
                const float u2 = solos_f16(t->scales, base + out + k);
                const float v1 = solos_f16(t->scales, base + out + rank + k);
                z[c * zs + s * rank + k] = solos_sign_dot(sv, k * in, in, colbuf) * (v1 * u2);
            }
        }
    }
}

void ggml_solos_sign_stage2(
        const struct ggml_solos_tile * t,
        const float * z, int64_t n_cols,
        float * y, int64_t y_stride,
        int64_t r0, int64_t r1) {
    const int64_t out = t->out, in = t->in, rank = t->p0;
    const int64_t zs = ggml_solos_sign_z_size(t);
    const int64_t set_size = out + 2 * rank + in;
    const int n_sets = t->p1 ? 2 : 1;
    for (int64_t c = 0; c < n_cols; ++c) {
        for (int64_t r = r0; r < r1; ++r) {
            float acc = 0.0f;
            for (int s = 0; s < n_sets; ++s) {
                const uint8_t * su = t->payload[s == 0 ? 1 : 3];
                const float u1 = solos_f16(t->scales, s * set_size + r);
                acc += u1 * solos_sign_dot(su, r * rank, rank, z + c * zs + s * rank);
            }
            y[c * y_stride + r] = acc;
        }
    }
}

// ---- EXL3 ----------------------------------------------------------------------------------------------------------
// payload[0] = EXL3's trellis: int16 (in / 16, out / 16, 16 K) in C order; scales (f16) = suh(in) then svh(out).
// x @ W with W (in x out) = diag(suh) H W_hat H diag(svh), H the 128-point Sylvester Hadamard / sqrt(128) per block.

static inline float solos_exl3_value(uint32_t x, int codebook) {
    x &= 0xFFFFu;
    if (codebook == 2) {
        // mul1: (1024 + bytesum) * fp16(0x1EEE) + fp16(0xC931); exact in float32, one rounding to fp16
        x *= 0x83DCD12Du;
        const uint32_t bsum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
        const float k_inv  = ggml_fp16_to_fp32((ggml_fp16_t) 0x1EEE);
        const float k_bias = ggml_fp16_to_fp32((ggml_fp16_t) 0xC931);
        const float v = (float) (1024u + bsum) * k_inv + k_bias;
        return ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
    }
    if (codebook == 0) {
        x = x * 89226354u + 64248484u;        // 3inst
    } else {
        x = x * 0xCBAC1FEDu;                  // mcg
    }
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const float lo = ggml_fp16_to_fp32((ggml_fp16_t) (x & 0xFFFFu));
    const float hi = ggml_fp16_to_fp32((ggml_fp16_t) (x >> 16));
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(lo + hi));
}

void ggml_solos_exl3_tile(const uint16_t * words, int k2, int codebook, float * tile) {
    const int n_u32 = 4 * k2;                  // the ring: 128 * k2 bits as 32-bit words, ring bit 0 the top of word 0
    const int ka = k2 / 2;
    const bool half = (k2 & 1) != 0;
    uint32_t window = words[2 * (n_u32 - 1)];  // the 16 ring bits before position 0: the low half of the last word
    int64_t pos = 0;
    for (int i = 0; i < 256; ++i) {
        const int d = ka + (half ? ((0xAAAA >> (i & 15)) & 1) : 0);
        for (int b = 0; b < d; ++b, ++pos) {
            const uint32_t w = (uint32_t) words[2 * (pos >> 5)] | ((uint32_t) words[2 * (pos >> 5) + 1] << 16);
            window = (window << 1) | ((w >> (31 - (pos & 31))) & 1u);
        }
        const int t = i >> 3, j = i & 7;
        const int r = (t & 3) * 2 + (j & 1) + ((j & 2) ? 8 : 0);
        const int c = (t >> 2) + ((j & 4) ? 8 : 0);
        tile[r * 16 + c] = solos_exl3_value(window, codebook);
    }
}

// in-place 128-point Walsh-Hadamard transform (Sylvester order), not normalized
static void solos_fwht128(float * v, int64_t stride) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += len << 1) {
            for (int j = i; j < i + len; ++j) {
                const float a = v[j * stride];
                const float b = v[(j + len) * stride];
                v[j * stride]         = a + b;
                v[(j + len) * stride] = a - b;
            }
        }
    }
}

#define SOLOS_INV_SQRT_128 0.08838834764831845f

void ggml_solos_trellis_rotate_in(
        const struct ggml_solos_tile * t,
        const float * x, int64_t x_stride,
        float * xr, int64_t c0, int64_t c1) {
    const int64_t in = t->in;
    for (int64_t c = c0; c < c1; ++c) {
        float * dst = xr + c * in;
        const float * src = x + c * x_stride;
        for (int64_t j = 0; j < in; ++j) {
            dst[j] = solos_f16(t->scales, j) * src[j];
        }
        for (int64_t b = 0; b < in; b += 128) {
            solos_fwht128(dst + b, 1);
            for (int j = 0; j < 128; ++j) {
                dst[b + j] *= SOLOS_INV_SQRT_128;
            }
        }
    }
}

void ggml_solos_trellis_blocks(
        const struct ggml_solos_tile * t,
        const float * xr, int64_t n_cols,
        float * y, int64_t y_stride,
        int64_t b0, int64_t b1) {
    const int64_t in = t->in, out = t->out;
    const int64_t tk_count = in / 16, tn_count = out / 16;
    const int k2 = t->p0;
    const int64_t words = 8 * (int64_t) k2;                 // uint16 per tile (16 K)
    const uint16_t * trellis = (const uint16_t *) t->payload[0];
    float tile[256];
    for (int64_t b = b0; b < b1; ++b) {
        for (int64_t c = 0; c < n_cols; ++c) {
            memset(y + c * y_stride + b * 128, 0, 128 * sizeof(float));
        }
        for (int64_t tn = b * 8; tn < b * 8 + 8; ++tn) {
            for (int64_t tk = 0; tk < tk_count; ++tk) {
                ggml_solos_exl3_tile(trellis + (tk * tn_count + tn) * words, k2, t->p1, tile);
                for (int64_t c = 0; c < n_cols; ++c) {
                    const float * xin = xr + c * in + tk * 16;
                    float * yout = y + c * y_stride + tn * 16;
                    for (int r = 0; r < 16; ++r) {
                        const float xv = xin[r];
                        const float * row = tile + r * 16;
                        for (int cc = 0; cc < 16; ++cc) {
                            yout[cc] += xv * row[cc];
                        }
                    }
                }
            }
        }
        for (int64_t c = 0; c < n_cols; ++c) {
            float * blk = y + c * y_stride + b * 128;
            solos_fwht128(blk, 1);
            for (int j = 0; j < 128; ++j) {
                blk[j] *= SOLOS_INV_SQRT_128 * solos_f16(t->scales, in + b * 128 + j);
            }
        }
    }
}

// Row r of an EXL3 matrix (out x in) whose 128-row block starts at 16 x 16 tile column tn0: W[r, k] = suh[k] svh[r] / 128
// (H_in (sum over the block's rows n of H_out[r, n] W_hat[k, n]))[k]. The block's 8 tile columns are decoded once and
// summed with the Sylvester signs of row r; one input-side transform follows (decode_dense: both transforms on the
// whole matrix; the same values up to the float32 summation order).
static void solos_exl3_row(const uint16_t * trellis, int64_t tn_count, int64_t in, int k2, int codebook,
        const uint8_t * suh, float svh, int64_t r, float * dst) {
    const int64_t words = 8 * (int64_t) k2;
    const int64_t b = r / 128;
    const int j = (int) (r % 128);
    float tile[256];
    memset(dst, 0, (size_t) in * sizeof(float));
    for (int64_t tn = b * 8; tn < b * 8 + 8; ++tn) {
        float sign[16];
        for (int c = 0; c < 16; ++c) {
            const int n = (int) ((tn - b * 8) * 16 + c);
            unsigned v = (unsigned) (n & j);          // the parity of n & j: the Sylvester sign H[j][n]
            v ^= v >> 4; v ^= v >> 2; v ^= v >> 1;
            sign[c] = (v & 1u) ? -1.0f : 1.0f;
        }
        for (int64_t tk = 0; tk < in / 16; ++tk) {
            ggml_solos_exl3_tile(trellis + (tk * tn_count + tn) * words, k2, codebook, tile);
            float * out = dst + tk * 16;
            for (int rr = 0; rr < 16; ++rr) {
                const float * row = tile + rr * 16;
                float acc = 0.0f;
                for (int c = 0; c < 16; ++c) {
                    acc += sign[c] * row[c];
                }
                out[rr] += acc;
            }
        }
    }
    for (int64_t k = 0; k < in; k += 128) {
        solos_fwht128(dst + k, 1);
    }
    for (int64_t k = 0; k < in; ++k) {
        dst[k] *= solos_f16(suh, k) * svh * (1.0f / 128.0f);
    }
}

void ggml_solos_trellis_decode_row(const struct ggml_solos_tile * t, int64_t r, float * dst) {
    GGML_ASSERT(t->mode == GGML_SOLOS_TRELLIS);
    if (r < 0) {
        memset(dst, 0, (size_t) t->in * sizeof(float));
        return;
    }
    GGML_ASSERT(r < t->out);
    solos_exl3_row((const uint16_t *) t->payload[0], t->out / 16, t->in, t->p0, t->p1, t->scales,
        solos_f16(t->scales, t->in + r), r, dst);
}

int64_t ggml_solos_table_windows(int64_t rows) {
    return (rows + GGML_SOLOS_RANK_WINDOW - 1) / GGML_SOLOS_RANK_WINDOW;
}

void ggml_solos_table_rank(const uint8_t * map, int64_t rows, uint32_t * rank) {
    uint32_t count[8] = { 0 };
    for (int64_t w = 0; w < ggml_solos_table_windows(rows); ++w) {
        memcpy(rank + 8 * w, count, sizeof(count));
        const int64_t r1 = (w + 1) * GGML_SOLOS_RANK_WINDOW < rows ? (w + 1) * GGML_SOLOS_RANK_WINDOW : rows;
        for (int64_t r = w * GGML_SOLOS_RANK_WINDOW; r < r1; ++r) {
            count[map[r] & 7]++;
        }
    }
}

void ggml_solos_table_decode_row(const struct ggml_solos_tile * t, int64_t r, float * dst) {
    GGML_ASSERT(t->mode == GGML_SOLOS_TRELLIS_TABLE);
    const int cls = (t->p1 >> 4) & 0xF;
    const uint8_t * map = t->payload[1];
    if (r < 0 || r >= t->p2 || map[r] != cls) {
        memset(dst, 0, (size_t) t->in * sizeof(float));
        return;
    }
    // the row's place among its class's rows: the rows of the class before its window, then those in the window
    const uint32_t * rank = (const uint32_t *) t->payload[2];
    const int64_t w0 = (r / GGML_SOLOS_RANK_WINDOW) * GGML_SOLOS_RANK_WINDOW;
    int64_t local = rank[8 * (r / GGML_SOLOS_RANK_WINDOW) + cls];
    for (int64_t i = w0; i < r; ++i) {
        local += map[i] == cls;
    }
    GGML_ASSERT(local < t->out);
    const int64_t chunk = (int64_t) ((uint32_t) t->p1 >> 8) * 128;
    const int64_t n_chunks = (t->out + chunk - 1) / chunk;
    const uint8_t * suh = t->scales + (local / chunk) * t->in * (int64_t) sizeof(ggml_fp16_t);
    const float svh = solos_f16(t->scales, n_chunks * t->in + local);
    solos_exl3_row((const uint16_t *) t->payload[0], t->out / 16, t->in, t->p0, t->p1 & 0xF, suh, svh, local, dst);
}

// ---- one tile, one thread ------------------------------------------------------------------------------------------

int64_t ggml_solos_scratch_size(const struct ggml_solos_tile * t, int64_t n_cols) {
    switch (t->mode) {
        case GGML_SOLOS_SIGN:    return t->in + n_cols * ggml_solos_sign_z_size(t);
        case GGML_SOLOS_TRELLIS: return n_cols * (int64_t) t->in;
        case GGML_SOLOS_FTRELLIS: {
            // the rank-wide vector of every column, then the larger factor's rotated input
            const int64_t rank = t->p0;
            return n_cols * rank + n_cols * (rank > t->in ? rank : (int64_t) t->in);
        }
        default:                 return t->in;
    }
}

void ggml_solos_forward(
        const struct ggml_solos_tile * t,
        const float * x, int64_t x_stride, int64_t n_cols,
        float * y, int64_t y_stride,
        float * scratch) {
    switch (t->mode) {
        case GGML_SOLOS_SIGN: {
            float * z = scratch + t->in;
            ggml_solos_sign_stage1(t, x, x_stride, n_cols, z, 0, t->p0, scratch);
            ggml_solos_sign_stage2(t, z, n_cols, y, y_stride, 0, t->out);
        } break;
        case GGML_SOLOS_TRELLIS: {
            ggml_solos_trellis_rotate_in(t, x, x_stride, scratch, 0, n_cols);
            ggml_solos_trellis_blocks(t, scratch, n_cols, y, y_stride, 0, t->out / 128);
        } break;
        case GGML_SOLOS_FTRELLIS: {
            // y = A (B x): the B product into the rank-wide vector, then the A product from it; W is never formed
            struct ggml_solos_tile b, a;
            GGML_ASSERT(ggml_solos_ftrellis_factor(t, 0, &b) && ggml_solos_ftrellis_factor(t, 1, &a));
            float * mid = scratch;
            float * rot = scratch + n_cols * (int64_t) b.out;
            ggml_solos_forward(&b, x, x_stride, n_cols, mid, b.out, rot);
            ggml_solos_forward(&a, mid, a.in, n_cols, y, y_stride, rot);
        } break;
        default:
            ggml_solos_rows_matmul(t, x, x_stride, n_cols, y, y_stride, 0, t->out, scratch);
    }
}

bool ggml_solos_decode_dense(const struct ggml_solos_tile * t, float * w) {
    const int64_t out = t->out, in = t->in;
    if (ggml_solos_mode_is_row(t->mode)) {
        for (int64_t r = 0; r < out; ++r) {
            ggml_solos_decode_row(t, r, w + r * in);
        }
        return true;
    }
    if (t->mode == GGML_SOLOS_SIGN) {
        // W = U' V' (+ the residual): out * rank * in, a reference for small tiles
        const int64_t rank = t->p0;
        const int64_t set_size = out + 2 * rank + in;
        memset(w, 0, out * in * sizeof(float));
        for (int s = 0; s < (t->p1 ? 2 : 1); ++s) {
            const uint8_t * sv = t->payload[s == 0 ? 0 : 2];
            const uint8_t * su = t->payload[s == 0 ? 1 : 3];
            const int64_t base = s * set_size;
            for (int64_t r = 0; r < out; ++r) {
                const float u1 = solos_f16(t->scales, base + r);
                for (int64_t k = 0; k < rank; ++k) {
                    const float mid = solos_f16(t->scales, base + out + k) * solos_f16(t->scales, base + out + rank + k);
                    const float uk = (solos_sign_bit(su, r * rank + k) ? u1 : -u1) * mid;
                    for (int64_t j = 0; j < in; ++j) {
                        const float v2 = solos_f16(t->scales, base + out + 2 * rank + j);
                        w[r * in + j] += uk * (solos_sign_bit(sv, k * in + j) ? v2 : -v2);
                    }
                }
            }
        }
        return true;
    }
    if (t->mode == GGML_SOLOS_TRELLIS) {
        // w[n * in + k] = suh[k] * (H W_hat H)[k, n] * svh[n]
        const int64_t tk_count = in / 16, tn_count = out / 16;
        const int64_t words = 8 * (int64_t) t->p0;
        const uint16_t * trellis = (const uint16_t *) t->payload[0];
        float tile[256];
        for (int64_t tk = 0; tk < tk_count; ++tk) {
            for (int64_t tn = 0; tn < tn_count; ++tn) {
                ggml_solos_exl3_tile(trellis + (tk * tn_count + tn) * words, t->p0, t->p1, tile);
                for (int r = 0; r < 16; ++r) {
                    for (int c = 0; c < 16; ++c) {
                        w[(tn * 16 + c) * in + tk * 16 + r] = tile[r * 16 + c];
                    }
                }
            }
        }
        for (int64_t n = 0; n < out; ++n) {                 // H on the input side: along k, contiguous
            for (int64_t b = 0; b < in; b += 128) {
                solos_fwht128(w + n * in + b, 1);
            }
        }
        for (int64_t k = 0; k < in; ++k) {                  // H on the output side: along n
            for (int64_t b = 0; b < out; b += 128) {
                solos_fwht128(w + b * in + k, in);
            }
        }
        for (int64_t n = 0; n < out; ++n) {
            const float svh = solos_f16(t->scales, in + n);
            for (int64_t k = 0; k < in; ++k) {
                w[n * in + k] *= solos_f16(t->scales, k) * svh * (1.0f / 128.0f);
            }
        }
        return true;
    }
    if (t->mode == GGML_SOLOS_FTRELLIS) {
        // W = A B in double, rounded once to float32 (ftrellis.reconstruct): a reference for tests and tools only
        struct ggml_solos_tile b, a;
        if (!ggml_solos_ftrellis_factor(t, 0, &b) || !ggml_solos_ftrellis_factor(t, 1, &a)) {
            return false;
        }
        const int64_t rank = b.out;
        float * wb = (float *) malloc((size_t) (rank * in) * sizeof(float));
        float * wa = (float *) malloc((size_t) (out * rank) * sizeof(float));
        double * row = (double *) malloc((size_t) in * sizeof(double));
        const bool ok = wb != NULL && wa != NULL && row != NULL && ggml_solos_decode_dense(&b, wb) && ggml_solos_decode_dense(&a, wa);
        for (int64_t r = 0; ok && r < out; ++r) {
            for (int64_t j = 0; j < in; ++j) {
                row[j] = 0.0;
            }
            for (int64_t k = 0; k < rank; ++k) {
                const double ark = wa[r * rank + k];
                const float * bk = wb + k * in;
                for (int64_t j = 0; j < in; ++j) {
                    row[j] += ark * (double) bk[j];
                }
            }
            for (int64_t j = 0; j < in; ++j) {
                w[r * in + j] = (float) row[j];
            }
        }
        free(wb);
        free(wa);
        free(row);
        return ok;
    }
    return false;
}

// ---- ternary_dict -> resident 2-bit symbols ----------------------------------------------------------------------------

bool ggml_solos_ternary_transcode(
        const int32_t * row_off, const uint16_t * codewords, int64_t n_words,
        const int8_t * dict_sym, const int32_t * dict_off, int64_t n_codewords,
        int64_t out, int64_t in, uint8_t * dst) {
    const int64_t rb = ggml_solos_code_row_bytes(in, 2);
    for (int64_t r = 0; r < out; ++r) {
        if (row_off[r] < 0 || row_off[r + 1] < row_off[r] || row_off[r + 1] > n_words) {
            return false;
        }
        uint8_t * row = dst + r * rb;
        int64_t j = 0;
        for (int64_t w = row_off[r]; w < row_off[r + 1]; ++w) {
            const int64_t idx = codewords[w];
            if (idx >= n_codewords) {
                return false;
            }
            for (int32_t s = dict_off[idx]; s < dict_off[idx + 1]; ++s) {
                const int v = dict_sym[s];                  // 9-ary: two ternary symbols, v % 3 then v / 3
                if (v < 0 || v > 8) {
                    return false;
                }
                if (j < in) { row[j >> 2] |= (uint8_t) ((v % 3) << ((j & 3) * 2)); }
                ++j;
                if (j < in) { row[j >> 2] |= (uint8_t) ((v / 3) << ((j & 3) * 2)); }
                ++j;
            }
        }
        if (j < in) {
            return false;                                   // the row's codewords do not cover its symbols
        }
    }
    return true;
}

// ---- the fallback counter ----------------------------------------------------------------------------------------------

static int64_t solos_fallback_calls = 0;

void ggml_solos_fallback_add(int64_t n) {
#if defined(__GNUC__) || defined(__clang__)
    __atomic_add_fetch(&solos_fallback_calls, n, __ATOMIC_RELAXED);
#else
    solos_fallback_calls += n;
#endif
}

int64_t ggml_solos_fallback_count(void) {
    return solos_fallback_calls;
}

bool ggml_solos_tile_bytes(const struct ggml_solos_params * p, enum ggml_type native_type,
                           int64_t payload[GGML_SOLOS_MAX_PAYLOAD], int64_t * scales) {
    const int64_t out = p->out, in = p->in;
    for (int i = 0; i < GGML_SOLOS_MAX_PAYLOAD; ++i) {
        payload[i] = 0;
    }
    *scales = 0;
    switch (p->mode) {
        case GGML_SOLOS_NATIVE:
            payload[0] = (int64_t) ggml_row_size(native_type, in) * out;
            return true;
        case GGML_SOLOS_AFFINE:
            payload[0] = out * ggml_solos_code_row_bytes(in, p->p0);
            *scales    = out * 2 * (int64_t) sizeof(float);
            return true;
        case GGML_SOLOS_CODEBOOK:
            payload[0] = out * ggml_solos_code_row_bytes(in, p->p0);
            *scales    = out * (int64_t) sizeof(ggml_fp16_t);
            return true;
        case GGML_SOLOS_AFFINE_GROUPED:
            if (p->p1 <= 0) {
                return false;
            }
            payload[0] = out * ggml_solos_code_row_bytes(in, p->p0);
            *scales    = out * ((in + p->p1 - 1) / p->p1) * 2 * (int64_t) sizeof(ggml_fp16_t);
            return true;
        case GGML_SOLOS_TCQ:
            payload[0] = out * ggml_solos_code_row_bytes(in, 4);
            *scales    = out * (int64_t) sizeof(float);
            return true;
        case GGML_SOLOS_ROWLUT:
            payload[0] = out * ggml_solos_code_row_bytes(in, 2);
            *scales    = out * 2 * (int64_t) sizeof(float);
            return true;
        case GGML_SOLOS_MIXED_ROWS: {
            int bits[3];
            int64_t rows[3], first[3];
            const int n = ggml_solos_mixed_classes_of(out, p->p0, p->p1, p->p2, bits, rows, first);
            if (n == 0 || p->n_payload != 1 + n) {
                return false;
            }
            payload[0] = out * (int64_t) sizeof(uint32_t);
            for (int c = 0; c < n; ++c) {
                payload[1 + c] = rows[c] * ggml_solos_code_row_bytes(in, bits[c]);
            }
            *scales = out * 2 * (int64_t) sizeof(float);
            return true;
        }
        case GGML_SOLOS_SIGN: {
            const int64_t rank = p->p0;
            const int sets = p->p1 ? 2 : 1;
            for (int s = 0; s < sets; ++s) {
                payload[2 * s]     = (rank * in + 7) / 8;     // sign(V)
                payload[2 * s + 1] = (out * rank + 7) / 8;    // sign(U)
            }
            *scales = sets * (out + 2 * rank + in) * (int64_t) sizeof(ggml_fp16_t);
            return true;
        }
        case GGML_SOLOS_TRELLIS:
            payload[0] = (in / 16) * (out / 16) * 16 * (int64_t) p->p0;   // 16 K int16 words per 16 x 16 tile, p0 = 2 K
            *scales    = (in + out) * (int64_t) sizeof(ggml_fp16_t);
            return true;
        case GGML_SOLOS_TRELLIS_TABLE: {
            // one class of an n-gram table (ggml-solos.h): its trellis, the row map, the rank index; suh chunks + svh
            const int64_t chunk = (int64_t) ((uint32_t) p->p1 >> 8) * 128;
            if (p->n_payload != 3 || chunk <= 0 || p->p2 <= 0 || out % 128 != 0 || in % 128 != 0) {
                return false;
            }
            payload[0] = (in / 16) * (out / 16) * 16 * (int64_t) p->p0;
            payload[1] = p->p2;
            payload[2] = 8 * ggml_solos_table_windows(p->p2) * (int64_t) sizeof(uint32_t);
            *scales    = (((out + chunk - 1) / chunk) * in + out) * (int64_t) sizeof(ggml_fp16_t);
            return true;
        }
        case GGML_SOLOS_FTRELLIS: {
            // payload[0] = B's trellis, [1] = A's trellis, [2] = A's scales; scales = B's (ggml-solos.h)
            struct ggml_solos_params b, a;
            if (p->n_payload != 3 || !ggml_solos_ftrellis_factor_params(p, 0, &b) || !ggml_solos_ftrellis_factor_params(p, 1, &a)) {
                return false;
            }
            payload[0] = (b.in / 16) * (b.out / 16) * 16 * (int64_t) b.p0;
            payload[1] = (a.in / 16) * (a.out / 16) * 16 * (int64_t) a.p0;
            payload[2] = (int64_t) (a.in + a.out) * (int64_t) sizeof(ggml_fp16_t);
            *scales    = (int64_t) (b.in + b.out) * (int64_t) sizeof(ggml_fp16_t);
            return true;
        }
        default:
            return false;
    }
}
