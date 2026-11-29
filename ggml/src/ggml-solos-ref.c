// SOLOS reference decoders and the packed forward of the nested codecs (see ggml-solos-ref.h).
//
// Each decoder names the Python function it mirrors (unified_format/codecs/*.py in the SOLOS repository) and computes
// the same float32 operations in the same order, so its result is bit-equal to the codec's `decode_dense`, with two
// stated exceptions:
//   - trellis_qtip: the codec applies its two Hadamard matrices as float64 matrix products (numpy / BLAS, summation
//     order not defined); here they are float64 butterflies. Both round once to float32 at the end, so the results
//     are equal except where the two float64 values straddle a float32 rounding boundary: at most 1 float32 ulp.
//   - a lowrank_binary (NanoQuant) child of a nested tile: decoded by ggml_solos_decode_dense, whose float32 sum over
//     the rank is in index order; the codec's is a BLAS matrix product. Relative difference of the order of 1e-6.
// The children of the nested codecs are decoded and run by the kernels of ggml-solos.c: nothing here re-implements one.

#include "ggml-solos-ref.h"
#include "ggml-impl.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// numpy rounds every float32 product and sum on its own: a fused multiply-add would change the last bit
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#define REF_MAX_DEPTH 3            // a tile, its nested child, and one more: the codecs refuse deeper nesting
#define REF_MAX_DIM   (1 << 30)

// ---- small readers (little-endian, unaligned) ---------------------------------------------------------------------------

static inline uint16_t ref_u16(const uint8_t * p) { uint16_t v; memcpy(&v, p, sizeof(v)); return v; }
static inline uint32_t ref_u32(const uint8_t * p) { uint32_t v; memcpy(&v, p, sizeof(v)); return v; }
static inline uint64_t ref_u64(const uint8_t * p) { uint64_t v; memcpy(&v, p, sizeof(v)); return v; }
static inline int64_t  ref_i64(const uint8_t * p) { int64_t  v; memcpy(&v, p, sizeof(v)); return v; }

static inline float ref_f32(const uint8_t * p, int64_t i) {
    float f;
    memcpy(&f, p + 4 * i, sizeof(f));
    return f;
}

static inline float ref_f16(const uint8_t * p, int64_t i) {
    ggml_fp16_t h;
    memcpy(&h, p + 2 * i, sizeof(h));
    return ggml_fp16_to_fp32(h);
}

// bit i of a stream, least significant bit of each byte first (numpy.packbits(bitorder="little"))
static inline int ref_bit_lsb(const uint8_t * bits, int64_t i) {
    return (bits[i >> 3] >> (i & 7)) & 1;
}

// bit i of a stream, most significant bit first (numpy.packbits default)
static inline int ref_bit_msb(const uint8_t * bits, int64_t i) {
    return (bits[i >> 3] >> (7 - (i & 7))) & 1;
}

// index i of a stream of nb-bit indices, most significant bit first, not byte-aligned (vptq._pack_idx)
static inline uint32_t ref_idx_msb(const uint8_t * buf, int64_t i, int nb) {
    uint32_t v = 0;
    int64_t bit = i * nb;
    for (int b = 0; b < nb; ++b, ++bit) {
        v = (v << 1) | (uint32_t) ref_bit_msb(buf, bit);
    }
    return v;
}

// vptq._bits: max(1, (k - 1).bit_length())
static int ref_index_bits(int64_t k) {
    int n = 0;
    for (int64_t v = k - 1; v > 0; v >>= 1) {
        ++n;
    }
    return n < 1 ? 1 : n;
}

static bool ref_is_pow2(int64_t v) {
    return v > 0 && (v & (v - 1)) == 0;
}

// ---- errors, the descriptor ------------------------------------------------------------------------------------------------

struct ref_ctx {
    const struct ggml_solos_ref_shared * shared;
    int    n_shared;
    char * err;
    size_t err_size;
};

#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 2, 3)))
#endif
static bool ref_fail(struct ref_ctx * c, const char * fmt, ...) {
    if (c->err != NULL && c->err_size > 0) {
        va_list args;
        va_start(args, fmt);
        vsnprintf(c->err, c->err_size, fmt, args);
        va_end(args);
    }
    return false;
}

struct ref_node {
    uint32_t codec, out, in, n_int, n_child, node_bytes;
    const uint8_t * ints;       // n_int int64
    const uint8_t * children;   // the first child
    const uint8_t * end;        // one past this node and its descendants
};

static bool ref_node_read(struct ref_ctx * c, const uint8_t * p, size_t avail, struct ref_node * n) {
    if (avail < GGML_SOLOS_REF_NODE_HEADER) {
        return ref_fail(c, "descriptor: a node is truncated");
    }
    n->codec      = ref_u32(p);
    n->out        = ref_u32(p + 4);
    n->in         = ref_u32(p + 8);
    n->n_int      = ref_u32(p + 12);
    n->n_child    = ref_u32(p + 16);
    n->node_bytes = ref_u32(p + 20);
    const uint64_t own = GGML_SOLOS_REF_NODE_HEADER + 8ull * n->n_int;
    if (own > n->node_bytes || n->node_bytes > avail) {
        return ref_fail(c, "descriptor: the node of %s does not fit its bytes", ggml_solos_ref_codec_name((int) n->codec));
    }
    if (n->out == 0 || n->in == 0 || n->out > REF_MAX_DIM || n->in > REF_MAX_DIM) {
        return ref_fail(c, "descriptor: the node of %s has the shape %u x %u", ggml_solos_ref_codec_name((int) n->codec), n->out, n->in);
    }
    n->ints     = p + GGML_SOLOS_REF_NODE_HEADER;
    n->children = p + own;
    n->end      = p + n->node_bytes;
    return true;
}

static inline int64_t ref_int(const struct ref_node * n, uint32_t i) {
    return ref_i64(n->ints + 8 * (size_t) i);
}

// the node has exactly `n_int` parameters (at least, with `at_least`) and `n_child` children
static bool ref_shape(struct ref_ctx * c, const struct ref_node * n, uint32_t n_int, bool at_least, uint32_t n_child) {
    if ((at_least ? n->n_int < n_int : n->n_int != n_int) || n->n_child != n_child) {
        return ref_fail(c, "descriptor: %s has %u parameters and %u children (expected %s%u and %u)",
            ggml_solos_ref_codec_name((int) n->codec), n->n_int, n->n_child, at_least ? "at least " : "", n_int, n_child);
    }
    if (n_child == 0 && n->children != n->end) {
        return ref_fail(c, "descriptor: %s has bytes after its parameters", ggml_solos_ref_codec_name((int) n->codec));
    }
    return true;
}

// child `*cursor` of `n` (start with n->children); advances the cursor
static bool ref_next_child(struct ref_ctx * c, const struct ref_node * n, const uint8_t ** cursor, struct ref_node * child) {
    if (!ref_node_read(c, *cursor, (size_t) (n->end - *cursor), child)) {
        return false;
    }
    *cursor = child->end;
    return true;
}

static bool ref_root(struct ref_ctx * c, const uint8_t * desc, size_t size, struct ref_node * root) {
    const size_t total = ggml_solos_ref_desc_size(desc, size);
    if (total == 0) {
        return ref_fail(c, "not a SOLOS reference descriptor (magic SLRD, version %d)", GGML_SOLOS_REF_DESC_VERSION);
    }
    if (!ref_node_read(c, desc + GGML_SOLOS_REF_DESC_HEADER, total - GGML_SOLOS_REF_DESC_HEADER, root)) {
        return false;
    }
    if (root->end != desc + total) {
        return ref_fail(c, "descriptor: the root node does not end where the descriptor ends");
    }
    return true;
}

const char * ggml_solos_ref_codec_name(int codec) {
    switch (codec) {
        case GGML_SOLOS_REF_RESIDUAL_BINARY: return "residual_binary";
        case GGML_SOLOS_REF_TRELLIS_QTIP:    return "trellis_qtip";
        case GGML_SOLOS_REF_VPTQ1:           return "vptq@1";
        case GGML_SOLOS_REF_VPTQ2:           return "vptq@2";
        case GGML_SOLOS_REF_BINARY_CLUSTER:  return "binary_cluster";
        case GGML_SOLOS_REF_ORTHOGONAL:      return "orthogonal_affine";
        case GGML_SOLOS_REF_SPARSE_RESIDUAL: return "sparse_residual";
        case GGML_SOLOS_REF_REGION_MIXED:    return "region_mixed";
        default:                             return ggml_solos_mode_name(codec);
    }
}

size_t ggml_solos_ref_desc_size(const uint8_t * desc, size_t size) {
    if (desc == NULL || size < GGML_SOLOS_REF_DESC_HEADER + GGML_SOLOS_REF_NODE_HEADER || memcmp(desc, "SLRD", 4) != 0) {
        return 0;
    }
    const uint32_t total = ref_u32(desc + 8);
    if (ref_u32(desc + 4) != GGML_SOLOS_REF_DESC_VERSION || total > size
            || total < GGML_SOLOS_REF_DESC_HEADER + GGML_SOLOS_REF_NODE_HEADER) {
        return 0;
    }
    return total;
}

bool ggml_solos_ref_desc_root(const uint8_t * desc, size_t size, int * codec, int64_t * out, int64_t * in) {
    struct ref_ctx c = { NULL, 0, NULL, 0 };
    struct ref_node root;
    if (!ref_root(&c, desc, size, &root)) {
        return false;
    }
    *codec = (int) root.codec;
    *out   = root.out;
    *in    = root.in;
    return true;
}

size_t ggml_solos_ref_desc_from_params(int codec, int64_t out, int64_t in, int32_t p1, int32_t p2, uint8_t * dst, size_t cap) {
    int64_t ints[2] = { p1, p2 };
    uint32_t n_int;
    switch (codec) {
        case GGML_SOLOS_REF_RESIDUAL_BINARY: n_int = 0; break;
        case GGML_SOLOS_REF_TRELLIS_QTIP:    n_int = 1; break;
        case GGML_SOLOS_REF_BINARY_CLUSTER:  n_int = 2; break;
        default:                             return 0;
    }
    const uint32_t node  = GGML_SOLOS_REF_NODE_HEADER + 8 * n_int;
    const uint32_t total = GGML_SOLOS_REF_DESC_HEADER + node;
    if (cap < total || out <= 0 || in <= 0 || out > REF_MAX_DIM || in > REF_MAX_DIM) {
        return 0;
    }
    const uint32_t head[10] = { 0, GGML_SOLOS_REF_DESC_VERSION, total, 1, (uint32_t) codec, (uint32_t) out, (uint32_t) in, n_int, 0, node };
    memcpy(dst, head, sizeof(head));
    memcpy(dst, "SLRD", 4);
    memcpy(dst + sizeof(head), ints, 8 * (size_t) n_int);
    return total;
}

int ggml_solos_ref_shared_ids(const uint8_t * desc, size_t size, int64_t * ids, int cap) {
    const size_t total = ggml_solos_ref_desc_size(desc, size);
    if (total == 0) {
        return -1;
    }
    struct ref_ctx c = { NULL, 0, NULL, 0 };
    int count = 0;
    // the nodes are stored in pre-order, each followed by its children: a linear walk visits every one
    const uint8_t * p = desc + GGML_SOLOS_REF_DESC_HEADER;
    while (p < desc + total) {
        struct ref_node n;
        if (!ref_node_read(&c, p, (size_t) (desc + total - p), &n)) {
            return -1;
        }
        if (n.codec == GGML_SOLOS_TERNARY && n.n_int >= 1) {
            const int64_t id = ref_int(&n, 0);
            bool seen = false;
            for (int i = 0; i < count && i < cap; ++i) {
                seen = seen || ids[i] == id;
            }
            if (!seen) {
                if (count < cap) {
                    ids[count] = id;
                }
                ++count;
            }
        }
        p = n.children;
    }
    return count;
}

// ---- a child the kernels of ggml-solos.c decode and run --------------------------------------------------------------------

struct ref_leaf {
    struct ggml_solos_tile tile;
    void * owned[2];           // buffers the tile points into
    int8_t nl4[16];
    float  tcq[16];
};

static void ref_leaf_close(struct ref_leaf * l) {
    free(l->owned[0]);
    free(l->owned[1]);
    l->owned[0] = NULL;
    l->owned[1] = NULL;
}

static const struct ggml_solos_ref_shared * ref_dictionary(const struct ref_ctx * c, int64_t id) {
    for (int i = 0; i < c->n_shared; ++i) {
        if (c->shared[i].id == id) {
            return &c->shared[i];
        }
    }
    return NULL;
}

// The operands of a ggml_solos_mode node, in the order the kernels of ggml-solos.c take them (the Python view of the
// same split is solos/export/gguf_solos_layout.py, `slices_of`). `l` must stay where it is until ref_leaf_close.
static bool ref_leaf_open(
        struct ref_ctx * c, const struct ref_node * n,
        const uint8_t * payload, size_t psz, const uint8_t * scales, size_t ssz,
        struct ref_leaf * l) {
    memset(l, 0, sizeof(*l));
    const char * name = ggml_solos_mode_name((int) n->codec);
    const int64_t out = n->out, in = n->in;
    struct ggml_solos_tile * t = &l->tile;
    t->mode = (int32_t) n->codec;
    t->out  = (int32_t) out;
    t->in   = (int32_t) in;

    // the kernels read 16- and 32-bit words through typed pointers: a child at an odd offset of its parent is copied
    if (((uintptr_t) payload & 7u) != 0 && psz > 0) {
        l->owned[0] = malloc(psz);
        if (l->owned[0] == NULL) {
            return ref_fail(c, "%s: out of memory", name);
        }
        memcpy(l->owned[0], payload, psz);
        payload = (const uint8_t *) l->owned[0];
    }
    t->payload[0] = payload;
    t->scales     = scales;

    bool sized = true;       // the stored bytes are exactly what the shape and the parameters imply
    switch (n->codec) {
        case GGML_SOLOS_NATIVE: {
            if (!ref_shape(c, n, 1, false, 0)) { return false; }
            const int64_t type = ref_int(n, 0);
            if (type < 0 || type >= GGML_TYPE_COUNT || ggml_solos_is_type((enum ggml_type) type)) {
                return ref_fail(c, "native: %lld is not a mainline ggml type", (long long) type);
            }
            const struct ggml_type_traits * traits = ggml_get_type_traits((enum ggml_type) type);
            if (traits->blck_size <= 0 || traits->type_size == 0 || (type != GGML_TYPE_F32 && traits->to_float == NULL)) {
                return ref_fail(c, "native: the ggml type %lld has no decoder", (long long) type);
            }
            if (in % traits->blck_size != 0) {
                return ref_fail(c, "native: %lld columns are not whole blocks of %s", (long long) in, traits->type_name);
            }
            t->native_type = (enum ggml_type) type;
            sized = psz == (size_t) out * ggml_row_size((enum ggml_type) type, in) && ssz == 0;
        } break;
        case GGML_SOLOS_AFFINE: {
            if (!ref_shape(c, n, 1, false, 0)) { return false; }
            const int64_t bits = ref_int(n, 0);
            if (bits < 2 || bits > 8) {
                return ref_fail(c, "int_affine: %lld bits", (long long) bits);
            }
            t->p0 = (int32_t) bits;
            sized = psz == (size_t) (out * ggml_solos_code_row_bytes(in, (int) bits)) && ssz == (size_t) out * 8;
        } break;
        case GGML_SOLOS_CODEBOOK: {
            if (!ref_shape(c, n, 17, false, 0)) { return false; }
            if (ref_int(n, 0) != 4) {
                return ref_fail(c, "nl4: %lld bits", (long long) ref_int(n, 0));
            }
            for (uint32_t i = 0; i < 16; ++i) {
                l->nl4[i] = (int8_t) ref_int(n, 1 + i);
            }
            t->p0    = 4;
            t->extra = (const uint8_t *) l->nl4;
            sized = psz == (size_t) (out * ggml_solos_code_row_bytes(in, 4)) && ssz == (size_t) out * 2;
        } break;
        case GGML_SOLOS_TERNARY: {
            // stored entropy-coded: transcoded to 2-bit symbols first, as the loader does (ternary_dict.reconstruct)
            if (!ref_shape(c, n, 1, false, 0)) { return false; }
            const struct ggml_solos_ref_shared * dict = ref_dictionary(c, ref_int(n, 0));
            if (dict == NULL) {
                return ref_fail(c, "ternary_dict: the dictionary %lld was not given", (long long) ref_int(n, 0));
            }
            const size_t header = ((size_t) out + 1) * 4;
            if (psz < header || (psz - header) % 2 != 0 || ssz != (size_t) out * 8) {
                return ref_fail(c, "ternary_dict: %llu / %llu bytes do not frame a %lld x %lld tile", (unsigned long long) psz, (unsigned long long) ssz, (long long) out, (long long) in);
            }
            const size_t resident = (size_t) (out * ggml_solos_code_row_bytes(in, 2));
            l->owned[1] = calloc(resident, 1);
            if (l->owned[1] == NULL) {
                return ref_fail(c, "ternary_dict: out of memory");
            }
            if (!ggml_solos_ternary_transcode((const int32_t *) (const void *) payload, (const uint16_t *) (const void *) (payload + header),
                    (int64_t) ((psz - header) / 2), dict->sym, dict->off, dict->n_codewords, out, in, (uint8_t *) l->owned[1])) {
                return ref_fail(c, "ternary_dict: the codewords do not decode");
            }
            t->mode       = GGML_SOLOS_ROWLUT;
            t->payload[0] = (const uint8_t *) l->owned[1];
        } break;
        case GGML_SOLOS_SIGN: {
            // stored order: sign(U), sign(V), then the residual's U and V; the kernels take V, U, residual V, residual U
            if (!ref_shape(c, n, 2, false, 0)) { return false; }
            const int64_t rank = ref_int(n, 0), residual = ref_int(n, 1);
            if (rank <= 0 || rank > REF_MAX_DIM || (residual != 0 && residual != 1)) {
                return ref_fail(c, "lowrank_binary: rank %lld, residual %lld", (long long) rank, (long long) residual);
            }
            const size_t bu = (size_t) ((out * rank + 7) / 8), bv = (size_t) ((rank * in + 7) / 8);
            const size_t sets = residual ? 2 : 1;
            t->p0 = (int32_t) rank;
            t->p1 = (int32_t) residual;
            t->payload[1] = payload;
            t->payload[0] = payload + bu;
            if (residual) {
                t->payload[3] = payload + bu + bv;
                t->payload[2] = payload + bu + bv + bu;
            }
            sized = psz == (bu + bv) * sets && ssz == 2 * (size_t) (out + 2 * rank + in) * sets;
        } break;
        case GGML_SOLOS_TRELLIS: {
            if (!ref_shape(c, n, 2, false, 0)) { return false; }
            const int64_t k2 = ref_int(n, 0), codebook = ref_int(n, 1);
            if (k2 < 2 || k2 > 16 || codebook < 0 || codebook > 2 || out % 128 != 0 || in % 128 != 0) {
                return ref_fail(c, "exl3: 2 K = %lld, codebook %lld, %lld x %lld", (long long) k2, (long long) codebook, (long long) out, (long long) in);
            }
            t->p0 = (int32_t) k2;
            t->p1 = (int32_t) codebook;
            sized = psz == (size_t) ((in / 16) * (out / 16) * 16 * k2) && ssz == 2 * (size_t) (in + out);
        } break;
        case GGML_SOLOS_AFFINE_GROUPED: {
            if (!ref_shape(c, n, 2, false, 0)) { return false; }
            const int64_t bits = ref_int(n, 0), g = ref_int(n, 1);
            if (bits < 2 || bits > 8 || g <= 0 || g > REF_MAX_DIM) {
                return ref_fail(c, "int_affine_grouped: %lld bits, groups of %lld", (long long) bits, (long long) g);
            }
            t->p0 = (int32_t) bits;
            t->p1 = (int32_t) g;
            sized = psz == (size_t) (out * ggml_solos_code_row_bytes(in, (int) bits)) && ssz == (size_t) (out * ((in + g - 1) / g) * 4);
        } break;
        case GGML_SOLOS_TCQ: {
            if (!ref_shape(c, n, 17, false, 0)) { return false; }
            for (uint32_t i = 0; i < 16; ++i) {
                const uint32_t pattern = (uint32_t) ref_int(n, 1 + i);
                memcpy(&l->tcq[i], &pattern, sizeof(pattern));
            }
            t->extra = (const uint8_t *) l->tcq;
            sized = psz == (size_t) (out * ggml_solos_code_row_bytes(in, 4)) && ssz == (size_t) out * 4;
        } break;
        default:
            return ref_fail(c, "the codec %u is not one this build decodes", n->codec);
    }
    if (!sized) {
        return ref_fail(c, "%s: %llu payload and %llu scales bytes do not frame a %lld x %lld tile", name, (unsigned long long) psz, (unsigned long long) ssz, (long long) out, (long long) in);
    }
    return true;
}

// ---- transforms ------------------------------------------------------------------------------------------------------------

// in-place Walsh-Hadamard transform of n = 2^k values (Sylvester order), not normalized: the butterfly order of
// orthogonal_affine.transform
static void ref_fwht_f32(float * v, int64_t n) {
    for (int64_t len = 1; len < n; len <<= 1) {
        for (int64_t i = 0; i < n; i += len << 1) {
            for (int64_t j = i; j < i + len; ++j) {
                const float a = v[j];
                const float b = v[j + len];
                v[j]       = a + b;
                v[j + len] = a - b;
            }
        }
    }
}

static void ref_fwht128_f64(double * v, int64_t stride) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += len << 1) {
            for (int j = i; j < i + len; ++j) {
                const double a = v[j * stride];
                const double b = v[(j + len) * stride];
                v[j * stride]         = a + b;
                v[(j + len) * stride] = a - b;
            }
        }
    }
}

// ---- residual_binary -------------------------------------------------------------------------------------------------------
// residual_binary._reconstruct: Q[r, c] = a1[r] * s1[r, c] (+ a2[r] * s2[r, c] on a flagged row), s = +1 for a set bit.
// payload = flag bits (ceil(out / 8) bytes), s1 rows, s2 rows of the flagged rows only; every row padded to a byte,
// least significant bit first. scales = float32 (out, 2) = (a1, a2).

static bool ref_decode_residual_binary(
        struct ref_ctx * c, const struct ref_node * n,
        const uint8_t * payload, size_t psz, const uint8_t * scales, size_t ssz, float * w) {
    if (!ref_shape(c, n, 0, false, 0)) { return false; }
    const int64_t out = n->out, in = n->in;
    const size_t flag_bytes = (size_t) ((out + 7) / 8), row_bytes = (size_t) ((in + 7) / 8);
    if (ssz != (size_t) out * 8 || psz < flag_bytes + (size_t) out * row_bytes) {
        return ref_fail(c, "residual_binary: %llu / %llu bytes do not frame a %lld x %lld tile", (unsigned long long) psz, (unsigned long long) ssz, (long long) out, (long long) in);
    }
    size_t n_flag = 0;
    for (int64_t r = 0; r < out; ++r) {
        n_flag += (size_t) ref_bit_lsb(payload, r);
    }
    if (psz != flag_bytes + ((size_t) out + n_flag) * row_bytes) {
        return ref_fail(c, "residual_binary: the payload has %llu bytes; its %llu flagged rows need %llu", (unsigned long long) psz,
            (unsigned long long) n_flag, (unsigned long long) (flag_bytes + ((size_t) out + n_flag) * row_bytes));
    }
    const uint8_t * s1 = payload + flag_bytes;
    const uint8_t * s2 = s1 + (size_t) out * row_bytes;
    for (int64_t r = 0; r < out; ++r) {
        const float a1 = ref_f32(scales, 2 * r), a2 = ref_f32(scales, 2 * r + 1);
        const uint8_t * row1 = s1 + (size_t) r * row_bytes;
        float * dst = w + r * in;
        for (int64_t j = 0; j < in; ++j) {
            dst[j] = a1 * (ref_bit_lsb(row1, j) ? 1.0f : -1.0f);
        }
        if (ref_bit_lsb(payload, r)) {
            for (int64_t j = 0; j < in; ++j) {
                dst[j] = dst[j] + a2 * (ref_bit_lsb(s2, j) ? 1.0f : -1.0f);
            }
            s2 += row_bytes;
        }
    }
    return true;
}

// ---- trellis_qtip ----------------------------------------------------------------------------------------------------------
// trellis_qtip.decode: W = D_v Had (row_scale * g * V) Had D_u. Each 16 x 16 tile is one circular bit stream (256 * rate
// bits, least significant bit first); weight t's 16-bit state is the window that ends at bit sum_{u <= t} k_u, and its
// value is (bytesum((state * 0x83DCD12D) mod 2^32) - 510) / 147.7 in float32.
// payload = the tiles' streams (tiles in row-major order), the input sign bits, the output sign bits (a set bit is -1).
// scales = g (float32), then row_scale (float16, out values).

static inline float ref_qtip_value(uint32_t state) {
    const uint32_t x = state * 0x83DCD12Du;
    const int32_t sum = (int32_t) ((x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24));
    return (float) (sum - 510) / 147.7f;
}

static bool ref_decode_trellis_qtip(
        struct ref_ctx * c, const struct ref_node * n,
        const uint8_t * payload, size_t psz, const uint8_t * scales, size_t ssz, float * w) {
    if (!ref_shape(c, n, 1, false, 0)) { return false; }
    const int64_t out = n->out, in = n->in, rate2 = ref_int(n, 0);
    if (rate2 < 3 || rate2 > 5 || out % 128 != 0 || in % 128 != 0) {
        return ref_fail(c, "trellis_qtip: rate %lld / 2 on %lld x %lld (rates 1.5, 2, 2.5; both sides multiples of 128)",
            (long long) rate2, (long long) out, (long long) in);
    }
    const int64_t tile_bits = 128 * rate2, tile_bytes = tile_bits / 8;
    const int64_t tiles_r = out / 16, tiles_c = in / 16;
    if (psz != (size_t) (tiles_r * tiles_c * tile_bytes + in / 8 + out / 8) || ssz != (size_t) (4 + 2 * out)) {
        return ref_fail(c, "trellis_qtip: %llu / %llu bytes do not frame a %lld x %lld tile", (unsigned long long) psz, (unsigned long long) ssz, (long long) out, (long long) in);
    }
    double * m = (double *) malloc((size_t) out * (size_t) in * sizeof(double));
    if (m == NULL) {
        return ref_fail(c, "trellis_qtip: out of memory");
    }
    const int base = (int) (rate2 / 2);
    const bool half = (rate2 & 1) != 0;
    const float g = ref_f32(scales, 0);
    const uint8_t * row_scale = scales + 4;
    for (int64_t a = 0; a < tiles_r; ++a) {
        for (int64_t b = 0; b < tiles_c; ++b) {
            const uint8_t * stream = payload + (a * tiles_c + b) * tile_bytes;
            int64_t end = 0;
            for (int t = 0; t < 256; ++t) {
                end += base + (half ? (t & 1) : 0);
                int64_t bit = (end - 16) % tile_bits;
                if (bit < 0) {
                    bit += tile_bits;
                }
                uint32_t state = 0;
                for (int j = 0; j < 16; ++j) {
                    state |= (uint32_t) ref_bit_lsb(stream, bit) << j;
                    bit = bit + 1 == tile_bits ? 0 : bit + 1;
                }
                const int64_t r = a * 16 + (t >> 4), col = b * 16 + (t & 15);
                const float incoherent = (ref_f16(row_scale, r) * g) * ref_qtip_value(state);     // float32, as the codec
                m[r * in + col] = (double) incoherent;
            }
        }
    }
    for (int64_t col = 0; col < in; ++col) {                    // Had on the output side: along the rows
        for (int64_t r = 0; r < out; r += 128) {
            ref_fwht128_f64(m + r * in + col, in);
        }
    }
    for (int64_t r = 0; r < out; ++r) {                         // Had on the input side: along the columns
        for (int64_t col = 0; col < in; col += 128) {
            ref_fwht128_f64(m + r * in + col, 1);
        }
    }
    const uint8_t * su = payload + tiles_r * tiles_c * tile_bytes;
    const uint8_t * sv = su + in / 8;
    for (int64_t r = 0; r < out; ++r) {
        const double v_sign = ref_bit_lsb(sv, r) ? -1.0 : 1.0;
        for (int64_t col = 0; col < in; ++col) {
            const double u_sign = ref_bit_lsb(su, col) ? -1.0 : 1.0;
            w[r * in + col] = (float) (v_sign * (m[r * in + col] * (1.0 / 128.0)) * u_sign);
        }
    }
    free(m);
    return true;
}

// ---- vptq@1 ----------------------------------------------------------------------------------------------------------------
// VptqCodec.reconstruct: W[r, g * v + e] = (C_main[main][e] + C_res[res][e]) * scale[r], vectors of length v along a row.
// payload = the main indices then the residual indices, each a stream of fixed-width fields, most significant bit first.
// scales (float16) = scale(out), C_main (K, v), C_res (Kr, v).

static bool ref_decode_vptq1(
        struct ref_ctx * c, const struct ref_node * n,
        const uint8_t * payload, size_t psz, const uint8_t * scales, size_t ssz, float * w) {
    if (!ref_shape(c, n, 3, false, 0)) { return false; }
    const int64_t out = n->out, in = n->in, v = ref_int(n, 0), K = ref_int(n, 1), Kr = ref_int(n, 2);
    if (v <= 0 || K <= 0 || Kr <= 0 || K > (1 << 24) || Kr > (1 << 24) || in % v != 0) {
        return ref_fail(c, "vptq@1: v %lld, K %lld, Kr %lld on %lld columns", (long long) v, (long long) K, (long long) Kr, (long long) in);
    }
    const int64_t groups = in / v, n_vec = out * groups;
    const int nb = ref_index_bits(K), nbr = ref_index_bits(Kr);
    const size_t main_bytes = (size_t) ((n_vec * nb + 7) / 8), res_bytes = (size_t) ((n_vec * nbr + 7) / 8);
    if (psz != main_bytes + res_bytes || ssz != 2 * (size_t) (out + K * v + Kr * v)) {
        return ref_fail(c, "vptq@1: %llu / %llu bytes do not frame a %lld x %lld tile", (unsigned long long) psz, (unsigned long long) ssz, (long long) out, (long long) in);
    }
    const uint8_t * res = payload + main_bytes;
    for (int64_t r = 0; r < out; ++r) {
        const float scale = ref_f16(scales, r);
        for (int64_t g = 0; g < groups; ++g) {
            const int64_t i = r * groups + g;
            const int64_t im = ref_idx_msb(payload, i, nb), ir = ref_idx_msb(res, i, nbr);
            if (im >= K || ir >= Kr) {
                return ref_fail(c, "vptq@1: an index is outside its codebook");
            }
            for (int64_t e = 0; e < v; ++e) {
                w[r * in + g * v + e] = (ref_f16(scales, out + im * v + e) + ref_f16(scales, out + K * v + ir * v + e)) * scale;
            }
        }
    }
    return true;
}

// ---- vptq@2 ----------------------------------------------------------------------------------------------------------------
// VptqOfficialCodec.reconstruct: vectors of length v run DOWN one input channel. Channel i of the permuted order holds
// column perm[i]; its codebook group is the one whose [edges[g], edges[g + 1]) contains i.
// W[a * v + e, perm[i]] = (C_main[g][main][e] (+ C_res[g][res][e])) * scale[perm[i]] + bias[perm[i]].
// payload = perm (uint32, in values), the main indices (in x ceil(out / v)), the residual indices when Kr > 0.
// scales (float16) = scale(in), bias(in), C_main (groups, K, v), C_res (groups, Kr, v) when Kr > 0.

static bool ref_decode_vptq2(
        struct ref_ctx * c, const struct ref_node * n,
        const uint8_t * payload, size_t psz, const uint8_t * scales, size_t ssz, float * w) {
    if (!ref_shape(c, n, 4, true, 0)) { return false; }
    const int64_t out = n->out, in = n->in;
    const int64_t v = ref_int(n, 0), K = ref_int(n, 1), Kr = ref_int(n, 2), groups = ref_int(n, 3);
    if (v <= 0 || K <= 0 || Kr < 0 || K > (1 << 24) || Kr > (1 << 24) || groups <= 0 || groups > in
            || n->n_int != (uint64_t) (4 + groups + 1)) {
        return ref_fail(c, "vptq@2: v %lld, K %lld, Kr %lld, %lld groups, %u parameters", (long long) v, (long long) K,
            (long long) Kr, (long long) groups, n->n_int);
    }
    const int64_t nv = (out + v - 1) / v, n_idx = in * nv;
    const int nb = ref_index_bits(K), nbr = Kr > 0 ? ref_index_bits(Kr) : 0;
    const size_t perm_bytes = 4 * (size_t) in;
    const size_t main_bytes = (size_t) ((n_idx * nb + 7) / 8), res_bytes = Kr > 0 ? (size_t) ((n_idx * nbr + 7) / 8) : 0;
    if (psz != perm_bytes + main_bytes + res_bytes || ssz != 2 * (size_t) (2 * in + groups * (K + Kr) * v)) {
        return ref_fail(c, "vptq@2: %llu / %llu bytes do not frame a %lld x %lld tile", (unsigned long long) psz, (unsigned long long) ssz, (long long) out, (long long) in);
    }
    uint8_t * seen = (uint8_t *) calloc((size_t) in, 1);
    if (seen == NULL) {
        return ref_fail(c, "vptq@2: out of memory");
    }
    const uint8_t * main_idx = payload + perm_bytes;
    const uint8_t * res_idx  = main_idx + main_bytes;
    const int64_t cmain = 2 * in, cres = cmain + groups * K * v;
    bool ok = true;
    for (int64_t i = 0; i < in && ok; ++i) {
        int64_t g = -1;
        for (int64_t j = 0; j < groups && g < 0; ++j) {
            if (ref_int(n, (uint32_t) (4 + j)) <= i && i < ref_int(n, (uint32_t) (5 + j))) {
                g = j;
            }
        }
        const int64_t col = ref_u32(payload + 4 * i);
        if (g < 0 || col >= in || seen[col]) {
            ok = ref_fail(c, "vptq@2: channel %lld has no codebook group, or perm is not a permutation", (long long) i);
            break;
        }
        seen[col] = 1;
        const float scale = ref_f16(scales, col), bias = ref_f16(scales, in + col);
        for (int64_t a = 0; a < nv && ok; ++a) {
            const int64_t im = ref_idx_msb(main_idx, i * nv + a, nb);
            const int64_t ir = Kr > 0 ? ref_idx_msb(res_idx, i * nv + a, nbr) : 0;
            if (im >= K || (Kr > 0 && ir >= Kr)) {
                ok = ref_fail(c, "vptq@2: an index is outside its codebook");
                break;
            }
            for (int64_t e = 0; e < v && a * v + e < out; ++e) {
                float q = ref_f16(scales, cmain + (g * K + im) * v + e);
                if (Kr > 0) {
                    q = q + ref_f16(scales, cres + (g * Kr + ir) * v + e);
                }
                w[(a * v + e) * in + col] = q * scale + bias;
            }
        }
    }
    free(seen);
    return ok;
}

// ---- binary_cluster --------------------------------------------------------------------------------------------------------
// BinaryClusterCodec.reconstruct: W[r, g * v + e] = C[idx][e] * alpha[r] + mu[r], C a +-1 codebook.
// payload = the indices (fixed-width fields, most significant bit first), then the codebook's K * v sign bits
// (most significant bit first, a set bit is +1). scales (float16) = alpha(out), mu(out).

static bool ref_decode_binary_cluster(
        struct ref_ctx * c, const struct ref_node * n,
        const uint8_t * payload, size_t psz, const uint8_t * scales, size_t ssz, float * w) {
    if (!ref_shape(c, n, 2, false, 0)) { return false; }
    const int64_t out = n->out, in = n->in, v = ref_int(n, 0), K = ref_int(n, 1);
    if (v <= 0 || K <= 0 || K > (1 << 24) || in % v != 0) {
        return ref_fail(c, "binary_cluster: v %lld, K %lld on %lld columns", (long long) v, (long long) K, (long long) in);
    }
    const int64_t groups = in / v, n_vec = out * groups;
    const int nb = ref_index_bits(K);
    const size_t idx_bytes = (size_t) ((n_vec * nb + 7) / 8), book_bytes = (size_t) ((K * v + 7) / 8);
    if (psz != idx_bytes + book_bytes || ssz != 4 * (size_t) out) {
        return ref_fail(c, "binary_cluster: %llu / %llu bytes do not frame a %lld x %lld tile", (unsigned long long) psz, (unsigned long long) ssz, (long long) out, (long long) in);
    }
    const uint8_t * book = payload + idx_bytes;
    for (int64_t r = 0; r < out; ++r) {
        const float alpha = ref_f16(scales, r), mu = ref_f16(scales, out + r);
        for (int64_t g = 0; g < groups; ++g) {
            const int64_t idx = ref_idx_msb(payload, r * groups + g, nb);
            if (idx >= K) {
                return ref_fail(c, "binary_cluster: an index is outside the codebook");
            }
            for (int64_t e = 0; e < v; ++e) {
                w[r * in + g * v + e] = (ref_bit_msb(book, idx * v + e) ? 1.0f : -1.0f) * alpha + mu;
            }
        }
    }
    return true;
}

// ---- the nested codecs: framing ----------------------------------------------------------------------------------------------

static bool ref_decode_node(
        struct ref_ctx * c, const struct ref_node * n,
        const uint8_t * payload, size_t psz, const uint8_t * scales, size_t ssz, float * w, int depth);

// sparse_residual: payload = four uint64 lengths (base payload, base scales, indices, values), then those four blobs.
// Indices: flat32 = uint32 row * in + col; rowdelta16 = a uint32 count per row, then uint16 columns in row order.
// Values: float16, added to the base's reconstruction in stored order (sparse_residual.reconstruct, numpy.add.at).
struct ref_sparse {
    const uint8_t * base_payload;
    size_t          base_psz;
    const uint8_t * base_scales;
    size_t          base_ssz;
    const uint8_t * values;
    int64_t         nnz;
    uint32_t      * rows;      // owned
    uint32_t      * cols;      // owned
};

static void ref_sparse_close(struct ref_sparse * s) {
    free(s->rows);
    free(s->cols);
    s->rows = NULL;
    s->cols = NULL;
}

static bool ref_sparse_open(struct ref_ctx * c, const struct ref_node * n, const uint8_t * payload, size_t psz, struct ref_sparse * s) {
    memset(s, 0, sizeof(*s));
    if (!ref_shape(c, n, 2, false, 1)) { return false; }
    const int64_t out = n->out, in = n->in, nnz = ref_int(n, 0), coding = ref_int(n, 1);
    if (psz < 32 || nnz < 0 || (coding != 0 && coding != 1)) {
        return ref_fail(c, "sparse_residual: %llu payload bytes, nnz %lld, index coding %lld", (unsigned long long) psz, (long long) nnz, (long long) coding);
    }
    const uint64_t n_bp = ref_u64(payload), n_bs = ref_u64(payload + 8), n_idx = ref_u64(payload + 16), n_val = ref_u64(payload + 24);
    const uint64_t body = psz - 32;
    if (n_bp > body || n_bs > body - n_bp || n_idx > body - n_bp - n_bs || n_val != body - n_bp - n_bs - n_idx) {
        return ref_fail(c, "sparse_residual: the four lengths of the header do not add up to the payload");
    }
    const uint64_t idx_need = coding == 0 ? 4 * (uint64_t) nnz : 4 * (uint64_t) out + 2 * (uint64_t) nnz;
    if ((uint64_t) nnz > (uint64_t) out * (uint64_t) in || n_idx < idx_need || n_val < 2 * (uint64_t) nnz) {
        return ref_fail(c, "sparse_residual: %lld corrections do not fit %llu index and %llu value bytes", (long long) nnz,
            (unsigned long long) n_idx, (unsigned long long) n_val);
    }
    s->base_payload = payload + 32;
    s->base_psz     = (size_t) n_bp;
    s->base_scales  = s->base_payload + n_bp;
    s->base_ssz     = (size_t) n_bs;
    const uint8_t * idx = s->base_scales + n_bs;
    s->values = idx + n_idx;
    s->nnz    = nnz;
    s->rows   = (uint32_t *) malloc(((size_t) nnz + 1) * sizeof(uint32_t));
    s->cols   = (uint32_t *) malloc(((size_t) nnz + 1) * sizeof(uint32_t));
    if (s->rows == NULL || s->cols == NULL) {
        ref_sparse_close(s);
        return ref_fail(c, "sparse_residual: out of memory");
    }
    bool ok = true;
    if (coding == 0) {
        for (int64_t i = 0; i < nnz; ++i) {
            const uint32_t flat = ref_u32(idx + 4 * i);
            s->rows[i] = (uint32_t) (flat / in);
            s->cols[i] = (uint32_t) (flat % in);
            ok = ok && s->rows[i] < (uint32_t) out;
        }
    } else {
        const uint8_t * cols = idx + 4 * (size_t) out;
        int64_t i = 0;
        for (int64_t r = 0; r < out && ok; ++r) {
            const int64_t count = ref_u32(idx + 4 * r);
            ok = count <= nnz - i;
            for (int64_t k = 0; ok && k < count; ++k, ++i) {
                s->rows[i] = (uint32_t) r;
                s->cols[i] = ref_u16(cols + 2 * i);
                ok = s->cols[i] < (uint32_t) in;
            }
        }
        ok = ok && i == nnz;
    }
    if (!ok) {
        ref_sparse_close(s);
        return ref_fail(c, "sparse_residual: an index is outside the tile, or the row counts do not sum to nnz");
    }
    return true;
}

// region_mixed: the region table is in the node's parameters (8 per region, after n_regions); the children follow
struct ref_region {
    int64_t row_start, row_stop, col_start, col_stop;
    const uint8_t * payload;
    size_t          psz;
    const uint8_t * scales;
    size_t          ssz;
};

static bool ref_region_at(
        struct ref_ctx * c, const struct ref_node * n, uint32_t index, const struct ref_node * child,
        const uint8_t * payload, size_t psz, const uint8_t * scales, size_t ssz, struct ref_region * r) {
    const uint32_t at = 1 + 8 * index;
    r->row_start = ref_int(n, at);
    r->row_stop  = ref_int(n, at + 1);
    r->col_start = ref_int(n, at + 2);
    r->col_stop  = ref_int(n, at + 3);
    const int64_t p_off = ref_int(n, at + 4), p_len = ref_int(n, at + 5), s_off = ref_int(n, at + 6), s_len = ref_int(n, at + 7);
    if (r->row_start < 0 || r->row_stop <= r->row_start || r->row_stop > n->out
            || r->col_start < 0 || r->col_stop <= r->col_start || r->col_stop > n->in
            || child->out != (uint64_t) (r->row_stop - r->row_start) || child->in != (uint64_t) (r->col_stop - r->col_start)) {
        return ref_fail(c, "region_mixed: region %u is outside the tile, or its child has another shape", index);
    }
    if (p_off < 0 || p_len < 0 || (uint64_t) p_off > psz || (uint64_t) p_len > psz - (uint64_t) p_off
            || s_off < 0 || s_len < 0 || (uint64_t) s_off > ssz || (uint64_t) s_len > ssz - (uint64_t) s_off) {
        return ref_fail(c, "region_mixed: the bytes of region %u are outside the tile's", index);
    }
    r->payload = payload + p_off;
    r->psz     = (size_t) p_len;
    r->scales  = scales + s_off;
    r->ssz     = (size_t) s_len;
    return true;
}

static bool ref_region_shape(struct ref_ctx * c, const struct ref_node * n) {
    if (n->n_int < 1 || ref_int(n, 0) <= 0 || (uint64_t) ref_int(n, 0) != n->n_child || n->n_int != 1 + 8ull * n->n_child) {
        return ref_fail(c, "descriptor: region_mixed has %u parameters for %u regions", n->n_int, n->n_child);
    }
    return true;
}

// ---- the nested codecs: decode -----------------------------------------------------------------------------------------------

// orthogonal_affine.reconstruct: transform(base) * signs. `transform` is a Hadamard butterfly over every `block`
// columns of a row, divided by sqrt(block), all in float32. payload = the base's payload, then `in` sign bits (least
// significant bit first, a set bit is +1); scales = the base's.
static bool ref_decode_orthogonal(
        struct ref_ctx * c, const struct ref_node * n,
        const uint8_t * payload, size_t psz, const uint8_t * scales, size_t ssz, float * w, int depth) {
    if (!ref_shape(c, n, 2, false, 1)) { return false; }
    const int64_t out = n->out, in = n->in, block = ref_int(n, 0), base_bytes = ref_int(n, 1);
    const size_t sign_bytes = (size_t) ((in + 7) / 8);
    if (!ref_is_pow2(block) || in % block != 0 || base_bytes < 0 || psz != (size_t) base_bytes + sign_bytes) {
        return ref_fail(c, "orthogonal_affine: block %lld, %lld base bytes of %llu on %lld columns", (long long) block,
            (long long) base_bytes, (unsigned long long) psz, (long long) in);
    }
    const uint8_t * cursor = n->children;
    struct ref_node child;
    if (!ref_next_child(c, n, &cursor, &child)) {
        return false;
    }
    if ((child.codec != GGML_SOLOS_AFFINE && child.codec != GGML_SOLOS_AFFINE_GROUPED) || child.out != n->out || child.in != n->in
            || cursor != n->end) {
        return ref_fail(c, "orthogonal_affine: the base must be one int_affine or int_affine_grouped tile of the same shape");
    }
    if (!ref_decode_node(c, &child, payload, (size_t) base_bytes, scales, ssz, w, depth + 1)) {
        return false;
    }
    const float norm = sqrtf((float) block);
    const uint8_t * signs = payload + base_bytes;
    for (int64_t r = 0; r < out; ++r) {
        float * row = w + r * in;
        for (int64_t b = 0; b < in; b += block) {
            ref_fwht_f32(row + b, block);
        }
        for (int64_t j = 0; j < in; ++j) {
            row[j] = (row[j] / norm) * (ref_bit_lsb(signs, j) ? 1.0f : -1.0f);
        }
    }
    return true;
}

static bool ref_decode_sparse_residual(
        struct ref_ctx * c, const struct ref_node * n,
        const uint8_t * payload, size_t psz, float * w, int depth) {
    struct ref_sparse s;
    if (!ref_sparse_open(c, n, payload, psz, &s)) {
        return false;
    }
    const uint8_t * cursor = n->children;
    struct ref_node child;
    bool ok = ref_next_child(c, n, &cursor, &child);
    if (ok && (child.out != n->out || child.in != n->in || cursor != n->end)) {
        ok = ref_fail(c, "sparse_residual: the base must be one tile of the same shape");
    }
    ok = ok && ref_decode_node(c, &child, s.base_payload, s.base_psz, s.base_scales, s.base_ssz, w, depth + 1);
    for (int64_t i = 0; ok && i < s.nnz; ++i) {
        float * cell = w + (int64_t) s.rows[i] * n->in + s.cols[i];
        *cell = *cell + ref_f16(s.values, i);
    }
    ref_sparse_close(&s);
    return ok;
}

// region_mixed.reconstruct: every region decoded by its own codec into its rectangle of a zeroed matrix
static bool ref_decode_region_mixed(
        struct ref_ctx * c, const struct ref_node * n,
        const uint8_t * payload, size_t psz, const uint8_t * scales, size_t ssz, float * w, int depth) {
    if (!ref_region_shape(c, n)) {
        return false;
    }
    const int64_t out = n->out, in = n->in;
    memset(w, 0, (size_t) out * (size_t) in * sizeof(float));
    const uint8_t * cursor = n->children;
    for (uint32_t i = 0; i < n->n_child; ++i) {
        struct ref_node child;
        struct ref_region r;
        if (!ref_next_child(c, n, &cursor, &child) || !ref_region_at(c, n, i, &child, payload, psz, scales, ssz, &r)) {
            return false;
        }
        const int64_t rows = r.row_stop - r.row_start, cols = r.col_stop - r.col_start;
        if (cols == in) {
            if (!ref_decode_node(c, &child, r.payload, r.psz, r.scales, r.ssz, w + r.row_start * in, depth + 1)) {
                return false;
            }
            continue;
        }
        float * block = (float *) malloc((size_t) rows * (size_t) cols * sizeof(float));
        if (block == NULL) {
            return ref_fail(c, "region_mixed: out of memory");
        }
        const bool ok = ref_decode_node(c, &child, r.payload, r.psz, r.scales, r.ssz, block, depth + 1);
        for (int64_t row = 0; ok && row < rows; ++row) {
            memcpy(w + (r.row_start + row) * in + r.col_start, block + row * cols, (size_t) cols * sizeof(float));
        }
        free(block);
        if (!ok) {
            return false;
        }
    }
    if (cursor != n->end) {
        return ref_fail(c, "descriptor: region_mixed has bytes after its last region");
    }
    return true;
}

static bool ref_decode_node(
        struct ref_ctx * c, const struct ref_node * n,
        const uint8_t * payload, size_t psz, const uint8_t * scales, size_t ssz, float * w, int depth) {
    if (depth >= REF_MAX_DEPTH) {
        return ref_fail(c, "descriptor: nested deeper than %d levels", REF_MAX_DEPTH);
    }
    switch (n->codec) {
        case GGML_SOLOS_REF_RESIDUAL_BINARY: return ref_decode_residual_binary(c, n, payload, psz, scales, ssz, w);
        case GGML_SOLOS_REF_TRELLIS_QTIP:    return ref_decode_trellis_qtip(c, n, payload, psz, scales, ssz, w);
        case GGML_SOLOS_REF_VPTQ1:           return ref_decode_vptq1(c, n, payload, psz, scales, ssz, w);
        case GGML_SOLOS_REF_VPTQ2:           return ref_decode_vptq2(c, n, payload, psz, scales, ssz, w);
        case GGML_SOLOS_REF_BINARY_CLUSTER:  return ref_decode_binary_cluster(c, n, payload, psz, scales, ssz, w);
        case GGML_SOLOS_REF_ORTHOGONAL:      return ref_decode_orthogonal(c, n, payload, psz, scales, ssz, w, depth);
        case GGML_SOLOS_REF_SPARSE_RESIDUAL: return ref_decode_sparse_residual(c, n, payload, psz, w, depth);
        case GGML_SOLOS_REF_REGION_MIXED:    return ref_decode_region_mixed(c, n, payload, psz, scales, ssz, w, depth);
        default: break;
    }
    struct ref_leaf leaf;
    bool ok = ref_leaf_open(c, n, payload, psz, scales, ssz, &leaf);
    if (ok && !ggml_solos_decode_dense(&leaf.tile, w)) {
        ok = ref_fail(c, "%s has no dense decoder", ggml_solos_mode_name(leaf.tile.mode));
    }
    ref_leaf_close(&leaf);
    return ok;
}

bool ggml_solos_ref_decode(const struct ggml_solos_ref_tile * tile, float * w, char * err, size_t err_size) {
    struct ref_ctx c = { tile->shared, tile->n_shared, err, err_size };
    struct ref_node root;
    if (!ref_root(&c, tile->desc, tile->desc_size, &root)) {
        return false;
    }
    return ref_decode_node(&c, &root, tile->payload, tile->payload_size, tile->scales, tile->scales_size, w, 0);
}

// ---- the nested codecs: packed forward -----------------------------------------------------------------------------------------

// y[c * y_stride + r] = (W x)[r] for a child the kernels of ggml-solos.c run from its packed bytes
static bool ref_leaf_forward(
        struct ref_ctx * c, const struct ref_node * n,
        const uint8_t * payload, size_t psz, const uint8_t * scales, size_t ssz,
        const float * x, int64_t x_stride, int64_t n_cols, float * y, int64_t y_stride) {
    if (n->codec >= GGML_SOLOS_REF_RESIDUAL_BINARY) {
        return ref_fail(c, "the nested %s has no packed kernel in this build", ggml_solos_ref_codec_name((int) n->codec));
    }
    struct ref_leaf leaf;
    bool ok = ref_leaf_open(c, n, payload, psz, scales, ssz, &leaf);
    if (ok) {
        float * scratch = (float *) malloc(((size_t) ggml_solos_scratch_size(&leaf.tile, n_cols) + 16) * sizeof(float));
        if (scratch == NULL) {
            ok = ref_fail(c, "%s: out of memory", ggml_solos_mode_name(leaf.tile.mode));
        } else {
            ggml_solos_forward(&leaf.tile, x, x_stride, n_cols, y, y_stride, scratch);
            free(scratch);
        }
    }
    ref_leaf_close(&leaf);
    return ok;
}

bool ggml_solos_ref_nested_forward(
        const struct ggml_solos_ref_tile * tile,
        const float * x, int64_t x_stride, int64_t n_cols,
        float * y, int64_t y_stride,
        char * err, size_t err_size) {
    struct ref_ctx ctx = { tile->shared, tile->n_shared, err, err_size };
    struct ref_ctx * c = &ctx;
    struct ref_node n;
    if (!ref_root(c, tile->desc, tile->desc_size, &n)) {
        return false;
    }
    const uint8_t * cursor = n.children;
    struct ref_node child;

    if (n.codec == GGML_SOLOS_REF_SPARSE_RESIDUAL) {
        // usbrt/kernels/sparse_residual.py: the base by its own kernel, then one gather, multiply and scatter-add
        struct ref_sparse s;
        if (!ref_sparse_open(c, &n, tile->payload, tile->payload_size, &s)) {
            return false;
        }
        bool ok = ref_next_child(c, &n, &cursor, &child);
        if (ok && (child.out != n.out || child.in != n.in || cursor != n.end)) {
            ok = ref_fail(c, "sparse_residual: the base must be one tile of the same shape");
        }
        ok = ok && ref_leaf_forward(c, &child, s.base_payload, s.base_psz, s.base_scales, s.base_ssz, x, x_stride, n_cols, y, y_stride);
        for (int64_t col = 0; ok && col < n_cols; ++col) {
            const float * xc = x + col * x_stride;
            float * yc = y + col * y_stride;
            for (int64_t i = 0; i < s.nnz; ++i) {
                yc[s.rows[i]] = yc[s.rows[i]] + xc[s.cols[i]] * ref_f16(s.values, i);
            }
        }
        ref_sparse_close(&s);
        return ok;
    }

    if (n.codec == GGML_SOLOS_REF_REGION_MIXED) {
        // usbrt/kernels/region_mixed.py: out[row_start:row_stop] += kernel(x[col_start:col_stop]) for every region
        if (!ref_region_shape(c, &n)) {
            return false;
        }
        float * part = (float *) malloc((size_t) n_cols * (size_t) n.out * sizeof(float));
        if (part == NULL) {
            return ref_fail(c, "region_mixed: out of memory");
        }
        for (int64_t col = 0; col < n_cols; ++col) {
            memset(y + col * y_stride, 0, (size_t) n.out * sizeof(float));
        }
        bool ok = true;
        for (uint32_t i = 0; ok && i < n.n_child; ++i) {
            struct ref_region r;
            ok = ref_next_child(c, &n, &cursor, &child)
                && ref_region_at(c, &n, i, &child, tile->payload, tile->payload_size, tile->scales, tile->scales_size, &r);
            if (!ok) {
                break;
            }
            const int64_t rows = r.row_stop - r.row_start;
            ok = ref_leaf_forward(c, &child, r.payload, r.psz, r.scales, r.ssz, x + r.col_start, x_stride, n_cols, part, rows);
            for (int64_t col = 0; ok && col < n_cols; ++col) {
                float * yc = y + col * y_stride + r.row_start;
                for (int64_t row = 0; row < rows; ++row) {
                    yc[row] = yc[row] + part[col * rows + row];
                }
            }
        }
        free(part);
        if (ok && cursor != n.end) {
            ok = ref_fail(c, "descriptor: region_mixed has bytes after its last region");
        }
        return ok;
    }

    return ref_fail(c, "%s is not a nested codec: it has no packed forward", ggml_solos_ref_codec_name((int) n.codec));
}
