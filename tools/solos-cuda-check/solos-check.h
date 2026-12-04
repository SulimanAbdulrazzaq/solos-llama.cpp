#pragma once

// Test cases for the SOLOS operations of a backend: synthetic tiles of every kernel mode, the expected result from the
// reference kernels (ggml-solos.c, called directly: no backend involved), and the comparison.
//
// Used by llama-solos-cuda-check (a real backend, tools/solos-cuda-check) and by the CPU emulation of the CUDA
// kernels in the SOLOS repository (llama_solos/cuda_emu). Random bytes are a valid tile of every mode here: a code, a
// sign bit and a trellis word have no invalid value.

#include "ggml.h"
#include "ggml-solos.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

// the bars of Gate R1a (SOLOS docs/gates/GATE_R1A_KERNEL_EQUIVALENCE.md), which spec V3 reuses
static const double SOLOS_CHECK_MAX_REL = 2e-2;
static const double SOLOS_CHECK_MIN_COS = 0.9995;

struct solos_check_blob {
    ggml_type            type   = GGML_TYPE_I8;
    int                  n_dims = 1;
    int64_t              ne[4]  = { 1, 1, 1, 1 };
    std::vector<uint8_t> data;
};

struct solos_check_spec {
    std::string name;
    ggml_op     op          = GGML_OP_SOLOS_MUL_MAT;
    int         mode        = 0;
    int         out         = 0;
    int         in          = 0;
    int         p0          = 0;
    int         p1          = 0;
    int         p2          = 0;               // GGML_SOLOS_FTRELLIS: B's 2 K | codebook << 8
    ggml_type   native_type = GGML_TYPE_F32;   // GGML_SOLOS_NATIVE
    int64_t     n_cols      = 1;               // SOLOS_MUL_MAT: columns; SOLOS_GET_ROWS: requested rows
    // SOLOS_MUL_MAT_ID
    int         n_tiles     = 1;               // experts of this node's group
    int         n_other     = 0;               // experts of other groups
    int         n_ids       = 1;               // routed experts per token
    int         x_ne1       = 1;               // 1: one activation per token; n_ids: one per routed expert
    int64_t     n_tokens    = 1;
    uint64_t    seed        = 1;
};

struct solos_check_case {
    solos_check_spec   spec;
    ggml_solos_params  params = {};
    solos_check_blob   payload[GGML_SOLOS_MAX_PAYLOAD];
    solos_check_blob   scales;
    solos_check_blob   extra;
    solos_check_blob   x;     // F32
    solos_check_blob   ids;   // I32
    solos_check_blob   map;   // I32 [2, n_expert]
    std::vector<float> ref;   // the expected result, contiguous
    bool               exact = false;   // the result must equal the reference bit for bit (a lookup: no sum)
};

// ---- random data --------------------------------------------------------------------------------------------------------

struct solos_check_rng {
    uint64_t s;
    explicit solos_check_rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (float) ((next() >> 40) / (double) (1ull << 24));
    }
    float scale() {   // magnitude in [0.25, 1.25], either sign
        const float v = uniform(0.25f, 1.25f);
        return (next() & 1) ? v : -v;
    }
};

static inline void solos_check_bytes(solos_check_rng & rng, std::vector<uint8_t> & dst, size_t n) {
    dst.resize(n);
    for (size_t i = 0; i < n; ++i) {
        dst[i] = (uint8_t) (rng.next() >> 33);
    }
}

static inline void solos_check_put_f32(std::vector<uint8_t> & dst, float v) {
    const size_t at = dst.size();
    dst.resize(at + sizeof(v));
    memcpy(dst.data() + at, &v, sizeof(v));
}

static inline void solos_check_put_f16(std::vector<uint8_t> & dst, float v) {
    const ggml_fp16_t h = ggml_fp32_to_fp16(v);
    const size_t at = dst.size();
    dst.resize(at + sizeof(h));
    memcpy(dst.data() + at, &h, sizeof(h));
}

static inline void solos_check_shape(solos_check_blob & blob, ggml_type type, std::initializer_list<int64_t> ne) {
    blob.type   = type;
    blob.n_dims = (int) ne.size();
    int d = 0;
    for (int64_t n : ne) {
        blob.ne[d++] = n;
    }
}

// ---- one case -----------------------------------------------------------------------------------------------------------

// the operands of tile `slot` of a case, as the reference kernels take them
static inline ggml_solos_tile solos_check_tile(const solos_check_case & c, int slot) {
    ggml_solos_tile tile = {};
    tile.mode = c.params.mode;
    tile.out  = c.params.out;
    tile.in   = c.params.in;
    tile.p0   = c.params.p0;
    tile.p1   = c.params.p1;
    tile.p2   = c.params.p2;
    for (int i = 0; i < c.params.n_payload; ++i) {
        tile.payload[i] = c.payload[i].data.data() + (size_t) slot * (c.payload[i].data.size() / c.params.n_tiles);
    }
    if (c.params.has_scales) {
        tile.scales = c.scales.data.data() + (size_t) slot * (c.scales.data.size() / c.params.n_tiles);
    }
    if (c.params.has_extra) {
        tile.extra = c.extra.data.data();
    }
    tile.native_type = c.payload[0].type;
    return tile;
}

static inline solos_check_case solos_check_build(const solos_check_spec & spec) {
    solos_check_case c;
    c.spec = spec;
    solos_check_rng rng(spec.seed);

    const bool    is_id   = spec.op == GGML_OP_SOLOS_MUL_MAT_ID;
    const bool    is_rows = spec.op == GGML_OP_SOLOS_GET_ROWS;
    const int     n_tiles = is_id ? spec.n_tiles : 1;
    const int64_t out = spec.out, in = spec.in;

    ggml_solos_params & p = c.params;
    p.mode    = spec.mode;
    p.out     = spec.out;
    p.in      = spec.in;
    p.p0      = spec.p0;
    p.p1      = spec.p1;
    p.p2      = spec.p2;
    p.group   = is_id ? 2 : 0;
    p.n_tiles = n_tiles;
    p.n_payload  = 1;
    p.has_scales = 1;
    p.has_extra  = 0;

    // the tiles, stacked: every source holds n_tiles tiles one after the other
    for (int t = 0; t < n_tiles; ++t) {
        std::vector<uint8_t> part;
        switch (spec.mode) {
            case GGML_SOLOS_AFFINE: {
                solos_check_bytes(rng, part, (size_t) (out * ggml_solos_code_row_bytes(in, spec.p0)));
                c.payload[0].data.insert(c.payload[0].data.end(), part.begin(), part.end());
                for (int64_t r = 0; r < out; ++r) {
                    solos_check_put_f32(c.scales.data, rng.scale() * 0.01f);
                    solos_check_put_f32(c.scales.data, (float) (rng.next() % (1u << spec.p0)));   // an integer zero point
                }
            } break;
            case GGML_SOLOS_CODEBOOK: {
                solos_check_bytes(rng, part, (size_t) (out * ggml_solos_code_row_bytes(in, spec.p0)));
                c.payload[0].data.insert(c.payload[0].data.end(), part.begin(), part.end());
                for (int64_t r = 0; r < out; ++r) {
                    solos_check_put_f16(c.scales.data, rng.scale() * 0.01f);
                }
            } break;
            case GGML_SOLOS_ROWLUT: {
                solos_check_bytes(rng, part, (size_t) (out * ggml_solos_code_row_bytes(in, 2)));
                c.payload[0].data.insert(c.payload[0].data.end(), part.begin(), part.end());
                for (int64_t r = 0; r < out; ++r) {
                    solos_check_put_f32(c.scales.data, -rng.uniform(0.25f, 1.25f));
                    solos_check_put_f32(c.scales.data,  rng.uniform(0.25f, 1.25f));
                }
            } break;
            case GGML_SOLOS_AFFINE_GROUPED: {
                const int64_t n_groups = (in + spec.p1 - 1) / spec.p1;
                solos_check_bytes(rng, part, (size_t) (out * ggml_solos_code_row_bytes(in, spec.p0)));
                c.payload[0].data.insert(c.payload[0].data.end(), part.begin(), part.end());
                for (int64_t i = 0; i < out * n_groups; ++i) {
                    solos_check_put_f16(c.scales.data, rng.scale() * 0.01f);
                    solos_check_put_f16(c.scales.data, (float) (rng.next() % (1u << spec.p0)));
                }
            } break;
            case GGML_SOLOS_TCQ: {
                solos_check_bytes(rng, part, (size_t) (out * ggml_solos_code_row_bytes(in, 4)));
                c.payload[0].data.insert(c.payload[0].data.end(), part.begin(), part.end());
                for (int64_t r = 0; r < out; ++r) {
                    solos_check_put_f32(c.scales.data, rng.scale());
                }
            } break;
            case GGML_SOLOS_SIGN: {
                const int64_t rank = spec.p0;
                const int n_sets = spec.p1 ? 2 : 1;
                p.n_payload = 2 * n_sets;
                for (int s = 0; s < n_sets; ++s) {
                    // payload 0 / 1 = sign(V) / sign(U) of the factor pair, 2 / 3 = of the residual pair
                    solos_check_bytes(rng, part, (size_t) ((rank * in + 7) / 8));
                    c.payload[2 * s].data.insert(c.payload[2 * s].data.end(), part.begin(), part.end());
                    solos_check_bytes(rng, part, (size_t) ((out * rank + 7) / 8));
                    c.payload[2 * s + 1].data.insert(c.payload[2 * s + 1].data.end(), part.begin(), part.end());
                    for (int64_t i = 0; i < out + 2 * rank + in; ++i) {   // u1, u2, v1, v2
                        solos_check_put_f16(c.scales.data, rng.scale() * 0.25f);
                    }
                }
            } break;
            case GGML_SOLOS_TRELLIS: {
                solos_check_bytes(rng, part, (size_t) ((in / 16) * (out / 16) * 8 * spec.p0 * 2));
                c.payload[0].data.insert(c.payload[0].data.end(), part.begin(), part.end());
                for (int64_t i = 0; i < in + out; ++i) {                  // suh, svh
                    solos_check_put_f16(c.scales.data, rng.scale());
                }
            } break;
            case GGML_SOLOS_FTRELLIS: {
                // the Factored Trellis's tile view (ggml-solos.h): payload 0 / 1 = B's / A's trellis, payload 2 = A's
                // scales (suh rank, svh out), scales = B's (suh in, svh rank). p0 = rank, p1 / p2 = A's / B's 2 K | cb << 8
                const int64_t rank = spec.p0;
                const int k2_a = spec.p1 & 0xFF, k2_b = spec.p2 & 0xFF;
                p.n_payload = 3;
                solos_check_bytes(rng, part, (size_t) ((in / 16) * (rank / 16) * 8 * k2_b * 2));
                c.payload[0].data.insert(c.payload[0].data.end(), part.begin(), part.end());
                solos_check_bytes(rng, part, (size_t) ((rank / 16) * (out / 16) * 8 * k2_a * 2));
                c.payload[1].data.insert(c.payload[1].data.end(), part.begin(), part.end());
                for (int64_t i = 0; i < rank + out; ++i) {
                    solos_check_put_f16(c.payload[2].data, rng.scale());
                }
                for (int64_t i = 0; i < in + rank; ++i) {
                    solos_check_put_f16(c.scales.data, rng.scale());
                }
            } break;
            case GGML_SOLOS_NATIVE: {
                p.has_scales = 0;
                std::vector<float> w((size_t) (out * in));
                for (float & v : w) {
                    v = rng.uniform(-0.05f, 0.05f);
                }
                part.resize(out * ggml_row_size(spec.native_type, in));
                if (spec.native_type == GGML_TYPE_F32) {
                    memcpy(part.data(), w.data(), part.size());
                } else if (spec.native_type == GGML_TYPE_F16) {
                    ggml_fp32_to_fp16_row(w.data(), (ggml_fp16_t *) part.data(), out * in);
                } else if (spec.native_type == GGML_TYPE_BF16) {
                    ggml_fp32_to_bf16_row_ref(w.data(), (ggml_bf16_t *) part.data(), out * in);
                } else {
                    ggml_quantize_chunk(spec.native_type, w.data(), part.data(), 0, out, in, nullptr);
                }
                c.payload[0].data.insert(c.payload[0].data.end(), part.begin(), part.end());
            } break;
            default:
                GGML_ABORT("solos-check: no generator for mode %d", spec.mode);
        }
    }

    for (int i = 0; i < p.n_payload; ++i) {
        solos_check_shape(c.payload[i], GGML_TYPE_I8, { (int64_t) c.payload[i].data.size() });
    }
    if (spec.mode == GGML_SOLOS_NATIVE) {
        solos_check_shape(c.payload[0], spec.native_type, { in, out, (int64_t) n_tiles });
    }
    if (p.has_scales) {
        solos_check_shape(c.scales, GGML_TYPE_I8, { (int64_t) c.scales.data.size() });
    }
    if (spec.mode == GGML_SOLOS_CODEBOOK) {
        // solos.codec.nl4.codebook (spec 7.4)
        static const int8_t nl4[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
        c.extra.data.assign((const uint8_t *) nl4, (const uint8_t *) nl4 + 16);
        solos_check_shape(c.extra, GGML_TYPE_I8, { 16 });
        p.has_extra = 1;
    }
    if (spec.mode == GGML_SOLOS_TCQ) {
        for (int i = 0; i < 16; ++i) {
            solos_check_put_f32(c.extra.data, rng.uniform(-0.05f, 0.05f));
        }
        solos_check_shape(c.extra, GGML_TYPE_F32, { 16 });
        p.has_extra = 1;
    }

    if (is_rows) {
        // the lookup: rows of tile 0
        std::vector<int32_t> ids((size_t) spec.n_cols);
        for (int32_t & id : ids) {
            id = (int32_t) (rng.next() % (uint64_t) out);
        }
        ids.front() = 0;
        ids.back()  = (int32_t) out - 1;
        c.ids.data.assign((const uint8_t *) ids.data(), (const uint8_t *) (ids.data() + ids.size()));
        solos_check_shape(c.ids, GGML_TYPE_I32, { spec.n_cols });

        const ggml_solos_tile tile = solos_check_tile(c, 0);
        c.ref.resize((size_t) (spec.n_cols * in));
        for (int64_t i = 0; i < spec.n_cols; ++i) {
            ggml_solos_decode_row(&tile, ids[(size_t) i], c.ref.data() + i * in);
        }
        c.exact = true;
        return c;
    }

    // activations
    const int64_t x_ne1    = is_id ? spec.x_ne1 : 1;
    const int64_t n_tokens = is_id ? spec.n_tokens : spec.n_cols;
    std::vector<float> x((size_t) (in * x_ne1 * n_tokens));
    for (float & v : x) {
        v = rng.uniform(-1.0f, 1.0f);
    }
    c.x.data.assign((const uint8_t *) x.data(), (const uint8_t *) (x.data() + x.size()));
    if (is_id) {
        solos_check_shape(c.x, GGML_TYPE_F32, { in, x_ne1, n_tokens });
    } else {
        solos_check_shape(c.x, GGML_TYPE_F32, { in, n_tokens });
    }

    std::vector<int32_t> ids, map;
    if (is_id) {
        // the map: experts of this node's group (group 2) take its slots in a shuffled order, the others belong to group 7
        const int n_expert = spec.n_tiles + spec.n_other;
        map.assign((size_t) 2 * n_expert, 0);
        std::vector<int> order((size_t) n_expert);
        for (int e = 0; e < n_expert; ++e) {
            order[(size_t) e] = e;
        }
        for (int e = n_expert - 1; e > 0; --e) {
            std::swap(order[(size_t) e], order[(size_t) (rng.next() % (uint64_t) (e + 1))]);
        }
        for (int i = 0; i < n_expert; ++i) {
            const int e = order[(size_t) i];
            map[(size_t) 2 * e]     = i < spec.n_tiles ? p.group : 7;
            map[(size_t) 2 * e + 1] = i < spec.n_tiles ? i : i - spec.n_tiles;
        }
        ids.resize((size_t) (spec.n_ids * n_tokens));
        for (int32_t & id : ids) {
            id = (int32_t) (rng.next() % (uint64_t) n_expert);
        }
        c.ids.data.assign((const uint8_t *) ids.data(), (const uint8_t *) (ids.data() + ids.size()));
        solos_check_shape(c.ids, GGML_TYPE_I32, { (int64_t) spec.n_ids, n_tokens });
        c.map.data.assign((const uint8_t *) map.data(), (const uint8_t *) (map.data() + map.size()));
        solos_check_shape(c.map, GGML_TYPE_I32, { 2, (int64_t) n_expert });
    }

    // the reference: every column on its own through ggml_solos_forward
    const int64_t n_ids  = is_id ? spec.n_ids : 1;
    const int64_t n_res  = n_ids * n_tokens;
    c.ref.assign((size_t) (n_res * out), 0.0f);
    std::vector<float> scratch;
    for (int64_t col = 0; col < n_res; ++col) {
        const int64_t t = col / n_ids, e = col % n_ids;
        int slot = 0;
        if (is_id) {
            const int32_t id = ids[(size_t) col];
            if (map[(size_t) 2 * id] != p.group) {
                continue;   // an expert of another group: zero
            }
            slot = map[(size_t) 2 * id + 1];
        }
        const ggml_solos_tile tile = solos_check_tile(c, slot);
        scratch.resize((size_t) ggml_solos_scratch_size(&tile, 1) + 16);
        const float * xc = x.data() + ((e % x_ne1) + t * x_ne1) * in;
        ggml_solos_forward(&tile, xc, in, 1, c.ref.data() + col * out, out, scratch.data());
    }
    return c;
}

// ---- the case list ------------------------------------------------------------------------------------------------------

// level 0: tiny shapes (the CPU emulation). 1: the default on a device. 2: adds the production shapes and row counts.
static inline std::vector<solos_check_spec> solos_check_specs(int level) {
    struct shape { int out, in; };
    struct config { const char * name; int mode, p0, p1; ggml_type type; };

    const std::vector<config> row_modes = {
        { "affine2", GGML_SOLOS_AFFINE, 2, 0, GGML_TYPE_I8 },   { "affine3", GGML_SOLOS_AFFINE, 3, 0, GGML_TYPE_I8 },
        { "affine4", GGML_SOLOS_AFFINE, 4, 0, GGML_TYPE_I8 },   { "affine5", GGML_SOLOS_AFFINE, 5, 0, GGML_TYPE_I8 },
        { "affine6", GGML_SOLOS_AFFINE, 6, 0, GGML_TYPE_I8 },   { "affine7", GGML_SOLOS_AFFINE, 7, 0, GGML_TYPE_I8 },
        { "affine8", GGML_SOLOS_AFFINE, 8, 0, GGML_TYPE_I8 },   { "nl4", GGML_SOLOS_CODEBOOK, 4, 0, GGML_TYPE_I8 },
        { "rowlut", GGML_SOLOS_ROWLUT, 0, 0, GGML_TYPE_I8 },    { "grouped4/32", GGML_SOLOS_AFFINE_GROUPED, 4, 32, GGML_TYPE_I8 },
        { "grouped3/16", GGML_SOLOS_AFFINE_GROUPED, 3, 16, GGML_TYPE_I8 }, { "tcq", GGML_SOLOS_TCQ, 0, 0, GGML_TYPE_I8 },
        { "f32", GGML_SOLOS_NATIVE, 0, 0, GGML_TYPE_F32 },      { "f16", GGML_SOLOS_NATIVE, 0, 0, GGML_TYPE_F16 },
        { "bf16", GGML_SOLOS_NATIVE, 0, 0, GGML_TYPE_BF16 },    { "q4_0", GGML_SOLOS_NATIVE, 0, 0, GGML_TYPE_Q4_0 },
    };
    // rank, residual
    const std::vector<config> sign_modes = {
        { "nq", GGML_SOLOS_SIGN, level == 0 ? 20 : 96, 0, GGML_TYPE_I8 },
        { "nq+res", GGML_SOLOS_SIGN, level == 0 ? 44 : 304, 1, GGML_TYPE_I8 },
    };
    // 2 K, codebook: every codebook at integer and at half rates
    const std::vector<config> trellis_modes = {
        { "exl3-3inst-K1", GGML_SOLOS_TRELLIS, 2, 0, GGML_TYPE_I8 },   { "exl3-3inst-K2", GGML_SOLOS_TRELLIS, 4, 0, GGML_TYPE_I8 },
        { "exl3-3inst-K3", GGML_SOLOS_TRELLIS, 6, 0, GGML_TYPE_I8 },   { "exl3-3inst-K4", GGML_SOLOS_TRELLIS, 8, 0, GGML_TYPE_I8 },
        { "exl3-3inst-K6", GGML_SOLOS_TRELLIS, 12, 0, GGML_TYPE_I8 },  { "exl3-3inst-K2.5", GGML_SOLOS_TRELLIS, 5, 0, GGML_TYPE_I8 },
        { "exl3-mcg-K2", GGML_SOLOS_TRELLIS, 4, 1, GGML_TYPE_I8 },     { "exl3-mcg-K3.5", GGML_SOLOS_TRELLIS, 7, 1, GGML_TYPE_I8 },
        { "exl3-mul1-K1.5", GGML_SOLOS_TRELLIS, 3, 2, GGML_TYPE_I8 },  { "exl3-mul1-K2.5", GGML_SOLOS_TRELLIS, 5, 2, GGML_TYPE_I8 },
        { "exl3-mul1-K5", GGML_SOLOS_TRELLIS, 10, 2, GGML_TYPE_I8 },   { "exl3-mul1-K8", GGML_SOLOS_TRELLIS, 16, 2, GGML_TYPE_I8 },
    };

    // (out, in): the second shape crosses a block of output rows, a staging step of the contraction and a thread sweep
    const std::vector<shape> shapes   = level == 0 ? std::vector<shape>{ { 24, 40 }, { 70, 160 } }
                                                   : std::vector<shape>{ { 40, 72 }, { 300, 544 } };
    const std::vector<shape> shapes_t = level == 0 ? std::vector<shape>{ { 128, 128 }, { 128, 256 } }
                                                   : std::vector<shape>{ { 128, 256 }, { 384, 128 } };
    const std::vector<shape> shapes_p = { { 1024, 2048 }, { 2048, 1024 }, { 2048, 2048 } };   // production (level 2)

    // decode columns stay in one block per output (<= 8 tokens), 9 and above take the many-column kernel
    const std::vector<int64_t> cols_a = { 1, 3 };
    const std::vector<int64_t> cols_b = level == 0 ? std::vector<int64_t>{ 8, 9, 37 } : std::vector<int64_t>{ 8, 9, 70 };
    const std::vector<int64_t> cols_p = { 1, 8, 9, 64 };
    const std::vector<int64_t> cols_r = { 128, 512, 2048 };   // prefill row counts of the frozen range (level 2)

    std::vector<solos_check_spec> specs;
    uint64_t seed = 1;

    auto add = [&](const config & m, ggml_op op, shape s, int64_t n_cols, int n_tiles, int n_ids, int x_ne1, int64_t n_tokens) {
        if (m.type == GGML_TYPE_Q4_0 && s.in % 32 != 0) {
            return;
        }
        solos_check_spec spec;
        spec.op = op; spec.mode = m.mode; spec.out = s.out; spec.in = s.in; spec.p0 = m.p0; spec.p1 = m.p1;
        spec.native_type = m.type; spec.n_cols = n_cols;
        spec.n_tiles = n_tiles; spec.n_other = 2; spec.n_ids = n_ids; spec.x_ne1 = x_ne1; spec.n_tokens = n_tokens;
        spec.seed = seed++;
        char name[160];
        if (op == GGML_OP_SOLOS_MUL_MAT) {
            snprintf(name, sizeof(name), "mul_mat    %-16s %4dx%-4d cols %lld", m.name, s.out, s.in, (long long) n_cols);
        } else if (op == GGML_OP_SOLOS_MUL_MAT_ID) {
            snprintf(name, sizeof(name), "mul_mat_id %-16s %4dx%-4d tiles %d ids %d x_ne1 %d tokens %lld",
                m.name, s.out, s.in, n_tiles, n_ids, x_ne1, (long long) n_tokens);
        } else {
            snprintf(name, sizeof(name), "get_rows   %-16s %4dx%-4d rows %lld", m.name, s.out, s.in, (long long) n_cols);
        }
        spec.name = name;
        specs.push_back(spec);
    };

    auto add_matmuls = [&](const config & m, const std::vector<shape> & sh) {
        for (int64_t n : cols_a) { add(m, GGML_OP_SOLOS_MUL_MAT, sh[0], n, 1, 1, 1, 1); }
        for (int64_t n : cols_b) { add(m, GGML_OP_SOLOS_MUL_MAT, sh[1], n, 1, 1, 1, 1); }
        add(m, GGML_OP_SOLOS_MUL_MAT_ID, sh[0], 1, 3, 2, 2, 3);    // a few tokens: one block per output
        add(m, GGML_OP_SOLOS_MUL_MAT_ID, sh[0], 1, 3, 4, 1, 1);    // one activation shared by the routed experts
        add(m, GGML_OP_SOLOS_MUL_MAT_ID, sh[1], 1, 3, 4, 1, 9);    // many tokens
        add(m, GGML_OP_SOLOS_MUL_MAT_ID, sh[1], 1, 2, 3, 3, 11);
    };

    for (const auto & m : row_modes) {
        add_matmuls(m, shapes);
        add(m, GGML_OP_SOLOS_GET_ROWS, shapes[0], 5, 1, 1, 1, 1);
        add(m, GGML_OP_SOLOS_GET_ROWS, shapes[1], 11, 1, 1, 1, 1);
    }
    for (const auto & m : sign_modes) {
        add_matmuls(m, shapes);
    }
    for (const auto & m : trellis_modes) {
        add_matmuls(m, shapes_t);
    }

    if (level >= 2) {
        const std::vector<config> production = {
            row_modes[0], row_modes[2], row_modes[6], row_modes[7], row_modes[8],   // int2, int4, int8, nl4, resident ternary
            { "nq", GGML_SOLOS_SIGN, 256, 0, GGML_TYPE_I8 }, { "nq+res", GGML_SOLOS_SIGN, 128, 1, GGML_TYPE_I8 },
            trellis_modes[0], trellis_modes[1], trellis_modes[2], trellis_modes[3], trellis_modes[4],
            trellis_modes[8], trellis_modes[9],
        };
        for (const auto & m : production) {
            for (const auto & s : shapes_p) {
                for (int64_t n : cols_p) { add(m, GGML_OP_SOLOS_MUL_MAT, s, n, 1, 1, 1, 1); }
                add(m, GGML_OP_SOLOS_MUL_MAT_ID, s, 1, 4, 8, 1, 1);
                add(m, GGML_OP_SOLOS_MUL_MAT_ID, s, 1, 4, 8, 1, 16);
            }
            const shape small = m.mode == GGML_SOLOS_TRELLIS ? shape{ 256, 384 } : shape{ 300, 544 };
            for (int64_t n : cols_r) { add(m, GGML_OP_SOLOS_MUL_MAT, small, n, 1, 1, 1, 1); }
        }
        add(row_modes[6], GGML_OP_SOLOS_GET_ROWS, { 4096, 2048 }, 2048, 1, 1, 1, 1);   // row-int8 and row-int4 tables
        add(row_modes[2], GGML_OP_SOLOS_GET_ROWS, { 4096, 2048 }, 2048, 1, 1, 1, 1);
    }
    return specs;
}

// The Factored Trellis (GGML_SOLOS_FTRELLIS, FK 2026-11-22): a backend runs a tile as TWO TRELLIS nodes, B then A
// (llama-solos.cpp), so a case here is that chain, compared with ggml_solos_forward of the tile (the reference: B's then
// A's reference kernels, the rank-wide vector float32). The shapes and factor rates of SOLOS's grid
// (docs/future/FACTORED_TRELLIS_BUILD.md section 3): a tall piece of a 0.6B model, an expert's down projection, and with
// `production` a 27B MLP gate at "0.5" (rank 1,280 at 1.5 / 1.5 bits) and "0.7" (rank 1,792).
static inline std::vector<solos_check_spec> solos_check_ftrellis_specs(bool production) {
    struct piece { const char * name; int out, in, rank, k2_a, cb_a, k2_b, cb_b; };
    std::vector<piece> pieces = {
        { "tiny   rank 128 (2, 1.5)", 512, 256, 128, 4, 0, 3, 2 },
        { "tall   rank 256 (1.5, 1)", 3072, 1024, 256, 3, 2, 2, 0 },
        { "tall   rank 256 (2, 2)", 3072, 1024, 256, 4, 0, 4, 1 },
        { "expert rank 128 (1.5, 1)", 2048, 512, 128, 3, 2, 2, 0 },
        { "wide   rank 128 (3, 1)", 512, 2048, 128, 6, 0, 2, 0 },
    };
    if (production) {
        pieces.push_back({ "27B gate rank 1280 (1.5, 1.5)", 17408, 5120, 1280, 3, 2, 3, 2 });
        pieces.push_back({ "27B gate rank 1792 (1.5, 1.5)", 17408, 5120, 1792, 3, 2, 3, 2 });
    }
    std::vector<solos_check_spec> specs;
    uint64_t seed = 770001;
    auto add = [&](const piece & pc, ggml_op op, int64_t n_cols, int n_tiles, int n_ids, int x_ne1, int64_t n_tokens) {
        solos_check_spec spec;
        spec.op = op; spec.mode = GGML_SOLOS_FTRELLIS; spec.out = pc.out; spec.in = pc.in; spec.p0 = pc.rank;
        spec.p1 = pc.k2_a | (pc.cb_a << 8); spec.p2 = pc.k2_b | (pc.cb_b << 8); spec.native_type = GGML_TYPE_I8;
        spec.n_cols = n_cols; spec.n_tiles = n_tiles; spec.n_other = 2; spec.n_ids = n_ids; spec.x_ne1 = x_ne1;
        spec.n_tokens = n_tokens; spec.seed = seed++;
        char name[200];
        if (op == GGML_OP_SOLOS_MUL_MAT) {
            snprintf(name, sizeof(name), "ftrellis mul_mat    %-30s %5dx%-5d cols %lld", pc.name, pc.out, pc.in, (long long) n_cols);
        } else {
            snprintf(name, sizeof(name), "ftrellis mul_mat_id %-30s %5dx%-5d tiles %d ids %d x_ne1 %d tokens %lld",
                pc.name, pc.out, pc.in, n_tiles, n_ids, x_ne1, (long long) n_tokens);
        }
        spec.name = name;
        specs.push_back(spec);
    };
    for (size_t i = 0; i < pieces.size(); ++i) {
        const piece & pc = pieces[i];
        const bool big = pc.out * (int64_t) pc.in > ((int64_t) 1 << 24);
        // decode (1 column: the tile kernels on a device), a few columns, a prefill (more than the tile kernels take)
        for (int64_t n : big ? std::vector<int64_t>{ 1, 64 } : std::vector<int64_t>{ 1, 3, 8, 9, 64 }) {
            add(pc, GGML_OP_SOLOS_MUL_MAT, n, 1, 1, 1, 1);
        }
        if (!big) {
            add(pc, GGML_OP_SOLOS_MUL_MAT_ID, 1, 3, 2, 1, 1);     // one activation per token, read by its experts
            add(pc, GGML_OP_SOLOS_MUL_MAT_ID, 1, 3, 2, 2, 3);     // one activation per routed expert (a down projection)
            add(pc, GGML_OP_SOLOS_MUL_MAT_ID, 1, 3, 4, 1, 40);    // many tokens
        }
    }
    return specs;
}

// ---- comparison ---------------------------------------------------------------------------------------------------------

// Plain EXL3 products of 1 to 8 columns, for the many-column and the one-load forms of the tile kernel
// (solos-exl3-tile.cu: GGML_SOLOS_EXL3_COLS, GGML_SOLOS_EXL3_SHFL), which must give the tile kernel's bits column by
// column. Every rate and codebook on one and two 128-blocks of outputs; an input of twenty 128-blocks for three rates
// (eight columns then need several blocks of columns when the contraction is not split); with `production` the matrix
// sizes of a 27B model at the rates of its plan.
static inline std::vector<solos_check_spec> solos_check_cols_specs(bool production) {
    static const char * const codebooks[3] = { "3inst", "mcg", "mul1" };
    static const int64_t      n_cols[6]    = { 1, 2, 3, 4, 5, 8 };
    std::vector<solos_check_spec> specs;
    uint64_t seed = 910001;
    auto add = [&](int k2, int cb, int out, int in, int64_t cols) {
        solos_check_spec spec;
        spec.op = GGML_OP_SOLOS_MUL_MAT; spec.mode = GGML_SOLOS_TRELLIS; spec.p0 = k2; spec.p1 = cb;
        spec.out = out; spec.in = in; spec.native_type = GGML_TYPE_I8; spec.n_cols = cols;
        spec.n_tiles = 1; spec.n_other = 2; spec.n_ids = 1; spec.x_ne1 = 1; spec.n_tokens = 1; spec.seed = seed++;
        char name[160];
        snprintf(name, sizeof(name), "cols exl3-%s-K%g %5dx%-5d cols %lld", codebooks[cb], k2 / 2.0, out, in, (long long) cols);
        spec.name = name;
        specs.push_back(spec);
    };
    for (int k2 = 2; k2 <= 16; ++k2) {
        for (int shape = 0; shape < 3; ++shape) {
            for (int ic = 0; ic < 6; ++ic) {
                // the wide input is slow to emulate: the column counts that split differently, three rates
                if (shape == 2 && ((n_cols[ic] != 8 && n_cols[ic] != 3) || (k2 != 5 && k2 != 8 && k2 != 13))) {
                    continue;
                }
                add(k2, (k2 + shape) % 3, shape == 0 ? 128 : 256, shape == 0 ? 384 : shape == 1 ? 640 : 2560, n_cols[ic]);
            }
        }
    }
    if (production) {
        for (int k2 : { 5, 6, 8, 10 }) {
            const int cb = k2 == 5 ? 2 : 0;   // a half rate is mul1, an integer rate 3inst
            for (int64_t cols : { 1, 2, 4, 8 }) {
                add(k2, cb, 5120, 5120, cols);
            }
            add(k2, cb, 5120, 17408, 4);
            add(k2, cb, 17408, 5120, 4);
        }
    }
    return specs;
}

struct solos_check_stats {
    double max_rel  = 0.0;    // max |got - ref| / max |ref|
    double cosine   = 1.0;
    size_t n_differ = 0;      // elements whose bits differ
    bool   finite   = true;
    bool   pass     = false;
};

static inline solos_check_stats solos_check_compare(const solos_check_case & c, const std::vector<float> & got) {
    solos_check_stats st;
    double max_abs = 0.0, max_ref = 0.0, dot = 0.0, n_got = 0.0, n_ref = 0.0;
    for (size_t i = 0; i < c.ref.size(); ++i) {
        const double a = got[i], b = c.ref[i];
        st.finite = st.finite && std::isfinite(got[i]);
        max_abs = std::fmax(max_abs, std::fabs(a - b));
        max_ref = std::fmax(max_ref, std::fabs(b));
        dot += a * b; n_got += a * a; n_ref += b * b;
        st.n_differ += memcmp(&got[i], &c.ref[i], sizeof(float)) != 0 ? 1 : 0;
    }
    st.max_rel = max_ref > 0.0 ? max_abs / max_ref : max_abs;
    st.cosine  = (n_got > 0.0 && n_ref > 0.0) ? dot / std::sqrt(n_got * n_ref) : (n_got == n_ref ? 1.0 : 0.0);
    st.pass    = st.finite && got.size() == c.ref.size() && st.max_rel <= SOLOS_CHECK_MAX_REL && st.cosine >= SOLOS_CHECK_MIN_COS &&
                 (!c.exact || st.n_differ == 0);
    return st;
}

enum solos_check_result { SOLOS_CHECK_COMPUTED, SOLOS_CHECK_UNSUPPORTED };

// compute: the result of a case on the backend under test (contiguous floats), or SOLOS_CHECK_UNSUPPORTED.
// expect_unsupported: the cases the backend is known not to implement (they must then report unsupported).
// Returns the number of failed cases.
static inline int solos_check_run(
        const std::vector<solos_check_spec> & specs,
        const std::function<solos_check_result(const solos_check_case &, std::vector<float> &)> & compute,
        const std::function<bool(const solos_check_spec &)> & expect_unsupported) {
    int n_pass = 0, n_fail = 0, n_skip = 0;
    double worst_rel = 0.0, worst_cos = 1.0;
    for (const auto & spec : specs) {
        const solos_check_case c = solos_check_build(spec);
        std::vector<float> got;
        const solos_check_result result = compute(c, got);
        const bool expected_off = expect_unsupported && expect_unsupported(spec);
        if (result == SOLOS_CHECK_UNSUPPORTED) {
            if (expected_off) {
                printf("SKIP  %s  (not implemented by this backend, by design: runs on the host)\n", spec.name.c_str());
                n_skip++;
            } else {
                printf("FAIL  %s  (the backend reports the operation unsupported)\n", spec.name.c_str());
                n_fail++;
            }
            continue;
        }
        const solos_check_stats st = solos_check_compare(c, got);
        worst_rel = std::fmax(worst_rel, st.max_rel);
        worst_cos = std::fmin(worst_cos, st.cosine);
        printf("%s  %s  rel %.3e cos %.8f%s%s\n", st.pass ? "PASS" : "FAIL", spec.name.c_str(), st.max_rel, st.cosine,
            st.n_differ == 0 ? " bit-equal" : "", st.finite ? "" : " NOT FINITE");
        (st.pass ? n_pass : n_fail)++;
        fflush(stdout);
    }
    printf("\n%d case(s): %d PASS, %d FAIL, %d SKIP; worst rel %.3e (bar <= %.0e), worst cos %.8f (bar >= %.4f)\n",
        n_pass + n_fail + n_skip, n_pass, n_fail, n_skip, worst_rel, SOLOS_CHECK_MAX_REL, worst_cos, SOLOS_CHECK_MIN_COS);
    return n_fail;
}
