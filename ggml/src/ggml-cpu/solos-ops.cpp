// The SOLOS operations on the CPU backend. No dense weight is ever built.
//
// Two paths, one result (within the bounds solos-simd.h states):
//   optimized   the vectorized kernels of solos-simd.cpp; SOLOS_MUL_MAT_ID groups the routed (token, expert) pairs
//               by expert, so every thread decodes a tile once and applies it to all the tile's tokens;
//   reference   the plain C kernels of ggml-solos.c, threaded as the fork first ran them. Taken on a CPU without
//               AVX2 + FMA + F16C, and anywhere under GGML_SOLOS_REFERENCE=1 (the comparison the tests make).
// The optimized path hands out chunks of rows (or rank rows, or blocks of 128) from the threadpool's shared counter,
// as the mainline MUL_MAT does, so a slower core takes fewer. NanoQuant has two stages that meet at a barrier (the
// first fills z, which every thread reads in the second). EXL3's first stage is the rotated input: for the few
// columns of a generation step every thread computes its own copy, for more columns the threads fill a shared one.
//
// Barriers are counted here on purpose. ggml's barrier waits by spinning (ggml-cpu.c), so when a thread of the
// pool is off its core every other thread waits a scheduler slice at each one. An EXL3 product has ONE inside the
// operation (the counter of its chunks), as the mainline MUL_MAT has.

#include "solos-ops.h"

#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "ggml-solos.h"
#include "solos-simd.h"

#include <cstdlib>
#include <cstring>

static inline void solos_slice(int64_t n, int ith, int nth, int64_t & i0, int64_t & i1) {
    i0 = n * ith / nth;
    i1 = n * (ith + 1) / nth;
}

static inline int64_t solos_n_cols(const ggml_tensor * x) {
    return x->ne[1] * x->ne[2] * x->ne[3];
}

static inline size_t solos_pad64(size_t n) {
    return (n + 63) & ~(size_t) 63;
}

static bool solos_reference() {
    static const bool value = [] {
        const char * v = getenv("GGML_SOLOS_REFERENCE");
        return !ggml_solos_simd_available() || (v != nullptr && v[0] != '\0' && v[0] != '0');
    }();
    return value;
}

static ggml_solos_tile solos_shape_of(const ggml_solos_params & p) {
    ggml_solos_tile tile = {};
    tile.mode = p.mode;
    tile.out  = p.out;
    tile.in   = p.in;
    tile.p0   = p.p0;
    tile.p1   = p.p1;
    tile.p2   = p.p2;
    return tile;
}

// ---- the work buffer -----------------------------------------------------------------------------------------------
// optimized SOLOS_MUL_MAT:    per thread [x pointers | y pointers | scratch], then z (shared)
// optimized SOLOS_MUL_MAT_ID: [tile starts | x pointers | y pointers] and z (shared), then per thread [scratch]
// z: NanoQuant's stage-1 result, or EXL3's rotated input (ggml_solos_simd_trellis_x_size) where the threads share it

struct solos_layout {
    size_t thread_bytes;   // one thread's region
    size_t pointer_bytes;  // one pointer array (n_cols or n_pairs entries), padded
    size_t head_bytes;     // SOLOS_MUL_MAT_ID: the tile starts, the count of routed tiles, the routed tiles
    size_t z_floats;
    size_t total;
};

// floats of z one column of SOLOS_MUL_MAT_ID takes: the tiles' columns lie one after another in z, each tile's
// stage reads its own range. EXL3: the stream layout's 2 in per column, which also holds the wide layout
// (pad8(n) in <= 2 n in wherever the wide layout is used: more than eight columns).
static size_t solos_z_per_col(const ggml_solos_tile & shape) {
    if (shape.mode == GGML_SOLOS_SIGN) {
        return (size_t) ggml_solos_sign_z_size(&shape);
    }
    return shape.mode == GGML_SOLOS_TRELLIS ? 2 * (size_t) shape.in : 0;
}

static solos_layout solos_layout_of(const struct ggml_tensor * node, const ggml_solos_params & p, int n_tasks) {
    const ggml_solos_tile shape = solos_shape_of(p);
    const size_t scratch = solos_pad64(ggml_solos_simd_scratch(&shape) * sizeof(float));
    solos_layout l = {};
    if (node->op == GGML_OP_SOLOS_MUL_MAT) {
        const size_t n_cols = (size_t) solos_n_cols(node->src[0]);
        l.pointer_bytes = solos_pad64(n_cols * sizeof(void *));
        l.thread_bytes  = 2 * l.pointer_bytes + scratch;
        if (p.mode != GGML_SOLOS_TRELLIS) {
            l.z_floats = n_cols * solos_z_per_col(shape);
        } else if (n_cols > GGML_SOLOS_SIMD_TRELLIS_STREAM_COLS) {
            l.z_floats = ggml_solos_simd_trellis_x_size(&shape, (int64_t) n_cols);
        }
        l.total         = 64 + (size_t) n_tasks * l.thread_bytes + solos_pad64(l.z_floats * sizeof(float));
    } else {
        const size_t n_pairs = (size_t) (node->src[1]->ne[0] * node->src[1]->ne[1]);
        l.pointer_bytes = solos_pad64(n_pairs * sizeof(void *));
        l.head_bytes    = solos_pad64((2 * (size_t) p.n_tiles + 2) * sizeof(int64_t));
        l.thread_bytes  = scratch;
        l.z_floats      = n_pairs * solos_z_per_col(shape);
        l.total         = 64 + l.head_bytes + 2 * l.pointer_bytes + solos_pad64(l.z_floats * sizeof(float))
                        + (size_t) n_tasks * l.thread_bytes;
    }
    return l;
}

static size_t solos_reference_work_size(const struct ggml_tensor * node, const ggml_solos_params & p, int n_tasks) {
    const ggml_solos_tile tile = solos_shape_of(p);
    size_t floats = 0;
    if (node->op == GGML_OP_SOLOS_MUL_MAT) {
        const int64_t n_cols = solos_n_cols(node->src[0]);
        if (p.mode == GGML_SOLOS_SIGN) {
            floats = (size_t) n_tasks * p.in + (size_t) n_cols * ggml_solos_sign_z_size(&tile);
        } else if (p.mode == GGML_SOLOS_TRELLIS) {
            floats = (size_t) n_cols * p.in;
        } else {
            floats = (size_t) n_tasks * p.in;
        }
    } else {
        floats = (size_t) n_tasks * ggml_solos_scratch_size(&tile, 1);
    }
    return floats * sizeof(float) + 64;
}

size_t ggml_solos_work_size(const struct ggml_tensor * node, int n_tasks) {
    if (node->op != GGML_OP_SOLOS_MUL_MAT && node->op != GGML_OP_SOLOS_MUL_MAT_ID) {
        return 64;
    }
    ggml_solos_params p;
    ggml_solos_get_params(node, &p);
    const size_t reference = solos_reference_work_size(node, p, n_tasks);
    const size_t optimized = solos_layout_of(node, p, n_tasks).total;
    return reference > optimized ? reference : optimized;
}

static inline char * solos_work_base(const struct ggml_compute_params * params) {
    return (char *) solos_pad64((size_t) (uintptr_t) params->wdata);
}

// ---- SOLOS_MUL_MAT -------------------------------------------------------------------------------------------------

static void solos_mul_mat_reference(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];

    ggml_solos_tile tile;
    ggml_solos_tile_of(dst, 1, 0, &tile);

    const int ith = params->ith, nth = params->nth;
    const int64_t n_cols = solos_n_cols(x);
    const float * xd = (const float *) x->data;
    float * yd = (float *) dst->data;
    float * wdata = (float *) params->wdata;

    if (tile.mode == GGML_SOLOS_SIGN) {
        // stage 1: rank rows of z (shared); stage 2: output rows
        float * colbuf = wdata + (size_t) ith * tile.in;
        float * z = wdata + (size_t) nth * tile.in;
        int64_t k0, k1, r0, r1;
        solos_slice(tile.p0, ith, nth, k0, k1);
        ggml_solos_sign_stage1(&tile, xd, tile.in, n_cols, z, k0, k1, colbuf);
        ggml_barrier(params->threadpool);
        solos_slice(tile.out, ith, nth, r0, r1);
        ggml_solos_sign_stage2(&tile, z, n_cols, yd, tile.out, r0, r1);
        return;
    }
    if (tile.mode == GGML_SOLOS_TRELLIS) {
        // stage 1: the input rotation, by columns (shared); stage 2: output blocks of 128 rows
        int64_t c0, c1, b0, b1;
        solos_slice(n_cols, ith, nth, c0, c1);
        ggml_solos_trellis_rotate_in(&tile, xd, tile.in, wdata, c0, c1);
        ggml_barrier(params->threadpool);
        solos_slice(tile.out / 128, ith, nth, b0, b1);
        ggml_solos_trellis_blocks(&tile, wdata, n_cols, yd, tile.out, b0, b1);
        return;
    }
    int64_t r0, r1;
    solos_slice(tile.out, ith, nth, r0, r1);
    ggml_solos_rows_matmul(&tile, xd, tile.in, n_cols, yd, tile.out, r0, r1, wdata + (size_t) ith * tile.in);
}

static inline int solos_n_stages(int mode) {
    return mode == GGML_SOLOS_SIGN ? 2 : 1;
}

// The units one stage of a tile splits into: rank rows (NanoQuant stage 1), output rows. (EXL3: solos_trellis_*.)
static int64_t solos_stage_units(const ggml_solos_tile & tile, bool second) {
    if (tile.mode == GGML_SOLOS_SIGN) {
        return second ? tile.out : tile.p0;
    }
    return tile.out;
}

// units per chunk: about eight chunks per thread, whole kernel row blocks
static int64_t solos_chunk_units(int64_t units, int nth) {
    if (nth == 1) {
        return units;
    }
    const int64_t chunk = (units / (8 * (int64_t) nth) + 7) & ~(int64_t) 7;
    return chunk < 16 ? 16 : chunk;
}

// units [i0, i1) of one stage of one tile on `n_cols` columns; z is shared by the threads (NanoQuant)
static void solos_tile_range(
        const ggml_solos_tile & tile, bool second,
        const float * const * xp, float * const * yp, int64_t n_cols, float * z, float * scratch,
        int64_t i0, int64_t i1) {
    if (tile.mode == GGML_SOLOS_SIGN) {
        if (!second) {
            ggml_solos_simd_sign_stage1(&tile, xp, n_cols, z, i0, i1, scratch);
        } else {
            ggml_solos_simd_sign_stage2(&tile, z, n_cols, yp, i0, i1, scratch);
        }
    } else {
        ggml_solos_simd_rows(&tile, xp, yp, n_cols, i0, i1, scratch);
    }
}

// run(chunk) for every chunk in [0, n_chunks): each thread starts with its own index and then takes the next free
// one. `first`: no chunk loop ran before in this operation (otherwise every thread must leave that loop before the
// counter is set again).
// the chunk loop alone: the counter holds `nth` and every thread knows it (a barrier since thread 0 set it)
template <typename F>
static void solos_chunks(const struct ggml_compute_params * params, int64_t n_chunks, F && run) {
    int64_t chunk = params->ith;
    while (chunk < n_chunks) {
        run(chunk);
        if (params->nth >= n_chunks) {
            break;
        }
        chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
    }
}

template <typename F>
static void solos_parallel(const struct ggml_compute_params * params, int64_t n_chunks, bool first, F && run) {
    if (!first) {
        ggml_barrier(params->threadpool);
    }
    if (params->ith == 0) {
        ggml_threadpool_chunk_set(params->threadpool, params->nth);
    }
    ggml_barrier(params->threadpool);
    solos_chunks(params, n_chunks, run);
}

void ggml_compute_forward_solos_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));

    if (solos_reference()) {
        solos_mul_mat_reference(params, dst);
        return;
    }

    ggml_solos_params p;
    ggml_solos_get_params(dst, &p);
    ggml_solos_tile tile;
    ggml_solos_tile_of(dst, 1, 0, &tile);

    const int ith = params->ith, nth = params->nth;
    const int64_t n_cols = solos_n_cols(x);
    const solos_layout l = solos_layout_of(dst, p, nth);
    GGML_ASSERT(params->wsize >= l.total);

    char * base = solos_work_base(params);
    char * mine = base + (size_t) ith * l.thread_bytes;
    const float ** xp = (const float **) mine;
    float ** yp = (float **) (mine + l.pointer_bytes);
    float * scratch = (float *) (mine + 2 * l.pointer_bytes);
    float * z = (float *) (base + (size_t) nth * l.thread_bytes);

    for (int64_t c = 0; c < n_cols; ++c) {
        xp[c] = (const float *) x->data + c * tile.in;
        yp[c] = (float *) dst->data + c * tile.out;
    }
    if (tile.mode == GGML_SOLOS_TRELLIS) {
        // Thread 0 sets the counter of the output blocks first; the rotation takes no chunk; ONE barrier.
        if (ith == 0) {
            ggml_threadpool_chunk_set(params->threadpool, nth);
        }
        const float * xs = z;
        if (n_cols <= GGML_SOLOS_SIMD_TRELLIS_STREAM_COLS) {
            ggml_solos_simd_trellis_rotate(&tile, xp, n_cols, scratch, 0, tile.in / 128);   // this thread's own copy
            xs = scratch;
        } else {
            int64_t j0, j1;
            solos_slice(tile.in / 128, ith, nth, j0, j1);
            ggml_solos_simd_trellis_rotate(&tile, xp, n_cols, z, j0, j1);
        }
        ggml_barrier(params->threadpool);                    // the counter is set (and the shared input complete)
        solos_chunks(params, tile.out / 128, [&](int64_t b) {
            ggml_solos_simd_trellis(&tile, xs, yp, n_cols, b, b + 1);
        });
        return;
    }
    const int n_stages = solos_n_stages(tile.mode);
    for (int stage = 0; stage < n_stages; ++stage) {
        const int64_t units = solos_stage_units(tile, stage == n_stages - 1);
        const int64_t per = solos_chunk_units(units, nth);
        solos_parallel(params, (units + per - 1) / per, stage == 0, [&](int64_t chunk) {
            const int64_t i0 = chunk * per, i1 = i0 + per < units ? i0 + per : units;
            solos_tile_range(tile, stage == n_stages - 1, xp, yp, n_cols, z, scratch, i0, i1);
        });
    }
}

// ---- SOLOS_MUL_MAT_ID ----------------------------------------------------------------------------------------------

static void solos_mul_mat_id_reference(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * x   = dst->src[0];
    const ggml_tensor * ids = dst->src[1];
    const ggml_tensor * map = dst->src[2];

    ggml_solos_params p;
    ggml_solos_get_params(dst, &p);

    const int ith = params->ith, nth = params->nth;
    const int64_t n_ids    = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    const int64_t n_expert = map->ne[1];
    const int32_t * map_data = (const int32_t *) map->data;

    ggml_solos_tile probe;
    ggml_solos_tile_of(dst, 3, 0, &probe);
    const size_t scratch_floats = (size_t) ggml_solos_scratch_size(&probe, 1);
    float * scratch = (float *) params->wdata + (size_t) ith * scratch_floats;

    for (int64_t pair = ith; pair < n_ids * n_tokens; pair += nth) {
        const int64_t e = pair % n_ids;
        const int64_t t = pair / n_ids;
        const int32_t id = *(const int32_t *) ((const char *) ids->data + t * ids->nb[1] + e * ids->nb[0]);
        float * y = (float *) dst->data + (size_t) (t * n_ids + e) * p.out;
        if (id < 0 || id >= n_expert || map_data[2 * id] != p.group) {
            memset(y, 0, (size_t) p.out * sizeof(float));      // an expert of another group: that node adds it
            continue;
        }
        const int32_t slot = map_data[2 * id + 1];
        GGML_ASSERT(slot >= 0 && slot < p.n_tiles);
        ggml_solos_tile tile;
        ggml_solos_tile_of(dst, 3, slot, &tile);
        const float * xc = (const float *) ((const char *) x->data + (e % x->ne[1]) * x->nb[1] + t * x->nb[2]);
        ggml_solos_forward(&tile, xc, tile.in, 1, y, tile.out, scratch);
    }
}

void ggml_compute_forward_solos_mul_mat_id(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * x   = dst->src[0];
    const ggml_tensor * ids = dst->src[1];
    const ggml_tensor * map = dst->src[2];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float));

    if (solos_reference()) {
        solos_mul_mat_id_reference(params, dst);
        return;
    }

    ggml_solos_params p;
    ggml_solos_get_params(dst, &p);

    const int ith = params->ith, nth = params->nth;
    const int64_t n_ids    = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    const int64_t n_expert = map->ne[1];
    const int32_t * map_data = (const int32_t *) map->data;
    const solos_layout l = solos_layout_of(dst, p, nth);
    GGML_ASSERT(params->wsize >= l.total);

    char * base = solos_work_base(params);
    int64_t * start = (int64_t *) base;                      // start[s] .. start[s + 1]: the pairs routed to tile s
    int64_t * n_used = start + p.n_tiles + 1;                // the count of tiles with a routed pair, then the tiles
    int64_t * used = n_used + 1;
    const float ** xp = (const float **) (base + l.head_bytes);
    float ** yp = (float **) (base + l.head_bytes + l.pointer_bytes);
    float * z = (float *) (base + l.head_bytes + 2 * l.pointer_bytes);
    float * scratch = (float *) ((char *) z + solos_pad64(l.z_floats * sizeof(float)) + (size_t) ith * l.thread_bytes);

    if (ith == 0) {
        // group the routed pairs by tile (the mainline MUL_MAT_ID groups its rows the same way)
        auto slot_of = [&](int64_t t, int64_t e) -> int32_t {
            const int32_t id = *(const int32_t *) ((const char *) ids->data + t * ids->nb[1] + e * ids->nb[0]);
            if (id < 0 || id >= n_expert || map_data[2 * id] != p.group) {
                return -1;                                  // an expert of another group: that node adds it
            }
            const int32_t slot = map_data[2 * id + 1];
            GGML_ASSERT(slot >= 0 && slot < p.n_tiles);
            return slot;
        };
        memset(start, 0, ((size_t) p.n_tiles + 1) * sizeof(int64_t));
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t e = 0; e < n_ids; ++e) {
                const int32_t slot = slot_of(t, e);
                if (slot >= 0) {
                    ++start[slot + 1];
                } else {
                    memset((float *) dst->data + (size_t) (t * n_ids + e) * p.out, 0, (size_t) p.out * sizeof(float));
                }
            }
        }
        for (int32_t s = 0; s < p.n_tiles; ++s) {
            start[s + 1] += start[s];                       // start[s + 1]: the end of tile s
        }
        const int64_t total = start[p.n_tiles];
        // fill every tile's range from its end: each end walks down to the range's first pair
        for (int64_t t = n_tokens - 1; t >= 0; --t) {
            for (int64_t e = n_ids - 1; e >= 0; --e) {
                const int32_t slot = slot_of(t, e);
                if (slot < 0) {
                    continue;
                }
                const int64_t at = --start[slot + 1];
                xp[at] = (const float *) ((const char *) x->data + (e % x->ne[1]) * x->nb[1] + t * x->nb[2]);
                yp[at] = (float *) dst->data + (size_t) (t * n_ids + e) * p.out;
            }
        }
        for (int32_t s = 0; s < p.n_tiles; ++s) {
            start[s] = start[s + 1];                        // back to: start[s] the first pair of tile s
        }
        start[p.n_tiles] = total;
        n_used[0] = 0;
        for (int32_t s = 0; s < p.n_tiles; ++s) {
            if (start[s + 1] > start[s]) {
                used[n_used[0]++] = s;
            }
        }
    }

    if (ith == 0 && p.mode == GGML_SOLOS_TRELLIS) {
        ggml_threadpool_chunk_set(params->threadpool, nth);  // for the output blocks: the rotation takes no chunk
    }

    ggml_barrier(params->threadpool);                        // the groups are thread 0's: every thread reads them from here

    const ggml_solos_tile shape = solos_shape_of(p);
    const int n_stages = solos_n_stages(p.mode);
    const int64_t zs = (int64_t) solos_z_per_col(shape);
    if (p.mode == GGML_SOLOS_TRELLIS) {
        // the rotated inputs of every routed tile, shared (a tile's columns lie at z + first * zs): each thread takes
        // its slice of the (tile, block of 128 inputs) units; then ONE barrier and the output blocks
        const int64_t blocks_in = shape.in / 128, blocks_out = shape.out / 128;
        int64_t u0, u1;
        solos_slice(n_used[0] * blocks_in, ith, nth, u0, u1);
        while (u0 < u1) {
            const int64_t s = used[u0 / blocks_in];
            const int64_t j0 = u0 % blocks_in;
            const int64_t j1 = j0 + (u1 - u0) < blocks_in ? j0 + (u1 - u0) : blocks_in;
            ggml_solos_tile tile;
            ggml_solos_tile_of(dst, 3, s, &tile);
            const int64_t first = start[s];
            ggml_solos_simd_trellis_rotate(&tile, xp + first, start[s + 1] - first, z + first * zs, j0, j1);
            u0 += j1 - j0;
        }
        ggml_barrier(params->threadpool);
        solos_chunks(params, n_used[0] * blocks_out, [&](int64_t chunk) {
            const int64_t s = used[chunk / blocks_out];
            const int64_t b = chunk % blocks_out;
            ggml_solos_tile tile;
            ggml_solos_tile_of(dst, 3, s, &tile);
            const int64_t first = start[s];
            ggml_solos_simd_trellis(&tile, z + first * zs, yp + first, start[s + 1] - first, b, b + 1);
        });
        return;
    }
    for (int stage = 0; stage < n_stages; ++stage) {
        const int64_t units = solos_stage_units(shape, stage == n_stages - 1);
        const int64_t per = solos_chunk_units(units, nth);
        const int64_t per_tile = (units + per - 1) / per;
        solos_parallel(params, n_used[0] * per_tile, stage == 0, [&](int64_t chunk) {
            const int64_t s = used[chunk / per_tile];
            const int64_t i0 = (chunk % per_tile) * per, i1 = i0 + per < units ? i0 + per : units;
            ggml_solos_tile tile;
            ggml_solos_tile_of(dst, 3, s, &tile);
            const int64_t first = start[s];
            solos_tile_range(tile, stage == n_stages - 1, xp + first, yp + first, start[s + 1] - first, z + first * zs, scratch,
                             i0, i1);
        });
    }
}

// ---- SOLOS_GET_ROWS ------------------------------------------------------------------------------------------------

void ggml_compute_forward_solos_get_rows(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * ids = dst->src[0];

    ggml_solos_tile tile;
    ggml_solos_tile_of(dst, 1, 0, &tile);

    const bool reference = solos_reference();
    int64_t i0, i1;
    solos_slice(ids->ne[0], params->ith, params->nth, i0, i1);
    for (int64_t i = i0; i < i1; ++i) {
        const int32_t r = *(const int32_t *) ((const char *) ids->data + i * ids->nb[0]);
        float * row = (float *) dst->data + (size_t) i * tile.in;
        // EXL3 lookups: a negative id (another group's row) or a row of another class decodes to zeros
        if (tile.mode == GGML_SOLOS_TRELLIS) {
            ggml_solos_trellis_decode_row(&tile, r, row);
            continue;
        }
        if (tile.mode == GGML_SOLOS_TRELLIS_TABLE) {
            ggml_solos_table_decode_row(&tile, r, row);
            continue;
        }
        GGML_ASSERT(r >= 0 && r < tile.out);
        if (reference) {
            ggml_solos_decode_row(&tile, r, row);
        } else {
            ggml_solos_simd_decode_row(&tile, r, row);
        }
    }
}
