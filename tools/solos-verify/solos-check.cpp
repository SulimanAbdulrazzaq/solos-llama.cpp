#include "solos-check.h"

#include "../../src/llama-model.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml-solos.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

const int64_t N_COLS = 3;     // columns of the random input (tokens)

// A tile of at most this many weights is ALSO decoded whole by ggml_solos_decode_dense, and the rows the check builds
// block by block must equal it bit for bit (every tile of the fixtures; the small tiles of a real model).
const int64_t WHOLE_DECODE_MAX = (int64_t) 1 << 22;

double seconds_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct checker {
    checker(const llama_model * model, int n_threads, double tolerance, solos_check_report & report) :
        model(model), n_threads(n_threads < 1 ? 1 : n_threads), tolerance(tolerance), report(report) {}

    const llama_model *  model;
    int                  n_threads;   // of the dense side too: blocks of rows, one per thread at a time
    double               tolerance;
    solos_check_report & report;

    std::vector<ggml_backend_ptr> backends;
    ggml_backend_sched_ptr        sched;
    std::mt19937                  rng { 20261114 };

    // tensors that live in a device buffer, copied to the host for the dense decode (cleared per weight)
    std::deque<std::vector<uint8_t>> copies;
    std::unordered_map<const ggml_tensor *, const uint8_t *> host;
};

void table_error(checker & c, const std::string & name, const char * fmt, ...) {
    char text[512];
    va_list args;
    va_start(args, fmt);
    vsnprintf(text, sizeof(text), fmt, args);
    va_end(args);
    printf("llama-solos-verify: check: TABLE %s: %s\n", name.c_str(), text);
    c.report.table_errors++;
}

const uint8_t * host_bytes(checker & c, const ggml_tensor * t) {
    if (t->buffer == nullptr || ggml_backend_buffer_is_host(t->buffer)) {
        return (const uint8_t *) t->data;
    }
    const auto it = c.host.find(t);
    if (it != c.host.end()) {
        return it->second;
    }
    c.copies.emplace_back(ggml_nbytes(t));
    ggml_backend_tensor_get(t, c.copies.back().data(), 0, c.copies.back().size());
    return c.host[t] = c.copies.back().data();
}

// ---- table consistency ---------------------------------------------------------------------------------------------

struct unit_bytes {
    int64_t payload[GGML_SOLOS_MAX_PAYLOAD] = {};
    int64_t scales = 0;
    bool    known  = true;
};

// the bytes of ONE tile's tensors, from its mode and parameters (the layouts of ggml-solos.h)
unit_bytes expected_bytes(const llama_solos_unit & u) {
    unit_bytes b;
    b.known = ggml_solos_tile_bytes(&u.params, u.payload[0]->type, b.payload, &b.scales);   // the loader's own rule
    return b;
}

bool check_unit_table(checker & c, const std::string & name, const llama_solos_unit & u) {
    const ggml_solos_params & p = u.params;
    const int errors_before = c.report.table_errors;
    ggml_solos_params factor;
    if (p.mode == GGML_SOLOS_FTRELLIS && !ggml_solos_ftrellis_factor_params(&p, 0, &factor)) {
        table_error(c, name, "tile '%s' is ftrellis with %d x %d, rank %d, p1 %d, p2 %d: not a Factored Trellis tile",
            u.base.c_str(), p.out, p.in, p.p0, p.p1, p.p2);
        return false;
    }
    const unit_bytes want = expected_bytes(u);
    if (!want.known) {
        table_error(c, name, "tile '%s' has the mode %d, which this check has no size rule for", u.base.c_str(), p.mode);
        return false;
    }
    if (p.mode == GGML_SOLOS_TRELLIS && (p.in % 128 != 0 || p.out % 128 != 0 || p.p0 < 2)) {
        table_error(c, name, "tile '%s' is exl3 with %d x %d, 2 K = %d", u.base.c_str(), p.out, p.in, p.p0);
    }
    for (int i = 0; i < p.n_payload; ++i) {
        const int64_t have = (int64_t) ggml_nbytes(u.payload[i]);
        if (have != p.n_tiles * want.payload[i]) {
            table_error(c, name, "tile '%s' payload %d holds %lld bytes; %d tile(s) of mode %s, %d x %d need %lld",
                u.base.c_str(), i, (long long) have, p.n_tiles, ggml_solos_mode_name(p.mode), p.out, p.in,
                (long long) (p.n_tiles * want.payload[i]));
        }
    }
    const int64_t have_scales = u.scales ? (int64_t) ggml_nbytes(u.scales) : 0;
    if (have_scales != p.n_tiles * want.scales) {
        table_error(c, name, "tile '%s' scales hold %lld bytes; mode %s, %d x %d needs %lld", u.base.c_str(),
            (long long) have_scales, ggml_solos_mode_name(p.mode), p.out, p.in, (long long) (p.n_tiles * want.scales));
    }
    return c.report.table_errors == errors_before;
}

bool check_fused_table(checker & c, const std::string & name, const llama_solos_weight & w) {
    const int errors_before = c.report.table_errors;
    int64_t row = 0;
    for (const auto & u : w.units) {
        if ((int64_t) u.row0 != row) {
            table_error(c, name, "member '%s' starts at row %u; the members before it end at row %lld",
                u.base.c_str(), u.row0, (long long) row);
        }
        if (u.params.in != w.units.front().params.in) {
            table_error(c, name, "member '%s' reads %d inputs, the first member %d", u.base.c_str(), u.params.in,
                w.units.front().params.in);
        }
        row += u.params.out;
    }
    return c.report.table_errors == errors_before;
}

// the logical shape of a unit: an exl3_parts expert part stands for its whole group's weight
int64_t unit_out(const llama_solos_unit & u) { return u.sub < 0 || u.sub_cols ? u.params.out : u.n_full; }
int64_t unit_in(const llama_solos_unit & u)  { return u.sub < 0 || !u.sub_cols ? u.params.in : u.n_full; }

bool check_expert_table(checker & c, const std::string & name, const llama_solos_weight & w) {
    const int errors_before = c.report.table_errors;
    if (w.map == nullptr || w.map->type != GGML_TYPE_I32 || w.map->ne[0] != 2) {
        table_error(c, name, "the expert map is not an I32 [2, n_expert] tensor");
        return false;
    }
    std::map<int, const llama_solos_unit *> by_group;
    std::map<int, int> routed;
    for (const auto & u : w.units) {
        by_group[u.params.group] = &u;
        const auto & f = w.units.front();
        if (unit_in(u) != unit_in(f) || unit_out(u) != unit_out(f)) {
            table_error(c, name, "group %d is %lld x %lld, group %d is %lld x %lld", u.params.group, (long long) unit_out(u),
                (long long) unit_in(u), f.params.group, (long long) unit_out(f), (long long) unit_in(f));
        }
    }
    const int32_t * map = (const int32_t *) host_bytes(c, w.map);
    std::set<std::pair<int, int>> seen;
    for (int64_t e = 0; e < w.map->ne[1]; ++e) {
        const int group = map[2 * e], slot = map[2 * e + 1];
        const auto it = by_group.find(group);
        if (it == by_group.end() || slot < 0 || slot >= it->second->params.n_tiles) {
            table_error(c, name, "expert %lld is mapped to group %d slot %d, which does not exist", (long long) e, group, slot);
        } else if (!seen.insert({ group, slot }).second) {
            table_error(c, name, "group %d slot %d serves two experts", group, slot);
        }
        routed[group]++;
    }
    for (const auto & [group, unit] : by_group) {
        if (routed[group] != unit->params.n_tiles) {
            table_error(c, name, "group %d stacks %d tile(s) but the map sends %d expert(s) to it", group,
                unit->params.n_tiles, routed[group]);
        }
    }
    return c.report.table_errors == errors_before;
}

// ---- the packed kernels against the dense decode -------------------------------------------------------------------

ggml_solos_tile tile_view(checker & c, const llama_solos_unit & u, int64_t slot) {
    const ggml_solos_params & p = u.params;
    ggml_solos_tile t = {};
    t.mode = p.mode; t.out = p.out; t.in = p.in; t.p0 = p.p0; t.p1 = p.p1; t.p2 = p.p2;
    for (int i = 0; i < p.n_payload; ++i) {
        t.payload[i] = host_bytes(c, u.payload[i]) + slot * (ggml_nbytes(u.payload[i]) / p.n_tiles);
    }
    t.native_type = u.payload[0]->type;
    if (u.scales) {
        t.scales = host_bytes(c, u.scales) + slot * (ggml_nbytes(u.scales) / p.n_tiles);
    }
    if (u.extra) {
        t.extra = host_bytes(c, u.extra);
    }
    return t;
}

// body(thread, i) for i in [0, n) on n_threads threads, each taking the next free i
template <typename F>
void parallel_blocks(int n_threads, int64_t n, F && body) {
    std::atomic<int64_t> next { 0 };
    auto work = [&](int thread) {
        for (int64_t i = next.fetch_add(1); i < n; i = next.fetch_add(1)) {
            body(thread, i);
        }
    };
    std::vector<std::thread> pool;
    const int n_used = (int) std::min<int64_t>(n_threads, n);
    for (int t = 1; t < n_used; ++t) {
        pool.emplace_back(work, t);
    }
    work(0);
    for (auto & t : pool) {
        t.join();
    }
}

// in-place 128-point Walsh-Hadamard transform (Sylvester order), not normalized: ggml-solos.c's butterflies
void fwht128(float * v, int64_t stride) {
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

float f16_at(const uint8_t * p, int64_t i) {
    ggml_fp16_t h;
    memcpy(&h, p + 2 * i, sizeof(h));
    return ggml_fp16_to_fp32(h);
}

// The rows a tile's dense weight is built in: a row mode decodes any row on its own, an EXL3 tile any block of 128
// rows (its output Hadamard mixes the rows of one block only). 0: the mode decodes whole (NanoQuant).
int64_t dense_block_rows(const ggml_solos_tile & tile) {
    if (ggml_solos_mode_is_row(tile.mode)) {
        return 64;
    }
    return tile.mode == GGML_SOLOS_TRELLIS && tile.in % 128 == 0 && tile.out % 128 == 0 ? 128 : 0;
}

// Rows [r0, r0 + n) of the dense weight, w[(r - r0) * in + j], with the arithmetic of ggml_solos_decode_dense
// operation for operation (the reference decoders ggml_solos_decode_row and ggml_solos_exl3_tile, the same
// butterflies, the same products): the bits are those of the whole decode.
// Rows [r0, r0 + n) (whole 128-row blocks) of an EXL3 matrix whose trellis has tn_count tile columns, with the input
// scales `suh` (in values) and the output scales svh[r] (f16 at svh + 2 r): ggml_solos_decode_dense's arithmetic.
void dense_exl3_rows(const uint16_t * trellis, int64_t tn_count, int64_t in, int k2, int codebook, const uint8_t * suh,
        const uint8_t * svh, int64_t r0, int64_t n, float * w);

void dense_rows(const ggml_solos_tile & tile, int64_t r0, int64_t n, float * w) {
    const int64_t in = tile.in;
    if (tile.mode != GGML_SOLOS_TRELLIS) {
        for (int64_t i = 0; i < n; ++i) {
            ggml_solos_decode_row(&tile, r0 + i, w + i * in);
        }
        return;
    }
    dense_exl3_rows((const uint16_t *) tile.payload[0], tile.out / 16, in, tile.p0, tile.p1, tile.scales,
        tile.scales + 2 * in, r0, n, w);
}

void dense_exl3_rows(const uint16_t * trellis, int64_t tn_count, int64_t in, int k2, int codebook, const uint8_t * suh,
        const uint8_t * svh, int64_t r0, int64_t n, float * w) {
    const int64_t tk_count = in / 16;
    const int64_t words = 8 * (int64_t) k2;
    float values[256];
    for (int64_t tk = 0; tk < tk_count; ++tk) {
        for (int64_t q = 0; q < n / 16; ++q) {
            ggml_solos_exl3_tile(trellis + (tk * tn_count + r0 / 16 + q) * words, k2, codebook, values);
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                    w[(q * 16 + c) * in + tk * 16 + r] = values[r * 16 + c];
                }
            }
        }
    }
    for (int64_t i = 0; i < n; ++i) {                       // H on the input side: along k, contiguous
        for (int64_t b = 0; b < in; b += 128) {
            fwht128(w + i * in + b, 1);
        }
    }
    for (int64_t k = 0; k < in; ++k) {                      // H on the output side: along n, inside each block of 128
        for (int64_t b = 0; b < n; b += 128) {
            fwht128(w + b * in + k, in);
        }
    }
    for (int64_t i = 0; i < n; ++i) {
        const float s_out = f16_at(svh, r0 + i);
        for (int64_t k = 0; k < in; ++k) {
            w[i * in + k] *= f16_at(suh, k) * s_out * (1.0f / 128.0f);
        }
    }
}

// want[c * want_stride + r] += sum_j w[r - r0, j] x[c * in + j] for the n rows in w, in double precision
void add_rows_product(const float * w, int64_t r0, int64_t n, int64_t in, const float * x, int64_t n_cols,
        double * want, int64_t want_stride) {
    for (int64_t i = 0; i < n; ++i) {
        const float * row = w + i * in;
        for (int64_t col = 0; col < n_cols; ++col) {
            const float * xc = x + col * in;
            double sum = 0.0;
            for (int64_t j = 0; j < in; ++j) {
                sum += (double) row[j] * xc[j];
            }
            want[col * want_stride + r0 + i] += sum;
        }
    }
}

// want[c * want_stride + r] += sum_j W[r, j] x[c * in + j], in double precision. The dense weight is never held
// whole (the head of a 27B model is 5 GB dense): the threads build it a block of rows at a time.
bool add_tile_product(checker & c, const std::string & name, const std::string & base, const ggml_solos_tile & tile,
        const float * x, int64_t n_cols, double * want, int64_t want_stride);

bool add_dense_product(checker & c, const std::string & name, const llama_solos_unit & u, int64_t slot, const float * x,
        int64_t n_cols, double * want, int64_t want_stride) {
    const ggml_solos_tile tile = tile_view(c, u, slot);
    if (tile.mode == GGML_SOLOS_FTRELLIS) {
        // the Factored Trellis: A (B x) from each factor's own dense decode (rank x in, out x rank), in double; the
        // rank-wide vector is rounded to float32 between them as the packed path holds it. W = A B is not formed: on a
        // real model it would cost out x rank x in operations a tile.
        ggml_solos_tile b, a;
        if (!ggml_solos_ftrellis_factor(&tile, 0, &b) || !ggml_solos_ftrellis_factor(&tile, 1, &a)) {
            return false;
        }
        std::vector<double> z((size_t) (b.out * n_cols), 0.0);
        if (!add_tile_product(c, name, u.base + " (B)", b, x, n_cols, z.data(), b.out)) {
            return false;
        }
        std::vector<float> zf(z.begin(), z.end());
        if (!add_tile_product(c, name, u.base + " (A)", a, zf.data(), n_cols, want, want_stride)) {
            return false;
        }
        c.report.tiles++;
        return true;
    }
    if (!add_tile_product(c, name, u.base, tile, x, n_cols, want, want_stride)) {
        return false;
    }
    c.report.tiles++;
    return true;
}

bool add_tile_product(checker & c, const std::string & name, const std::string & base, const ggml_solos_tile & tile,
        const float * x, int64_t n_cols, double * want, int64_t want_stride) {
    const int64_t out = tile.out, in = tile.in;
    const int64_t rows = dense_block_rows(tile);
    std::vector<float> whole;
    if (rows == 0 || out * in <= WHOLE_DECODE_MAX) {
        whole.resize((size_t) out * in);
        if (!ggml_solos_decode_dense(&tile, whole.data())) {
            return false;
        }
    }
    if (rows == 0) {
        parallel_blocks(c.n_threads, out, [&](int, int64_t r) {
            add_rows_product(whole.data() + r * in, r, 1, in, x, n_cols, want, want_stride);
        });
        return true;
    }
    const int64_t n_blocks = (out + rows - 1) / rows;
    std::vector<std::vector<float>> buffers((size_t) std::min<int64_t>(c.n_threads, n_blocks));
    std::atomic<int64_t> differing { 0 };
    parallel_blocks(c.n_threads, n_blocks, [&](int thread, int64_t b) {
        std::vector<float> & w = buffers[(size_t) thread];
        w.resize((size_t) rows * in);
        const int64_t r0 = b * rows;
        const int64_t n = std::min(rows, out - r0);
        dense_rows(tile, r0, n, w.data());
        if (!whole.empty() && memcmp(w.data(), whole.data() + r0 * in, (size_t) (n * in) * sizeof(float)) != 0) {
            differing++;
        }
        add_rows_product(w.data(), r0, n, in, x, n_cols, want, want_stride);
    });
    if (differing > 0) {
        table_error(c, name, "tile '%s': %lld block(s) of rows decoded by the check differ from ggml_solos_decode_dense",
            base.c_str(), (long long) differing.load());
    }
    return true;
}

ggml_context_ptr graph_context() {
    ggml_init_params params = { ggml_tensor_overhead() * 512 + ggml_graph_overhead(), nullptr, true };
    return ggml_context_ptr(ggml_init(params));
}

bool run_graph(checker & c, ggml_context * ctx, ggml_tensor * result,
        const std::vector<std::pair<ggml_tensor *, const void *>> & feeds, std::vector<float> & got) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_set_output(result);
    ggml_build_forward_expand(gf, result);
    ggml_backend_sched_reset(c.sched.get());
    if (!ggml_backend_sched_alloc_graph(c.sched.get(), gf)) {
        return false;
    }
    for (const auto & [tensor, data] : feeds) {
        ggml_backend_tensor_set(tensor, data, 0, ggml_nbytes(tensor));
    }
    if (ggml_backend_sched_graph_compute(c.sched.get(), gf) != GGML_STATUS_SUCCESS) {
        return false;
    }
    got.resize((size_t) ggml_nelements(result));
    ggml_backend_tensor_get(result, got.data(), 0, ggml_nbytes(result));
    return true;
}

void compare(checker & c, const std::string & name, const std::vector<float> & got, const std::vector<double> & want) {
    double max_want = 0.0, max_err = 0.0;
    bool finite = got.size() == want.size();
    for (size_t i = 0; finite && i < got.size(); ++i) {
        finite = std::isfinite(got[i]);
        max_want = std::max(max_want, std::fabs(want[i]));
        max_err  = std::max(max_err, std::fabs((double) got[i] - want[i]));
    }
    const double relative = finite ? max_err / std::max(max_want, 1e-30) : INFINITY;
    if (!(relative <= c.tolerance)) {
        printf("llama-solos-verify: check: OVER %s: max |packed - dense| / max |dense| = %.3e (tolerance %.1e)\n",
            name.c_str(), relative, c.tolerance);
        c.report.over++;
    }
    if (relative > c.report.worst || c.report.worst_name.empty()) {
        c.report.worst      = relative;
        c.report.worst_name = name;
    }
}

std::vector<float> random_input(checker & c, int64_t n) {
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> x((size_t) n);
    for (float & v : x) {
        v = uniform(c.rng);
    }
    return x;
}

// one tile, or the members of a fused weight: y = W x through build_mm
bool check_matrix(checker & c, const std::string & name, const llama_solos_weight & w) {
    const int64_t in = w.units.front().params.in;
    int64_t out = 0;
    for (const auto & u : w.units) {
        out += u.params.out;
    }
    const std::vector<float> x = random_input(c, in * N_COLS);
    std::vector<double> want((size_t) out * N_COLS, 0.0);
    int64_t row = 0;
    for (const auto & u : w.units) {
        if (!add_dense_product(c, name, u, 0, x.data(), N_COLS, want.data() + row, out)) {
            table_error(c, name, "mode %s has no dense decoder", ggml_solos_mode_name(u.params.mode));
            return true;
        }
        row += u.params.out;
    }
    ggml_context_ptr ctx = graph_context();
    ggml_tensor * x_t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, in, N_COLS);
    ggml_set_input(x_t);
    ggml_tensor * y = c.model->solos.build_mm(ctx.get(), w, x_t);
    std::vector<float> got;
    if (!run_graph(c, ctx.get(), y, { { x_t, x.data() } }, got)) {
        return false;
    }
    compare(c, name, got, want);
    return true;
}

// expert slot `slot` of an exl3_parts group (the parts sharing `first`'s base): its parts' dense products placed by
// the group's gathers (the loader made them from the stored index)
bool add_parts_product(checker & c, const std::string & name, const llama_solos_weight & w, const llama_solos_unit & first,
        int64_t expert, int64_t slot, const float * x, int64_t n_cols, double * want, int64_t want_stride) {
    const int64_t in = unit_in(first), out = unit_out(first);
    if (first.sub_cols) {
        for (const auto & u : w.units) {
            if (u.base != first.base || u.sub < 0 || u.part != first.part) {
                continue;
            }
            const int32_t * cols = (const int32_t *) host_bytes(c, u.gather) + expert * u.params.in;
            std::vector<float> xg((size_t) (u.params.in * n_cols));
            for (int64_t col = 0; col < n_cols; ++col) {
                for (int64_t j = 0; j < u.params.in; ++j) {
                    xg[(size_t) (col * u.params.in + j)] = x[(size_t) (col * in + cols[j])];
                }
            }
            if (!add_dense_product(c, name, u, slot, xg.data(), n_cols, want, want_stride)) {
                return false;
            }
        }
        return true;
    }
    std::vector<double> st((size_t) ((first.kept + 1) * n_cols), 0.0);
    int64_t row = 0;
    for (const auto & u : w.units) {
        if (u.base != first.base || u.sub < 0 || u.part != first.part) {
            continue;
        }
        if (!add_dense_product(c, name, u, slot, x, n_cols, st.data() + row, first.kept + 1)) {
            return false;
        }
        row += u.params.out;
    }
    const int32_t * gather = (const int32_t *) host_bytes(c, first.gather) + expert * out;
    for (int64_t col = 0; col < n_cols; ++col) {
        for (int64_t i = 0; i < out; ++i) {
            want[col * want_stride + i] += st[(size_t) (col * (first.kept + 1) + gather[i])];
        }
    }
    return true;
}

// a layer's experts: every expert routed for every token through build_mm_id (the sum of the codec groups)
bool check_experts(checker & c, const std::string & name, const llama_solos_weight & w) {
    const int64_t in = unit_in(w.units.front()), out = unit_out(w.units.front());
    const int64_t n_expert = w.map->ne[1];
    const int32_t * map = (const int32_t *) host_bytes(c, w.map);
    const std::vector<float> x = random_input(c, in * N_COLS);
    std::vector<int32_t> ids((size_t) n_expert * N_COLS);
    std::vector<double> want((size_t) out * n_expert * N_COLS, 0.0);
    for (int64_t e = 0; e < n_expert; ++e) {
        const llama_solos_unit * unit = nullptr;
        for (const auto & u : w.units) {
            unit = u.params.group == map[2 * e] && u.sub <= 0 && unit == nullptr ? &u : unit;
        }
        // column t of expert e is at (t * n_expert + e) * out
        const bool ok = unit->sub >= 0 ?
            add_parts_product(c, name, w, *unit, e, map[2 * e + 1], x.data(), N_COLS, want.data() + e * out, n_expert * out) :
            add_dense_product(c, name, *unit, map[2 * e + 1], x.data(), N_COLS, want.data() + e * out, n_expert * out);
        if (!ok) {
            table_error(c, name, "mode %s has no dense decoder", ggml_solos_mode_name(unit->params.mode));
            return true;
        }
        for (int64_t t = 0; t < N_COLS; ++t) {
            ids[(size_t) (t * n_expert + e)] = (int32_t) e;
        }
    }
    ggml_context_ptr ctx = graph_context();
    ggml_tensor * x_t   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, in, 1, N_COLS);
    ggml_tensor * ids_t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert, N_COLS);
    ggml_set_input(x_t);
    ggml_set_input(ids_t);
    ggml_tensor * y = c.model->solos.build_mm_id(ctx.get(), w, x_t, ids_t);
    std::vector<float> got;
    if (!run_graph(c, ctx.get(), y, { { x_t, x.data() }, { ids_t, ids.data() } }, got)) {
        return false;
    }
    compare(c, name, got, want);
    return true;
}

// ---- the EXL3 file modes 11 to 13: the weight from its matrices and its own index tensors ---------------------------

// lookups of `ids` through build_rows against `want` (one row of in_full floats per id)
bool check_rows(checker & c, const std::string & name, const llama_solos_weight & w, const std::vector<int32_t> & ids,
        const std::vector<double> & want) {
    ggml_context_ptr ctx = graph_context();
    ggml_tensor * ids_t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, (int64_t) ids.size());
    ggml_set_input(ids_t);
    ggml_tensor * y = c.model->solos.build_rows(ctx.get(), w, ids_t);
    std::vector<float> got;
    if (!run_graph(c, ctx.get(), y, { { ids_t, ids.data() } }, got)) {
        return false;
    }
    compare(c, name + " (row lookup)", got, want);
    return true;
}

// one row (stored row s of a TRELLIS unit) through the dense decode of its 128-row block
void unit_row(checker & c, const llama_solos_unit & u, int64_t s, double * dst) {
    const ggml_solos_tile tile = tile_view(c, u, 0);
    std::vector<float> block((size_t) 128 * tile.in);
    dense_rows(tile, s / 128 * 128, 128, block.data());
    for (int64_t j = 0; j < tile.in; ++j) {
        dst[j] = block[(size_t) ((s % 128) * tile.in + j)];
    }
}

// an n-gram table (exl3_table): rows of every class through build_rows against each class's dense decode (its
// chunk's input scales, its own output scale), the class and place of a row from the row map
bool check_table(checker & c, const std::string & name, const llama_solos_weight & w) {
    const llama_solos_unit & u0 = w.units.front();
    const int64_t rows = u0.params.p2, in = w.in_full;
    const uint8_t * map = host_bytes(c, u0.payload[1]);
    std::vector<int32_t> ids;
    std::vector<int64_t> seen(w.units.size(), 0);
    for (int64_t r = 0; r < rows && ids.size() < 4 * w.units.size(); ++r) {
        if (seen[map[r]]++ < 2 || r == rows - 1) {
            ids.push_back((int32_t) r);
        }
    }
    std::vector<double> want;
    std::vector<float> block((size_t) 128 * in);
    for (const int32_t r : ids) {
        const llama_solos_unit & u = w.units[map[r]];
        int64_t local = 0;
        for (int64_t i = 0; i < r; ++i) {
            local += map[i] == map[r];
        }
        const ggml_solos_params & p = u.params;
        const int64_t chunk = (int64_t) ((uint32_t) p.p1 >> 8) * 128, n_chunks = (p.out + chunk - 1) / chunk;
        const uint8_t * scales = host_bytes(c, u.scales);
        dense_exl3_rows((const uint16_t *) host_bytes(c, u.payload[0]), p.out / 16, in, p.p0, p.p1 & 0xF,
            scales + 2 * (local / chunk) * in, scales + 2 * n_chunks * in, local / 128 * 128, 128, block.data());
        want.insert(want.end(), block.begin() + (local % 128) * in, block.begin() + (local % 128 + 1) * in);
    }
    c.report.tiles += w.units.size();
    return check_rows(c, name, w, ids, want);
}

// exl3_rows / exl3_parts: y = W x through build_mm against every matrix's dense product placed by the weight's own
// index (a gathered row, a dropped row's zero, a gathered input); exl3_rows also by row lookups
bool check_composite(checker & c, const std::string & name, const llama_solos_weight & w) {
    if (w.composite == GGML_SOLOS_TRELLIS_TABLE) {
        return check_table(c, name, w);
    }
    const int64_t in = w.in_full, out = w.out_full;
    const std::vector<float> x = random_input(c, in * N_COLS);
    std::vector<double> want((size_t) out * N_COLS, 0.0);
    int64_t stored = 0;
    for (const auto & u : w.units) {
        stored += u.params.out;
    }
    const int32_t * gather = w.out_gather ? (const int32_t *) host_bytes(c, w.out_gather) : nullptr;
    if (w.cols) {
        for (const auto & u : w.units) {
            const int32_t * cols = (const int32_t *) host_bytes(c, u.in_gather);
            std::vector<float> xg((size_t) u.params.in * N_COLS);
            for (int64_t col = 0; col < N_COLS; ++col) {
                for (int64_t j = 0; j < u.params.in; ++j) {
                    xg[(size_t) (col * u.params.in + j)] = x[(size_t) (col * in + cols[j])];
                }
            }
            if (!add_dense_product(c, name, u, 0, xg.data(), N_COLS, want.data(), out)) {
                return true;
            }
        }
    } else {
        std::vector<double> st((size_t) (stored + 1) * N_COLS, 0.0);   // one zero row after the stored ones
        for (const auto & u : w.units) {
            if (!add_dense_product(c, name, u, 0, x.data(), N_COLS, st.data() + u.row0, stored + 1)) {
                return true;
            }
        }
        for (int64_t col = 0; col < N_COLS; ++col) {
            for (int64_t i = 0; i < out; ++i) {
                want[(size_t) (col * out + i)] = st[(size_t) (col * (stored + 1) + (gather ? gather[i] : i))];
            }
        }
    }
    ggml_context_ptr ctx = graph_context();
    ggml_tensor * x_t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, in, N_COLS);
    ggml_set_input(x_t);
    ggml_tensor * y = c.model->solos.build_mm(ctx.get(), w, x_t);
    std::vector<float> got;
    if (!run_graph(c, ctx.get(), y, { { x_t, x.data() } }, got)) {
        return false;
    }
    compare(c, name, got, want);
    if (w.composite != GGML_SOLOS_TRELLIS_ROWS) {
        return true;
    }
    const std::vector<int32_t> ids = { 0, (int32_t) (out / 3), (int32_t) (out / 2), (int32_t) (out - 1) };
    std::vector<double> rows((size_t) ids.size() * in);
    for (size_t k = 0; k < ids.size(); ++k) {
        const int64_t s = gather ? gather[ids[k]] : ids[k];
        for (const auto & u : w.units) {
            if (s >= u.row0 && s < u.row0 + u.params.out) {
                unit_row(c, u, s - u.row0, rows.data() + k * in);
            }
        }
    }
    return check_rows(c, name, w, ids, rows);
}

// the token embedding, when it is a SOLOS weight: four rows through build_rows against the decoded rows
bool check_lookup(checker & c) {
    const llama_solos_weight * w = c.model->tok_embd ? c.model->solos.find(c.model->tok_embd) : nullptr;
    if (w == nullptr || w->kind != llama_solos_weight::SINGLE || !ggml_solos_mode_is_row(w->units.front().params.mode)) {
        return true;
    }
    const llama_solos_unit & u = w->units.front();
    const int64_t rows = u.params.out, in = u.params.in;
    const std::vector<int32_t> ids = { 0, (int32_t) (rows / 3), (int32_t) (rows / 2), (int32_t) (rows - 1) };
    const ggml_solos_tile tile = tile_view(c, u, 0);
    std::vector<float> row((size_t) in);
    std::vector<double> want;
    for (const int32_t id : ids) {
        ggml_solos_decode_row(&tile, id, row.data());
        want.insert(want.end(), row.begin(), row.end());
    }
    ggml_context_ptr ctx = graph_context();
    ggml_tensor * ids_t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, (int64_t) ids.size());
    ggml_set_input(ids_t);
    ggml_tensor * y = c.model->solos.build_rows(ctx.get(), *w, ids_t);
    std::vector<float> got;
    if (!run_graph(c, ctx.get(), y, { { ids_t, ids.data() } }, got)) {
        return false;
    }
    compare(c, w->name + " (row lookup)", got, want);
    return true;
}

bool init_backends(checker & c, int n_threads, int n_gpu_layers) {
    if (n_gpu_layers > 0) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                continue;
            }
            if (ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr)) {
                c.backends.emplace_back(backend);
            }
        }
    }
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (cpu == nullptr) {
        return false;
    }
    ggml_backend_cpu_set_n_threads(cpu, n_threads);
    c.backends.emplace_back(cpu);
    std::vector<ggml_backend_t> raw;
    for (const auto & backend : c.backends) {
        raw.push_back(backend.get());
    }
    c.sched.reset(ggml_backend_sched_new(raw.data(), nullptr, (int) raw.size(), GGML_DEFAULT_GRAPH_SIZE, false, true));
    return c.sched != nullptr;
}

bool check_weight(checker & c, const std::string & name, const llama_solos_weight & w) {
    if (w.kind == llama_solos_weight::EXPERTS && w.n_parts > 1) {
        // a fused expert weight (gate_up_exps): each row part is a layer's experts of its own, with its own map
        bool ok = true;
        for (int k = 0; k < w.n_parts; ++k) {
            llama_solos_weight part;
            part.kind   = llama_solos_weight::EXPERTS;
            part.name   = w.name;
            part.handle = w.handle;
            part.map    = k == 0 ? w.map : w.part_maps[(size_t) k - 1];
            for (const auto & u : w.units) {
                if (u.part == k) {
                    part.units.push_back(u);
                    part.units.back().part = 0;
                }
            }
            ok = check_weight(c, name + " (part " + std::to_string(k) + ")", part) && ok;
        }
        return ok;
    }
    bool table_ok = true;
    for (const auto & u : w.units) {
        table_ok = check_unit_table(c, name, u) && table_ok;
    }
    if (w.composite != 0) {
        c.report.weights++;
        return !table_ok || check_composite(c, name, w);
    }
    if (w.kind == llama_solos_weight::EXPERTS) {
        table_ok = check_expert_table(c, name, w) && table_ok;
    } else {
        table_ok = check_fused_table(c, name, w) && table_ok;
    }
    c.report.weights++;
    if (!table_ok) {
        return true;    // the bytes are not what the kernels expect: nothing is computed from them
    }
    return w.kind == llama_solos_weight::EXPERTS ? check_experts(c, name, w) : check_matrix(c, name, w);
}

// the weights of every tile a SOLOS weight holds (the measure of the check's progress)
double weight_size(const llama_solos_weight & w) {
    double n = 0.0;
    for (const auto & u : w.units) {
        n += (double) u.params.out * u.params.in * u.params.n_tiles;
    }
    return n;
}

} // namespace

bool solos_check_model(const llama_model * model, int n_threads, int n_gpu_layers, double tolerance, solos_check_report & report) {
    checker c(model, n_threads, tolerance, report);
    report.solos_file = model->solos.active;
    if (!init_backends(c, n_threads, n_gpu_layers)) {
        printf("llama-solos-verify: check: failed to create the backends of the check\n");
        return false;
    }
    std::vector<std::string> names;
    for (const auto & [name, weight] : model->solos.weights) {
        names.push_back(name);
    }
    std::sort(names.begin(), names.end());
    double total = 0.0, done = 0.0;
    for (const auto & name : names) {
        total += weight_size(model->solos.weights.at(name));
    }
    // progress on stderr: a line at most once a second, and the last weight (stdout keeps the findings and the summary)
    const double t_start = seconds_now();
    double t_line = t_start;
    try {
        for (size_t i = 0; i < names.size(); ++i) {
            const std::string & name = names[i];
            const llama_solos_weight & weight = model->solos.weights.at(name);
            if (!check_weight(c, name, weight)) {
                printf("llama-solos-verify: check: the graph of '%s' could not be computed\n", name.c_str());
                return false;
            }
            c.copies.clear();
            c.host.clear();
            done += weight_size(weight);
            const double now = seconds_now();
            if (now - t_line >= 1.0 || i + 1 == names.size()) {
                const double elapsed = now - t_start;
                fprintf(stderr, "llama-solos-verify: check: %zu / %zu weights, %.1f %% of %.3g parameters, %.0f s, about %.0f s "
                                "left, %d thread(s); worst so far %.3e; last: %s\n",
                    i + 1, names.size(), 100.0 * done / std::max(total, 1.0), total, elapsed,
                    done > 0.0 ? elapsed * (total - done) / done : 0.0, c.n_threads, report.worst, name.c_str());
                fflush(stderr);
                t_line = now;
            }
        }
        return check_lookup(c);
    } catch (const std::exception & err) {
        printf("llama-solos-verify: check: %s\n", err.what());
        return false;
    }
}
