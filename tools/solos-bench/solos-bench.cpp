// llama-solos-bench: CPU speed of a model file, and the CPU backend's SOLOS operations on one tile's operands.
//
//   llama-solos-bench model MODEL.gguf [--threads N|auto] [--prompt P] [--gen G] [--repeat R] [--n-vocab V] [--seed S]
//                                      [--logits OUT.bin] [--f32-attention]
//       prefill: one batch of P tokens; decode: G more tokens, one per batch, on the same sequence. Repeated R times
//       (after one warm-up token). ONE result line:
//         solos-bench: model=... threads=N n_prompt=P n_gen=G reference=0|1 prefill_tps=<median> decode_tps=<median>
//                      prefill_all=a,b,c decode_all=a,b,c [threads_auto=N:tps,...]
//       The threads live in one pool for the whole run (as llama-cli's do), not one pool per pass.
//       --threads auto: a single-token pass is timed at every hardware thread, then 3/4, 1/2, 3/8, 1/4 and 1/8 of
//       them (best of two each), and the fastest count runs the measurement. Use it on a machine that is not idle:
//       every graph node ends in a barrier that waits by spinning, so a thread that shares its core with another
//       job stalls all the others at every node, and the cost is seconds per pass, whatever the token count.
//       --logits: the logits of the first repeat: int32 rows, int32 n_vocab, then the prefill's last position and
//       every decode step, float32. --f32-attention: no flash attention and a float32 KV cache (the default rounds
//       Q, K and V to float16, which turns a last-bit difference between two kernels into a float16 step).
//
//   llama-solos-bench tile OUT.bin TILE.bin [TILE2.bin ...] [--threads N] [--repeat R] [--no-dump]
//       --no-dump: time only; OUT.bin is not written (the dense weight of a large tile is out * in * 4 bytes).
//       TILE.bin is the file `llama-solos-verify tile` reads (solos/export/gguf_solos_tiletest.py). The operands
//       become ggml tensors and the result is computed by the CPU BACKEND's operation (ggml-cpu/solos-ops.cpp), so
//       the optimized kernels run, or the reference kernels under GGML_SOLOS_REFERENCE=1.
//       One file:  SOLOS_MUL_MAT. OUT.bin as the verify tool writes it: out * in float32 (the dense weight: rows
//                  through SOLOS_GET_ROWS for a row mode, the reference decoder otherwise), then n_cols * out
//                  float32 (W x).
//       Several:   the tiles are stacked as the experts of one codec group and run through SOLOS_MUL_MAT_ID with two
//                  experts per token; expert id n_tiles belongs to another group (its output must be zero).
//                  OUT.bin: int32 n_tokens, int32 n_used, the ids (int32, n_tokens * n_used), then
//                  n_tokens * n_used * out float32. The columns of x are the first file's; expert e is the tile
//                  file n_tiles - 1 - e.
//                  An EXL3 tile: every 16 x 16 tile of it is also decoded by the vector decoder and by the reference
//                  decoder; a difference in any bit fails the run.
//       ONE result line:
//         solos-bench: tile mode=... op=mul_mat|mul_mat_id out=.. in=.. cols=.. threads=N reference=0|1 ms_min=.. ms_med=..

#include "llama.h"

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-solos.h"
#include "../../ggml/src/ggml-cpu/solos-simd.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static int usage() {
    fprintf(stderr,
        "usage: llama-solos-bench model MODEL.gguf [--threads N|auto] [--prompt P] [--gen G] [--repeat R] [--n-vocab V]\n"
        "                                          [--seed S] [--logits OUT.bin] [--f32-attention]\n"
        "       llama-solos-bench tile  OUT.bin TILE.bin [TILE2.bin ...] [--threads N] [--repeat R] [--no-dump]\n");
    return 2;
}

static bool reference_mode() {
    const char * v = getenv("GGML_SOLOS_REFERENCE");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n == 0 ? 0.0 : (n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]));
}

static std::string join(const std::vector<double> & v, const char * fmt) {
    std::string out;
    char buf[64];
    for (size_t i = 0; i < v.size(); ++i) {
        snprintf(buf, sizeof(buf), fmt, v[i]);
        out += (i ? "," : "");
        out += buf;
    }
    return out;
}

// ---- tile ----------------------------------------------------------------------------------------------------------

struct tile_file {
    int32_t head[7] = {};                                   // mode, out, in, p0, p1, p2, native_type
    std::vector<uint8_t> payload[GGML_SOLOS_MAX_PAYLOAD], scales, extra;
    std::vector<float> x;
    int32_t n_cols = 0;
};

static bool read_exact(FILE * f, void * dst, size_t size) {
    return size == 0 || fread(dst, 1, size, f) == size;
}

static bool read_blob(FILE * f, std::vector<uint8_t> & blob) {
    int64_t size = 0;
    if (!read_exact(f, &size, sizeof(size)) || size < 0) {
        return false;
    }
    blob.resize((size_t) size);
    return read_exact(f, blob.data(), blob.size());
}

// Reads one tile file; a ternary_dict tile (mode 3) is transcoded to its resident form, as the loader does.
static bool read_tile(const char * path, tile_file & t) {
    FILE * f = fopen(path, "rb");
    if (f == nullptr) {
        fprintf(stderr, "llama-solos-bench: cannot read %s\n", path);
        return false;
    }
    char magic[4];
    bool ok = read_exact(f, magic, 4) && memcmp(magic, "SLTT", 4) == 0 && read_exact(f, t.head, sizeof(t.head));
    for (int i = 0; ok && i < GGML_SOLOS_MAX_PAYLOAD; ++i) {
        ok = read_blob(f, t.payload[i]);
    }
    ok = ok && read_blob(f, t.scales) && read_blob(f, t.extra) && read_exact(f, &t.n_cols, sizeof(t.n_cols));
    ok = ok && t.head[1] > 0 && t.head[2] > 0 && t.n_cols >= 0;
    if (ok) {
        t.x.resize((size_t) t.n_cols * t.head[2]);
        ok = read_exact(f, t.x.data(), t.x.size() * sizeof(float));
    }
    fclose(f);
    if (!ok) {
        fprintf(stderr, "llama-solos-bench: %s is not a tile test file\n", path);
        return false;
    }
    if (t.head[0] == GGML_SOLOS_TERNARY) {
        const int64_t out = t.head[1], in = t.head[2];
        std::vector<uint8_t> resident((size_t) out * ggml_solos_code_row_bytes(in, 2), 0);
        const bool decoded = ggml_solos_ternary_transcode(
            (const int32_t *) t.payload[1].data(), (const uint16_t *) t.payload[0].data(), (int64_t) (t.payload[0].size() / 2),
            (const int8_t *) t.extra.data(), (const int32_t *) t.payload[2].data(), (int64_t) (t.payload[2].size() / 4) - 1,
            out, in, resident.data());
        if (!decoded) {
            fprintf(stderr, "llama-solos-bench: the ternary tile of %s does not decode\n", path);
            return false;
        }
        t.head[0] = GGML_SOLOS_ROWLUT;
        t.payload[0] = resident;
        t.payload[1].clear();
        t.payload[2].clear();
        t.extra.clear();
    }
    return true;
}

// the tiles' blob `get(tile)` stacked into one tensor; a NATIVE primary keeps its type and shape
static ggml_tensor * stacked(ggml_context * ctx, const std::vector<tile_file> & tiles, int which, bool native) {
    auto blob = [&](const tile_file & t) -> const std::vector<uint8_t> & {
        return which < GGML_SOLOS_MAX_PAYLOAD ? t.payload[which] : which == GGML_SOLOS_MAX_PAYLOAD ? t.scales : t.extra;
    };
    const size_t each = blob(tiles[0]).size();
    if (each == 0) {
        return nullptr;
    }
    const bool shared = which == GGML_SOLOS_MAX_PAYLOAD + 1;             // the codebook: one for every tile
    const int64_t n = shared ? 1 : (int64_t) tiles.size();
    ggml_tensor * t = native
        ? ggml_new_tensor_3d(ctx, (ggml_type) tiles[0].head[6], tiles[0].head[2], tiles[0].head[1], n)
        : ggml_new_tensor_2d(ctx, GGML_TYPE_I8, (int64_t) each, n);
    GGML_ASSERT(ggml_nbytes(t) == each * (size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        GGML_ASSERT(blob(tiles[i]).size() == each);
        memcpy((char *) t->data + i * each, blob(tiles[i]).data(), each);
    }
    return t;
}

static int run_tile(const char * out_path, const std::vector<const char *> & paths, int n_threads, int repeat, bool dump) {
    std::vector<tile_file> tiles(paths.size());
    size_t bytes = 0;
    for (size_t i = 0; i < paths.size(); ++i) {
        if (!read_tile(paths[i], tiles[i])) {
            return 1;
        }
        if (memcmp(tiles[i].head, tiles[0].head, sizeof(tiles[0].head)) != 0) {
            fprintf(stderr, "llama-solos-bench: %s does not have the first tile's layout\n", paths[i]);
            return 1;
        }
        for (const auto & p : tiles[i].payload) {
            bytes += p.size();
        }
        bytes += tiles[i].scales.size() + tiles[i].extra.size();
    }
    const tile_file & first = tiles[0];
    const int32_t mode = first.head[0], out = first.head[1], in = first.head[2];
    const int64_t n_tiles = (int64_t) tiles.size();
    const int64_t n_cols = first.n_cols;
    const bool expert = n_tiles > 1;
    const int64_t n_used = 2;
    if (n_cols < 1) {
        fprintf(stderr, "llama-solos-bench: the tile file holds no column\n");
        return 1;
    }

    ggml_solos_params p = {};
    p.mode = mode;
    p.out  = out;
    p.in   = in;
    p.p0   = first.head[3];
    p.p1   = first.head[4];
    p.p2   = first.head[5];
    p.n_tiles = (int32_t) n_tiles;

    // every tensor and the result live in this context; the work buffer is the plan's
    const size_t y_floats = (size_t) n_cols * out * (expert ? n_used : 1);
    const size_t mem = bytes + first.x.size() * 4 + y_floats * 4 + (dump ? (size_t) out * in * 4 * 2 : 0) + (64u << 20);
    ggml_context * ctx = ggml_init({ mem, nullptr, false });
    if (ctx == nullptr) {
        fprintf(stderr, "llama-solos-bench: cannot allocate %zu bytes\n", mem);
        return 1;
    }

    ggml_tensor * payload[GGML_SOLOS_MAX_PAYLOAD] = {};
    for (int i = 0; i < GGML_SOLOS_MAX_PAYLOAD; ++i) {
        ggml_tensor * t = stacked(ctx, tiles, i, mode == GGML_SOLOS_NATIVE && i == 0);
        if (t != nullptr) {
            GGML_ASSERT(p.n_payload == i);                  // payloads are dense from slot 0
            payload[p.n_payload++] = t;
        }
    }
    ggml_tensor * scales = stacked(ctx, tiles, GGML_SOLOS_MAX_PAYLOAD, false);
    ggml_tensor * extra  = stacked(ctx, tiles, GGML_SOLOS_MAX_PAYLOAD + 1, false);
    p.has_scales = scales != nullptr;
    p.has_extra  = extra != nullptr;

    ggml_tensor * y = nullptr;
    std::vector<int32_t> id_values;
    if (!expert) {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, in, n_cols);
        memcpy(x->data, first.x.data(), first.x.size() * sizeof(float));
        y = ggml_solos_mul_mat(ctx, &p, payload, scales, extra, x);
    } else {
        // x: [in, 1, n_tokens] (broadcast over the used experts); ids: [n_used, n_tokens]; map: [2, n_tiles + 1]
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, in, 1, n_cols);
        memcpy(x->data, first.x.data(), first.x.size() * sizeof(float));
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_cols);
        ggml_tensor * map = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, n_tiles + 1);
        int32_t * idd = (int32_t *) ids->data;
        int32_t * mapd = (int32_t *) map->data;
        for (int64_t t = 0; t < n_cols; ++t) {
            for (int64_t e = 0; e < n_used; ++e) {
                idd[t * n_used + e] = (int32_t) ((t * 7 + e * 3 + (t * t) % 5) % (n_tiles + 1));
            }
        }
        id_values.assign(idd, idd + n_cols * n_used);
        // expert e is stored in slot n_tiles - 1 - e (tile file n_tiles - 1 - e), so a wrong slot offset cannot pass
        for (int64_t e = 0; e < n_tiles; ++e) {
            mapd[2 * e]     = 0;
            mapd[2 * e + 1] = (int32_t) (n_tiles - 1 - e);
        }
        mapd[2 * n_tiles]     = 1;                          // another group
        mapd[2 * n_tiles + 1] = 0;
        p.group = 0;
        y = ggml_solos_mul_mat_id(ctx, &p, payload, scales, extra, x, ids, map);
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
    ggml_threadpool * threadpool = ggml_threadpool_new(&tpp);            // one pool: no thread start inside the timing
    ggml_cplan plan = ggml_graph_plan(gf, n_threads, threadpool);
    std::vector<uint8_t> work(plan.work_size + 64);
    plan.work_data = work.data();

    std::vector<double> ms;
    std::vector<float> y_first;
    for (int r = 0; r < std::max(1, repeat); ++r) {
        const int64_t t0 = ggml_time_us();
        if (ggml_graph_compute(gf, &plan) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "llama-solos-bench: the graph failed\n");
            return 1;
        }
        ms.push_back((double) (ggml_time_us() - t0) / 1000.0);
        if (r == 0) {
            y_first.assign((const float *) y->data, (const float *) y->data + y_floats);
        } else if (memcmp(y_first.data(), y->data, y_floats * sizeof(float)) != 0) {
            fprintf(stderr, "llama-solos-bench: repeat %d returned different bytes\n", r);
            return 1;
        }
    }

    FILE * fo = dump ? fopen(out_path, "wb") : nullptr;
    if (dump && fo == nullptr) {
        fprintf(stderr, "llama-solos-bench: cannot write %s\n", out_path);
        return 1;
    }
    if (!dump) {
        // time only: no dense weight is built
    } else if (!expert) {
        std::vector<float> w((size_t) out * in);
        if (ggml_solos_mode_is_row(mode)) {
            ggml_tensor * rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, out);
            for (int32_t r = 0; r < out; ++r) {
                ((int32_t *) rows->data)[r] = r;
            }
            ggml_tensor * wt = ggml_solos_get_rows(ctx, &p, payload, scales, extra, rows);
            ggml_cgraph * gw = ggml_new_graph(ctx);
            ggml_build_forward_expand(gw, wt);
            ggml_cplan wplan = ggml_graph_plan(gw, n_threads, threadpool);
            std::vector<uint8_t> wwork(wplan.work_size + 64);
            wplan.work_data = wwork.data();
            if (ggml_graph_compute(gw, &wplan) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "llama-solos-bench: the row graph failed\n");
                return 1;
            }
            memcpy(w.data(), wt->data, w.size() * sizeof(float));
        } else {
            ggml_solos_tile tile;
            ggml_solos_tile_of(y, 1, 0, &tile);
            if (!ggml_solos_decode_dense(&tile, w.data())) {
                fprintf(stderr, "llama-solos-bench: mode %d has no dense decoder\n", mode);
                return 1;
            }
            if (mode == GGML_SOLOS_TRELLIS && !reference_mode()) {
                // the vector decoder against the reference decoder, every 16 x 16 tile, bit for bit
                const int64_t n = (int64_t) (in / 16) * (out / 16);
                const int64_t words = 8 * (int64_t) tile.p0;
                float a[256], b[256];
                for (int64_t i = 0; i < n; ++i) {
                    ggml_solos_exl3_tile((const uint16_t *) tile.payload[0] + i * words, tile.p0, tile.p1, a);
                    if (!ggml_solos_simd_exl3_tile(&tile, i, b)) {
                        break;                              // no vector decoder for this K: the reference kernels ran
                    }
                    if (memcmp(a, b, sizeof(a)) != 0) {
                        fprintf(stderr, "llama-solos-bench: EXL3 tile %lld of %lld: the vector decoder differs from the "
                                        "reference decoder\n", (long long) i, (long long) n);
                        return 1;
                    }
                }
            }
        }
        fwrite(w.data(), sizeof(float), w.size(), fo);
    } else {
        const int32_t header[2] = { (int32_t) n_cols, (int32_t) n_used };
        fwrite(header, sizeof(int32_t), 2, fo);
        fwrite(id_values.data(), sizeof(int32_t), id_values.size(), fo);
    }
    if (dump) {
        fwrite(y_first.data(), sizeof(float), y_first.size(), fo);
        fclose(fo);
    }

    printf("solos-bench: tile mode=%s op=%s out=%d in=%d cols=%lld tiles=%lld threads=%d reference=%d ms_min=%.4f ms_med=%.4f\n",
        ggml_solos_mode_name(mode), expert ? "mul_mat_id" : "mul_mat", out, in, (long long) n_cols, (long long) n_tiles,
        n_threads, reference_mode() ? 1 : 0, *std::min_element(ms.begin(), ms.end()), median(ms));
    ggml_threadpool_free(threadpool);
    ggml_free(ctx);
    return 0;
}

// ---- model ---------------------------------------------------------------------------------------------------------

static void quiet_log(enum ggml_log_level level, const char * text, void * /*user*/) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static int run_model(const char * model_path, int n_threads, bool auto_threads, int n_prompt, int n_gen, int repeat,
                     int n_vocab, uint32_t seed, const char * logits_path, bool f32_attention) {
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (model == nullptr) {
        fprintf(stderr, "llama-solos-bench: failed to load %s\n", model_path);
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) (n_prompt + n_gen + 8);
    cparams.n_batch         = (uint32_t) n_prompt;
    cparams.n_ubatch        = (uint32_t) n_prompt;
    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads;
    if (f32_attention) {
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;   // flash attention casts K and V to float16
        cparams.type_k = GGML_TYPE_F32;
        cparams.type_v = GGML_TYPE_F32;
    }
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        fprintf(stderr, "llama-solos-bench: failed to create the context\n");
        return 1;
    }
    if (n_vocab <= 0) {
        n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    }
    if (n_vocab <= 0) {
        fprintf(stderr, "llama-solos-bench: the model reports no vocabulary size: pass --n-vocab\n");
        return 1;
    }

    std::vector<llama_token> tokens((size_t) (n_prompt + n_gen));
    uint32_t state = seed * 2654435761u + 12345u;
    for (auto & t : tokens) {
        state = state * 1664525u + 1013904223u;
        t = (llama_token) ((state >> 8) % (uint32_t) n_vocab);
    }

    llama_batch batch = llama_batch_init(n_prompt, 0, 1);
    auto decode = [&](int first, int count) -> bool {
        for (int i = 0; i < count; ++i) {
            batch.token[i]     = tokens[(size_t) (first + i)];
            batch.pos[i]       = (llama_pos) (first + i);
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = i == count - 1;
        }
        batch.n_tokens = count;
        const int32_t rc = llama_decode(ctx, batch);
        if (rc != 0) {
            fprintf(stderr, "llama-solos-bench: llama_decode failed (%d)\n", rc);
        }
        return rc == 0;
    };

    // one pool for the run: without one, every pass starts and joins its own threads (ggml_graph_compute)
    ggml_threadpool * pool = nullptr;
    auto use_threads = [&](int n) {
        llama_detach_threadpool(ctx);
        if (pool != nullptr) {
            ggml_threadpool_free(pool);
        }
        ggml_threadpool_params tpp = ggml_threadpool_params_default(n);
        pool = ggml_threadpool_new(&tpp);
        llama_attach_threadpool(ctx, pool, pool);
        llama_set_n_threads(ctx, n, n);
    };
    use_threads(n_threads);

    if (!decode(0, 1)) {                                    // warm-up: the graph, the threads, the page cache
        return 1;
    }

    std::string auto_report;
    if (auto_threads) {
        const int hw = std::max(1, (int) std::thread::hardware_concurrency());
        std::vector<int> candidates;
        for (const int n : { hw, hw * 3 / 4, hw / 2, hw * 3 / 8, hw / 4, hw / 8 }) {
            if (n >= 1 && std::find(candidates.begin(), candidates.end(), n) == candidates.end()) {
                candidates.push_back(n);
            }
        }
        double best = 0.0;
        for (const int n : candidates) {
            use_threads(n);
            double tps = 0.0;
            for (int pass = 0; pass < 3; ++pass) {          // the first pass starts the pool
                llama_memory_clear(llama_get_memory(ctx), true);
                const int64_t t0 = llama_time_us();
                if (!decode(0, 1)) {
                    return 1;
                }
                if (pass > 0) {
                    tps = std::max(tps, 1e6 / (double) std::max<int64_t>(1, llama_time_us() - t0));
                }
            }
            char buf[64];
            snprintf(buf, sizeof(buf), "%s%d:%.3f", auto_report.empty() ? "" : ",", n, tps);
            auto_report += buf;
            if (tps > best) {
                best = tps;
                n_threads = n;
            }
        }
        use_threads(n_threads);
        llama_memory_clear(llama_get_memory(ctx), true);
        if (!decode(0, 1)) {                                // the chosen pool's first pass
            return 1;
        }
    }

    std::vector<double> prefill, gen;
    std::vector<float> logits;
    for (int r = 0; r < repeat; ++r) {
        llama_memory_clear(llama_get_memory(ctx), true);
        int64_t t0 = llama_time_us();
        if (!decode(0, n_prompt)) {
            return 1;
        }
        prefill.push_back((double) n_prompt * 1e6 / (double) (llama_time_us() - t0));
        if (r == 0 && logits_path != nullptr) {
            const float * row = llama_get_logits_ith(ctx, n_prompt - 1);
            logits.insert(logits.end(), row, row + n_vocab);
        }
        t0 = llama_time_us();
        for (int g = 0; g < n_gen; ++g) {
            if (!decode(n_prompt + g, 1)) {
                return 1;
            }
            if (r == 0 && logits_path != nullptr) {
                const float * row = llama_get_logits_ith(ctx, 0);
                logits.insert(logits.end(), row, row + n_vocab);
            }
        }
        if (n_gen > 0) {
            gen.push_back((double) n_gen * 1e6 / (double) (llama_time_us() - t0));
        }
    }

    if (logits_path != nullptr) {
        FILE * fo = fopen(logits_path, "wb");
        if (fo == nullptr) {
            fprintf(stderr, "llama-solos-bench: cannot write %s\n", logits_path);
            return 1;
        }
        const int32_t header[2] = { (int32_t) (logits.size() / (size_t) n_vocab), (int32_t) n_vocab };
        fwrite(header, sizeof(int32_t), 2, fo);
        fwrite(logits.data(), sizeof(float), logits.size(), fo);
        fclose(fo);
    }

    const char * name = strrchr(model_path, '/');
    const char * name2 = strrchr(model_path, '\\');
    name = name2 > name ? name2 : name;
    printf("solos-bench: model=%s threads=%d n_prompt=%d n_gen=%d reference=%d fallback_calls=%lld "
           "prefill_tps=%.3f decode_tps=%.3f prefill_all=%s decode_all=%s%s%s\n",
        name ? name + 1 : model_path, n_threads, n_prompt, n_gen, reference_mode() ? 1 : 0,
        (long long) ggml_solos_fallback_count(), median(prefill), median(gen),
        join(prefill, "%.3f").c_str(), join(gen, "%.3f").c_str(), auto_threads ? " threads_auto=" : "", auto_report.c_str());

    llama_batch_free(batch);
    llama_detach_threadpool(ctx);
    ggml_threadpool_free(pool);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        return usage();
    }
    const std::string command = argv[1];
    int n_threads = 4, n_prompt = 128, n_gen = 16, repeat = 3, n_vocab = 0;
    uint32_t seed = 1;
    const char * logits_path = nullptr;
    bool f32_attention = false, dump = true, auto_threads = false;
    std::vector<const char *> positional;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (arg == "--threads" && has_value) {
            auto_threads = strcmp(argv[i + 1], "auto") == 0;
            n_threads = auto_threads ? std::max(1, (int) std::thread::hardware_concurrency()) : atoi(argv[i + 1]);
            ++i;
        } else if (arg == "--prompt" && has_value) {
            n_prompt = atoi(argv[++i]);
        } else if (arg == "--gen" && has_value) {
            n_gen = atoi(argv[++i]);
        } else if (arg == "--repeat" && has_value) {
            repeat = atoi(argv[++i]);
        } else if (arg == "--n-vocab" && has_value) {
            n_vocab = atoi(argv[++i]);
        } else if (arg == "--seed" && has_value) {
            seed = (uint32_t) atoi(argv[++i]);
        } else if (arg == "--logits" && has_value) {
            logits_path = argv[++i];
        } else if (arg == "--f32-attention") {
            f32_attention = true;
        } else if (arg == "--no-dump") {
            dump = false;
        } else if (arg.rfind("--", 0) == 0) {
            return usage();
        } else {
            positional.push_back(argv[i]);
        }
    }
    if (n_threads < 1 || n_prompt < 1 || n_gen < 0 || repeat < 1) {
        return usage();
    }
    ggml_time_init();
    if (command == "tile") {
        if (positional.size() < 2) {
            return usage();
        }
        const std::vector<const char *> tiles(positional.begin() + 1, positional.end());
        return run_tile(positional[0], tiles, n_threads, repeat, dump);
    }
    if (command == "model" && positional.size() == 1) {
        return run_model(positional[0], n_threads, auto_threads, n_prompt, n_gen, repeat, n_vocab, seed, logits_path,
                         f32_attention);
    }
    return usage();
}
