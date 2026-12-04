// llama-solos-verify: check a SOLOS GGUF through llama.cpp's own engine.
//
//   llama-solos-verify check  MODEL.gguf [--threads N] [--n-gpu-layers N] [--tolerance X]
//       load the model (the SOLOS loader reads the tile table); check every SOLOS weight of the loaded model
//       (solos-check.h): the consistency of its table entries, and its packed kernels against its own dense decode
//       on a random input; then build the model's graph (the graph verifier runs) and decode one token.
//       --threads: of both sides of the check (default: every hardware thread; `logits` keeps 4). Progress on
//       stderr, one summary line on stdout.
//   llama-solos-verify logits MODEL.gguf OUT.bin --tokens 1,2,3 [--n-vocab N] [--threads N] [--n-gpu-layers N]
//       decode the tokens in one batch and write the logits of every position:
//       int32 n_tokens, int32 n_vocab, then n_tokens * n_vocab float32.
//
// Exit status: 0 the command passed; 1 the model could not be loaded or run; 2 usage; 3 `check` found a problem
// (a table entry that does not fit its tensors, a weight over the tolerance, or a SOLOS fallback call).
//
// The logits of a SOLOS file are compared with those of the same model written dense (`solos gguf --mode dense`) by
// the SOLOS repository's smokes: the packed execution against llama.cpp's ordinary execution of the decoded weights.

#include "llama.h"

#include "ggml-solos.h"
#include "solos-check.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

enum { EXIT_PASS = 0, EXIT_RUN = 1, EXIT_USAGE = 2, EXIT_CHECK = 3 };

// max |packed - dense| / max |dense| of one weight: float32 accumulation against the double-precision reference
static const double CHECK_TOLERANCE = 1e-4;

static int usage() {
    fprintf(stderr,
        "usage: llama-solos-verify check  MODEL.gguf [--threads N] [--n-gpu-layers N] [--tolerance X]\n"
        "       llama-solos-verify logits MODEL.gguf OUT.bin --tokens 1,2,3 [--n-vocab N] [--threads N] [--n-gpu-layers N]\n"
        "       (logits and check: [--load-mode none|mmap|mlock|mmap+mlock|dio] [--lazy-mode on|auto|off])\n"
        "       llama-solos-verify tile   TILE.bin OUT.bin\n"
        "exit status: 0 passed, 1 the model could not be loaded or run, 2 usage, 3 check found a problem\n");
    return EXIT_USAGE;
}

// ---- tile: the reference kernels on one tile's operands, with no model --------------------------------------------------
//
// TILE.bin (little-endian): "SLTT", int32 mode, out, in, p0, p1, p2, native_type; four payload blobs, the scales blob
// and the extra blob, each as int64 size + bytes; int32 n_cols; n_cols * in float32 (the columns of x).
// A ternary_dict tile comes as stored (mode 3): payload 0 = the uint16 codewords, payload 1 = the int32 row offsets,
// payload 2 = the dictionary's int32 offsets, extra = the dictionary's int8 symbols; it is transcoded first.
// OUT.bin: out * in float32 (the dense weight, row-major), then n_cols * out float32 (W x by the packed kernel).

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

static int run_tile(const char * in_path, const char * out_path) {
    FILE * f = fopen(in_path, "rb");
    if (f == nullptr) {
        fprintf(stderr, "llama-solos-verify: cannot read %s\n", in_path);
        return 1;
    }
    char magic[4];
    int32_t head[7];
    std::vector<uint8_t> payload[GGML_SOLOS_MAX_PAYLOAD], scales, extra;
    int32_t n_cols = 0;
    bool ok = read_exact(f, magic, 4) && memcmp(magic, "SLTT", 4) == 0 && read_exact(f, head, sizeof(head));
    for (int i = 0; ok && i < GGML_SOLOS_MAX_PAYLOAD; ++i) {
        ok = read_blob(f, payload[i]);
    }
    ok = ok && read_blob(f, scales) && read_blob(f, extra) && read_exact(f, &n_cols, sizeof(n_cols));

    ggml_solos_tile tile = {};
    if (ok) {
        tile.mode = head[0];
        tile.out  = head[1];
        tile.in   = head[2];
        tile.p0   = head[3];
        tile.p1   = head[4];
        tile.p2   = head[5];
        tile.native_type = (ggml_type) head[6];
    }
    ok = ok && tile.out > 0 && tile.in > 0 && n_cols >= 0;
    std::vector<float> x(ok ? (size_t) n_cols * tile.in : 0);
    ok = ok && read_exact(f, x.data(), x.size() * sizeof(float));
    fclose(f);
    if (!ok) {
        fprintf(stderr, "llama-solos-verify: %s is not a tile test file\n", in_path);
        return 1;
    }

    std::vector<uint8_t> resident;
    if (tile.mode == GGML_SOLOS_TERNARY) {
        resident.assign((size_t) tile.out * ggml_solos_code_row_bytes(tile.in, 2), 0);
        const bool decoded = ggml_solos_ternary_transcode(
            (const int32_t *) payload[1].data(), (const uint16_t *) payload[0].data(), (int64_t) (payload[0].size() / 2),
            (const int8_t *) extra.data(), (const int32_t *) payload[2].data(), (int64_t) (payload[2].size() / 4) - 1,
            tile.out, tile.in, resident.data());
        if (!decoded) {
            fprintf(stderr, "llama-solos-verify: the ternary tile does not decode\n");
            return 1;
        }
        tile.mode = GGML_SOLOS_ROWLUT;
        tile.payload[0] = resident.data();
    } else {
        for (int i = 0; i < GGML_SOLOS_MAX_PAYLOAD; ++i) {
            tile.payload[i] = payload[i].empty() ? nullptr : payload[i].data();
        }
        tile.extra = extra.empty() ? nullptr : extra.data();
    }
    tile.scales = scales.empty() ? nullptr : scales.data();

    std::vector<float> w((size_t) tile.out * tile.in);
    if (!ggml_solos_decode_dense(&tile, w.data())) {
        fprintf(stderr, "llama-solos-verify: mode %d has no dense decoder\n", tile.mode);
        return 1;
    }
    std::vector<float> y((size_t) n_cols * tile.out);
    std::vector<float> scratch((size_t) ggml_solos_scratch_size(&tile, n_cols) + 16);
    ggml_solos_forward(&tile, x.data(), tile.in, n_cols, y.data(), tile.out, scratch.data());

    FILE * out = fopen(out_path, "wb");
    if (out == nullptr) {
        fprintf(stderr, "llama-solos-verify: cannot write %s\n", out_path);
        return 1;
    }
    fwrite(w.data(), sizeof(float), w.size(), out);
    fwrite(y.data(), sizeof(float), y.size(), out);
    fclose(out);
    printf("llama-solos-verify: tile: mode %s, %d x %d, %d column(s)\n", ggml_solos_mode_name(tile.mode), tile.out, tile.in, n_cols);
    return 0;
}

static std::vector<llama_token> parse_tokens(const char * text) {
    std::vector<llama_token> out;
    const char * p = text;
    while (*p) {
        char * end = nullptr;
        const long v = strtol(p, &end, 10);
        if (end == p) {
            break;
        }
        out.push_back((llama_token) v);
        p = *end == ',' ? end + 1 : end;
    }
    return out;
}

// the one summary line of `check`, and its exit status
static int check_summary(const solos_check_report & report, bool ran, double tolerance, size_t n_decoded, int n_vocab) {
    const long long fallback = (long long) ggml_solos_fallback_count();
    const bool pass = ran && report.solos_file && report.table_errors == 0 && report.over == 0 && fallback == 0;
    if (ran && !report.solos_file) {
        printf("llama-solos-verify: check: the model is not a SOLOS file (it has no solos.format_version)\n");
    }
    printf("llama-solos-verify: check: %s: %d SOLOS weight(s), %d tile(s) against their dense decode, "
           "%d table error(s), %d over the tolerance %.1e, worst %.3e (%s), %zu token(s) decoded, n_vocab %d, "
           "SOLOS fallback calls %lld\n",
        pass ? "PASS" : ran ? "FAIL" : "NOT RUN", report.weights, report.tiles, report.table_errors, report.over,
        tolerance, report.worst, report.worst_name.empty() ? "no SOLOS weight" : report.worst_name.c_str(),
        n_decoded, n_vocab, fallback);
    return pass ? EXIT_PASS : ran ? EXIT_CHECK : EXIT_RUN;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        return usage();
    }
    const std::string command = argv[1];
    if (command == "ref") { extern int llama_solos_verify_ref(int, char **); return llama_solos_verify_ref(argc, argv); }   // solos-verify-ref.cpp
    if (command == "tile") {
        return argc == 4 ? run_tile(argv[2], argv[3]) : usage();
    }
    const char * model_path = argv[2];
    const char * out_path = nullptr;
    std::vector<llama_token> tokens;
    int n_vocab = 0;
    int n_threads = 0;                                      // 0: not given
    int n_gpu_layers = 0;
    double tolerance = CHECK_TOLERANCE;
    const char * load_mode = nullptr;   // as llama.cpp's --load-mode / --lazy-mode (nullptr: the default)
    const char * lazy_mode = nullptr;

    int i = 3;
    if (command == "logits") {
        if (argc < 4) {
            return usage();
        }
        out_path = argv[3];
        i = 4;
    } else if (command != "check") {
        return usage();
    }
    for (; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--tokens" && i + 1 < argc) {
            tokens = parse_tokens(argv[++i]);
        } else if (arg == "--n-vocab" && i + 1 < argc) {
            n_vocab = atoi(argv[++i]);
        } else if (arg == "--threads" && i + 1 < argc) {
            n_threads = atoi(argv[++i]);
        } else if ((arg == "--n-gpu-layers" || arg == "-ngl") && i + 1 < argc) {
            n_gpu_layers = atoi(argv[++i]);
        } else if (arg == "--load-mode" && i + 1 < argc) {
            load_mode = argv[++i];
        } else if (arg == "--lazy-mode" && i + 1 < argc) {
            lazy_mode = argv[++i];
        } else if (arg == "--tolerance" && command == "check" && i + 1 < argc) {
            tolerance = atof(argv[++i]);
        } else {
            return usage();
        }
    }
    if (command == "check" && tokens.empty()) {
        tokens = { 1 };
    }
    if (n_threads < 1) {
        const int hardware = (int) std::thread::hardware_concurrency();
        n_threads = command == "check" && hardware > 0 ? hardware : 4;
    }
    if (tokens.empty()) {
        fprintf(stderr, "llama-solos-verify: --tokens is required\n");
        return EXIT_USAGE;
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    if (load_mode != nullptr) {
        mparams.load_mode = llama_load_mode_from_str(load_mode);
    }
    if (lazy_mode != nullptr) {
        const std::string m = lazy_mode;
        if (m != "on" && m != "auto" && m != "off") {
            return usage();
        }
        mparams.lazy_mode = m == "on" ? LLAMA_LAZY_MODE_ON : m == "auto" ? LLAMA_LAZY_MODE_AUTO : LLAMA_LAZY_MODE_OFF;
    }
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (model == nullptr) {
        fprintf(stderr, "llama-solos-verify: failed to load %s\n", model_path);
        return 1;
    }

    solos_check_report report;
    if (command == "check") {
        // before the first decode, which would read past the end of a tensor the tile table is wrong about
        const bool ran = solos_check_model(model, n_threads, n_gpu_layers, tolerance, report);
        if (!ran || !report.solos_file || report.table_errors > 0) {
            const int failed = check_summary(report, ran, tolerance, 0, 0);
            llama_model_free(model);
            llama_backend_free();
            return failed;
        }
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) (tokens.size() < 32 ? 64 : tokens.size() * 2);
    cparams.n_batch         = (uint32_t) tokens.size();
    cparams.n_ubatch        = (uint32_t) tokens.size();
    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        fprintf(stderr, "llama-solos-verify: failed to create the context\n");
        llama_model_free(model);
        return 1;
    }

    if (n_vocab <= 0) {
        n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    }
    if (n_vocab <= 0) {
        fprintf(stderr, "llama-solos-verify: the model reports no vocabulary size: pass --n-vocab\n");
        return 1;
    }

    llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
    for (size_t t = 0; t < tokens.size(); ++t) {
        batch.token[t]     = tokens[t];
        batch.pos[t]       = (llama_pos) t;
        batch.n_seq_id[t]  = 1;
        batch.seq_id[t][0] = 0;
        batch.logits[t]    = 1;
    }
    batch.n_tokens = (int32_t) tokens.size();

    const int32_t rc = llama_decode(ctx, batch);
    if (rc != 0) {
        fprintf(stderr, "llama-solos-verify: llama_decode failed (%d)\n", rc);
        return 1;
    }

    int status = 0;
    if (out_path != nullptr) {
        FILE * out = fopen(out_path, "wb");
        if (out == nullptr) {
            fprintf(stderr, "llama-solos-verify: cannot write %s\n", out_path);
            return 1;
        }
        const int32_t header[2] = { (int32_t) tokens.size(), (int32_t) n_vocab };
        fwrite(header, sizeof(int32_t), 2, out);
        for (size_t t = 0; t < tokens.size(); ++t) {
            const float * logits = llama_get_logits_ith(ctx, (int32_t) t);
            if (logits == nullptr) {
                fprintf(stderr, "llama-solos-verify: no logits for position %zu\n", t);
                status = 1;
                break;
            }
            fwrite(logits, sizeof(float), (size_t) n_vocab, out);
        }
        fclose(out);
    }

    if (command == "check") {
        status = check_summary(report, true, tolerance, tokens.size(), n_vocab);
    } else {
        printf("llama-solos-verify: %s: %zu token(s) decoded, n_vocab %d, SOLOS fallback calls %lld\n",
            command.c_str(), tokens.size(), n_vocab, (long long) ggml_solos_fallback_count());
    }

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return status;
}
