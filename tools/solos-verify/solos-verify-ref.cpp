// llama-solos-verify ref: the reference decoders (ggml-solos-ref.h) on one tile's stored bytes, with no model.
//
//   llama-solos-verify ref TILE.bin OUT.bin
//
// TILE.bin (little-endian), written by solos/export/gguf_solos_tiletest.py (`write_reference`):
//   "SLRT", int32 out, in, codec, p1, p2 (the tile table's p0, p1, p2 of a reference tile);
//   the descriptor, the payload and the scales, each as int64 size + bytes (an empty descriptor: built from codec, p1, p2);
//   int32 n_shared, then per ternary dictionary: int64 id, its int8 symbols and its int32 offsets (int64 size + bytes each);
//   int32 n_cols, then n_cols * in float32 (the columns of x).
// OUT.bin: int32 has_y, out * in float32 (the dense weight, row-major), then, when has_y is 1, n_cols * out float32:
//   W x by the packed forward of a nested codec (sparse_residual, region_mixed).
//
//   llama-solos-verify ref logits MODEL.gguf OUT.bin --tokens 1,2,3 [--n-vocab N] [--threads N]
//
// The `logits` command with attention in float32: flash attention off (llama.cpp casts the keys and values to float16
// for it, src/llama-graph.cpp) and the cache float32 (the default is float16). For comparing a file loaded under
// LLAMA_SOLOS_ALLOW_REFERENCE with the same model written dense: with float16 keys and values, one that sits on a
// rounding boundary flips with the last bit of a weight, and the logits of two float32 executions of ONE dense model
// then differ by 1e-3, so nothing can be told apart at that level. OUT.bin as the `logits` command writes it.

#include "ggml-solos-ref.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int ref_logits(int argc, char ** argv) {
    std::vector<llama_token> tokens;
    int n_vocab = 0, n_threads = 4;
    for (int i = 5; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--tokens" && i + 1 < argc) {
            for (const char * p = argv[++i]; *p != '\0';) {
                char * end = nullptr;
                const long value = strtol(p, &end, 10);
                if (end == p) {
                    break;
                }
                tokens.push_back((llama_token) value);
                p = *end == ',' ? end + 1 : end;
            }
        } else if (arg == "--n-vocab" && i + 1 < argc) {
            n_vocab = atoi(argv[++i]);
        } else if (arg == "--threads" && i + 1 < argc) {
            n_threads = atoi(argv[++i]);
        } else {
            tokens.clear();
            break;
        }
    }
    if (argc < 5 || tokens.empty()) {
        fprintf(stderr, "usage: llama-solos-verify ref logits MODEL.gguf OUT.bin --tokens 1,2,3 [--n-vocab N] [--threads N]\n");
        return 2;
    }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[3], mparams);
    if (model == nullptr) {
        fprintf(stderr, "llama-solos-verify: failed to load %s\n", argv[3]);
        return 1;
    }
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) (tokens.size() < 32 ? 64 : tokens.size() * 2);
    cparams.n_batch         = (uint32_t) tokens.size();
    cparams.n_ubatch        = (uint32_t) tokens.size();
    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.type_k          = GGML_TYPE_F32;
    cparams.type_v          = GGML_TYPE_F32;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        fprintf(stderr, "llama-solos-verify: failed to create the context\n");
        llama_model_free(model);
        return 1;
    }
    if (n_vocab <= 0) {
        n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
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

    int status = n_vocab > 0 && llama_decode(ctx, batch) == 0 ? 0 : 1;
    FILE * out = status == 0 ? fopen(argv[4], "wb") : nullptr;
    if (out == nullptr) {
        fprintf(stderr, "llama-solos-verify: the decode failed, or %s cannot be written\n", argv[4]);
        status = 1;
    } else {
        const int32_t header[2] = { (int32_t) tokens.size(), (int32_t) n_vocab };
        bool wrote = fwrite(header, sizeof(int32_t), 2, out) == 2;
        for (size_t t = 0; t < tokens.size(); ++t) {
            const float * logits = llama_get_logits_ith(ctx, (int32_t) t);
            wrote = wrote && logits != nullptr && fwrite(logits, sizeof(float), (size_t) n_vocab, out) == (size_t) n_vocab;
        }
        if (fclose(out) != 0 || !wrote) {
            fprintf(stderr, "llama-solos-verify: failed to write the logits to %s\n", argv[4]);
            status = 1;
        }
    }
    printf("llama-solos-verify: ref logits: %zu token(s) decoded with float32 attention, n_vocab %d, SOLOS fallback calls %lld\n",
        tokens.size(), n_vocab, (long long) ggml_solos_fallback_count());

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return status;
}

static bool ref_read(FILE * f, void * dst, size_t size) {
    return size == 0 || fread(dst, 1, size, f) == size;
}

static bool ref_read_blob(FILE * f, std::vector<uint8_t> & blob) {
    int64_t size = 0;
    if (!ref_read(f, &size, sizeof(size)) || size < 0) {
        return false;
    }
    blob.resize((size_t) size);
    return ref_read(f, blob.data(), blob.size());
}

int llama_solos_verify_ref(int argc, char ** argv);

int llama_solos_verify_ref(int argc, char ** argv) {
    if (argc >= 3 && strcmp(argv[2], "logits") == 0) {
        return ref_logits(argc, argv);
    }
    if (argc != 4) {
        fprintf(stderr, "usage: llama-solos-verify ref TILE.bin OUT.bin\n"
                        "       llama-solos-verify ref logits MODEL.gguf OUT.bin --tokens 1,2,3 [--n-vocab N] [--threads N]\n");
        return 2;
    }
    const char * in_path = argv[2];
    const char * out_path = argv[3];
    FILE * f = fopen(in_path, "rb");
    if (f == nullptr) {
        fprintf(stderr, "llama-solos-verify: cannot read %s\n", in_path);
        return 1;
    }
    char magic[4];
    int32_t head[5];
    std::vector<uint8_t> desc, payload, scales;
    int32_t n_shared = 0, n_cols = 0;
    bool ok = ref_read(f, magic, 4) && memcmp(magic, "SLRT", 4) == 0 && ref_read(f, head, sizeof(head))
        && ref_read_blob(f, desc) && ref_read_blob(f, payload) && ref_read_blob(f, scales)
        && ref_read(f, &n_shared, sizeof(n_shared)) && n_shared >= 0 && n_shared < 4096;
    std::vector<std::vector<uint8_t>> symbols(ok ? n_shared : 0), offsets(ok ? n_shared : 0);
    std::vector<ggml_solos_ref_shared> shared(ok ? n_shared : 0);
    for (int i = 0; ok && i < n_shared; ++i) {
        ok = ref_read(f, &shared[i].id, sizeof(int64_t)) && ref_read_blob(f, symbols[i]) && ref_read_blob(f, offsets[i])
            && offsets[i].size() >= sizeof(int32_t);
        if (ok) {
            shared[i].sym = (const int8_t *) symbols[i].data();
            shared[i].off = (const int32_t *) offsets[i].data();
            shared[i].n_codewords = (int64_t) (offsets[i].size() / sizeof(int32_t)) - 1;
        }
    }
    const int64_t out = ok ? head[0] : 0, in = ok ? head[1] : 0;
    ok = ok && out > 0 && in > 0 && ref_read(f, &n_cols, sizeof(n_cols)) && n_cols >= 0;
    std::vector<float> x(ok ? (size_t) n_cols * in : 0);
    ok = ok && ref_read(f, x.data(), x.size() * sizeof(float));
    fclose(f);
    if (!ok) {
        fprintf(stderr, "llama-solos-verify: %s is not a reference tile test file\n", in_path);
        return 1;
    }

    if (desc.empty()) {
        desc.resize(64);
        desc.resize(ggml_solos_ref_desc_from_params(head[2], out, in, head[3], head[4], desc.data(), desc.size()));
        if (desc.empty()) {
            fprintf(stderr, "llama-solos-verify: the codec %s needs a stored descriptor\n", ggml_solos_ref_codec_name(head[2]));
            return 1;
        }
    }
    int codec = 0;
    int64_t d_out = 0, d_in = 0;
    if (!ggml_solos_ref_desc_root(desc.data(), desc.size(), &codec, &d_out, &d_in) || d_out != out || d_in != in || codec != head[2]) {
        fprintf(stderr, "llama-solos-verify: the descriptor is malformed, or is not of a %s tile of %d x %d\n",
            ggml_solos_ref_codec_name(head[2]), head[0], head[1]);
        return 1;
    }

    ggml_solos_ref_tile tile = {};
    tile.desc         = desc.data();
    tile.desc_size    = desc.size();
    tile.payload      = payload.data();
    tile.payload_size = payload.size();
    tile.scales       = scales.data();
    tile.scales_size  = scales.size();
    tile.shared       = shared.data();
    tile.n_shared     = n_shared;

    char err[512] = "";
    std::vector<float> w((size_t) out * in);
    if (!ggml_solos_ref_decode(&tile, w.data(), err, sizeof(err))) {
        fprintf(stderr, "llama-solos-verify: %s\n", err);
        return 1;
    }

    std::vector<float> y;
    int32_t has_y = 0;
    const bool nested = codec == GGML_SOLOS_REF_SPARSE_RESIDUAL || codec == GGML_SOLOS_REF_REGION_MIXED;
    if (nested && n_cols > 0) {
        y.resize((size_t) n_cols * out);
        if (ggml_solos_ref_nested_forward(&tile, x.data(), in, n_cols, y.data(), out, err, sizeof(err))) {
            has_y = 1;
        } else {
            printf("llama-solos-verify: ref: no packed forward: %s\n", err);
        }
    }

    FILE * out_file = fopen(out_path, "wb");
    if (out_file == nullptr) {
        fprintf(stderr, "llama-solos-verify: cannot write %s\n", out_path);
        return 1;
    }
    bool wrote = fwrite(&has_y, sizeof(has_y), 1, out_file) == 1 && fwrite(w.data(), sizeof(float), w.size(), out_file) == w.size();
    if (has_y) {
        wrote = wrote && fwrite(y.data(), sizeof(float), y.size(), out_file) == y.size();
    }
    wrote = fclose(out_file) == 0 && wrote;
    if (!wrote) {
        fprintf(stderr, "llama-solos-verify: failed to write %s\n", out_path);
        return 1;
    }
    printf("llama-solos-verify: ref: %s, %d x %d, descriptor %zu bytes, %d column(s)%s\n", ggml_solos_ref_codec_name(codec),
        head[0], head[1], desc.size(), n_cols, has_y ? ", packed forward" : "");
    return 0;
}
