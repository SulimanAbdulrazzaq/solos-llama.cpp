// llama-solos-cuda-check: the SOLOS operations of a device backend against the reference kernels.
//
//   llama-solos-cuda-check kernels [--full] [--cpu]
//       Every SOLOS kernel mode, tile by tile: synthetic tiles (random packed bytes are valid tiles), each operation
//       computed by the backend of the first GPU device with its operands in that device's memory, compared with the
//       reference kernels of ggml-solos.c called directly. --full adds the production shapes and row counts.
//       --cpu (or no GPU device) checks the CPU backend's operations instead: a self-check of this tool.
//   llama-solos-cuda-check ftrellis [--full] [--cpu]
//       The Factored Trellis (GGML_SOLOS_FTRELLIS): each case is the two chained TRELLIS nodes the fork's graph emits for
//       a factored tile (B, then A on B's rank-wide result), dense and expert-grouped, against the reference forward
//       of the tile. --full adds the 27B MLP gate at both factored rates. --cpu: the CPU backend (a self-check).
//   llama-solos-cuda-check model MODEL.gguf --tokens 1,2,3 [--steps K] [--gpu-layers N] [--n-vocab N] [--threads N]
//       A whole model twice: on the host (no layer offloaded: the reference kernels) and with N layers offloaded
//       (default: all). Each run decodes the tokens as one batch, then K more tokens one at a time (default 16; the
//       host run picks them, the offloaded run replays them). Compares the logits of every position and prints the
//       SOLOS fallback count of the offloaded run (expected 0).
//   llama-solos-cuda-check tiles [--small] [--cpu] [--reps N]
//       What one packed product costs, no model: the shapes and rates of the 27B dense model's tiles (Qwen3.8-27B: the
//       seven EXL3 shapes at K = 1, 2, 3, 4 with 3inst and 1.5, 2.5 with mul1, an int8 head slice, a resident ternary
//       tile), one column each as in generation. A graph of 16 products of one tile is computed N times; prints
//       microseconds per product, picoseconds per weight, and the error against the reference kernel. --small: two
//       shapes and two rates (a check of this command on a CPU).
//   llama-solos-cuda-check bench MODEL.gguf [--prompt N] [--gen N] [--gpu-layers N] [--threads N] [--nodes]
//       Speed of one stream, no comparison: a prompt of N tokens as one batch (prefill tokens/s), then N tokens
//       generated one at a time, each step a decode, the logits read back and the top token taken (decode tokens/s:
//       the loop a sampler runs). Prints the operations of the one-token graph first (how many SOLOS operations of
//       each codec, how many other nodes, the SOLOS kernel launches a device makes for them) and the SOLOS fallback
//       count at the end (expected 0). --nodes also lists every node of the one-token graph in order.
//
// Bars (spec V3 = Gate R1a of the SOLOS repository): max relative error <= 2e-2 and cosine similarity >= 0.9995 per
// case, where max relative error = max |got - ref| / max |ref|; a lookup (no sum) must equal the reference bit for
// bit. Exit code 0 only when every case passes.

#include "solos-check.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama.h"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

static int usage() {
    fprintf(stderr,
        "usage: llama-solos-cuda-check kernels [--full] [--cpu]\n"
        "       llama-solos-cuda-check ftrellis [--full] [--cpu]\n"
        "       llama-solos-cuda-check cols [--cpu] [--dump FILE]\n"
        "       llama-solos-cuda-check model MODEL.gguf --tokens 1,2,3 [--steps K] [--gpu-layers N] [--n-vocab N] [--threads N]\n"
        "       llama-solos-cuda-check tiles [--small] [--cpu] [--reps N] [--cols N]\n"
        "       llama-solos-cuda-check bench MODEL.gguf [--prompt N] [--gen N] [--gpu-layers N] [--threads N] [--nodes]\n");
    return 2;
}

// ---- kernels ------------------------------------------------------------------------------------------------------------

static ggml_tensor * make_tensor(ggml_context * ctx, const solos_check_blob & blob, const char * name) {
    ggml_tensor * t = ggml_new_tensor(ctx, blob.type, blob.n_dims, blob.ne);
    ggml_set_name(t, name);
    GGML_ASSERT(ggml_nbytes(t) == blob.data.size());
    return t;
}

// one case on `backend`: the packed operands in a weights buffer of the backend, the node computed by the backend
static solos_check_result compute_on_backend(ggml_backend_t backend, const solos_check_case & c, std::vector<float> & got) {
    const ggml_solos_params & p = c.params;

    ggml_init_params wparams = { ggml_tensor_overhead() * 16, nullptr, true };
    ggml_context_ptr ctx_w { ggml_init(wparams) };
    ggml_init_params gparams = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx_g { ggml_init(gparams) };
    GGML_ASSERT(ctx_w && ctx_g);

    // weights: the payloads, the scales, the codebook and the expert map
    ggml_tensor * payload[GGML_SOLOS_MAX_PAYLOAD] = {};
    std::vector<std::pair<ggml_tensor *, const solos_check_blob *>> weights;
    for (int i = 0; i < p.n_payload; ++i) {
        payload[i] = make_tensor(ctx_w.get(), c.payload[i], "payload");
        weights.emplace_back(payload[i], &c.payload[i]);
    }
    ggml_tensor * scales = nullptr, * extra = nullptr, * map = nullptr;
    if (p.has_scales) {
        scales = make_tensor(ctx_w.get(), c.scales, "scales");
        weights.emplace_back(scales, &c.scales);
    }
    if (p.has_extra) {
        extra = make_tensor(ctx_w.get(), c.extra, "extra");
        weights.emplace_back(extra, &c.extra);
    }
    if (c.spec.op == GGML_OP_SOLOS_MUL_MAT_ID) {
        map = make_tensor(ctx_w.get(), c.map, "map");
        weights.emplace_back(map, &c.map);
    }
    ggml_backend_buffer_ptr buf_w { ggml_backend_alloc_ctx_tensors(ctx_w.get(), backend) };
    GGML_ASSERT(buf_w);
    ggml_backend_buffer_set_usage(buf_w.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (const auto & [t, blob] : weights) {
        ggml_backend_tensor_set(t, blob->data.data(), 0, blob->data.size());
    }

    // the graph: one SOLOS node
    ggml_tensor * x = nullptr, * ids = nullptr, * node = nullptr;
    if (c.spec.op != GGML_OP_SOLOS_GET_ROWS) {
        x = make_tensor(ctx_g.get(), c.x, "x");
        ggml_set_input(x);
    }
    if (c.spec.op != GGML_OP_SOLOS_MUL_MAT) {
        ids = make_tensor(ctx_g.get(), c.ids, "ids");
        ggml_set_input(ids);
    }
    ggml_tensor * mid = nullptr;
    if (p.mode == GGML_SOLOS_FTRELLIS) {
        // the Factored Trellis as the fork's graph runs it (llama-solos.cpp solos_ftrellis_mm): B's TRELLIS node, then
        // A's on its rank-wide F32 result
        ggml_solos_params pb_params, pa_params;
        GGML_ASSERT(ggml_solos_ftrellis_factor_params(&p, 0, &pb_params) && ggml_solos_ftrellis_factor_params(&p, 1, &pa_params));
        ggml_tensor * pb[GGML_SOLOS_MAX_PAYLOAD] = { payload[0], nullptr, nullptr, nullptr };
        ggml_tensor * pa[GGML_SOLOS_MAX_PAYLOAD] = { payload[1], nullptr, nullptr, nullptr };
        if (c.spec.op == GGML_OP_SOLOS_MUL_MAT_ID) {
            mid  = ggml_solos_mul_mat_id(ctx_g.get(), &pb_params, pb, scales, nullptr, x, ids, map);
            node = ggml_solos_mul_mat_id(ctx_g.get(), &pa_params, pa, payload[2], nullptr, mid, ids, map);
        } else {
            mid  = ggml_solos_mul_mat(ctx_g.get(), &pb_params, pb, scales, nullptr, x);
            node = ggml_solos_mul_mat(ctx_g.get(), &pa_params, pa, payload[2], nullptr, mid);
        }
    } else {
        switch (c.spec.op) {
            case GGML_OP_SOLOS_MUL_MAT:    node = ggml_solos_mul_mat(ctx_g.get(), &p, payload, scales, extra, x); break;
            case GGML_OP_SOLOS_MUL_MAT_ID: node = ggml_solos_mul_mat_id(ctx_g.get(), &p, payload, scales, extra, x, ids, map); break;
            default:                       node = ggml_solos_get_rows(ctx_g.get(), &p, payload, scales, extra, ids); break;
        }
    }
    ggml_set_output(node);

    if (!ggml_backend_supports_op(backend, node) || (mid != nullptr && !ggml_backend_supports_op(backend, mid))) {
        return SOLOS_CHECK_UNSUPPORTED;
    }

    ggml_cgraph * gf = ggml_new_graph(ctx_g.get());
    ggml_build_forward_expand(gf, node);
    ggml_gallocr_ptr galloc { ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)) };
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), gf));
    if (x != nullptr) {
        ggml_backend_tensor_set(x, c.x.data.data(), 0, c.x.data.size());
    }
    if (ids != nullptr) {
        ggml_backend_tensor_set(ids, c.ids.data.data(), 0, c.ids.data.size());
    }

    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    got.resize(ggml_nelements(node));
    ggml_backend_tensor_get(node, got.data(), 0, ggml_nbytes(node));
    return SOLOS_CHECK_COMPUTED;
}

// `cols`: plain EXL3 products of 1 to 8 columns (solos_check_cols_specs) instead of the kernel list. `dump` receives every
// computed result as raw float32: two runs that differ only in GGML_SOLOS_EXL3_COLS / GGML_SOLOS_EXL3_SHFL must write the
// SAME bytes (`cmp`), which is the many-column and the one-load tile kernels' bar on a device.
static int run_kernels(bool full, bool force_cpu, bool cols = false, const char * dump = nullptr, bool ftrellis = false) {
    ggml_backend_load_all();

    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !force_cpu && dev == nullptr; ++i) {
        ggml_backend_dev_t cur = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(cur);
        dev = (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) ? cur : nullptr;
    }
    const bool on_device = dev != nullptr;
    if (!on_device) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        printf("llama-solos-cuda-check: %s: checking the CPU backend's SOLOS operations (a self-check of this tool, "
               "NOT a check of a device kernel)\n", force_cpu ? "--cpu" : "no GPU device in this build");
    }
    GGML_ASSERT(dev != nullptr);
    ggml_backend_ptr backend { ggml_backend_dev_init(dev, nullptr) };
    GGML_ASSERT(backend);
    printf("llama-solos-cuda-check: backend %s (%s)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));

    FILE * dumped = dump != nullptr ? fopen(dump, "wb") : nullptr;
    if (dump != nullptr && dumped == nullptr) {
        fprintf(stderr, "llama-solos-cuda-check: cannot write %s\n", dump);
        return 2;
    }
    const auto specs = ftrellis ? solos_check_ftrellis_specs(full) : cols ? solos_check_cols_specs(true) : solos_check_specs(full ? 2 : 1);
    const int n_fail = solos_check_run(specs,
        [&](const solos_check_case & c, std::vector<float> & got) {
            const solos_check_result result = compute_on_backend(backend.get(), c, got);
            if (dumped != nullptr && result == SOLOS_CHECK_COMPUTED) {
                fwrite(got.data(), sizeof(float), got.size(), dumped);
            }
            return result;
        },
        // a quantized mainline type inside a SOLOS weight is left to the host by the device kernels (solos-moe.cu)
        [&](const solos_check_spec & spec) {
            return on_device && spec.mode == GGML_SOLOS_NATIVE && ggml_is_quantized(spec.native_type);
        });
    if (dumped != nullptr) {
        fclose(dumped);
        printf("llama-solos-cuda-check: every result written to %s (compare two runs with cmp)\n", dump);
    }
    printf("llama-solos-cuda-check: %s on %s: %s\n", ftrellis ? "ftrellis" : cols ? "cols" : "kernels", ggml_backend_dev_name(dev), n_fail == 0 ? "PASS" : "FAIL");
    return n_fail == 0 ? 0 : 1;
}

// ---- tiles --------------------------------------------------------------------------------------------------------------

// `n_products` products of one tile and one column in ONE graph, computed `reps` times after a first, untimed pass
// (which also lets a backend capture the repeated graph). The time of a pass / n_products is the device time of one
// product with its launches, as a token pays it; `got` is the last product.
static solos_check_result time_on_backend(
        ggml_backend_t backend, const solos_check_case & c, int n_products, int reps, double & us_per_product,
        std::vector<float> & got) {
    const ggml_solos_params & p = c.params;

    ggml_init_params wparams = { ggml_tensor_overhead() * 16, nullptr, true };
    ggml_context_ptr ctx_w { ggml_init(wparams) };
    ggml_init_params gparams = { ggml_tensor_overhead() * (size_t) (n_products + 8) + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx_g { ggml_init(gparams) };
    GGML_ASSERT(ctx_w && ctx_g);

    ggml_tensor * payload[GGML_SOLOS_MAX_PAYLOAD] = {};
    std::vector<std::pair<ggml_tensor *, const solos_check_blob *>> weights;
    for (int i = 0; i < p.n_payload; ++i) {
        payload[i] = make_tensor(ctx_w.get(), c.payload[i], "payload");
        weights.emplace_back(payload[i], &c.payload[i]);
    }
    ggml_tensor * scales = nullptr, * extra = nullptr;
    if (p.has_scales) {
        scales = make_tensor(ctx_w.get(), c.scales, "scales");
        weights.emplace_back(scales, &c.scales);
    }
    if (p.has_extra) {
        extra = make_tensor(ctx_w.get(), c.extra, "extra");
        weights.emplace_back(extra, &c.extra);
    }
    ggml_backend_buffer_ptr buf_w { ggml_backend_alloc_ctx_tensors(ctx_w.get(), backend) };
    GGML_ASSERT(buf_w);
    ggml_backend_buffer_set_usage(buf_w.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (const auto & [t, blob] : weights) {
        ggml_backend_tensor_set(t, blob->data.data(), 0, blob->data.size());
    }

    ggml_tensor * x = make_tensor(ctx_g.get(), c.x, "x");
    ggml_set_input(x);
    ggml_cgraph * gf = ggml_new_graph(ctx_g.get());
    ggml_tensor * node = nullptr;
    for (int i = 0; i < n_products; ++i) {
        node = ggml_solos_mul_mat(ctx_g.get(), &p, payload, scales, extra, x);
        ggml_set_output(node);
        if (i == 0 && !ggml_backend_supports_op(backend, node)) {
            return SOLOS_CHECK_UNSUPPORTED;
        }
        ggml_build_forward_expand(gf, node);
    }
    ggml_gallocr_ptr galloc { ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)) };
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), gf));
    ggml_backend_tensor_set(x, c.x.data.data(), 0, c.x.data.size());

    for (int warm = 0; warm < 3; ++warm) {
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    }
    const int64_t t0 = ggml_time_us();
    for (int r = 0; r < reps; ++r) {
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);   // waits for the device
    }
    us_per_product = (double) (ggml_time_us() - t0) / ((double) reps * n_products);

    got.resize(ggml_nelements(node));
    ggml_backend_tensor_get(node, got.data(), 0, ggml_nbytes(node));
    return SOLOS_CHECK_COMPUTED;
}

// `cols`: columns of every product (1: a generated token; 2 to 8: a pass that verifies drafted tokens, where
// GGML_SOLOS_EXL3_COLS=1 decodes each weight once for all of them). The printed cost is of ONE product of `cols` columns.
static int run_tiles(bool small, bool force_cpu, int reps, int cols) {
    ggml_backend_load_all();
    ggml_time_init();

    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !force_cpu && dev == nullptr; ++i) {
        ggml_backend_dev_t cur = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(cur);
        dev = (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) ? cur : nullptr;
    }
    if (dev == nullptr) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        printf("llama-solos-cuda-check: %s: timing the CPU backend's SOLOS operations (NOT a device number)\n",
            force_cpu ? "--cpu" : "no GPU device in this build");
    }
    GGML_ASSERT(dev != nullptr);
    ggml_backend_ptr backend { ggml_backend_dev_init(dev, nullptr) };
    GGML_ASSERT(backend);
    printf("llama-solos-cuda-check: tiles on %s (%s), %d column(s), 16 products a graph, %d timed pass(es)\n",
        ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), cols, reps);

    struct shape { const char * role; int out, in; };
    struct rate  { const char * name; int mode, p0, p1; };
    // the EXL3 tiles of Qwen3.8-27B (out x in) and the rates its 3.0-BPW file holds
    const std::vector<shape> shapes = small
        ? std::vector<shape>{ { "k / v", 1024, 5120 }, { "o / out_proj", 5120, 6144 } }
        : std::vector<shape>{ { "gate / up", 17408, 5120 }, { "down", 5120, 17408 }, { "q", 12288, 5120 },
                              { "in_proj_qkv", 10240, 5120 }, { "in_proj_z", 6144, 5120 }, { "o / out_proj", 5120, 6144 },
                              { "k / v", 1024, 5120 } };
    const std::vector<rate> rates = small
        ? std::vector<rate>{ { "exl3-3inst-K3", GGML_SOLOS_TRELLIS, 6, 0 }, { "exl3-mul1-K2.5", GGML_SOLOS_TRELLIS, 5, 2 } }
        : std::vector<rate>{ { "exl3-3inst-K1", GGML_SOLOS_TRELLIS, 2, 0 },  { "exl3-mul1-K1.5", GGML_SOLOS_TRELLIS, 3, 2 },
                             { "exl3-3inst-K2", GGML_SOLOS_TRELLIS, 4, 0 },  { "exl3-mul1-K2.5", GGML_SOLOS_TRELLIS, 5, 2 },
                             { "exl3-3inst-K3", GGML_SOLOS_TRELLIS, 6, 0 },  { "exl3-3inst-K4", GGML_SOLOS_TRELLIS, 8, 0 } };

    std::vector<solos_check_spec> specs;
    uint64_t seed = 700001;
    auto add = [&](const char * role, const rate & r, int out, int in) {
        solos_check_spec spec;
        spec.op = GGML_OP_SOLOS_MUL_MAT; spec.mode = r.mode; spec.out = out; spec.in = in; spec.p0 = r.p0; spec.p1 = r.p1;
        spec.native_type = GGML_TYPE_I8; spec.n_cols = cols; spec.seed = seed++;
        char name[160];
        snprintf(name, sizeof(name), "%-16s %6dx%-6d %-13s", r.name, out, in, role);
        spec.name = name;
        specs.push_back(spec);
    };
    for (const auto & r : rates) {
        for (const auto & sh : shapes) {
            add(sh.role, r, sh.out, sh.in);
        }
    }
    // the output head (int8, a slice of its 248,320 rows) and a resident ternary tile
    add("head rows", { "int_affine-8", GGML_SOLOS_AFFINE, 8, 0 }, small ? 4096 : 32768, 5120);
    add("ternary", { "rowlut", GGML_SOLOS_ROWLUT, 0, 0 }, 5120, 5120);

    int n_fail = 0;
    double exl3_weights = 0.0, exl3_us = 0.0;
    for (const auto & spec : specs) {
        const solos_check_case c = solos_check_build(spec);
        std::vector<float> got;
        double us = 0.0;
        if (time_on_backend(backend.get(), c, 16, reps, us, got) == SOLOS_CHECK_UNSUPPORTED) {
            printf("FAIL  %s  (the backend reports the operation unsupported)\n", spec.name.c_str());
            n_fail++;
            continue;
        }
        const solos_check_stats st = solos_check_compare(c, got);
        const double weights = (double) spec.out * spec.in;
        printf("%s  %s  %9.1f us a product  %9.3f ps a weight  %7.3f e12 weights/s  rel %.3e\n", st.pass ? "PASS" : "FAIL",
            spec.name.c_str(), us, us * 1e6 / weights, weights / us * 1e-6, st.max_rel);
        fflush(stdout);
        n_fail += st.pass ? 0 : 1;
        if (spec.mode == GGML_SOLOS_TRELLIS) {
            exl3_weights += weights;
            exl3_us      += us;
        }
    }
    if (exl3_weights > 0.0) {
        // the first 3.0-BPW file of 2026-11-15: 23.3e9 weights a token in 381 EXL3 tiles (a later file of the same model
        // and budget has other rates and nearly the same weight count)
        const double ps = exl3_us * 1e6 / exl3_weights;
        printf("\nEXL3, every listed tile once: %.3f ps a weight. A token of the 27B file reads 23.3e9 EXL3 weights: %.1f ms at\n"
               "that cost (the listed tiles weigh every shape and rate equally; the file does not). 40 tokens/s leaves 25 ms\n"
               "a token for these products AND the rest of the graph.\n", ps, ps * 23.3e9 * 1e-9);
    }
    printf("llama-solos-cuda-check: tiles on %s: %s\n", ggml_backend_dev_name(dev), n_fail == 0 ? "PASS" : "FAIL");
    return n_fail == 0 ? 0 : 1;
}

// ---- model --------------------------------------------------------------------------------------------------------------

static std::vector<llama_token> parse_tokens(const char * text) {
    std::vector<llama_token> tokens;
    const char * cur = text;
    while (*cur != 0) {
        char * end = nullptr;
        const long value = strtol(cur, &end, 10);
        if (end == cur) {
            break;
        }
        tokens.push_back((llama_token) value);
        cur = *end == ',' ? end + 1 : end;
    }
    return tokens;
}

static bool copy_logits(llama_context * ctx, int32_t i, int n_vocab, std::vector<float> & logits) {
    const float * row = llama_get_logits_ith(ctx, i);
    if (row == nullptr) {
        return false;
    }
    logits.insert(logits.end(), row, row + n_vocab);
    return true;
}

// The logits of every position: the prompt `tokens` as one batch, then `steps` more tokens decoded one at a time (the
// repeated one-token graph that generation runs and CUDA graphs capture). `forced`: empty = each step takes the top
// token of the previous position and records it; otherwise the recorded tokens are replayed.
static bool model_logits(const char * path, int n_gpu_layers, const std::vector<llama_token> & tokens, int steps,
        std::vector<llama_token> & forced, int n_threads, int & n_vocab, std::vector<float> & logits) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(path, mparams);
    if (model == nullptr) {
        fprintf(stderr, "llama-solos-cuda-check: failed to load %s\n", path);
        return false;
    }
    if (n_vocab <= 0) {
        n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    }

    const size_t n_positions = tokens.size() + (size_t) steps;
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) (n_positions < 32 ? 64 : n_positions * 2);
    cparams.n_batch         = (uint32_t) tokens.size();
    cparams.n_ubatch        = (uint32_t) tokens.size();
    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads;
    llama_context * ctx = llama_init_from_model(model, cparams);
    bool ok = ctx != nullptr && n_vocab > 0;

    if (ok) {
        const bool replay = !forced.empty();
        llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
        for (size_t i = 0; i < tokens.size(); ++i) {
            batch.token[i]     = tokens[i];
            batch.pos[i]       = (llama_pos) i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = 1;
        }
        batch.n_tokens = (int32_t) tokens.size();
        ok = llama_decode(ctx, batch) == 0;
        for (size_t i = 0; ok && i < tokens.size(); ++i) {
            ok = copy_logits(ctx, (int32_t) i, n_vocab, logits);
        }
        for (int s = 0; ok && s < steps; ++s) {
            llama_token next;
            if (replay) {
                next = forced[(size_t) s];
            } else {
                const float * last = logits.data() + logits.size() - (size_t) n_vocab;
                next = (llama_token) (std::max_element(last, last + n_vocab) - last);
                forced.push_back(next);
            }
            batch.token[0]     = next;
            batch.pos[0]       = (llama_pos) (tokens.size() + (size_t) s);
            batch.n_seq_id[0]  = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0]    = 1;
            batch.n_tokens     = 1;
            ok = llama_decode(ctx, batch) == 0 && copy_logits(ctx, 0, n_vocab, logits);
        }
        llama_batch_free(batch);
    }
    if (!ok) {
        fprintf(stderr, "llama-solos-cuda-check: decoding failed (%d layers offloaded)\n", n_gpu_layers);
    }
    if (ctx != nullptr) {
        llama_free(ctx);
    }
    llama_model_free(model);
    return ok;
}

static int run_model(const char * path, const std::vector<llama_token> & tokens, int steps, int n_gpu_layers, int n_vocab,
        int n_threads) {
    llama_backend_init();

    std::vector<float> host, device;
    std::vector<llama_token> forced;
    if (!model_logits(path, 0, tokens, steps, forced, n_threads, n_vocab, host)) {
        return 1;
    }
    if (steps > 0 && forced.empty()) {
        return 1;
    }
    const int64_t fallback_before = ggml_solos_fallback_count();
    if (!model_logits(path, n_gpu_layers, tokens, steps, forced, n_threads, n_vocab, device)) {
        return 1;
    }
    const int64_t fallback = ggml_solos_fallback_count() - fallback_before;

    solos_check_case c;
    c.ref = host;
    const solos_check_stats st = solos_check_compare(c, device);
    const size_t n_positions = host.size() / (size_t) n_vocab;
    size_t n_top1 = 0;
    for (size_t i = 0; i < n_positions && device.size() == host.size(); ++i) {
        const float * a = host.data() + i * (size_t) n_vocab;
        const float * b = device.data() + i * (size_t) n_vocab;
        n_top1 += (std::max_element(a, a + n_vocab) - a) == (std::max_element(b, b + n_vocab) - b) ? 1 : 0;
    }
    const bool pass = st.pass && n_top1 == n_positions && fallback == 0;
    printf("llama-solos-cuda-check: model: %zu prompt position(s) and %d one-token step(s), n_vocab %d, %d layer(s) offloaded\n",
        tokens.size(), steps, n_vocab, n_gpu_layers);
    printf("  logits, offloaded vs host: rel %.3e (bar <= %.0e), cos %.8f (bar >= %.4f), top-1 equal at %zu / %zu position(s)\n",
        st.max_rel, SOLOS_CHECK_MAX_REL, st.cosine, SOLOS_CHECK_MIN_COS, n_top1, n_positions);
    printf("  SOLOS fallback calls in the offloaded run: %lld (expected 0)\n", (long long) fallback);
    printf("llama-solos-cuda-check: model: %s\n", pass ? "PASS" : "FAIL");

    llama_backend_free();
    return pass ? 0 : 1;
}

// ---- bench --------------------------------------------------------------------------------------------------------------

// the operations of a graph, counted by the scheduler's callback (it asks before every node; the answer "no" changes
// nothing in what is computed)
struct solos_census {
    std::map<std::string, int64_t> ops;     // every node by operation
    std::map<std::string, int64_t> solos;   // SOLOS nodes by operation and codec
    int64_t n_nodes    = 0;
    int64_t n_launches = 0;                  // SOLOS kernel launches on a device (solos-*.cu)
    bool    tile       = true;               // the EXL3 tile kernels serve a few tokens (GGML_SOLOS_EXL3_TILE)
    bool    list       = false;              // print every node
};

static bool census_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    solos_census & census = *(solos_census *) user_data;
    if (!ask) {
        return true;
    }
    census.n_nodes++;
    census.ops[ggml_op_name(t->op)]++;
    if (census.list) {
        printf("    node %5lld  %-20s [%lld, %lld, %lld, %lld]  %s\n", (long long) census.n_nodes, ggml_op_name(t->op),
            (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], t->name);
    }
    if (ggml_solos_is_op(t->op)) {
        ggml_solos_params p;
        ggml_solos_get_params(t, &p);
        census.solos[std::string(ggml_op_name(t->op)) + " " + ggml_solos_mode_name(p.mode)]++;
        // launches per operation: EXL3 two with the tile kernels (three without), NanoQuant two, a row codec one
        census.n_launches += p.mode == GGML_SOLOS_TRELLIS ? (census.tile ? 2 : 3) : p.mode == GGML_SOLOS_SIGN ? 2 : 1;
    }
    return false;
}

static void print_census(const solos_census & census) {
    int64_t n_solos = 0;
    for (const auto & [name, n] : census.solos) {
        n_solos += n;
    }
    printf("  one-token graph: %lld node(s), %lld of them SOLOS operation(s)\n", (long long) census.n_nodes, (long long) n_solos);
    for (const auto & [name, n] : census.solos) {
        printf("    %-40s %6lld\n", name.c_str(), (long long) n);
    }
    printf("    SOLOS kernel launches when every one runs on a device: %lld (EXL3 tile kernels %s)\n",
        (long long) census.n_launches, census.tile ? "on: 2 per operation" : "off: 3 per operation");
    printf("  every operation of the graph (views and reshapes launch nothing; a backend may fuse neighbours):\n");
    for (const auto & [name, n] : census.ops) {
        printf("    %-40s %6lld\n", name.c_str(), (long long) n);
    }
}

static llama_token top_token(llama_context * ctx, int n_vocab) {
    const float * row = llama_get_logits_ith(ctx, 0);   // waits for the device
    if (row == nullptr) {
        return -1;
    }
    return (llama_token) (std::max_element(row, row + n_vocab) - row);
}

static void one_token(llama_batch & batch, llama_token token, llama_pos pos) {
    batch.token[0]     = token;
    batch.pos[0]       = pos;
    batch.n_seq_id[0]  = 1;
    batch.seq_id[0][0] = 0;
    batch.logits[0]    = 1;
    batch.n_tokens     = 1;
}

static int run_bench(const char * path, int n_prompt, int n_gen, int n_gpu_layers, int n_threads, bool list_nodes) {
    llama_backend_init();

    const int64_t t_load = ggml_time_us();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(path, mparams);
    if (model == nullptr) {
        fprintf(stderr, "llama-solos-cuda-check: failed to load %s\n", path);
        return 1;
    }
    const double load_s  = (ggml_time_us() - t_load) / 1e6;
    const int    n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    printf("llama-solos-cuda-check: bench: %s, %d layer(s) offloaded, load %.1f s\n", path, n_gpu_layers, load_s);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) (n_prompt + n_gen + 16);
    cparams.n_batch         = (uint32_t) n_prompt;
    cparams.n_ubatch        = (uint32_t) n_prompt;
    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads;

    // the operations of the one-token graph: a context of its own, two steps
    {
        solos_census census;
        const char * env = getenv("GGML_SOLOS_EXL3_TILE");
        census.tile = env == nullptr || atoi(env) != 0;
        const bool tile = census.tile;
        llama_context_params counted = cparams;
        counted.cb_eval           = census_cb;
        counted.cb_eval_user_data = &census;
        llama_context * ctx = llama_init_from_model(model, counted);
        bool ok = ctx != nullptr;
        if (ok) {
            llama_batch batch = llama_batch_init(1, 0, 1);
            one_token(batch, 1 % n_vocab, 0);
            ok = llama_decode(ctx, batch) == 0 && top_token(ctx, n_vocab) >= 0;
            census = solos_census();   // count the second step: the repeated graph
            census.tile = tile;
            census.list = list_nodes;
            one_token(batch, 2 % n_vocab, 1);
            ok = ok && llama_decode(ctx, batch) == 0 && top_token(ctx, n_vocab) >= 0;
            llama_batch_free(batch);
            llama_free(ctx);
        }
        if (!ok) {
            fprintf(stderr, "llama-solos-cuda-check: bench: the counting step failed\n");
            llama_model_free(model);
            return 1;
        }
        print_census(census);
    }

    const int64_t fallback_before = ggml_solos_fallback_count();
    llama_context * ctx = llama_init_from_model(model, cparams);
    bool ok = ctx != nullptr;
    double prefill_s = 0.0;
    std::vector<double> step_ms;
    if (ok) {
        // prefill: one batch; only the last position's logits are asked for, as a chat does
        llama_batch batch = llama_batch_init(n_prompt, 0, 1);
        for (int i = 0; i < n_prompt; ++i) {
            batch.token[i]     = (llama_token) (1 + ((int64_t) i * 7919) % (n_vocab - 1));
            batch.pos[i]       = i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = i == n_prompt - 1;
        }
        batch.n_tokens = n_prompt;
        const int64_t t0 = ggml_time_us();
        ok = llama_decode(ctx, batch) == 0;
        llama_synchronize(ctx);
        prefill_s = (ggml_time_us() - t0) / 1e6;
        const float * row = ok ? llama_get_logits_ith(ctx, n_prompt - 1) : nullptr;
        ok = row != nullptr;
        llama_token next = ok ? (llama_token) (std::max_element(row, row + n_vocab) - row) : 0;

        // decode: one token a step, the logits read back and the top token taken
        for (int s = 0; ok && s < n_gen; ++s) {
            const int64_t t1 = ggml_time_us();
            one_token(batch, next, n_prompt + s);
            ok = llama_decode(ctx, batch) == 0;
            next = ok ? top_token(ctx, n_vocab) : -1;
            ok = ok && next >= 0;
            step_ms.push_back((ggml_time_us() - t1) / 1e3);
        }
        llama_batch_free(batch);
    }
    const int64_t fallback = ggml_solos_fallback_count() - fallback_before;

    if (ok) {
        printf("  prefill: %d token(s) in %.3f s = %.2f tokens/s\n", n_prompt, prefill_s, n_prompt / prefill_s);
        double total = 0.0;
        for (double ms : step_ms) {
            total += ms;
        }
        printf("  decode:  %d token(s) in %.3f s = %.2f tokens/s (every step)\n", n_gen, total / 1e3, n_gen / (total / 1e3));
        // the first steps build the repeated graph (a CUDA graph is captured on the second identical call)
        const size_t skip = step_ms.size() > 8 ? 3 : 0;
        if (skip > 0) {
            std::vector<double> steady(step_ms.begin() + skip, step_ms.end());
            double sum = 0.0;
            for (double ms : steady) {
                sum += ms;
            }
            std::sort(steady.begin(), steady.end());
            printf("  decode, steady (steps %zu..%zu): %.2f tokens/s; ms per token: mean %.3f, median %.3f, min %.3f, max %.3f\n",
                skip + 1, step_ms.size(), steady.size() / (sum / 1e3), sum / steady.size(), steady[steady.size() / 2],
                steady.front(), steady.back());
        }
        printf("  SOLOS fallback calls: %lld (expected 0)\n", (long long) fallback);
    } else {
        fprintf(stderr, "llama-solos-cuda-check: bench: decoding failed\n");
    }
    if (ctx != nullptr) {
        llama_free(ctx);
    }
    llama_model_free(model);
    llama_backend_free();
    return ok && fallback == 0 ? 0 : 1;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        return usage();
    }
    const std::string command = argv[1];

    if (command == "kernels") {
        bool full = false, force_cpu = false;
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--full") {
                full = true;
            } else if (arg == "--cpu") {
                force_cpu = true;
            } else {
                return usage();
            }
        }
        return run_kernels(full, force_cpu);
    }

    if (command == "ftrellis") {
        bool full = false, force_cpu = false;
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--full") {
                full = true;
            } else if (arg == "--cpu") {
                force_cpu = true;
            } else {
                return usage();
            }
        }
        return run_kernels(full, force_cpu, false, nullptr, true);
    }

    if (command == "cols") {
        bool force_cpu = false;
        const char * dump = nullptr;
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--cpu") {
                force_cpu = true;
            } else if (arg == "--dump" && i + 1 < argc) {
                dump = argv[++i];
            } else {
                return usage();
            }
        }
        return run_kernels(false, force_cpu, true, dump);
    }

    if (command == "tiles") {
        bool small = false, force_cpu = false;
        int reps = 20, cols = 1;
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--small") {
                small = true;
            } else if (arg == "--cpu") {
                force_cpu = true;
            } else if (arg == "--reps" && i + 1 < argc) {
                reps = atoi(argv[++i]);
            } else if (arg == "--cols" && i + 1 < argc) {
                cols = atoi(argv[++i]);
            } else {
                return usage();
            }
        }
        return run_tiles(small, force_cpu, reps < 1 ? 1 : reps, cols < 1 ? 1 : cols > 8 ? 8 : cols);
    }

    if (command == "model" && argc >= 3) {
        std::vector<llama_token> tokens;
        int n_gpu_layers = 999, n_vocab = 0, n_threads = 4, steps = 16;
        for (int i = 3; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--tokens" && i + 1 < argc) {
                tokens = parse_tokens(argv[++i]);
            } else if (arg == "--gpu-layers" && i + 1 < argc) {
                n_gpu_layers = atoi(argv[++i]);
            } else if (arg == "--steps" && i + 1 < argc) {
                steps = atoi(argv[++i]);
            } else if (arg == "--n-vocab" && i + 1 < argc) {
                n_vocab = atoi(argv[++i]);
            } else if (arg == "--threads" && i + 1 < argc) {
                n_threads = atoi(argv[++i]);
            } else {
                return usage();
            }
        }
        if (tokens.empty()) {
            fprintf(stderr, "llama-solos-cuda-check: --tokens is required\n");
            return 2;
        }
        return run_model(argv[2], tokens, steps < 0 ? 0 : steps, n_gpu_layers, n_vocab, n_threads);
    }

    if (command == "bench" && argc >= 3) {
        int n_prompt = 512, n_gen = 128, n_gpu_layers = 999, n_threads = 4;
        bool list_nodes = false;
        for (int i = 3; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--prompt" && i + 1 < argc) {
                n_prompt = atoi(argv[++i]);
            } else if (arg == "--gen" && i + 1 < argc) {
                n_gen = atoi(argv[++i]);
            } else if (arg == "--gpu-layers" && i + 1 < argc) {
                n_gpu_layers = atoi(argv[++i]);
            } else if (arg == "--threads" && i + 1 < argc) {
                n_threads = atoi(argv[++i]);
            } else if (arg == "--nodes") {
                list_nodes = true;
            } else {
                return usage();
            }
        }
        if (n_prompt < 1 || n_gen < 1) {
            return usage();
        }
        return run_bench(argv[2], n_prompt, n_gen, n_gpu_layers, n_threads, list_nodes);
    }

    return usage();
}
