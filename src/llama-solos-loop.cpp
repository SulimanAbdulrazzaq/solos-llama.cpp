#include "llama-solos-loop.h"

#include "llama-impl.h"
#include "llama-model-loader.h"

#include "gguf.h"

#include <stdexcept>

// architectures whose graph reads a layer only through model.layers[il] and the per-layer hyperparameters (checked by
// reading their graph builders at the fork's pin), and that run a SOLOS loop on a fixture against its unrolled dense
// reference (tools/llama_solos_check.py loop)
static const char * const LLAMA_SOLOS_LOOP_ARCHS[] = { "llama", "qwen3", "qwen3moe", "olmoe" };

// architectures with a looped graph of their own: their loop is read from their own keys, never from solos.loop.*
static const char * const LLAMA_NATIVE_LOOP_ARCHS[] = { "inkling2_loop", "nanbeige" };

static bool solos_loop_in(const char * const * list, size_t n, const std::string & name) {
    for (size_t i = 0; i < n; ++i) {
        if (name == list[i]) {
            return true;
        }
    }
    return false;
}

static uint32_t solos_loop_u32(const gguf_context * meta, const char * key) {
    const int id = gguf_find_key(meta, key);
    if (id < 0) {
        throw std::runtime_error(format("SOLOS loop: the file has solos.loop.count but no '%s'", key));
    }
    if (gguf_get_kv_type(meta, id) != GGUF_TYPE_UINT32) {
        throw std::runtime_error(format("SOLOS loop: '%s' is not a uint32", key));
    }
    return gguf_get_val_u32(meta, id);
}

void llama_solos_loop_hparams(llama_solos_loop & loop, llama_model_loader & ml, const std::string & arch_name,
                              const llama_hparams & hparams) {
    const gguf_context * meta = ml.metadata;
    if (gguf_find_key(meta, "solos.loop.count") < 0) {
        for (const char * key : { "solos.loop.start", "solos.loop.end", "solos.loop.per_pass", "solos.loop.varying" }) {
            if (gguf_find_key(meta, key) >= 0) {
                throw std::runtime_error(format("SOLOS loop: the file has '%s' but no solos.loop.count", key));
            }
        }
        return;
    }
    if (solos_loop_in(LLAMA_NATIVE_LOOP_ARCHS, sizeof(LLAMA_NATIVE_LOOP_ARCHS) / sizeof(*LLAMA_NATIVE_LOOP_ARCHS), arch_name)) {
        throw std::runtime_error(format("SOLOS loop: '%s' has a looped graph of its own; its loop is read from its own "
                                        "keys, not from solos.loop.*", arch_name.c_str()));
    }
    if (!solos_loop_in(LLAMA_SOLOS_LOOP_ARCHS, sizeof(LLAMA_SOLOS_LOOP_ARCHS) / sizeof(*LLAMA_SOLOS_LOOP_ARCHS), arch_name)) {
        throw std::runtime_error(format("SOLOS loop: the architecture '%s' is not checked for a SOLOS loop (its graph may "
                                        "read a layer's index other than through the per-layer hyperparameters)", arch_name.c_str()));
    }
    // a loop with parameters of its own per pass, or one whose number of passes is chosen per token, has no graph here
    for (const char * key : { "solos.loop.per_pass", "solos.loop.varying" }) {
        const int id = gguf_find_key(meta, key);
        if (id >= 0 && (gguf_get_kv_type(meta, id) != GGUF_TYPE_BOOL || gguf_get_val_bool(meta, id))) {
            throw std::runtime_error(format("SOLOS loop: '%s' is set: this build runs a loop with the same weights and "
                                            "no per-pass parameters, a fixed number of passes", key));
        }
    }
    loop.start  = solos_loop_u32(meta, "solos.loop.start");
    loop.end    = solos_loop_u32(meta, "solos.loop.end");
    loop.count  = solos_loop_u32(meta, "solos.loop.count");
    loop.n_phys = hparams.n_layer_all;
    if (hparams.n_layer_nextn) {
        throw std::runtime_error("SOLOS loop: a model with next-token prediction layers is not supported in a loop");
    }
    if (loop.count < 2 || loop.start >= loop.end || loop.end > loop.n_phys) {
        throw std::runtime_error(format("SOLOS loop: invalid loop: core [%u, %u) of %u stored blocks, %u passes",
                                        loop.start, loop.end, loop.n_phys, loop.count));
    }
    const size_t n_slot = loop.n_phys + (size_t) (loop.count - 1) * (loop.end - loop.start);
    if (n_slot > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("SOLOS loop: %zu cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
    }
    loop.phys.clear();
    for (uint32_t i = 0; i < loop.start; ++i) {
        loop.phys.push_back(i);
    }
    for (uint32_t p = 0; p < loop.count; ++p) {
        for (uint32_t i = loop.start; i < loop.end; ++i) {
            loop.phys.push_back(i);
        }
    }
    for (uint32_t i = loop.end; i < loop.n_phys; ++i) {
        loop.phys.push_back(i);
    }
    loop.active = true;
    LLAMA_LOG_INFO("%s: SOLOS loop: %u stored blocks, blocks %u..%u run %u times, %zu block executions per token\n",
                   __func__, loop.n_phys, loop.start, loop.end - 1, loop.count, n_slot);
}

template <typename T>
static void solos_loop_permute(T & arr, const std::vector<uint32_t> & phys) {
    const T src = arr;
    for (size_t s = 0; s < phys.size(); ++s) {
        arr[s] = src[phys[s]];
    }
}

void llama_solos_loop_expand(const llama_solos_loop & loop, llama_hparams & hp) {
    if (!loop.active) {
        return;
    }
    if (hp.n_layer_all != loop.n_phys) {
        throw std::runtime_error("SOLOS loop: the stored block count changed between the hyperparameters and the tensors");
    }
    const auto & phys = loop.phys;
    for (uint32_t i = 0; i < loop.n_phys; ++i) {
        if (hp.kv_source_impl[i] != i) {
            throw std::runtime_error("SOLOS loop: a model whose layers share a KV cache is not supported in a loop");
        }
    }
    solos_loop_permute(hp.n_head_arr, phys);
    solos_loop_permute(hp.n_head_kv_arr, phys);
    solos_loop_permute(hp.n_ff_arr, phys);
    solos_loop_permute(hp.n_ff_exp_arr, phys);
    solos_loop_permute(hp.n_expert_used_arr, phys);
    solos_loop_permute(hp.rope_pattern, phys);
    solos_loop_permute(hp.is_swa_impl, phys);
    solos_loop_permute(hp.is_recr_impl, phys);
    solos_loop_permute(hp.xielu_alpha_n, phys);
    solos_loop_permute(hp.xielu_alpha_p, phys);
    solos_loop_permute(hp.xielu_beta, phys);
    solos_loop_permute(hp.xielu_eps, phys);
    solos_loop_permute(hp.swiglu_clamp_exp, phys);
    solos_loop_permute(hp.swiglu_clamp_shexp, phys);
    solos_loop_permute(hp.swiglu_clamp, phys);
    for (size_t s = 0; s < phys.size(); ++s) {
        hp.kv_source_impl[s] = (uint32_t) s;   // every slot keeps its own KV cache
    }
    hp.n_layer_all = (uint32_t) phys.size();
}
