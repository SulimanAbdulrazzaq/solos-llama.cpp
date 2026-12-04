#pragma once

// SOLOS looped models on an architecture with no looped graph of its own (docs/serving/SOLOS_GGUF.md, "Looped
// models"). A file with `solos.loop.start`, `solos.loop.end` and `solos.loop.count` stores n blocks; blocks
// [start, end) run `count` times per token with the same weights, the output of one pass is the input of the next.
//
// The cache slots are laid out in EXECUTION order: slot s runs stored block phys[s] (the prelude, pass 1 .. count of
// the core, the coda). After the architecture created its tensors for the stored blocks, the slots are expanded:
// every per-layer hyperparameter and every layer's tensors are copied from the block it runs (the weights are shared:
// a SOLOS tile serves every pass), and every slot keeps its own KV cache. The architecture's own graph then walks the
// slots in order, which is the looped forward.
//
// Only architectures whose graph reads a layer's index through the per-layer hyperparameters alone are allowed
// (LLAMA_SOLOS_LOOP_ARCHS); an architecture with a looped graph of its own (inkling2_loop, nanbeige) uses its own keys.

#include "llama-hparams.h"

#include <cstdint>
#include <string>
#include <vector>

struct llama_model_loader;

struct llama_solos_loop {
    bool     active = false;
    uint32_t start  = 0;
    uint32_t end    = 0;
    uint32_t count  = 1;
    uint32_t n_phys = 0;
    std::vector<uint32_t> phys;   // slot -> stored block, in execution order

    // the stored block a slot runs
    uint32_t block_of(uint32_t slot) const { return slot < phys.size() ? phys[slot] : slot; }
};

// with the hyperparameters, after the architecture read its own: read solos.loop.* (a file without them leaves
// `loop.active` false) and check the architecture. Nothing is expanded yet: the architecture creates the stored
// blocks' tensors first.
void llama_solos_loop_hparams(llama_solos_loop & loop, llama_model_loader & ml, const std::string & arch_name,
                              const llama_hparams & hparams);

// after the architecture created its tensors: the per-layer hyperparameters in execution order (n_layer_all becomes
// the number of slots). The caller copies the layers and their devices with block_of().
void llama_solos_loop_expand(const llama_solos_loop & loop, llama_hparams & hparams);
