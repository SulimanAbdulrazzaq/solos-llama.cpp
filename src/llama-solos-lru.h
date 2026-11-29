#pragma once

// The per-expert LRU MoE cache for SOLOS expert groups (LLAMA_SOLOS_MOE_LRU=1 with --moe-cache-mib; OFF by default:
// the static cache of llama-solos-cache.h runs instead). Modelled on llama-moe-cache.cpp:
//
//   - a host-resident codec group of a layer's experts (--cpu-moe, --n-cpu-moe, ...) whose layer is assigned to a GPU
//     gets a BANK on that GPU: the same codec with n_slots tile slots, a share of the budget by its host bytes;
//   - two maps per expert weight part (I32 [2, n_expert], llama-solos.h's (group, slot)): the device map gives the
//     banked experts their (bank group, slot), the host map gives the experts the host computes their stored
//     (group, slot); each node reads the other experts as zero, so the bank node plus the host node is the group;
//   - the device map is a host weight read by the bank node, so the scheduler copies it at the start of the bank's
//     split and calls the copy callback (llama_context::sched_copy_experts, as for mainline's slot maps). The callback
//     reads the selected experts, plans with an LRU per bank, uploads the misses' packed tiles into evicted slots, and
//     leaves --moe-cache-cpu-share of the misses to the host once the bank is full;
//   - an expert with no slot this ubatch (more distinct experts than slots, an unexpected graph) is computed on the
//     host: the cache never changes a result, only where it is computed. Ubatches over 32 tokens read no bank.

#include "ggml-backend.h"

#include <vector>

struct llama_model;
struct llama_solos_lru;
struct llama_solos_unit;

struct llama_solos_lru_bank {
    struct ggml_solos_params * params;      // the bank's tile parameters (group = its own bank group id)
    ggml_tensor *              payload[4];
    ggml_tensor *              scales;
    ggml_tensor *              extra;
    ggml_tensor *              dev_map;     // read by the bank node (on `backend`)
    ggml_tensor *              host_map;    // read by the stored group's node (on the host)
    ggml_backend_t             backend;
};

// nullptr when no group can be cached (the caller keeps the static cache's path) or for the memory-fit pass
llama_solos_lru * llama_solos_lru_create(const llama_model & model, const std::vector<ggml_backend_t> & backends,
        size_t budget, float cpu_share, bool no_alloc);
void llama_solos_lru_free(llama_solos_lru * lru);

// the bank of a stored unit, nullptr if it has none
const llama_solos_lru_bank * llama_solos_lru_bank_of(const llama_solos_lru * lru, const llama_solos_unit * unit);

// the scheduler's copy callback: true if src is a device map of this cache (it was written here)
bool llama_solos_lru_copy(llama_solos_lru * lru, ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);
