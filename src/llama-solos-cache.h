#pragma once

// The MoE cache (--moe-cache-mib, --moe-cache-cpu-share) with a SOLOS model.
//
// Mainline's cache (llama-moe-cache.h) keeps recently used experts of host-resident MoE layers in a device buffer and
// uploads misses expert by expert through the slot maps. A SOLOS layer's experts are codec groups of packed tiles
// (llama-solos.h): a group is one SOLOS_MUL_MAT_ID node over all of its experts, so a group is the unit the device
// computes. At 1.5 to 3 bits a weight a whole group costs a fifth to a tenth of mainline's 16-bit expert bank, so the
// budget holds whole layers' groups: here the budget is filled ONCE, at context creation, with the host-resident
// groups (--cpu-moe, --n-cpu-moe, -ot, a layer left on the host), in layer order, each on the device its layer is
// assigned to (as mainline assigns a cached layer). A group placed this way stays on the device; its node runs there,
// reading its expert map from the device too. Nothing is evicted, so --moe-cache-cpu-share has nothing to share:
// a group that did not fit is computed on the host as before.
//
// Not built (stated, llama_solos/README.md): the per-expert LRU of mainline (a miss uploading one expert's slice of a
// group), which needs a SOLOS_MUL_MAT_ID over a slot-indexed bank.

#include "ggml-backend.h"

#include <cstddef>
#include <vector>

struct llama_model;

// Fill the budget (bytes, over all devices) with host-resident SOLOS expert groups. no_alloc: count, place nothing.
// Returns the bytes placed (or that would be placed). Runs once per model: a second context finds the groups placed.
// An exl3_parts group (the block codec's experts) moves whole: its parts and their gathers, or nothing. parts_only:
// only those groups, with their share of the budget by host bytes (the LRU, LLAMA_SOLOS_MOE_LRU=1, banks the others).
size_t llama_solos_moe_cache(const llama_model & model, const std::vector<ggml_backend_t> & backends, size_t budget, bool no_alloc,
        bool parts_only = false);
