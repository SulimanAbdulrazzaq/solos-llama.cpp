#pragma once

// SOLOS weights on a device: where a SOLOS weight and the tensors loaded beside it are placed, and how those tensors
// are allocated and written there. Spec: docs/future/GGUF_FULL_SUPPORT_SPEC.md (R11) in the SOLOS repository.
//
// The rule. A SOLOS weight goes to the first GPU device of its layer's buffer-type list whose backend implements the
// SOLOS operations of the weight (ggml_backend_dev_supports_op on a probe node), else to the CPU buffer type. Every
// tensor loaded for the weight (payload slices, scales, the resident form of a ternary tile, a codebook) is allocated
// in a buffer of that same buffer type, marked as weights: the scheduler then runs the SOLOS node on the backend that
// holds its operands, and nothing is copied between backends to compute it.
//
//   - A layer that is not offloaded has no GPU device in its list: its SOLOS weights are placed, allocated and
//     computed exactly as before this file existed.
//   - A layer's experts (EXPERTS): the handle (the expert map) goes to the device when the device runs at least one
//     codec group; a group the device does not run keeps its tensors on the host and is computed there.
//   - A weight created twice for two layers (a tied output head, TENSOR_DUPLICATED) is placed twice, each tensor by
//     its own layer's list; when the two land on different buffer types, the second one gets its own units and
//     sidecars there (llama_solos::dups). The token table stays where the input layer is (the host, as in mainline)
//     and the head runs on the output layer's device.
//   - A tensor buffer override (--override-tensor, --cpu-moe, --n-cpu-moe, --n-cpu-ffn) is honored: a host buffer
//     type keeps the weight on the host, a device's own buffer type puts it there when that device runs the weight's
//     SOLOS operations (otherwise it stays on the host and the load says why).
//   - A meta device (-sm tensor) is not a GPU device here: SOLOS weights stay off it (llama_solos/README.md).
//   - An RPC device: a unit with a quantized NATIVE payload stays off it (the remote CUDA kernels lack it).
//   - LLAMA_SOLOS_OFFLOAD=0 keeps every SOLOS weight on the host (the reference kernels), whatever is offloaded.

#include "llama-solos.h"

#include "ggml-backend.h"

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

struct llama_model_loader;

struct llama_solos_placement {
    // the buffer type of a tensor created by llama_solos_load_tensors; a tensor not listed goes to the CPU buffer type
    std::unordered_map<const ggml_tensor *, ggml_backend_buffer_type_t> buft;
    // a codebook read by weights on several buffer types: (the copy on a device, the original on the host)
    std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> copies;
    size_t n_units_device = 0;
    size_t n_units_host   = 0;
    // host tensors that point into the file's mapping (--mmap): no buffer of their own (llama_solos_finish)
    std::unordered_set<const ggml_tensor *> mapped;
};

// The buffer type of the handle of the SOLOS weight `name` (the loader calls this in place of its own selection).
// buft_list: the list of the weight's layer, in priority order. override_buft: the buffer type a tensor buffer
// override asks for (nullptr: none matched). duplicated: the second tensor of a weight created twice.
ggml_backend_buffer_type_t llama_solos_select_buft(
        const llama_model_loader & ml,
        const std::string & name,
        const std::vector<std::pair<ggml_backend_dev_t, ggml_backend_buffer_type_t>> & buft_list,
        ggml_backend_buffer_type_t override_buft,
        bool duplicated);

// Does the backend of `dev` run this unit's SOLOS operation (a probe node, no operand data)? native_type: the
// payload's type for a NATIVE unit (GGML_TYPE_COUNT: unknown, refused).
bool llama_solos_dev_runs_unit(
        ggml_backend_dev_t dev, const llama_solos_weight & w, const llama_solos_unit & u, ggml_type native_type);

// The buffer types holding a tensor of each handle name, in the loader's contexts (two for a weight created twice).
std::unordered_map<std::string, std::vector<ggml_backend_buffer_type_t>> llama_solos_handle_bufts(
        const llama_solos & solos, const llama_model_loader & ml);

// The buffer type of the FIRST tensor of a weight's handle (for a weight created twice: the one that is not the
// duplicate's), the CPU buffer type when the loader made none.
ggml_backend_buffer_type_t llama_solos_primary_buft(const llama_solos & solos, const std::string & name,
        const std::unordered_map<std::string, std::vector<ggml_backend_buffer_type_t>> & handle_bufts);

// After the handles and the SOLOS tensors were created (in `ctx`): give every tensor of every unit the buffer type of
// its weight's handle, with a copy of a shared codebook per device.
void llama_solos_place(llama_solos & solos, const llama_model_loader & ml, ggml_context * ctx, llama_solos_placement & place);

// One buffer per buffer type for the tensors of `ctx`. no_alloc: buffers of size 0 (the memory-fit pass); the sizes
// are recorded in solos.memory either way.
void llama_solos_alloc(llama_solos & solos, ggml_context * ctx, const llama_solos_placement & place, bool no_alloc);

// After the host codebooks were filled: write their device copies.
void llama_solos_fill_copies(const llama_solos_placement & place);

// The memory a loader writes a tensor's bytes to: the tensor itself in a host buffer, else a staging buffer that
// commit() sends to the device.
class llama_solos_staging {
public:
    explicit llama_solos_staging(ggml_tensor * tensor);
    uint8_t * data();
    void      commit();

private:
    ggml_tensor *        tensor;
    bool                 staged;
    std::vector<uint8_t> host;
};
