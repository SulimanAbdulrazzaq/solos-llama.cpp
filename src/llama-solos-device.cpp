#include "llama-solos-device.h"

#include "llama-impl.h"
#include "llama-model-loader.h"

#include "ggml-alloc.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <stdexcept>
#include <unordered_set>

// columns of a probe node, as the loader's own probes use (weight_buft_supported)
static const int64_t SOLOS_PROBE_COLS = 512;

static bool solos_offload_enabled() {
    const char * env = std::getenv("LLAMA_SOLOS_OFFLOAD");
    return env == nullptr || std::atoi(env) != 0;
}

static bool solos_is_gpu(ggml_backend_dev_t dev) {
    if (dev == nullptr) {
        return false;
    }
    // a meta device (-sm tensor) has its own type: a SOLOS weight goes there only through llama-solos-tp.cpp
    // (LLAMA_SOLOS_TENSOR_SPLIT=1)
    const auto type = ggml_backend_dev_type(dev);
    return type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

// An RPC device answers every supports_op with true (ggml-rpc.cpp has no remote query yet). The remote backend runs
// the SOLOS operations of a fork build (the CPU backend: every mode; CUDA: every mode but a quantized NATIVE payload),
// so a unit the remote CUDA kernels do not implement is kept off an RPC device.
static bool solos_is_rpc(ggml_backend_dev_t dev) {
    const char * name = dev ? ggml_backend_dev_name(dev) : nullptr;
    return name != nullptr && strncmp(name, "RPC", 3) == 0;
}

// Does the backend of `dev` implement the SOLOS operation of this unit? The answer comes from the backend itself: a
// probe node with the unit's parameters and no packed operand (a backend that needs the operands on its own device
// sees none on another one). For a mainline payload type the probe carries a tensor of that type, which decides.
bool llama_solos_dev_runs_unit(
        ggml_backend_dev_t dev, const llama_solos_weight & w, const llama_solos_unit & u, ggml_type native_type) {
    if (u.params.mode == GGML_SOLOS_FTRELLIS) {
        // the Factored Trellis runs as two TRELLIS nodes (llama-solos.cpp): the device must run both factors
        llama_solos_unit factor = u;
        for (int which = 0; which < 2; ++which) {
            if (!ggml_solos_ftrellis_factor_params(&u.params, which, &factor.params) ||
                    !llama_solos_dev_runs_unit(dev, w, factor, native_type)) {
                return false;
            }
        }
        return true;
    }
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 8,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    if (!ctx_ptr) {
        throw std::runtime_error("SOLOS: failed to create a ggml context");
    }
    ggml_context * ctx = ctx_ptr.get();

    const bool experts = w.kind == llama_solos_weight::EXPERTS;
    const int  first   = experts ? 3 : 1;   // the first payload source (ggml-solos.h)

    ggml_solos_params p = u.params;
    p.n_payload  = 0;
    p.has_scales = 0;
    p.has_extra  = 0;

    ggml_tensor * node;
    if (experts) {
        node         = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, p.out, 1, SOLOS_PROBE_COLS);
        node->op     = GGML_OP_SOLOS_MUL_MAT_ID;
        node->src[0] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, p.in, 1, SOLOS_PROBE_COLS);
        node->src[1] = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, SOLOS_PROBE_COLS);
    } else {
        node         = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.out, SOLOS_PROBE_COLS);
        node->op     = GGML_OP_SOLOS_MUL_MAT;
        node->src[0] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.in, SOLOS_PROBE_COLS);
    }
    if (p.mode == GGML_SOLOS_NATIVE) {
        if (native_type == GGML_TYPE_COUNT || (solos_is_rpc(dev) && ggml_is_quantized(native_type))) {
            return false;
        }
        // the payload's type decides; its shape does not (no data is read)
        node->src[first] = ggml_new_tensor_1d(ctx, native_type, ggml_blck_size(native_type));
        p.n_payload = 1;
    }
    memcpy(node->op_params, &p, sizeof(p));

    return ggml_backend_dev_supports_op(dev, node);
}

static bool solos_dev_runs_unit(
        ggml_backend_dev_t dev, const llama_model_loader & ml, const llama_solos_weight & w, const llama_solos_unit & u) {
    ggml_type native_type = GGML_TYPE_COUNT;
    if (u.params.mode == GGML_SOLOS_NATIVE) {
        const ggml_tensor * meta = ml.get_tensor_meta((u.base + ".weight").c_str());
        native_type = meta ? meta->type : GGML_TYPE_COUNT;
    }
    return llama_solos_dev_runs_unit(dev, w, u, native_type);
}

// every unit of one matrix (or of its fused members) runs on dev; experts: at least one codec group does
static bool solos_dev_takes_weight(ggml_backend_dev_t dev, const llama_model_loader & ml, const llama_solos_weight & w) {
    size_t n_run = 0;
    for (const auto & u : w.units) {
        n_run += solos_dev_runs_unit(dev, ml, w, u) ? 1 : 0;
    }
    return w.kind == llama_solos_weight::EXPERTS ? n_run > 0 : n_run == w.units.size();
}

ggml_backend_buffer_type_t llama_solos_select_buft(
        const llama_model_loader & ml,
        const std::string & name,
        const std::vector<std::pair<ggml_backend_dev_t, ggml_backend_buffer_type_t>> & buft_list,
        ggml_backend_buffer_type_t override_buft,
        bool duplicated) {
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
    if (ml.solos == nullptr || !solos_offload_enabled()) {
        return cpu_buft;
    }
    const auto it = ml.solos->weights.find(name);
    if (it == ml.solos->weights.end()) {
        return cpu_buft;
    }
    const llama_solos_weight & w = it->second;

    auto chosen = [&](ggml_backend_buffer_type_t buft) {
        if (duplicated) {
            // the second tensor of a weight created twice (a tied output head): it gets its own sidecars on this
            // buffer type (llama_solos_load_tensors), unless the loader hands back the first tensor (same type)
            ml.solos->dup_buft[name] = buft;
        }
        return buft;
    };

    // -sm row: the layer's list starts with a device's split buffer type. A weight whose units can all be cut by rows
    // is cut into one shard per device (llama-solos-split.cpp); its handle stays on the host (mapped, never read)
    if (override_buft == nullptr && !duplicated && !buft_list.empty() && solos_is_gpu(buft_list.front().first) &&
            buft_list.front().second != ggml_backend_dev_buffer_type(buft_list.front().first) &&
            !ggml_backend_buft_is_host(buft_list.front().second) && llama_solos_row_cuttable(*ml.solos, ml, w)) {
        ml.solos->row_cut.insert(name);
        return cpu_buft;
    }

    if (override_buft != nullptr) {
        // --override-tensor, --cpu-moe, --n-cpu-moe, --n-cpu-ffn: a host buffer type (CPU, or a CPU extra type that
        // repacks mainline types) keeps the weight on the host; a device's buffer type puts it on that device when
        // the device runs the weight's SOLOS operations, else the weight stays on the host and the load says why
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(override_buft);
        if (ggml_backend_buft_is_host(override_buft) || !solos_is_gpu(dev)) {
            return chosen(cpu_buft);
        }
        if (override_buft == ggml_backend_dev_buffer_type(dev) && solos_dev_takes_weight(dev, ml, w)) {
            return chosen(override_buft);
        }
        LLAMA_LOG_WARN("%s: the override of '%s' to %s cannot hold it (%s): kept on the host\n", __func__, name.c_str(),
            ggml_backend_buft_name(override_buft), override_buft == ggml_backend_dev_buffer_type(dev) ?
            "the device does not run its SOLOS operations" : "not the device's own buffer type");
        return chosen(cpu_buft);
    }

    for (const auto & [dev, buft] : buft_list) {
        // -sm tensor: the meta device's buffer type. With LLAMA_SOLOS_TENSOR_SPLIT=1 a weight that can take mainline's
        // split of its name goes there, or is cut into per-card tiles with its handle on the host (llama-solos-tp.cpp);
        // otherwise (and without the switch) it stays on the host
        if (dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_META) {
            if (buft == ggml_backend_dev_buffer_type(dev)) {
                ggml_backend_buffer_type_t tp = llama_solos_tp_select(ml, *ml.solos, name, dev, buft, duplicated);
                if (tp != nullptr) {
                    return chosen(tp);
                }
            }
            continue;
        }
        // a GPU device's own buffer type: not a host, split or extra buffer type
        if (!solos_is_gpu(dev) || buft != ggml_backend_dev_buffer_type(dev)) {
            continue;
        }
        // one matrix (or its fused members): every unit must run there. Experts: the groups the device runs go there.
        if (solos_dev_takes_weight(dev, ml, w)) {
            return chosen(buft);
        }
    }
    return chosen(cpu_buft);
}

std::unordered_map<std::string, std::vector<ggml_backend_buffer_type_t>> llama_solos_handle_bufts(
        const llama_solos & solos, const llama_model_loader & ml) {
    std::unordered_map<std::string, std::vector<ggml_backend_buffer_type_t>> out;
    for (const auto & [name, w] : solos.weights) {
        out.emplace(w.handle, std::vector<ggml_backend_buffer_type_t>());
    }
    for (const auto & [key, ctx_ptr] : ml.ctx_map) {
        if (!ctx_ptr) {
            continue;
        }
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_ptr.get()); t != nullptr; t = ggml_get_next_tensor(ctx_ptr.get(), t)) {
            const auto it = out.find(ggml_get_name(t));
            if (it != out.end() && std::find(it->second.begin(), it->second.end(), key.buft) == it->second.end()) {
                it->second.push_back(key.buft);
            }
        }
    }
    return out;
}

ggml_backend_buffer_type_t llama_solos_primary_buft(const llama_solos & solos, const std::string & name,
        const std::unordered_map<std::string, std::vector<ggml_backend_buffer_type_t>> & handle_bufts) {
    const auto & w = solos.weights.at(name);
    const auto it = handle_bufts.find(w.handle);
    if (it == handle_bufts.end() || it->second.empty()) {
        return ggml_backend_cpu_buffer_type();
    }
    const auto dup = solos.dups.count(name) ? solos.dup_buft.find(name) : solos.dup_buft.end();
    for (ggml_backend_buffer_type_t buft : it->second) {
        if (dup == solos.dup_buft.end() || buft != dup->second) {
            return buft;
        }
    }
    return it->second.front();
}

using solos_codebook_copies = std::map<std::pair<const ggml_tensor *, ggml_backend_buffer_type_t>, ggml_tensor *>;

static void solos_place_weight(llama_solos_weight & w, ggml_backend_buffer_type_t weight_buft, const llama_model_loader & ml,
        ggml_context * ctx, llama_solos_placement & place, solos_codebook_copies & codebooks) {
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
    ggml_backend_dev_t dev = weight_buft == cpu_buft ? nullptr : ggml_backend_buft_get_device(weight_buft);
    const bool on_meta = dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_META;
    if (!solos_is_gpu(dev) && !on_meta) {
        weight_buft = cpu_buft;
    }

    for (auto & u : w.units) {
        if (u.buft != nullptr) {
            // a row shard (-sm row): its tensors on its own device
            place.n_units_device++;
            for (ggml_tensor * t : u.payload) {
                if (t != nullptr) {
                    place.buft[t] = u.buft;
                }
            }
            if (u.scales != nullptr) {
                place.buft[u.scales] = u.buft;
            }
            if (u.in_gather != nullptr) {
                place.buft.emplace(u.in_gather, u.buft);   // an exl3_parts matrix by columns: its gather beside its first shard
            }
            if (u.extra != nullptr) {
                ggml_tensor *& copy = codebooks[{ u.extra, u.buft }];
                if (copy == nullptr) {
                    copy = ggml_dup_tensor(ctx, u.extra);
                    ggml_format_name(copy, "%s@%s", ggml_get_name(u.extra), ggml_backend_buft_name(u.buft));
                    place.buft[copy] = u.buft;
                    place.copies.emplace_back(copy, u.extra);
                }
                u.extra = copy;
            }
            continue;
        }
        // a matrix on a device runs there whole (llama_solos_select_buft); experts go there group by group
        const bool on_device = weight_buft != cpu_buft &&
            (w.kind != llama_solos_weight::EXPERTS || solos_dev_runs_unit(dev, ml, w, u));
        if (!on_device) {
            place.n_units_host++;
            continue;
        }
        place.n_units_device++;

        for (ggml_tensor * t : u.payload) {
            if (t != nullptr) {
                place.buft[t] = weight_buft;
            }
        }
        if (u.scales != nullptr) {
            place.buft[u.scales] = weight_buft;
        }
        if (u.extra != nullptr) {
            // a codebook is one tensor for every tile that reads it: a device gets its own copy
            ggml_tensor *& copy = codebooks[{ u.extra, weight_buft }];
            if (copy == nullptr) {
                copy = ggml_dup_tensor(ctx, u.extra);
                ggml_format_name(copy, "%s@%s", ggml_get_name(u.extra), ggml_backend_buft_name(weight_buft));
                place.buft[copy] = weight_buft;
                place.copies.emplace_back(copy, u.extra);
            }
            u.extra = copy;
        }
    }
    if (w.composite != 0 && w.out_gather != nullptr && !w.units.empty() && w.units.front().buft != nullptr) {
        place.buft[w.out_gather] = w.units.front().buft;   // -sm row: the gather of the matrices' rows on a device
    }
    if (weight_buft != cpu_buft) {
        // the maps of a fused expert weight's later parts sit beside its handle (part 0's map): a device node reads
        // its map where it runs
        for (ggml_tensor * m : w.part_maps) {
            place.buft[m] = weight_buft;
        }
        // the gathers of a tile of EXL3 matrices (modes 11, 12) beside its products; lookups stay on the host
        if (w.out_gather != nullptr) {
            place.buft[w.out_gather] = weight_buft;
        }
        for (const auto & u : w.units) {
            if (u.in_gather != nullptr) {
                place.buft[u.in_gather] = weight_buft;
            }
            if (u.gather != nullptr && (w.kind != llama_solos_weight::EXPERTS || solos_dev_runs_unit(dev, ml, w, u))) {
                place.buft[u.gather] = weight_buft;   // an exl3_parts expert group's gather beside its parts
            }
        }
    }
}

void llama_solos_place(llama_solos & solos, const llama_model_loader & ml, ggml_context * ctx, llama_solos_placement & place) {
    const auto handle_bufts = llama_solos_handle_bufts(solos, ml);
    solos_codebook_copies codebooks;
    for (auto & [name, w] : solos.weights) {
        solos_place_weight(w, llama_solos_primary_buft(solos, name, handle_bufts), ml, ctx, place, codebooks);
    }
    for (auto & [name, d] : solos.dups) {
        solos_place_weight(d, solos.dup_buft.at(name), ml, ctx, place, codebooks);
    }
}

void llama_solos_alloc(llama_solos & solos, ggml_context * ctx, const llama_solos_placement & place, bool no_alloc) {
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();

    // the tensors of each buffer type, in the context's order
    std::vector<std::pair<ggml_backend_buffer_type_t, std::vector<ggml_tensor *>>> groups;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (place.mapped.count(t)) {
            continue;   // points into the file's mapping
        }
        const auto it = place.buft.find(t);
        ggml_backend_buffer_type_t buft = it == place.buft.end() ? cpu_buft : it->second;
        auto group = groups.begin();
        while (group != groups.end() && group->first != buft) {
            ++group;
        }
        if (group == groups.end()) {
            groups.emplace_back(buft, std::vector<ggml_tensor *>());
            group = std::prev(groups.end());
        }
        group->second.push_back(t);
    }

    for (auto & [buft, tensors] : groups) {
        const size_t align = ggml_backend_buft_get_alignment(buft);
        size_t size = 0;
        for (const ggml_tensor * t : tensors) {
            size += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
        }

        // the meta device (-sm tensor, llama-solos-tp.cpp) allocates its tensors itself: each card's slices, by the
        // split state of each tensor
        const bool meta = ggml_backend_buft_get_device(buft) != nullptr &&
            ggml_backend_dev_type(ggml_backend_buft_get_device(buft)) == GGML_BACKEND_DEVICE_TYPE_META;
        ggml_backend_buffer_t buf = meta && !no_alloc ?
            ggml_backend_buft_alloc_buffer_n(buft, tensors.data(), (int) tensors.size()) :
            ggml_backend_buft_alloc_buffer(buft, no_alloc ? 0 : size);
        if (buf == nullptr) {
            throw std::runtime_error(format("SOLOS: unable to allocate a %s buffer of %.2f MiB for the SOLOS tensors",
                ggml_backend_buft_name(buft), size / 1024.0 / 1024.0));
        }
        solos.bufs.emplace_back(buf);
        if (meta && !no_alloc) {
            size = ggml_backend_buffer_get_size(buf);   // the largest card's share
        }

        if (meta && !no_alloc) {
            // allocated and initialized by the meta buffer type
        } else if (no_alloc) {
            // the memory-fit pass: a buffer of the right type and no memory, as llama's loader gives its own weights
            for (ggml_tensor * t : tensors) {
                t->buffer = buf;
            }
        } else {
            ggml_tallocr talloc = ggml_tallocr_new(buf);
            for (ggml_tensor * t : tensors) {
                if (ggml_tallocr_alloc(&talloc, t) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error(format("SOLOS: failed to place '%s' in its %s buffer",
                        ggml_get_name(t), ggml_backend_buft_name(buft)));
                }
            }
        }
        // the scheduler runs an operation on the backend that holds its weights (and, with --op-offload, offers a
        // large batch on host weights to a device), as for llama's own weight buffers
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        solos.memory[buft]   += size;
        solos.resident_bytes += size;
        LLAMA_LOG_INFO("%s: %12s SOLOS buffer size = %8.2f MiB (%zu tensors)\n",
            __func__, ggml_backend_buft_name(buft), size / 1024.0 / 1024.0, tensors.size());
    }

    if (place.n_units_device > 0) {
        LLAMA_LOG_INFO("%s: %zu SOLOS unit(s) on a device, %zu on the host\n", __func__, place.n_units_device, place.n_units_host);
    }
}

void llama_solos_fill_copies(const llama_solos_placement & place) {
    for (const auto & [copy, original] : place.copies) {
        ggml_backend_tensor_set(copy, original->data, 0, ggml_nbytes(original));
    }
}

llama_solos_staging::llama_solos_staging(ggml_tensor * tensor) : tensor(tensor), staged(false) {
    if (tensor->buffer == nullptr || tensor->data == nullptr) {
        throw std::runtime_error(format("SOLOS: tensor '%s' has no memory to load into", ggml_get_name(tensor)));
    }
    if (!ggml_backend_buffer_is_host(tensor->buffer)) {
        staged = true;
        host.resize(ggml_nbytes(tensor));
    }
}

uint8_t * llama_solos_staging::data() {
    return staged ? host.data() : (uint8_t *) tensor->data;
}

void llama_solos_staging::commit() {
    if (staged) {
        ggml_backend_tensor_set(tensor, host.data(), 0, host.size());
    }
}
