#include "llama-solos-cache.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-solos-device.h"

#include "ggml-cpp.h"

#include <cstdio>
#include <map>
#include <stdexcept>

static bool solos_cache_is_gpu(ggml_backend_dev_t dev) {
    const auto type = dev ? ggml_backend_dev_type(dev) : GGML_BACKEND_DEVICE_TYPE_CPU;
    return type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

static bool solos_cache_on_host(const ggml_tensor * t) {
    return t == nullptr || t->buffer == nullptr || ggml_backend_buffer_is_host(t->buffer);
}

// every tensor a unit's node reads besides the activations: all on the host for a group the cache may take
static std::vector<ggml_tensor *> solos_cache_unit_tensors(const llama_solos_unit & u) {
    std::vector<ggml_tensor *> out;
    for (int i = 0; i < GGML_SOLOS_MAX_PAYLOAD; ++i) {
        if (u.payload[i] != nullptr) {
            out.push_back(u.payload[i]);
        }
    }
    if (u.scales != nullptr) {
        out.push_back(u.scales);
    }
    if (u.extra != nullptr) {
        out.push_back(u.extra);
    }
    return out;
}

size_t llama_solos_moe_cache(const llama_model & model, const std::vector<ggml_backend_t> & backends, size_t budget, bool no_alloc) {
    // the registry is the model's: the groups placed here serve every context made from it, so it is written once
    llama_solos & solos = const_cast<llama_solos &>(model.solos);
    if (!solos.active || solos.moe_cache_done) {
        return 0;
    }

    struct pick {
        llama_solos_weight * w;
        size_t               unit;
        ggml_backend_dev_t   dev;
    };
    std::vector<pick> picks;
    size_t used = 0, n_host = 0;

    // the expert weights in layer order (the registry is a hash map)
    std::map<std::pair<int, std::string>, llama_solos_weight *> ordered;
    for (auto & [name, w] : solos.weights) {
        int il = -1;
        if (w.kind != llama_solos_weight::EXPERTS || sscanf(name.c_str(), "blk.%d.", &il) != 1) {
            continue;
        }
        ordered[{ il, name }] = &w;
    }

    for (auto & [key, w] : ordered) {
        const int il = key.first;
        ggml_backend_dev_t dev = il < (int) model.layers.size() ? model.dev_layer(il) : nullptr;
        bool has_backend = false;
        for (ggml_backend_t b : backends) {
            has_backend = has_backend || ggml_backend_get_device(b) == dev;
        }
        if (!solos_cache_is_gpu(dev) || !has_backend) {
            continue;   // the layer is assigned to the host (no device to cache on), as mainline skips such a layer
        }
        for (size_t i = 0; i < w->units.size(); ++i) {
            const llama_solos_unit & u = w->units[i];
            if (u.sub >= 0) {
                continue;   // an exl3_parts group: its parts and gathers move together or not at all (not cached)
            }
            const auto tensors = solos_cache_unit_tensors(u);
            bool host = true;
            size_t bytes = 0;
            for (const ggml_tensor * t : tensors) {
                host  = host && solos_cache_on_host(t);
                bytes += ggml_nbytes(t);
            }
            if (!host) {
                continue;   // already on a device
            }
            n_host++;
            const ggml_type native = u.params.mode == GGML_SOLOS_NATIVE && u.payload[0] ? u.payload[0]->type : GGML_TYPE_COUNT;
            if (!llama_solos_dev_runs_unit(dev, *w, u, native) || used + bytes > budget) {
                continue;   // the device cannot run it, or the budget is spent: computed on the host
            }
            used += bytes;
            picks.push_back({ w, i, dev });
        }
    }

    LLAMA_LOG_INFO("%s: SOLOS MoE cache: %zu of %zu host expert group(s) fit the budget of %.2f MiB (%.2f MiB used); "
        "they stay on their layer's device for the model's life (no eviction, --moe-cache-cpu-share is not used)\n",
        __func__, picks.size(), n_host, budget / 1024.0 / 1024.0, used / 1024.0 / 1024.0);
    if (no_alloc || picks.empty()) {
        return used;   // the memory-fit pass: counted, nothing placed (a later context places the groups)
    }

    // the device copies: one context and one buffer per device; every copy a weight buffer, so the scheduler runs the
    // group's node where its bytes are
    std::map<ggml_backend_dev_t, ggml_context *> ctxs;
    auto ctx_of = [&](ggml_backend_dev_t dev) {
        auto it = ctxs.find(dev);
        if (it == ctxs.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ ggml_tensor_overhead() * (8 * picks.size() + 2 * ordered.size() * 4 + 16),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx = ggml_init(params);
            if (ctx == nullptr) {
                throw std::runtime_error("SOLOS: failed to create the MoE cache context");
            }
            solos.ctxs.emplace_back(ctx);
            it = ctxs.emplace(dev, ctx).first;
        }
        return it->second;
    };

    struct copy_job {
        ggml_tensor * dst;
        ggml_tensor * src;
    };
    std::vector<copy_job> jobs;
    std::map<std::pair<ggml_tensor *, ggml_backend_dev_t>, ggml_tensor *> copies;   // a tensor shared by units: one copy
    auto copy_of = [&](ggml_tensor * src, ggml_backend_dev_t dev) -> ggml_tensor * {
        if (src == nullptr) {
            return nullptr;
        }
        ggml_tensor *& dst = copies[{ src, dev }];
        if (dst == nullptr) {
            dst = ggml_dup_tensor(ctx_of(dev), src);
            ggml_format_name(dst, "%s@cache", ggml_get_name(src));
            jobs.push_back({ dst, src });
        }
        return dst;
    };

    std::map<llama_solos_weight *, ggml_backend_dev_t> maps_to_move;
    for (const auto & p : picks) {
        llama_solos_unit & u = p.w->units[p.unit];
        for (int i = 0; i < GGML_SOLOS_MAX_PAYLOAD; ++i) {
            u.payload[i] = copy_of(u.payload[i], p.dev);
        }
        u.scales = copy_of(u.scales, p.dev);
        u.extra  = copy_of(u.extra, p.dev);
        maps_to_move[p.w] = p.dev;
    }
    // a device node reads its expert map on its own device (ggml_cuda_solos_supports_op); a group left on the host
    // reads it through the scheduler's copy back, a few bytes per layer
    for (auto & [w, dev] : maps_to_move) {
        if (solos_cache_on_host(w->map)) {
            w->map = copy_of(w->map, dev);
        }
        for (auto & m : w->part_maps) {
            if (solos_cache_on_host(m)) {
                m = copy_of(m, dev);
            }
        }
    }

    for (auto & [dev, ctx] : ctxs) {
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (buf == nullptr) {
            throw std::runtime_error(format("SOLOS: unable to allocate the MoE cache on %s", ggml_backend_dev_name(dev)));
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        solos.bufs.emplace_back(buf);
        solos.memory[buft]   += ggml_backend_buffer_get_size(buf);
        solos.resident_bytes += ggml_backend_buffer_get_size(buf);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            solos.owned.insert(t);   // read only by SOLOS operations, like the originals
        }
        LLAMA_LOG_INFO("%s: %12s SOLOS MoE cache buffer size = %8.2f MiB\n", __func__, ggml_backend_buft_name(buft),
            ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0);
    }
    for (const auto & job : jobs) {
        ggml_backend_tensor_copy(job.src, job.dst);
    }

    solos.moe_cache_done = true;
    return used;
}
