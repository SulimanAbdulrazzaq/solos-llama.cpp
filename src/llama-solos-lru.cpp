#include "llama-solos-lru.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-solos-device.h"
#include "ggml-solos.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <memory>
#include <stdexcept>
#include <unordered_map>

static const int32_t SOLOS_LRU_BANK_GROUP = 0x4000;   // bank group ids: above every stored group id
static const int64_t SOLOS_LRU_MAX_BATCH  = 32;       // as mainline's max_batch

namespace {

struct lru_bank {
    llama_solos_lru_bank     view;
    ggml_solos_params        params;
    const llama_solos_unit * unit;          // the stored group on the host
    size_t                   part;          // index into parts
    std::vector<size_t>      tile_bytes;    // one tile of each payload tensor
    size_t                   scale_bytes = 0;
    int32_t                  n_slots = 0;
    std::vector<int32_t>     slot_expert;   // -1: empty
    std::vector<int64_t>     slot_use;
    std::vector<int32_t>     expert_slot;   // -1: not banked
    int32_t                  n_filled = 0;
    uint32_t                 cpu_acc  = 0;
};

struct lru_part {
    ggml_tensor *        dev_map  = nullptr;
    ggml_tensor *        host_map = nullptr;
    std::vector<int32_t> stored;            // the stored (group, slot) of every expert
    std::vector<size_t>  banks;
    ggml_backend_t       backend = nullptr;
};

} // namespace

struct llama_solos_lru {
    std::vector<lru_bank> banks;
    std::vector<lru_part> parts;
    std::unordered_map<const llama_solos_unit *, size_t> bank_of;
    std::unordered_map<const ggml_tensor *, size_t>      part_of;   // device map -> part
    std::vector<ggml_context_ptr>        ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;
    uint32_t cpu_share_q = 0;
    int64_t  clock = 0;
    size_t   hits = 0, misses = 0, cpu = 0, bytes = 0, fallbacks = 0;
    llama_solos * solos = nullptr;
};

static bool solos_lru_is_gpu(ggml_backend_dev_t dev) {
    const auto type = dev ? ggml_backend_dev_type(dev) : GGML_BACKEND_DEVICE_TYPE_CPU;
    return type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

static bool solos_lru_host(const ggml_tensor * t) {
    return t == nullptr || (t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer) && t->data != nullptr);
}

llama_solos_lru * llama_solos_lru_create(const llama_model & model, const std::vector<ggml_backend_t> & backends,
        size_t budget, float cpu_share, bool no_alloc) {
    llama_solos & solos = const_cast<llama_solos &>(model.solos);
    if (!solos.active || no_alloc || solos.lru != nullptr) {
        return nullptr;
    }
    auto lru = std::make_unique<llama_solos_lru>();
    lru->solos = &solos;
    lru->cpu_share_q = (uint32_t) (std::clamp(cpu_share, 0.0f, 1.0f) * 65536.0f + 0.5f);

    // the candidate groups and their host bytes
    struct cand { llama_solos_weight * w; int part; size_t unit; ggml_backend_t backend; size_t bytes; };
    std::vector<cand> cands;
    size_t total = 0;
    for (auto & [name, w] : solos.weights) {
        int il = -1;
        if (w.kind != llama_solos_weight::EXPERTS || sscanf(name.c_str(), "blk.%d.", &il) != 1 || il >= (int) model.layers.size()) {
            continue;
        }
        ggml_backend_dev_t dev = model.dev_layer(il);
        ggml_backend_t backend = nullptr;
        for (ggml_backend_t b : backends) {
            backend = ggml_backend_get_device(b) == dev ? b : backend;
        }
        if (!solos_lru_is_gpu(dev) || backend == nullptr) {
            continue;
        }
        for (size_t i = 0; i < w.units.size(); ++i) {
            const llama_solos_unit & u = w.units[i];
            if (u.params.mode == GGML_SOLOS_FTRELLIS || u.params.n_tiles < 2 || u.sub >= 0) {
                continue;   // two nodes per group / nothing to choose among / an exl3_parts group: not banked
            }
            bool host = solos_lru_host(u.scales) && solos_lru_host(u.extra);
            size_t bytes = u.scales ? ggml_nbytes(u.scales) : 0;
            for (int k = 0; k < u.params.n_payload; ++k) {
                host  = host && u.payload[k] != nullptr && solos_lru_host(u.payload[k]);
                bytes += u.payload[k] ? ggml_nbytes(u.payload[k]) : 0;
            }
            const ggml_type native = u.params.mode == GGML_SOLOS_NATIVE && u.payload[0] ? u.payload[0]->type : GGML_TYPE_COUNT;
            if (!host || !llama_solos_dev_runs_unit(dev, w, u, native)) {
                continue;
            }
            cands.push_back({ &w, u.part, i, backend, bytes });
            total += bytes;
        }
    }
    if (cands.empty() || total == 0) {
        LLAMA_LOG_WARN("%s: SOLOS MoE LRU: no host expert group of a GPU layer can be banked: the static cache runs\n", __func__);
        return nullptr;
    }

    // banks: a share of the budget by host bytes, whole tiles
    std::map<ggml_backend_t, ggml_context *> ctx_of;
    auto ctx_for = [&](ggml_backend_t backend) {
        auto it = ctx_of.find(backend);
        if (it == ctx_of.end()) {
            ggml_init_params params = { ggml_tensor_overhead() * (16 * cands.size() + 16), nullptr, true };
            lru->ctxs.emplace_back(ggml_init(params));
            it = ctx_of.emplace(backend, lru->ctxs.back().get()).first;
        }
        return it->second;
    };
    std::map<std::pair<const llama_solos_weight *, int>, size_t> part_index;
    ggml_init_params host_params = { ggml_tensor_overhead() * (2 * cands.size() + 8), nullptr, true };
    lru->ctxs.emplace_back(ggml_init(host_params));
    ggml_context * ctx_host = lru->ctxs.back().get();

    for (const auto & c : cands) {
        const llama_solos_unit & u = c.w->units[c.unit];
        const int64_t n_tiles = u.params.n_tiles;
        const size_t  per_tile = c.bytes / (size_t) n_tiles;
        const int32_t n_slots  = (int32_t) std::min<int64_t>(n_tiles, (int64_t) ((double) budget * c.bytes / total / per_tile));
        if (n_slots < 1) {
            continue;
        }
        lru_bank b;
        b.unit    = &u;
        b.params  = u.params;
        b.params.n_tiles = n_slots;
        b.params.group   = SOLOS_LRU_BANK_GROUP + (int32_t) lru->banks.size();
        b.n_slots = n_slots;
        b.slot_expert.assign(n_slots, -1);
        b.slot_use.assign(n_slots, -1);
        ggml_context * ctx = ctx_for(c.backend);
        b.view = {};
        bool ok = true;
        for (int k = 0; k < u.params.n_payload && ok; ++k) {
            const ggml_tensor * t = u.payload[k];
            const size_t tb = ggml_nbytes(t) / (size_t) n_tiles;
            b.tile_bytes.push_back(tb);
            const int nd = ggml_n_dims(t);
            ggml_tensor * bank;
            if (t->ne[nd - 1] == n_tiles && ggml_is_contiguous(t)) {
                int64_t ne[GGML_MAX_DIMS] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
                ne[nd - 1] = n_slots;
                bank = ggml_new_tensor(ctx, t->type, nd, ne);
            } else if (u.params.mode != GGML_SOLOS_NATIVE) {
                bank = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) tb * n_slots);
            } else {
                ok = false;   // a mainline payload whose tiles are not its outer dimension: not banked
                break;
            }
            ggml_format_name(bank, "%s.solos.bank.%d", u.base.c_str(), k);
            b.view.payload[k] = bank;
        }
        if (!ok) {
            continue;
        }
        if (u.scales != nullptr) {
            b.scale_bytes = ggml_nbytes(u.scales) / (size_t) n_tiles;
            b.view.scales = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) b.scale_bytes * n_slots);
            ggml_format_name(b.view.scales, "%s.solos.bank.s", u.base.c_str());
        }
        if (u.extra != nullptr) {
            b.view.extra = ggml_dup_tensor(ctx, u.extra);
            ggml_format_name(b.view.extra, "%s.solos.bank.x", u.base.c_str());
        }

        // the part's maps (one per expert weight part, shared by its banks)
        const auto key = std::make_pair((const llama_solos_weight *) c.w, c.part);
        auto pit = part_index.find(key);
        if (pit == part_index.end()) {
            ggml_tensor * stored_map = c.part == 0 ? c.w->map : c.w->part_maps[c.part - 1];
            if (stored_map == nullptr || stored_map->type != GGML_TYPE_I32 || stored_map->ne[0] != 2) {
                continue;   // no (group, slot) map: this part is not banked
            }
            // its values are read wherever it is (an exl3_parts group the cache placed first moved it to the device)
            lru_part p;
            p.backend = c.backend;
            p.stored.resize((size_t) ggml_nelements(stored_map));
            ggml_backend_tensor_get(stored_map, p.stored.data(), 0, ggml_nbytes(stored_map));
            p.dev_map  = ggml_new_tensor_2d(ctx_host, GGML_TYPE_I32, 2, stored_map->ne[1]);
            p.host_map = ggml_new_tensor_2d(ctx_host, GGML_TYPE_I32, 2, stored_map->ne[1]);
            ggml_format_name(p.dev_map,  "%s.solos.lru.dev_map.%d",  c.w->name.c_str(), c.part);
            ggml_format_name(p.host_map, "%s.solos.lru.host_map.%d", c.w->name.c_str(), c.part);
            pit = part_index.emplace(key, lru->parts.size()).first;
            lru->parts.push_back(std::move(p));
        }
        b.part = pit->second;
        b.expert_slot.assign(lru->parts[b.part].stored.size() / 2, -1);
        lru->parts[b.part].banks.push_back(lru->banks.size());
        lru->banks.push_back(std::move(b));
    }
    if (lru->banks.empty()) {
        LLAMA_LOG_WARN("%s: SOLOS MoE LRU: the budget holds no tile slot: the static cache runs\n", __func__);
        return nullptr;
    }

    for (auto & [backend, ctx] : ctx_of) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_get_default_buffer_type(backend));
        if (buf == nullptr) {
            LLAMA_LOG_WARN("%s: SOLOS MoE LRU: the banks do not fit on %s: the static cache runs\n", __func__, ggml_backend_name(backend));
            return nullptr;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        lru->bufs.emplace_back(buf);
        LLAMA_LOG_INFO("%s: %12s SOLOS MoE LRU banks = %8.2f MiB\n", __func__, ggml_backend_name(backend),
            ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0);
    }
    ggml_backend_buffer_t host_buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_host, ggml_backend_cpu_buffer_type());
    if (host_buf == nullptr) {
        return nullptr;
    }
    // the device maps are host WEIGHTS: the scheduler copies them at the start of the bank's split, with the callback
    ggml_backend_buffer_set_usage(host_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    lru->bufs.emplace_back(host_buf);

    for (auto & p : lru->parts) {
        int32_t * dev  = (int32_t *) p.dev_map->data;
        int32_t * host = (int32_t *) p.host_map->data;
        for (size_t e = 0; e < p.stored.size() / 2; ++e) {
            dev[2 * e] = -1;            dev[2 * e + 1] = 0;
            host[2 * e] = p.stored[2 * e]; host[2 * e + 1] = p.stored[2 * e + 1];
        }
    }
    for (size_t i = 0; i < lru->banks.size(); ++i) {
        lru_bank & b = lru->banks[i];
        if (b.view.extra != nullptr) {
            ggml_backend_tensor_copy(b.unit->extra, b.view.extra);
        }
        b.view.params   = &b.params;
        b.view.dev_map  = lru->parts[b.part].dev_map;
        b.view.host_map = lru->parts[b.part].host_map;
        b.view.backend  = lru->parts[b.part].backend;
        lru->bank_of[b.unit] = i;
    }
    for (size_t i = 0; i < lru->parts.size(); ++i) {
        lru->part_of[lru->parts[i].dev_map] = i;
    }
    LLAMA_LOG_INFO("%s: SOLOS MoE LRU: %zu bank(s) over %zu expert weight part(s), %.0f%% of the misses on the CPU once full\n",
        __func__, lru->banks.size(), lru->parts.size(), 100.0 * lru->cpu_share_q / 65536.0);
    solos.lru = lru.get();
    return lru.release();
}

void llama_solos_lru_free(llama_solos_lru * lru) {
    if (lru == nullptr) {
        return;
    }
    const size_t n = lru->hits + lru->misses;
    if (n > 0 || lru->fallbacks > 0) {
        LLAMA_LOG_INFO("llama_solos_lru: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB, "
            "ubatches computed on the host by a fallback = %zu\n", lru->hits, lru->misses, lru->cpu,
            n ? 100.0 * lru->hits / n : 0.0, lru->bytes / 1024.0 / 1024.0, lru->fallbacks);
    }
    if (lru->solos != nullptr && lru->solos->lru == lru) {
        lru->solos->lru = nullptr;
    }
    delete lru;
}

const llama_solos_lru_bank * llama_solos_lru_bank_of(const llama_solos_lru * lru, const llama_solos_unit * unit) {
    if (lru == nullptr) {
        return nullptr;
    }
    const auto it = lru->bank_of.find(unit);
    return it == lru->bank_of.end() ? nullptr : &lru->banks[it->second].view;
}

bool llama_solos_lru_copy(llama_solos_lru * lru, ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    if (lru == nullptr) {
        return false;
    }
    const auto it = lru->part_of.find(src);
    if (it == lru->part_of.end()) {
        return false;
    }
    lru_part & p = lru->parts[it->second];
    int32_t * dev  = (int32_t *) p.dev_map->data;
    int32_t * host = (int32_t *) p.host_map->data;
    const size_t n_expert = p.stored.size() / 2;

    // every expert to the host, no bank read: the fallback for anything unexpected (results unchanged)
    auto fallback = [&](const char * why) {
        for (size_t e = 0; e < n_expert; ++e) {
            dev[2 * e] = -1; dev[2 * e + 1] = 0;
            host[2 * e] = p.stored[2 * e]; host[2 * e + 1] = p.stored[2 * e + 1];
        }
        if (lru->fallbacks++ == 0) {
            LLAMA_LOG_WARN("llama_solos_lru: %s: this ubatch's banked experts are computed on the host (logged once)\n", why);
        }
        ggml_backend_tensor_set_async(backend, dst, dev, 0, ggml_nbytes(dst));
        return true;
    };

    // the selected experts: the ids of the bank node that reads this map
    const ggml_tensor * ids = nullptr;
    for (int i = 0; i < ggml_graph_n_nodes(graph) && ids == nullptr; ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        if (node->op == GGML_OP_SOLOS_MUL_MAT_ID && node->src[2] == dst) {
            ids = node->src[1];
        }
    }
    if (ids == nullptr || ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids) || ids->buffer == nullptr ||
            ggml_nbytes(dst) != ggml_nbytes(p.dev_map) || ids->ne[1] > SOLOS_LRU_MAX_BATCH) {
        return fallback("the bank node or its ids are not as built");
    }
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        if (node == ids || node == ids->view_src) {
            return fallback("the experts are selected in the bank's own split");
        }
    }
    std::vector<int32_t> sel((size_t) ggml_nelements(ids));
    ggml_backend_buffer_t ids_buf = ids->view_src ? ids->view_src->buffer : ids->buffer;
    if (ggml_backend_buffer_get_type(ids_buf) == ggml_backend_get_default_buffer_type(backend)) {
        ggml_backend_tensor_get_async(backend, ids, sel.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);   // also: no in-flight graph reads a bank slot while it is rewritten
    } else {
        // the router ran on another backend (its split is done): a plain read
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(ids, sel.data(), 0, ggml_nbytes(ids));
    }
    lru->clock++;

    // the distinct selected experts, by bank
    std::vector<char> seen(n_expert, 0);
    std::map<size_t, std::vector<int32_t>> by_bank;
    for (int32_t e : sel) {
        if (e < 0 || (size_t) e >= n_expert || seen[e]) {
            if (e >= 0 && (size_t) e >= n_expert) {
                return fallback("an expert id out of range");
            }
            continue;
        }
        seen[e] = 1;
        for (size_t bi : p.banks) {
            if (p.stored[2 * e] == lru->banks[bi].unit->params.group) {
                by_bank[bi].push_back(e);
            }
        }
    }

    size_t up = 0;
    for (auto & [bi, experts] : by_bank) {
        lru_bank & b = lru->banks[bi];
        std::vector<int32_t> miss;
        for (int32_t e : experts) {
            if (b.expert_slot[e] >= 0) {
                b.slot_use[b.expert_slot[e]] = lru->clock;
                lru->hits++;
            } else {
                miss.push_back(e);
            }
        }
        // once the bank is full, --moe-cache-cpu-share of the misses stay on the host (the carry keeps the share)
        size_t n_cpu = 0;
        if (b.n_filled == b.n_slots) {
            const uint64_t acc = (uint64_t) miss.size() * lru->cpu_share_q + b.cpu_acc;
            b.cpu_acc = (uint32_t) (acc & 0xffff);
            n_cpu = std::min(miss.size(), (size_t) (acc >> 16));
        }
        for (size_t mi = 0; mi < miss.size(); ++mi) {
            const int32_t e = miss[mi];
            lru->misses++;
            if (mi < n_cpu) {
                lru->cpu++;
                continue;   // on the host
            }
            // the victim: an empty slot, else the least recently used slot not selected now
            int32_t victim = -1;
            for (int32_t s = 0; s < b.n_slots; ++s) {
                if (b.slot_expert[s] < 0) {
                    victim = s;
                    break;
                }
                if (b.slot_use[s] < lru->clock && (victim < 0 || b.slot_use[s] < b.slot_use[victim])) {
                    victim = s;
                }
            }
            if (victim < 0) {
                lru->cpu++;   // more distinct experts than slots: this one on the host
                continue;
            }
            if (b.slot_expert[victim] >= 0) {
                b.expert_slot[b.slot_expert[victim]] = -1;
            } else {
                b.n_filled++;
            }
            b.slot_expert[victim] = e;
            b.slot_use[victim]    = lru->clock;
            b.expert_slot[e]      = victim;
            // the expert's packed tile, from its stored slot on the host to the bank slot
            const int64_t so = p.stored[2 * e + 1];
            for (size_t k = 0; k < b.tile_bytes.size(); ++k) {
                ggml_backend_tensor_set_async(backend, b.view.payload[k], (const uint8_t *) b.unit->payload[k]->data + so * b.tile_bytes[k],
                    victim * b.tile_bytes[k], b.tile_bytes[k]);
                up += b.tile_bytes[k];
            }
            if (b.view.scales != nullptr) {
                ggml_backend_tensor_set_async(backend, b.view.scales, (const uint8_t *) b.unit->scales->data + so * b.scale_bytes,
                    victim * b.scale_bytes, b.scale_bytes);
                up += b.scale_bytes;
            }
        }
    }
    lru->bytes += up;

    // the two maps: a banked expert reads its slot on the device, every other one its stored tile on the host
    for (size_t e = 0; e < n_expert; ++e) {
        int32_t slot = -1, group = -1;
        for (size_t bi : p.banks) {
            const lru_bank & b = lru->banks[bi];
            if (p.stored[2 * e] == b.unit->params.group && b.expert_slot[e] >= 0) {
                slot = b.expert_slot[e];
                group = b.params.group;
            }
        }
        dev[2 * e]  = group;  dev[2 * e + 1]  = slot < 0 ? 0 : slot;
        host[2 * e] = slot < 0 ? p.stored[2 * e] : -1;
        host[2 * e + 1] = p.stored[2 * e + 1];
    }
    ggml_backend_tensor_set_async(backend, dst, dev, 0, ggml_nbytes(dst));
    return true;
}
