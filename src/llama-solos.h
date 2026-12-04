#pragma once

// SOLOS in llama.cpp: the registry of compressed weights of a SOLOS GGUF, its loading, the graph hook's helpers and
// the graph verifier. Format: solos/export/gguf_solos.py in the SOLOS repository (docs/future/GGUF_FULL_SUPPORT_SPEC.md).
//
// A SOLOS file keeps the model's real architecture. Every weight the architecture asks for is either a mainline tensor,
// loaded as always, or a SOLOS weight: one tile, several tiles under one fused name, or a layer's experts in codec
// groups. For a SOLOS weight, llama's loader creates one HANDLE tensor (the tile's own primary tensor where it has the
// logical shape, else a small tensor of the tile); every other tensor of the tile is loaded here. The graph builders
// look the handle up and emit the SOLOS operations (ggml-solos.h) in place of ggml_mul_mat / ggml_mul_mat_id /
// ggml_get_rows. A dense weight is never built.

#include "llama.h"

#include "ggml-cpp.h"
#include "ggml-solos.h"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct llama_model_loader;
struct llama_solos_lru;

// what one SOLOS node reads: a tile, or one codec group of stacked expert tiles
struct llama_solos_unit {
    ggml_solos_params params = {};
    ggml_tensor * payload[GGML_SOLOS_MAX_PAYLOAD] = {};
    ggml_tensor * scales = nullptr;
    ggml_tensor * extra  = nullptr;
    uint32_t      row0   = 0;      // a fused member: its first output row
    std::string   base;            // the prefix of its tensors in the file
    int           file_mode = 0;   // the mode in the file (ternary_dict becomes ROWLUT in memory)
    int           part   = 0;      // EXPERTS: the row part of a fused expert weight (gate, up) it serves
    // one EXL3 matrix of a tile of a file mode 11 to 13 (ggml-solos.h): its payload and scales tensors in the file
    // (empty: `<base>.weight`, `<base>.solos.scales`). exl3_parts by columns: in_gather = I32 [in] the input entries
    // (columns of the weight) this matrix reads
    std::string   pname;
    std::string   sname;
    ggml_tensor * in_gather = nullptr;
    // EXPERTS: one part of a codec group of exl3_parts experts (`sub` = the part; cols: by columns). gather: by rows,
    // on the part-0 unit, I32 [n_full, n_expert], row i of expert e = row gather[e][i] of the group's stacked parts
    // (kept = a zero row); by columns, on every part, I32 [in, n_expert], the input entries the part reads for expert e
    int           sub      = -1;
    bool          sub_cols = false;
    int64_t       n_full   = 0;
    int64_t       kept     = 0;
    ggml_tensor * gather   = nullptr;
    // -sm row (llama-solos-split.cpp): a row shard of a stored tile, on its own device. shard_r0: its first row in the
    // stored tile (-1: not a shard); shard_of: the stored tile's parameters; buft: the shard's buffer type
    int64_t                    shard_r0 = -1;
    ggml_solos_params          shard_of = {};
    ggml_backend_buffer_type_t buft     = nullptr;
    // -sm tensor (llama-solos-tp.cpp, route CUT): each card's tile cut from this unit's stored bytes, held as a byte
    // block. tp_axis: 1 by output rows, 0 by input columns, -1 not cut. tp_ne: each card's rows or columns. tp_c: bytes
    // per row (or per column) of each byte-block tensor, payload slots then the scales at [GGML_SOLOS_MAX_PAYLOAD]; 0:
    // that tensor is the stored one, whole on every card
    int                        tp_axis  = -1;
    std::vector<int64_t>       tp_ne;
    int64_t                    tp_c[GGML_SOLOS_MAX_PAYLOAD + 1] = {};
};

struct llama_solos_weight {
    enum kind_t { SINGLE, FUSED, EXPERTS };

    kind_t        kind = SINGLE;
    std::string   name;            // the canonical tensor name the architecture asks for
    std::string   handle;          // the tensor llama's loader creates for that name
    std::vector<llama_solos_unit> units;
    ggml_tensor * map = nullptr;   // EXPERTS: I32 [2, n_expert] = (group, slot)
    // EXPERTS with row parts (a fused gate_up_exps: part 0 the gate rows, part 1 the up rows): each part has its
    // own codec groups and map; part 0's map is `map` (the handle), part k's is `<parent>.p<k>.solos.map`
    int           n_parts = 1;
    std::vector<ggml_tensor *> part_maps;
    // A tile of file mode 11 to 13 (ggml-solos.h) made of plain EXL3 matrices, one TRELLIS (or table class) unit each
    // (0: none). out_full x in_full: the weight's own shape. out_gather: I32 [out_full], row i of the result is row
    // out_gather[i] of the units' stacked rows (pad_zero: one zero row is appended first, for the rows exl3_parts did
    // not store). row_local (exl3_rows lookups): per group, I32 [out_full], the group's row of token t, or -1. cols:
    // exl3_parts by columns (the units' products are summed, each on its own gathered input).
    int           composite = 0;
    bool          cols      = false;
    bool          pad_zero  = false;
    int64_t       out_full  = 0, in_full = 0;
    ggml_tensor * out_gather = nullptr;
    std::vector<ggml_tensor *> row_local;
    // -sm tensor, a weight held whole on every card (llama-solos-tp.cpp, route REPLICATED) whose result mainline splits
    // by rows: out_gather is split across the cards, so each card's gather keeps its own rows
    bool          tp_rows_out = false;
};

enum {
    LLAMA_SOLOS_GDN_ROWS = 1,   // the last value rows of the result are re-tiled
    LLAMA_SOLOS_GDN_COLS = 2,   // the input's value entries are re-tiled
};

struct llama_solos_census_row {
    size_t tiles      = 0;
    size_t parameters = 0;
    size_t bytes      = 0;
};

struct llama_solos {
    bool     active         = false;
    uint32_t format_version = 0;
    float    bpw_file       = 0.0f;
    float    bpw_payload    = 0.0f;
    size_t   resident_bytes = 0;   // bytes of the tensors loaded here (the handles are counted by llama)
    size_t   reference_tiles = 0;  // [solos-ref] tiles decoded to dense at load (LLAMA_SOLOS_ALLOW_REFERENCE): when not
    size_t   reference_bytes = 0;  //             zero the session is reference-only; the bytes of those dense tensors
    std::map<ggml_backend_buffer_type_t, size_t> memory;   // those bytes by buffer type (llama-solos-device.h)
    bool     moe_cache_done = false;
    // the per-expert LRU MoE cache of the context using this model (LLAMA_SOLOS_MOE_LRU=1; llama-solos-lru.h)
    llama_solos_lru * lru = nullptr;
    // -sm row: the GPU devices and their shares of every cut weight's rows; the weights the loader chose to cut
    std::vector<std::pair<ggml_backend_dev_t, float>> row_split;
    // -sm tensor with LLAMA_SOLOS_TENSOR_SPLIT=1 (llama-solos-tp.cpp): the plan (nullptr: the switch is off or the
    // split mode is not tensor), and the loader while the weights are made (mainline's split rules look a partner up)
    std::shared_ptr<struct llama_solos_tp> tp;
    const llama_model_loader * tp_ml = nullptr;
    mutable std::unordered_set<std::string> row_cut;   // the host expert groups the MoE cache took are on their devices (llama-solos-cache.h)

    std::unordered_map<std::string, llama_solos_weight> weights;                      // by canonical name
    // A weight created twice on two buffer types (a tied output head: the input layer's table and the output layer's
    // matrix, TENSOR_DUPLICATED): the second tensor's own units, their tensors on that second buffer type. dup_buft is
    // written by the loader's buffer-type choice (llama_solos_select_buft), before the tensors are made.
    std::unordered_map<std::string, llama_solos_weight> dups;                         // by canonical name
    mutable std::unordered_map<std::string, ggml_backend_buffer_type_t> dup_buft;
    std::unordered_map<const ggml_tensor *, const llama_solos_weight *> by_tensor;    // by handle
    std::unordered_set<const ggml_tensor *> owned;                                    // only a SOLOS op may read these
    std::unordered_set<const ggml_tensor *> aux;                                      // index tensors any op may read
    std::map<std::string, llama_solos_census_row> census;                             // by codec

    // the tensors loaded here
    std::vector<ggml_context_ptr>        ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    // The Qwen3.5-family re-tiling of the value heads. llama.cpp's converter permutes three weights of every linear
    // attention layer (the value rows of attn_qkv and attn_gate, the columns of ssm_out) from the checkpoint's order
    // (value heads grouped by key head) to its own (tiled). A tile's bytes are never permuted, so a SOLOS file keeps
    // the checkpoint's order, flags the tile, and the activation is permuted here instead: k key heads, v_per_k value
    // heads per key head, head_dim values per head; always the LAST k * v_per_k * head_dim entries of the axis.
    int gdn_k = 0, gdn_v_per_k = 0, gdn_head_dim = 0;
    std::unordered_map<std::string, int>         gdn_by_name;      // canonical weight name -> LLAMA_SOLOS_GDN_*
    std::unordered_map<const ggml_tensor *, int> gdn_by_tensor;    // the tensor the graph holds for it

    int gdn_of(const ggml_tensor * w) const {
        const auto it = gdn_by_tensor.find(w);
        return it == gdn_by_tensor.end() ? 0 : it->second;
    }
    // before the product: the columns bit turns `cur` from llama.cpp's tiled order into the checkpoint's
    ggml_tensor * gdn_in(ggml_context * ctx, ggml_tensor * cur, int bits) const;
    // after the product: the rows bit turns the result from the checkpoint's order into llama.cpp's tiled order
    ggml_tensor * gdn_out(ggml_context * ctx, ggml_tensor * res, int bits) const;

    const llama_solos_weight * find(const ggml_tensor * w) const {
        const auto it = by_tensor.find(w);
        return it == by_tensor.end() ? nullptr : it->second;
    }

    // y = W cur for a SINGLE or FUSED weight
    ggml_tensor * build_mm(ggml_context * ctx, const llama_solos_weight & w, ggml_tensor * cur) const;
    // the routed experts of an EXPERTS weight: the sum of its codec groups. sched / gf: the graph's scheduler and
    // graph, which the LRU MoE cache needs to place its bank nodes (nullptr: no cache)
    ggml_tensor * build_mm_id(ggml_context * ctx, const llama_solos_weight & w, ggml_tensor * cur, ggml_tensor * ids,
                              ggml_backend_sched_t sched = nullptr, ggml_cgraph * gf = nullptr) const;
    // rows of a SINGLE weight (an embedding)
    ggml_tensor * build_rows(ggml_context * ctx, const llama_solos_weight & w, ggml_tensor * ids) const;

    // internal state between the load steps
    struct pending;
    std::shared_ptr<pending> load;

    // the weights whose rows llama_prefetch_rows asks for (a table read lazily): unregistered when the model is freed
    std::shared_ptr<void> prefetch_reg;
};

// 1. with the hyperparameters: read the solos.* metadata, check the architecture, build the registry and tell the
//    loader which names stand for SOLOS weights. A file without solos.format_version leaves `solos.active` false.
void llama_solos_load_hparams(llama_solos & solos, llama_model_loader & ml, const std::string & arch_name);

// 2. after the architecture created its tensors, before ml.done_getting_tensors(): create the tensors loaded here and
//    account for every SOLOS tensor of the file.
void llama_solos_load_tensors(llama_solos & solos, llama_model_loader & ml);

// 3. after the weights' buffers were made, before llama's loader reads its own tensors: read the SOLOS tensors,
//    transcode ternary tiles, resolve the handles. With --mmap (the default load mode where supported), a SOLOS tensor
//    read as stored into a host buffer is not read: it points into the file's mapping, as llama's own host weights do,
//    and is mlocked with them (lmlocks: the model's per-file locks, --mlock; nullptr: none).
void llama_solos_finish(
        llama_solos & solos,
        llama_model_loader & ml,
        const std::vector<std::pair<std::string, ggml_tensor *>> & tensors_by_name,
        std::vector<std::unique_ptr<struct llama_mlock>> * lmlocks = nullptr);

// --lazy-mode for a SOLOS weight the architecture reads lazily (TENSOR_READ_LAZY: a per-layer or n-gram table). True:
// every tensor of the weight is read from the file's mapping on demand (not read at load, not mlocked, on the host,
// whatever --load-mode says): on = always, auto = when the weight's tensors in the file exceed 4 GiB (mainline's rule,
// on the whole table), off = never (the table is loaded as the rest of the model: --load-mode decides).
bool llama_solos_table_lazy(const llama_model_loader & ml, const std::string & name);
// llama_prefetch_rows on a SOLOS table read lazily: the file pages that rows `rows` of the table read are prefetched
// (an n-gram table: each row's trellis blocks and scales). False: `t` is not such a table (mainline's prefetch runs).
bool llama_solos_prefetch_rows(const ggml_tensor * t, const int32_t * rows, size_t n_rows);
// A LoRA tensor named `name` on a SOLOS weight (or on a re-tiled mainline-typed tile): `handle` = the tensor the
// graph holds for it, ne = (input features, output rows) as the tile table gives them. False: not a SOLOS weight.
bool llama_solos_lora_target(const llama_solos & solos, const std::string & name, std::string & handle, int64_t ne[2]);

// llama-quantize from a SOLOS GGUF (llama-solos-dense.cpp). llama_solos_is_file: the file has solos.format_version.
// llama_solos_write_dense: the dense twin of a SOLOS GGUF (every SOLOS weight decoded by the reference decoders to
// `type`, F16 / BF16 / F32, under its canonical name and shape and in llama.cpp's own order; everything else as
// stored; the solos.* keys and tensors dropped). llama_solos_quantize: writes that twin beside the output
// (LLAMA_SOLOS_DENSE_TYPE = f16 (default) | bf16 | f32), runs `quantize` on it, removes it (LLAMA_SOLOS_DENSE_KEEP=1
// keeps it).
bool llama_solos_is_file(const std::string & fname);
std::vector<uint8_t> llama_solos_read_tensor(llama_model_loader & ml, const std::string & name);   // every byte of one tensor
void llama_solos_write_dense(const std::string & fname_in, const std::string & fname_out, ggml_type type);
void llama_solos_quantize(const std::string & fname_in, const std::string & fname_out,
        const std::function<void(const std::string &)> & quantize);

// -sm row (llama-solos-split.cpp). row_split: the shares, from --tensor-split or free memory. row_cuttable: every unit
// of the weight can be cut by rows and runs on every split device. make_shards: the weight's units become row shards.
// cut_rows: rows [r0, r1) of a stored tile's bytes as the bytes of that shard. payload_names: a unit's payload tensors
// in the file. fill_shard: read, cut and write a shard's tensors.
void llama_solos_row_split(llama_solos & solos, const std::vector<ggml_backend_dev_t> & devs, const float * tensor_split);
bool llama_solos_row_cuttable(const llama_solos & solos, const llama_model_loader & ml, const llama_solos_weight & w);
void llama_solos_make_shards(llama_solos_weight & w, const llama_solos & solos);
void llama_solos_cut_rows(const ggml_solos_params & full, ggml_type native,
        const std::vector<std::vector<uint8_t>> & payload, const std::vector<uint8_t> & scales, int64_t r0, int64_t r1,
        std::vector<std::vector<uint8_t>> & out_payload, std::vector<uint8_t> & out_scales);
std::vector<std::string> llama_solos_payload_names(const llama_solos_unit & u);
std::string llama_solos_scales_name(const llama_solos_unit & u);   // `<base>.solos.scales`, or an EXL3 matrix's own
void llama_solos_fill_shard(llama_model_loader & ml, const llama_solos_unit & shard);

// -sm tensor (llama-solos-tp.cpp; LLAMA_SOLOS_TENSOR_SPLIT=1, OFF by default). tp_begin / tp_end: around the
// weights' creation and loading (split_state_ud: the model's meta-device userdata in tensor split mode, else nullptr).
// tp_select: the buffer type of a SOLOS weight whose layer is on the meta device (nullptr: as without the switch).
// tp_cut: the weight's units are cut into per-card byte blocks (llama_solos_tp_tensor makes their tensors,
// llama_solos_tp_fill writes them); tp_buft: the meta device's buffer type. tp_register: after the placement, the split
// state of every SOLOS tensor on the meta device. meta_state: that state (llama_meta_device_get_split_state asks it
// first). meta_partner: model.get_tensor, else a SOLOS weight's logical tensor, else (while loading) the file's tensor:
// what mainline's split rules read for a weight's partner.
struct llama_model;
bool llama_solos_tensor_split_enabled();
void llama_solos_tp_begin(llama_solos & solos, llama_model_loader & ml, void * split_state_ud);
void llama_solos_tp_end(llama_solos & solos);
ggml_backend_buffer_type_t llama_solos_tp_select(const llama_model_loader & ml, const llama_solos & solos,
        const std::string & name, ggml_backend_dev_t meta_dev, ggml_backend_buffer_type_t meta_buft, bool duplicated);
bool llama_solos_tp_cut(const llama_solos & solos, const std::string & name);
ggml_backend_buffer_type_t llama_solos_tp_buft(const llama_solos & solos);
ggml_tensor * llama_solos_tp_tensor(ggml_context * ctx, const llama_solos_unit & u, int slot, const ggml_tensor * stored);
void llama_solos_tp_fill(llama_model_loader & ml, const llama_solos_unit & u);
void llama_solos_tp_register(llama_solos & solos);
bool llama_solos_meta_state(const llama_model & model, const ggml_tensor * t, struct ggml_backend_meta_split_state & out);
const ggml_tensor * llama_solos_meta_partner(const llama_model & model, const std::string & name);

// throws if a SOLOS tensor is read by anything but a SOLOS operation (an architecture that bypasses the hook)
void llama_solos_verify_graph(const llama_solos & solos, const ggml_cgraph * gf);
