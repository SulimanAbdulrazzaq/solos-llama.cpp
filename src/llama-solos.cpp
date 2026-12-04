#include "llama-solos.h"

#include "ggml-solos-ref.h"   // [solos-ref]
#include "llama-impl.h"
#include "llama-model-loader.h"
#include "llama-solos-device.h"
#include "llama-solos-lru.h"

#include "gguf.h"
#include "llama-mmap.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>

// the file format this build reads (solos.format_version)
static const uint32_t LLAMA_SOLOS_FORMAT_VERSION = 1;

// architectures whose graphs were checked: every SOLOS weight is reached through build_lora_mm / build_lora_mm_id /
// build_get_rows, the graph verifier passes and the logits match the dense reference (docs: llama_solos/README.md)
// inkling2_loop (2026-11-21, at pin e6d624b9): a tiny checkpoint in the real naming through the converter, the core run
// 3 times on the same tiles, against the converter's own GGUF (tools/llama_solos_check.py inkling)
// qwen4exp (2026-12-04, at pin 72a780e6): a tiny checkpoint in Qwen4-35B-A3B's naming through the converter, the
// n-gram table, the embedding, the head and the MTP block included (tools/llama_solos_check.py qwen4)
static const char * const LLAMA_SOLOS_VERIFIED_ARCHS[] = { "llama", "qwen3", "qwen3moe", "olmoe", "qwen35", "qwen35moe",
                                                           "inkling2_loop", "qwen4exp" };

// writer flags of solos.tile.flags (solos/export/gguf_solos_layout.py)
static const int SOLOS_FLAG_TIED     = 1 << 10;
static const int SOLOS_FLAG_GDN_ROWS = 1 << 13;
static const int SOLOS_FLAG_GDN_COLS = 1 << 14;

struct solos_tile_rec {
    std::string base;
    std::string parent;
    std::string slots;
    int64_t out = 0, in = 0;
    int flags = 0, group = -1, slot = -1, mode = 0, p0 = 0, p1 = 0, p2 = 0;
    uint32_t row0 = 0;
};

struct llama_solos::pending {
    struct read_job {
        std::string   name;   // the tensor in the file
        ggml_tensor * dst;
    };
    struct ternary_job {
        std::string   base;
        ggml_tensor * resident;
        int64_t       out, in, n_tiles;
        int           dict_id;
        bool          stacked;
    };
    struct codebook_job {
        int           res_id;
        ggml_tensor * dst;
    };

    std::vector<read_job>     reads;
    std::vector<ternary_job>  ternary;
    std::vector<codebook_job> tcq;
    std::vector<int8_t>       nl4_codebook;
    ggml_tensor *             nl4_tensor = nullptr;
    std::unordered_set<std::string> claimed;
    ggml_context *            ctx = nullptr;

    // [solos-ref] a tile of a codec with no packed kernel, decoded once at load under the reference flag
    struct reference_job {
        std::string   base;
        ggml_tensor * dense;      // F32 [in, out] (x n_tiles): the unit's payload, run in NATIVE mode
        int64_t       out, in, n_tiles;
        int           codec, p1, p2;   // ggml_solos_ref_codec and its two table parameters
        bool          has_scales;
    };
    std::vector<reference_job> reference;
    llama_solos_placement     place;   // the buffer type of every tensor of ctx (llama-solos-device.h)
    std::vector<llama_solos_unit *> shards;   // -sm row: the row shards, filled from the stored tiles in finish
    std::vector<llama_solos_unit *> tp;       // -sm tensor: the units cut into per-card byte blocks (llama-solos-tp.cpp)
    std::vector<std::pair<llama_solos_weight *, ggml_tensor *>> tp_maps;   // -sm tensor: their expert maps' card copies
};

// ---- metadata readers --------------------------------------------------------------------------------------------------

static int solos_key(const gguf_context * meta, const char * key, bool required = true) {
    const int id = gguf_find_key(meta, key);
    if (id < 0 && required) {
        throw std::runtime_error(format("SOLOS: the file has no '%s'", key));
    }
    return id;
}

static std::vector<std::string> solos_strings(const gguf_context * meta, const char * key) {
    const int id = solos_key(meta, key);
    if (gguf_get_kv_type(meta, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(meta, id) != GGUF_TYPE_STRING) {
        throw std::runtime_error(format("SOLOS: '%s' is not a string array", key));
    }
    std::vector<std::string> out(gguf_get_arr_n(meta, id));
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = gguf_get_arr_str(meta, id, i);
    }
    return out;
}

template <typename T>
static std::vector<int64_t> solos_numbers(const gguf_context * meta, const char * key, gguf_type type) {
    const int id = solos_key(meta, key);
    if (gguf_get_kv_type(meta, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(meta, id) != type) {
        throw std::runtime_error(format("SOLOS: '%s' has the wrong array type", key));
    }
    const T * data = (const T *) gguf_get_arr_data(meta, id);
    std::vector<int64_t> out(gguf_get_arr_n(meta, id));
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = (int64_t) data[i];
    }
    return out;
}

static bool solos_has_slot(const std::string & slots, const char * slot) {
    size_t start = 0;
    while (start <= slots.size()) {
        const size_t end = std::min(slots.find(',', start), slots.size());
        if (slots.compare(start, end - start, slot) == 0) {
            return true;
        }
        start = end + 1;
    }
    return false;
}

static int solos_runtime_mode(int file_mode) {
    return file_mode == GGML_SOLOS_TERNARY ? GGML_SOLOS_ROWLUT : file_mode;
}

static std::string solos_handle_of(const solos_tile_rec & t) {
    // the tensor llama's loader creates for the weight: the tile's primary, or for ternary its small row table
    return t.base + (t.mode == GGML_SOLOS_TERNARY ? ".solos.row" : ".weight");
}

// ==== [solos-ref] BEGIN: the reference flag (docs/future/GGUF_FULL_SUPPORT_SPEC.md section 8.6) ==============================
//
// A tile whose codec has no packed kernel in this build has the mode GGML_SOLOS_REFERENCE in the file. By default the
// file is refused, with the codec's name. With the environment variable LLAMA_SOLOS_ALLOW_REFERENCE=1 each such tile is
// decoded ONCE at load, by the reference decoders of ggml-solos-ref.h, into a dense F32 tensor owned here; its unit then
// runs through the existing NATIVE mode. The load prints what that costs and says that the session is reference-only.
// The tile's parameters come from its descriptor tensor `<base>.solos.desc` (several, concatenated, for a stacked
// expert group), or from the tile table's p1 and p2 for the codecs that need no more.

static std::vector<uint8_t> solos_read_all(llama_model_loader & ml, const std::string & name);

static bool solos_reference_allowed() {
    const char * value = std::getenv("LLAMA_SOLOS_ALLOW_REFERENCE");
    return value != nullptr && value[0] != '\0' && strcmp(value, "0") != 0;
}

// in llama_solos_load_tensors: the unit gets a dense tensor in place of its packed operands
static void solos_reference_plan(llama_solos::pending & load, llama_model_loader & ml, llama_solos_unit & u, bool stacked) {
    ggml_solos_params & p = u.params;
    llama_solos::pending::reference_job job;
    job.base       = u.base;
    job.out        = p.out;
    job.in         = p.in;
    job.n_tiles    = p.n_tiles;
    job.codec      = p.p0;
    job.p1         = p.p1;
    job.p2         = p.p2;
    job.has_scales = ml.get_tensor_meta((u.base + ".solos.scales").c_str()) != nullptr;

    const int64_t ne[3] = { p.in, p.out, p.n_tiles };
    job.dense = ggml_new_tensor(load.ctx, GGML_TYPE_F32, stacked ? 3 : 2, ne);
    ggml_format_name(job.dense, "%s.solos.rt.dense", u.base.c_str());

    u.payload[0] = job.dense;
    u.scales     = nullptr;
    u.extra      = nullptr;
    p.mode       = GGML_SOLOS_NATIVE;
    p.p0 = p.p1 = p.p2 = 0;
    p.n_payload  = 1;
    p.has_scales = 0;
    p.has_extra  = 0;

    load.claimed.insert(u.base + ".weight");   // read from the file at decode time (the caller un-claims a handle)
    load.reference.push_back(std::move(job));
}

// in llama_solos_finish, after the buffers were allocated: decode every reference tile into its dense tensor
static void solos_reference_decode(llama_solos & solos, llama_model_loader & ml, const llama_solos::pending & load) {
    if (load.reference.empty()) {
        return;
    }
    struct dictionary {
        std::vector<uint8_t> sym, off;
    };
    std::map<int64_t, dictionary> dicts;      // the materialized ternary dictionaries a region_mixed tile names
    size_t packed_bytes = 0;

    for (const auto & job : load.reference) {
        const char * codec_name = ggml_solos_ref_codec_name(job.codec);
        const std::string desc_name = job.base + ".solos.desc";
        const bool stored = ml.get_tensor_meta(desc_name.c_str()) != nullptr;
        llama_solos_staging stage(job.dense);   // the dense tensor on the host, else staged and sent to its device
        const std::vector<uint8_t> payload = solos_read_all(ml, job.base + ".weight");
        const std::vector<uint8_t> scales  = job.has_scales ? solos_read_all(ml, job.base + ".solos.scales") : std::vector<uint8_t>();
        const std::vector<uint8_t> descs   = stored ? solos_read_all(ml, desc_name) : std::vector<uint8_t>();
        if (payload.size() % job.n_tiles != 0 || scales.size() % job.n_tiles != 0) {
            throw std::runtime_error(format("SOLOS: the tensors of '%s' are not %d stacked tiles", job.base.c_str(), (int) job.n_tiles));
        }
        const size_t each_payload = payload.size() / job.n_tiles;
        const size_t each_scales  = scales.size() / job.n_tiles;

        size_t cursor = 0;
        for (int64_t s = 0; s < job.n_tiles; ++s) {
            uint8_t built[64];
            ggml_solos_ref_tile tile = {};
            if (stored) {
                tile.desc      = descs.data() + cursor;
                tile.desc_size = ggml_solos_ref_desc_size(tile.desc, descs.size() - cursor);
                cursor += tile.desc_size;
            } else {
                tile.desc      = built;
                tile.desc_size = ggml_solos_ref_desc_from_params(job.codec, job.out, job.in, job.p1, job.p2, built, sizeof(built));
            }
            int codec = 0;
            int64_t out = 0, in = 0;
            if (tile.desc_size == 0 && !stored) {
                throw std::runtime_error(format(
                    "SOLOS: tile '%s' (%s) needs the descriptor tensor '%s', which the file does not hold: it was written "
                    "by a SOLOS that stores no reference descriptors", job.base.c_str(), codec_name, desc_name.c_str()));
            }
            if (tile.desc_size == 0 || !ggml_solos_ref_desc_root(tile.desc, tile.desc_size, &codec, &out, &in)
                    || codec != job.codec || out != job.out || in != job.in) {
                throw std::runtime_error(format("SOLOS: the descriptor '%s' is malformed, or is not of a %s tile of %d x %d",
                    desc_name.c_str(), codec_name, (int) job.out, (int) job.in));
            }

            int64_t ids[64];
            const int n_ids = ggml_solos_ref_shared_ids(tile.desc, tile.desc_size, ids, 64);
            if (n_ids < 0 || n_ids > 64) {
                throw std::runtime_error(format("SOLOS: the descriptor '%s' names %d dictionaries", desc_name.c_str(), n_ids));
            }
            std::vector<ggml_solos_ref_shared> shared;
            for (int k = 0; k < n_ids; ++k) {
                auto it = dicts.find(ids[k]);
                if (it == dicts.end()) {
                    it = dicts.emplace(ids[k], dictionary{
                        solos_read_all(ml, format("solos.dict.%d.sym", (int) ids[k])),
                        solos_read_all(ml, format("solos.dict.%d.off", (int) ids[k])) }).first;
                }
                shared.push_back({ ids[k], (const int8_t *) it->second.sym.data(), (const int32_t *) it->second.off.data(),
                                   (int64_t) (it->second.off.size() / sizeof(int32_t)) - 1 });
            }

            tile.payload      = payload.data() + s * each_payload;
            tile.payload_size = each_payload;
            tile.scales       = scales.data() + s * each_scales;
            tile.scales_size  = each_scales;
            tile.shared       = shared.data();
            tile.n_shared     = (int) shared.size();

            char err[512] = "";
            if (!ggml_solos_ref_decode(&tile, (float *) stage.data() + s * job.out * job.in, err, sizeof(err))) {
                throw std::runtime_error(format("SOLOS: tile '%s' (%s, slot %d) does not decode: %s",
                    job.base.c_str(), codec_name, (int) s, err));
            }
        }
        stage.commit();
        packed_bytes          += payload.size() + scales.size();
        solos.reference_tiles += (size_t) job.n_tiles;
        solos.reference_bytes += ggml_nbytes(job.dense);
    }

    LLAMA_LOG_WARN("%s: SOLOS: %zu tile(s) of codecs with no packed runtime were decoded to dense float32 "
        "(LLAMA_SOLOS_ALLOW_REFERENCE): %.2f MiB dense, from %.2f MiB packed\n", __func__, solos.reference_tiles,
        solos.reference_bytes / 1024.0 / 1024.0, packed_bytes / 1024.0 / 1024.0);
    LLAMA_LOG_WARN("%s: SOLOS: this session is REFERENCE-ONLY: those tiles run as dense weights, not from their packed bytes\n", __func__);
}

// ==== [solos-ref] END ========================================================================================================

// ---- 1. hyperparameters --------------------------------------------------------------------------------------------------

// ---- the EXL3 file modes 11 to 13 (exl3_rows, exl3_parts, exl3_table): one unit per stored EXL3 matrix -------------

static bool solos_is_composite(int mode) {
    return mode == GGML_SOLOS_TRELLIS_ROWS || mode == GGML_SOLOS_TRELLIS_PARTS || mode == GGML_SOLOS_TRELLIS_TABLE;
}

// A tile of mode 11 to 13 as the weight `w`: one unit per stored matrix, its shape from its trellis tensor (I16
// (16 K, rows / 16, in / 16), EXL3's layout), its codebook from the tile table. The index tensors are made in
// llama_solos_load_tensors and filled in llama_solos_finish.
static void solos_expand_composite(llama_model_loader & ml, const solos_tile_rec & t, llama_solos_weight & w) {
    const bool parts = t.mode == GGML_SOLOS_TRELLIS_PARTS;
    const bool table = t.mode == GGML_SOLOS_TRELLIS_TABLE;
    const int  n     = parts ? (t.p0 & 0xFF) : t.p0;
    w.cols      = parts && ((t.p0 >> 8) & 1) != 0;
    if (n < 1 || n > GGML_SOLOS_MAX_PARTS || t.out <= 0 || t.in <= 0 || (table && (t.p1 <= 0 || t.p1 % 128 != 0)) ||
            (!table && t.p1 != 0 && t.p1 != 2 && t.p1 != 4)) {
        throw std::runtime_error(format("SOLOS: tile '%s' (%s) has the parameters %d, %d, %d: no such tile",
            t.base.c_str(), ggml_solos_mode_name(t.mode), t.p0, t.p1, t.p2));
    }
    w.kind      = table ? llama_solos_weight::SINGLE : llama_solos_weight::FUSED;
    w.composite = t.mode;
    w.out_full  = t.out;
    w.in_full   = t.in;
    w.handle    = t.base + ".weight";
    int64_t rows = 0, cols = 0;
    for (int g = 0; g < n; ++g) {
        const std::string name = g == 0 ? t.base + ".weight" : t.base + format(".solos.t%d", g);
        const ggml_tensor * meta = ml.get_tensor_meta(name.c_str());
        if (meta == nullptr || meta->type != GGML_TYPE_I16 || meta->ne[0] % 8 != 0 || meta->ne[0] < 16 || meta->ne[0] > 128) {
            throw std::runtime_error(format("SOLOS: tile '%s': '%s' is not an EXL3 trellis (I16, 16 K words a tile)",
                t.base.c_str(), name.c_str()));
        }
        llama_solos_unit u;
        u.base      = t.base;
        u.pname     = name;
        u.sname     = t.base + format(".solos.s%d", g);
        u.row0      = (uint32_t) rows;
        u.file_mode = table ? GGML_SOLOS_TRELLIS_TABLE : GGML_SOLOS_TRELLIS;
        ggml_solos_params & p = u.params;
        p.mode    = u.file_mode;
        p.out     = (int32_t) (meta->ne[1] * 16);
        p.in      = (int32_t) (meta->ne[2] * 16);
        p.p0      = (int32_t) (meta->ne[0] / 8);                 // 2 K
        p.p1      = (t.p2 >> (2 * g)) & 3;                      // the codebook
        p.group   = 0;
        p.n_tiles = 1;
        if (table) {
            p.p1 |= g << 4 | (t.p1 / 128) << 8;
            p.p2  = (int32_t) t.out;
        }
        if ((w.cols ? p.out != t.out : p.in != t.in) || p.out % 128 != 0 || p.in % 128 != 0) {
            throw std::runtime_error(format("SOLOS: tile '%s' (%lld x %lld): matrix %d is %d x %d", t.base.c_str(),
                (long long) t.out, (long long) t.in, g, p.out, p.in));
        }
        rows += p.out;
        cols += p.in;
        w.units.push_back(std::move(u));
    }
    const bool fits = t.mode == GGML_SOLOS_TRELLIS_ROWS ? (rows >= t.out && rows < t.out + 128) :
                      table ? (rows >= t.out && rows < t.out + 128 * (int64_t) n) :
                      w.cols ? cols <= t.in : rows <= t.out;
    if (!fits) {
        throw std::runtime_error(format("SOLOS: tile '%s' (%s, %lld x %lld): its matrices hold %lld rows, %lld columns",
            t.base.c_str(), ggml_solos_mode_name(t.mode), (long long) t.out, (long long) t.in, (long long) rows, (long long) cols));
    }
}

void llama_solos_load_hparams(llama_solos & solos, llama_model_loader & ml, const std::string & arch_name) {
    const gguf_context * meta = ml.metadata;
    const int version_key = gguf_find_key(meta, "solos.format_version");
    if (version_key < 0) {
        return;
    }
    solos.format_version = gguf_get_val_u32(meta, version_key);
    if (solos.format_version > LLAMA_SOLOS_FORMAT_VERSION) {
        throw std::runtime_error(format("SOLOS: the file has solos.format_version %u; this build reads %u",
            solos.format_version, LLAMA_SOLOS_FORMAT_VERSION));
    }

    bool verified = false;
    for (const char * name : LLAMA_SOLOS_VERIFIED_ARCHS) {
        verified = verified || arch_name == name;
    }
    if (!verified) {
        if (std::getenv("LLAMA_SOLOS_UNVERIFIED_ARCH") == nullptr) {
            throw std::runtime_error(format(
                "SOLOS: the architecture '%s' is not verified for SOLOS weights (its graph may bypass the SOLOS hook). "
                "Set LLAMA_SOLOS_UNVERIFIED_ARCH=1 to load it anyway: the graph verifier still runs", arch_name.c_str()));
        }
        LLAMA_LOG_WARN("%s: architecture '%s' is NOT verified for SOLOS weights; loading on request\n", __func__, arch_name.c_str());
    }

    const auto bases   = solos_strings(meta, "solos.tile.gguf");
    const auto parents = solos_strings(meta, "solos.tile.parent");
    const auto slots   = solos_strings(meta, "solos.tile.slots");
    const auto codecs  = solos_strings(meta, "solos.codecs");
    const auto outs    = solos_numbers<uint32_t>(meta, "solos.tile.out",   GGUF_TYPE_UINT32);
    const auto ins     = solos_numbers<uint32_t>(meta, "solos.tile.in",    GGUF_TYPE_UINT32);
    const auto flags   = solos_numbers<uint16_t>(meta, "solos.tile.flags", GGUF_TYPE_UINT16);
    const auto groups  = solos_numbers<int32_t> (meta, "solos.tile.group", GGUF_TYPE_INT32);
    const auto slot_no = solos_numbers<int32_t> (meta, "solos.tile.slot",  GGUF_TYPE_INT32);
    const auto row0    = solos_numbers<uint32_t>(meta, "solos.tile.row0",  GGUF_TYPE_UINT32);
    const auto modes   = solos_numbers<uint8_t> (meta, "solos.tile.mode",  GGUF_TYPE_UINT8);
    const auto p0      = solos_numbers<int32_t> (meta, "solos.tile.p0",    GGUF_TYPE_INT32);
    const auto p1      = solos_numbers<int32_t> (meta, "solos.tile.p1",    GGUF_TYPE_INT32);
    const auto p2      = solos_numbers<int32_t> (meta, "solos.tile.p2",    GGUF_TYPE_INT32);
    const auto codec   = solos_numbers<uint16_t>(meta, "solos.tile.codec", GGUF_TYPE_UINT16);
    const auto pbytes  = solos_numbers<uint64_t>(meta, "solos.tile.payload_bytes", GGUF_TYPE_UINT64);
    const auto sbytes  = solos_numbers<uint64_t>(meta, "solos.tile.scales_bytes",  GGUF_TYPE_UINT64);

    const size_t n = bases.size();
    for (const size_t size : { parents.size(), slots.size(), outs.size(), ins.size(), flags.size(), groups.size(),
                               slot_no.size(), row0.size(), modes.size(), p0.size(), p1.size(), p2.size(),
                               codec.size(), pbytes.size(), sbytes.size() }) {
        if (size != n) {
            throw std::runtime_error("SOLOS: the tile table's arrays do not have one entry per tile");
        }
    }

    for (const auto & [key, dst] : std::initializer_list<std::pair<const char *, int *>>{
            { "solos.gdn.k_heads", &solos.gdn_k }, { "solos.gdn.v_per_k", &solos.gdn_v_per_k }, { "solos.gdn.head_dim", &solos.gdn_head_dim } }) {
        const int id = gguf_find_key(meta, key);
        *dst = id >= 0 ? (int) gguf_get_val_u32(meta, id) : 0;
    }

    std::map<std::string, std::vector<solos_tile_rec>> by_parent;
    for (size_t i = 0; i < n; ++i) {
        solos_tile_rec t;
        t.base = bases[i]; t.parent = parents[i]; t.slots = slots[i];
        t.out = outs[i]; t.in = ins[i]; t.flags = (int) flags[i]; t.group = (int) groups[i]; t.slot = (int) slot_no[i];
        t.row0 = (uint32_t) row0[i]; t.mode = (int) modes[i]; t.p0 = (int) p0[i]; t.p1 = (int) p1[i]; t.p2 = (int) p2[i];
        if (t.mode == GGML_SOLOS_REFERENCE && !solos_reference_allowed()) {   // [solos-ref]
            throw std::runtime_error(format(
                "SOLOS: tile '%s' uses the codec %s, which has no packed runtime in this build. Set "
                "LLAMA_SOLOS_ALLOW_REFERENCE=1 to decode such tiles to dense float32 at load (a reference-only session)",
                t.base.c_str(), codec[i] < (int64_t) codecs.size() ? codecs[codec[i]].c_str() : "?"));
        }
        if (codec[i] < (int64_t) codecs.size()) {
            auto & row = solos.census[codecs[codec[i]]];
            row.tiles      += 1;
            row.parameters += (size_t) (t.out * t.in);
            row.bytes      += (size_t) (pbytes[i] + sbytes[i]);
        }
        if (t.flags & (SOLOS_FLAG_GDN_ROWS | SOLOS_FLAG_GDN_COLS)) {
            const int64_t v_dim = (int64_t) solos.gdn_k * solos.gdn_v_per_k * solos.gdn_head_dim;
            const bool rows = (t.flags & SOLOS_FLAG_GDN_ROWS) != 0;
            const bool cols = (t.flags & SOLOS_FLAG_GDN_COLS) != 0;
            if (v_dim <= 0 || t.slot >= 0 || t.row0 != 0 || (rows && t.out < v_dim) || (cols && t.in != v_dim)) {
                throw std::runtime_error(format(
                    "SOLOS: tile '%s' (%lld x %lld) is flagged for the value-head re-tiling, which needs solos.gdn.* "
                    "(%d key heads x %d x %d) and one whole tile whose value part has that size",
                    t.base.c_str(), (long long) t.out, (long long) t.in, solos.gdn_k, solos.gdn_v_per_k, solos.gdn_head_dim));
            }
            solos.gdn_by_name[t.parent + ".weight"] |= (rows ? LLAMA_SOLOS_GDN_ROWS : 0) | (cols ? LLAMA_SOLOS_GDN_COLS : 0);
        }
        by_parent[t.parent].push_back(std::move(t));
    }

    for (auto & [parent, tiles] : by_parent) {
        llama_solos_weight w;
        w.name = parent + ".weight";
        const bool stacked = tiles.front().slot >= 0;

        if (stacked) {
            // a layer's experts. One mainline group under the canonical name is an ordinary llama.cpp tensor. A fused
            // expert weight (gate_up_exps) holds its parts by first row (row0): each part its own codec groups.
            std::map<uint32_t, std::map<int, std::vector<const solos_tile_rec *>>> by_part;
            for (const auto & t : tiles) {
                by_part[t.row0][t.group].push_back(&t);
            }
            const auto & by_group = by_part.begin()->second;
            if (by_part.size() == 1 && by_group.size() == 1 && tiles.front().base == parent) {
                if (tiles.front().mode != GGML_SOLOS_NATIVE) {
                    throw std::runtime_error(format("SOLOS: '%s' is stacked under its canonical name with a SOLOS codec", w.name.c_str()));
                }
                continue;
            }
            for (const auto & t : tiles) {
                if (solos_is_composite(t.mode) && t.mode != GGML_SOLOS_TRELLIS_PARTS) {   // experts: the block codec's form only
                    throw std::runtime_error(format("SOLOS: '%s': experts of the %s form have no runtime", w.name.c_str(),
                        ggml_solos_mode_name(t.mode)));
                }
            }
            w.kind    = llama_solos_weight::EXPERTS;
            w.handle  = parent + ".solos.map";
            w.n_parts = (int) by_part.size();
            uint32_t next_row = 0;
            int part = 0;
            for (const auto & [row0, groups] : by_part) {
                int64_t part_out = -1;
                for (const auto & [j, members] : groups) {
                    const solos_tile_rec & t = *members.front();
                    if (part_out >= 0 && t.out != part_out) {
                        throw std::runtime_error(format("SOLOS: the experts of '%s' (rows from %u) have different output sizes", w.name.c_str(), row0));
                    }
                    part_out = t.out;
                    if (t.mode == GGML_SOLOS_TRELLIS_PARTS) {
                        // a codec group of experts in the block codec's form: one stacked TRELLIS unit per part
                        llama_solos_weight one;
                        solos_expand_composite(ml, t, one);
                        int64_t kept = 0;
                        for (const auto & sub : one.units) {
                            kept += one.cols ? sub.params.in : sub.params.out;
                        }
                        for (size_t k = 0; k < one.units.size(); ++k) {
                            llama_solos_unit u = one.units[k];
                            u.part = part;
                            u.row0 = row0;
                            u.sub = (int) k;
                            u.sub_cols = one.cols;
                            u.n_full = one.cols ? t.in : t.out;
                            u.kept = kept;
                            u.params.group = j;
                            u.params.n_tiles = (int32_t) members.size();
                            w.units.push_back(std::move(u));
                        }
                        continue;
                    }
                    llama_solos_unit u;
                    u.base = t.base;
                    u.file_mode = t.mode;
                    u.part = part;
                    u.row0 = row0;
                    u.params.mode = solos_runtime_mode(t.mode);
                    u.params.out = (int32_t) t.out; u.params.in = (int32_t) t.in;
                    u.params.p0 = t.p0; u.params.p1 = t.p1; u.params.p2 = t.p2;
                    u.params.group = j;
                    u.params.n_tiles = (int32_t) members.size();
                    w.units.push_back(std::move(u));
                }
                if (row0 != next_row) {
                    throw std::runtime_error(format("SOLOS: the parts of the fused expert weight '%s' do not tile its rows (a part starts at %u, %u expected)", w.name.c_str(), row0, next_row));
                }
                next_row = row0 + (uint32_t) part_out;
                ++part;
            }
        } else if (tiles.size() == 1 && solos_is_composite(tiles.front().mode)) {
            solos_expand_composite(ml, tiles.front(), w);
        } else {
            if (tiles.size() == 1 && tiles.front().mode == GGML_SOLOS_NATIVE) {
                continue;   // an fp or i-quant tile: a mainline tensor with the logical shape
            }
            std::sort(tiles.begin(), tiles.end(), [](const solos_tile_rec & a, const solos_tile_rec & b) { return a.row0 < b.row0; });
            w.kind   = tiles.size() == 1 ? llama_solos_weight::SINGLE : llama_solos_weight::FUSED;
            w.handle = solos_handle_of(tiles.front());
            for (const auto & t : tiles) {
                llama_solos_unit u;
                u.base = t.base;
                u.file_mode = t.mode;
                u.row0 = t.row0;
                u.params.mode = solos_runtime_mode(t.mode);
                u.params.out = (int32_t) t.out; u.params.in = (int32_t) t.in;
                u.params.p0 = t.p0; u.params.p1 = t.p1; u.params.p2 = t.p2;
                u.params.group = 0;
                u.params.n_tiles = 1;
                w.units.push_back(std::move(u));
            }
        }

        ml.solos_weights.insert(w.name);
        if (w.handle != w.name) {
            ml.solos_alias[w.name] = w.handle;
        }
        solos.weights.emplace(w.name, std::move(w));
    }

    const int bpw_file = gguf_find_key(meta, "solos.bpw.file");
    const int bpw_payload = gguf_find_key(meta, "solos.bpw.payload");
    solos.bpw_file    = bpw_file    >= 0 ? gguf_get_val_f32(meta, bpw_file)    : 0.0f;
    solos.bpw_payload = bpw_payload >= 0 ? gguf_get_val_f32(meta, bpw_payload) : 0.0f;

    solos.load = std::make_shared<llama_solos::pending>();
    const int cb = gguf_find_key(meta, "solos.codec.nl4.codebook");
    if (cb >= 0 && gguf_get_kv_type(meta, cb) == GGUF_TYPE_ARRAY && gguf_get_arr_type(meta, cb) == GGUF_TYPE_INT8) {
        const int8_t * data = (const int8_t *) gguf_get_arr_data(meta, cb);
        solos.load->nl4_codebook.assign(data, data + gguf_get_arr_n(meta, cb));
    }

    solos.active = true;
    (void) SOLOS_FLAG_TIED;
}

// ---- 2. tensors --------------------------------------------------------------------------------------------------------

static const ggml_tensor * solos_meta(llama_model_loader & ml, const std::string & name) {
    const ggml_tensor * t = ml.get_tensor_meta(name.c_str());
    if (t == nullptr) {
        throw std::runtime_error(format("SOLOS: tensor '%s' is missing from the file", name.c_str()));
    }
    return t;
}

// ---- --lazy-mode: a table read from the file on demand ------------------------------------------------------------

static const size_t SOLOS_LAZY_AUTO_BYTES = 4ull * 1024 * 1024 * 1024;   // mainline's --lazy-mode auto threshold

// the bytes of every tensor of the file that belongs to the weight's tiles (`<base>.weight`, `<base>.solos.*`)
static size_t solos_weight_file_bytes(const llama_model_loader & ml, const llama_solos_weight & w) {
    std::unordered_set<std::string> bases;
    for (const auto & u : w.units) {
        bases.insert(u.base + ".");
    }
    size_t bytes = 0;
    for (const auto & [name, weight] : ml.weights_map) {
        for (const auto & base : bases) {
            if (name.compare(0, base.size(), base) == 0) {
                bytes += ggml_nbytes(weight.tensor);
                break;
            }
        }
    }
    return bytes;
}

bool llama_solos_table_lazy(const llama_model_loader & ml, const std::string & name) {
    if (ml.solos == nullptr || ml.lazy.mode == LLAMA_LAZY_MODE_OFF) {
        return false;
    }
    const auto it = ml.solos->weights.find(name);
    if (it == ml.solos->weights.end() || it->second.kind == llama_solos_weight::EXPERTS) {
        return false;
    }
    const size_t bytes = solos_weight_file_bytes(ml, it->second);
    if (ml.lazy.mode != LLAMA_LAZY_MODE_ON && bytes <= SOLOS_LAZY_AUTO_BYTES) {
        return false;
    }
    if (!llama_mmap::SUPPORTED) {
        LLAMA_LOG_WARN("%s: mmap is not available, so the SOLOS table %s (%zu MiB) is loaded into RAM in full\n",
            __func__, name.c_str(), bytes / 1024 / 1024);
        return false;
    }
    LLAMA_LOG_INFO("%s: SOLOS table %s (%zu MiB) is read from the file on demand (--lazy-mode)\n", __func__,
        name.c_str(), bytes / 1024 / 1024);
    return true;
}

// The handle of a lazy table was given to llama's lazy reader when the architecture created it (llama-model-loader.cpp);
// its other tensors (the other classes' trellis, the scales, the row map) are given to it here, before the files are
// mapped, so they are mapped with it: not read at load, not mlocked (llama_solos_finish maps them)
static void solos_lazy_tables(const llama_solos & solos, llama_model_loader & ml, const llama_solos::pending & load) {
    std::unordered_set<std::string> lazy_names;
    for (const auto & [key, ctx_ptr] : ml.ctx_map) {
        if (!key.lazy || !ctx_ptr) {
            continue;
        }
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_ptr.get()); t != nullptr; t = ggml_get_next_tensor(ctx_ptr.get(), t)) {
            lazy_names.insert(ggml_get_name(t));
        }
    }
    for (const auto & [name, w] : solos.weights) {
        if (!lazy_names.count(name)) {
            continue;
        }
        std::unordered_set<const ggml_tensor *> mine;
        for (const auto & u : w.units) {
            for (const ggml_tensor * t : u.payload) {
                if (t != nullptr) {
                    mine.insert(t);
                }
            }
            if (u.scales != nullptr) {
                mine.insert(u.scales);
            }
        }
        std::unordered_set<std::string> added;
        for (const auto & job : load.reads) {
            if (!mine.count(job.dst) || !added.insert(job.name).second) {
                continue;
            }
            const auto mode = ml.lazy.mode;
            ml.lazy.mode = LLAMA_LAZY_MODE_ON;   // the whole table was decided on (llama_solos_table_lazy)
            ml.lazy.add(ggml_get_name(job.dst), job.dst, ml.no_alloc ? nullptr : &ml.require_weight(job.name.c_str()));
            ml.lazy.mode = mode;
        }
    }
}

void llama_solos_load_tensors(llama_solos & solos, llama_model_loader & ml) {
    if (!solos.active) {
        return;
    }
    auto & load = *solos.load;

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * (ml.weights_map.size() + 4 * solos.weights.size() + 64),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw std::runtime_error("SOLOS: failed to create the ggml context of the SOLOS tensors");
    }
    solos.ctxs.emplace_back(ctx);
    load.ctx = ctx;

    // a tensor of the file that SOLOS reads into its own buffer
    auto take = [&](const std::string & name) -> ggml_tensor * {
        const ggml_tensor * meta = solos_meta(ml, name);
        ggml_tensor * t = ggml_dup_tensor(ctx, meta);
        ggml_set_name(t, name.c_str());
        load.reads.push_back({ name, t });
        load.claimed.insert(name);
        return t;
    };

    // a weight created twice on two buffer types (a tied output head on a device): the second tensor gets its own
    // units, made from the file's tile table as the first one's were (llama-solos-device.h)
    {
        const auto handle_bufts = llama_solos_handle_bufts(solos, ml);
        for (const auto & [name, buft] : solos.dup_buft) {
            const auto it = handle_bufts.find(solos.weights.at(name).handle);
            if (it != handle_bufts.end() && it->second.size() > 1 && llama_solos_primary_buft(solos, name, handle_bufts) != buft) {
                solos.dups.emplace(name, solos.weights.at(name));
            }
        }
    }

    // -sm row: the weights the loader chose to cut become one row shard per device (llama-solos-split.cpp)
    for (const auto & name : solos.row_cut) {
        llama_solos_make_shards(solos.weights.at(name), solos);
    }
    // LLAMA_SOLOS_ROW_SHARDS_TEST=N: a CPU check of that cut, never for a run. Every tile of EXL3 matrices with an
    // index (modes 11, 12) is cut as -sm row cuts it, in N equal shares, every shard on the host
    if (const char * env = std::getenv("LLAMA_SOLOS_ROW_SHARDS_TEST"); env != nullptr && std::atoi(env) >= 2 &&
            solos.row_split.empty()) {
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        for (int i = 0; i < std::atoi(env); ++i) {
            solos.row_split.emplace_back(cpu, 1.0f / (float) std::atoi(env));
        }
        size_t n_cut = 0;
        for (auto & [name, w] : solos.weights) {
            if ((w.composite == GGML_SOLOS_TRELLIS_ROWS || w.composite == GGML_SOLOS_TRELLIS_PARTS) &&
                    w.kind != llama_solos_weight::EXPERTS && !solos.dups.count(name)) {
                llama_solos_make_shards(w, solos);
                n_cut++;
            }
        }
        solos.row_split.clear();
        LLAMA_LOG_WARN("%s: LLAMA_SOLOS_ROW_SHARDS_TEST=%s: %zu weight(s) of EXL3 matrices cut into row shards on the "
            "host (a check, not a run)\n", __func__, env, n_cut);
    }
    // the codebook a unit reads (nl4: one for the file; trellis@1: one per shared resource)
    auto plan_extra = [&](llama_solos_unit & u) {
        ggml_solos_params & p = u.params;
        if (u.file_mode == GGML_SOLOS_CODEBOOK) {
            if (load.nl4_tensor == nullptr) {
                if (load.nl4_codebook.size() != 16) {
                    throw std::runtime_error("SOLOS: the file has no 16-value solos.codec.nl4.codebook");
                }
                load.nl4_tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, 16);
                ggml_set_name(load.nl4_tensor, "solos.rt.nl4_codebook");
            }
            u.extra = load.nl4_tensor;
            p.has_extra = 1;
        } else if (u.file_mode == GGML_SOLOS_TCQ) {
            ggml_tensor * cb = nullptr;
            for (const auto & job : load.tcq) {
                cb = job.res_id == p.p0 ? job.dst : cb;
            }
            if (cb == nullptr) {
                cb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
                ggml_format_name(cb, "solos.rt.tcq_codebook.%d", p.p0);
                load.tcq.push_back({ p.p0, cb });
            }
            u.extra = cb;
            p.has_extra = 1;
        }
    };

    // a row shard's tensors: made here at the shard's sizes, filled in finish from the stored tile's bytes
    auto plan_shard = [&](llama_solos_unit & u) {
        ggml_solos_params & p = u.params;
        const auto names = llama_solos_payload_names(u);
        const ggml_type native = p.mode == GGML_SOLOS_NATIVE ? solos_meta(ml, u.base + ".weight")->type : GGML_TYPE_COUNT;
        int64_t want[GGML_SOLOS_MAX_PAYLOAD], want_scales = 0;
        if (!ggml_solos_tile_bytes(&p, native, want, &want_scales)) {
            throw std::runtime_error(format("SOLOS: no size rule for a row shard of '%s'", u.base.c_str()));
        }
        p.n_payload  = (int32_t) names.size();
        p.has_scales = 0;
        p.has_extra  = 0;
        for (size_t i = 0; i < names.size(); ++i) {
            const ggml_type type = solos_meta(ml, names[i])->type;
            const int64_t   bs   = (int64_t) ggml_type_size(type), blck = ggml_blck_size(type);
            ggml_tensor * t = type == native && i == 0 ? ggml_new_tensor_2d(ctx, native, p.in, p.out) :
                want[i] % bs == 0 ? ggml_new_tensor_1d(ctx, type, want[i] / bs * blck) : ggml_new_tensor_1d(ctx, GGML_TYPE_I8, want[i]);
            // one EXL3 matrix of a tile of mode 11 or 12 names its shards after its own tensor (unique in the tile)
            ggml_format_name(t, "%s.solos.rs%lld.%d", (u.pname.empty() ? u.base : u.pname).c_str(), (long long) u.shard_r0, (int) i);
            u.payload[i] = t;
        }
        const std::string sname = llama_solos_scales_name(u);
        if (ml.get_tensor_meta(sname.c_str()) != nullptr) {
            u.scales = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, want_scales);
            ggml_format_name(u.scales, "%s.solos.rs%lld.s", (u.pname.empty() ? u.base : u.pname).c_str(), (long long) u.shard_r0);
            p.has_scales = 1;
        }
        plan_extra(u);
        for (const auto & name : names) {
            load.claimed.insert(name);
        }
        if (p.has_scales) {
            load.claimed.insert(sname);
        }
        load.shards.push_back(&u);
    };

    // -sm tensor (llama-solos-tp.cpp, route CUT): each slot is a byte-block tensor cut from the stored bytes in finish,
    // or the stored tensor whole on every card; the unit lives on the meta device (its handle stays on the host)
    auto plan_tp = [&](llama_solos_unit & u) {
        ggml_solos_params & p = u.params;
        const auto names = llama_solos_payload_names(u);
        p.n_payload  = (int32_t) names.size();
        p.has_scales = 0;
        p.has_extra  = 0;
        for (size_t i = 0; i < names.size(); ++i) {
            u.payload[i] = llama_solos_tp_tensor(ctx, u, (int) i, solos_meta(ml, names[i]));
            if (u.tp_c[i] == 0) {
                load.reads.push_back({ names[i], u.payload[i] });
            }
            load.claimed.insert(names[i]);
        }
        const std::string scales = u.base + ".solos.scales";
        if (ml.get_tensor_meta(scales.c_str()) != nullptr) {
            u.scales = llama_solos_tp_tensor(ctx, u, GGML_SOLOS_MAX_PAYLOAD, solos_meta(ml, scales));
            if (u.tp_c[GGML_SOLOS_MAX_PAYLOAD] == 0) {
                load.reads.push_back({ scales, u.scales });
            }
            load.claimed.insert(scales);
            p.has_scales = 1;
        }
        plan_extra(u);
        u.buft = llama_solos_tp_buft(solos);
        load.tp.push_back(&u);
    };

    auto plan_weight = [&](llama_solos_weight & w) {
        if (llama_solos_tp_cut(solos, w.name)) {
            for (auto & u : w.units) {
                plan_tp(u);
            }
            if (w.kind == llama_solos_weight::EXPERTS) {
                // the expert map (the handle, on the host) has a copy on the cards: a node reading a host weight would
                // be scheduled on the host, and the cut tiles mean nothing there
                ggml_tensor * m = ggml_dup_tensor(ctx, solos_meta(ml, w.handle));
                ggml_format_name(m, "%s.solos.tp.map", w.name.c_str());
                load.reads.push_back({ w.handle, m });
                load.place.buft[m] = llama_solos_tp_buft(solos);
                load.tp_maps.emplace_back(&w, m);
            }
            load.claimed.erase(w.handle);
            return;
        }
        for (auto & u : w.units) {
            if (u.shard_r0 >= 0) {
                plan_shard(u);
                continue;
            }
            const bool stacked = w.kind == llama_solos_weight::EXPERTS;
            if (u.file_mode == GGML_SOLOS_REFERENCE) {   // [solos-ref]
                solos_reference_plan(load, ml, u, stacked);
                continue;
            }
            const std::string primary = u.pname.empty() ? u.base + ".weight" : u.pname;
            const std::string scales_name = u.sname.empty() ? u.base + ".solos.scales" : u.sname;
            // a matrix placed on its own device (-sm row, modes 11 and 12) reads its own copy, never the host handle
            const std::string handle_payload = (!stacked && u.buft == nullptr && &u == &w.units.front() && w.handle == primary) ? primary : "";
            auto take_unless_handle = [&](const std::string & tensor) -> ggml_tensor * {
                return tensor == handle_payload ? nullptr : take(tensor);   // the handle is resolved in finish
            };

            ggml_solos_params & p = u.params;
            p.n_payload  = 1;
            p.has_scales = 0;
            p.has_extra  = 0;

            const bool has_scales_tensor = ml.get_tensor_meta(scales_name.c_str()) != nullptr;
            if (has_scales_tensor) {
                u.scales = take(scales_name);
                p.has_scales = 1;
            }

            switch (u.file_mode) {
                case GGML_SOLOS_NATIVE:
                case GGML_SOLOS_AFFINE:
                case GGML_SOLOS_AFFINE_GROUPED:
                case GGML_SOLOS_TRELLIS:
                    u.payload[0] = take_unless_handle(primary);
                    break;
                case GGML_SOLOS_TRELLIS_TABLE: {
                    // one class of an n-gram table: its trellis, the table's row map (one tensor for every class) and the
                    // rank index made from it in finish (ggml-solos.h)
                    u.payload[0] = take_unless_handle(primary);
                    ggml_tensor * map = nullptr, * rank = nullptr;
                    for (const auto & other : w.units) {
                        if (&other != &u && other.payload[1] != nullptr) {
                            map  = other.payload[1];
                            rank = other.payload[2];
                        }
                    }
                    if (map == nullptr) {
                        map  = take(u.base + ".solos.map");
                        rank = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 8 * ggml_solos_table_windows(p.p2));
                        ggml_format_name(rank, "%s.solos.rt.rank", u.base.c_str());
                        if (ggml_nbytes(map) != (size_t) p.p2) {
                            throw std::runtime_error(format("SOLOS: '%s.solos.map' holds %zu bytes for a table of %d rows",
                                u.base.c_str(), ggml_nbytes(map), p.p2));
                        }
                    }
                    u.payload[1] = map;
                    u.payload[2] = rank;
                    p.n_payload  = 3;
                } break;
                case GGML_SOLOS_CODEBOOK:
                    u.payload[0] = take_unless_handle(primary);
                    if (load.nl4_tensor == nullptr) {
                        if (load.nl4_codebook.size() != 16) {
                            throw std::runtime_error("SOLOS: the file has no 16-value solos.codec.nl4.codebook");
                        }
                        load.nl4_tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, 16);
                        ggml_set_name(load.nl4_tensor, "solos.rt.nl4_codebook");
                    }
                    u.extra = load.nl4_tensor;
                    p.has_extra = 1;
                    break;
                case GGML_SOLOS_TCQ: {
                    u.payload[0] = take_unless_handle(primary);
                    ggml_tensor * cb = nullptr;
                    for (const auto & job : load.tcq) {
                        cb = job.res_id == p.p0 ? job.dst : cb;
                    }
                    if (cb == nullptr) {
                        cb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
                        ggml_format_name(cb, "solos.rt.tcq_codebook.%d", p.p0);
                        load.tcq.push_back({ p.p0, cb });
                    }
                    u.extra = cb;
                    p.has_extra = 1;
                } break;
                case GGML_SOLOS_SIGN: {
                    // payload[0] = sign(V), [1] = sign(U), [2] / [3] = the residual's V / U (ggml-solos.c)
                    u.payload[0] = take_unless_handle(primary);
                    u.payload[1] = take(u.base + ".solos.u");
                    if (p.p1) {
                        u.payload[2] = take(u.base + ".solos.rv");
                        u.payload[3] = take(u.base + ".solos.ru");
                        p.n_payload = 4;
                    } else {
                        p.n_payload = 2;
                    }
                } break;
                case GGML_SOLOS_FTRELLIS: {
                    // the Factored Trellis: payload[0] = B's trellis (the handle), [1] = A's trellis, [2] = A's scales;
                    // scales = B's (ggml-solos.h). Run as two TRELLIS nodes (solos_ftrellis_mm).
                    ggml_solos_params factor;
                    if (!ggml_solos_ftrellis_factor_params(&p, 0, &factor) || !ggml_solos_ftrellis_factor_params(&p, 1, &factor)) {
                        throw std::runtime_error(format(
                            "SOLOS: tile '%s' is a Factored Trellis tile of %d x %d with rank %d, p1 %d, p2 %d: no such tile "
                            "(the rank a multiple of 128 within min(out, in), both sides multiples of 128, EXL3 rates)",
                            u.base.c_str(), p.out, p.in, p.p0, p.p1, p.p2));
                    }
                    u.payload[0] = take_unless_handle(primary);
                    u.payload[1] = take(u.base + ".solos.a");
                    u.payload[2] = take(u.base + ".solos.scales_a");
                    p.n_payload = 3;
                } break;
                case GGML_SOLOS_MIXED_ROWS: {
                    // int_rows_mixed: payload[0] = the slot map (the handle), payload[1 + c] = class c's rows
                    const int n = (p.p1 >> 12) & 0xF;
                    if (n < 1 || n > 3) {
                        throw std::runtime_error(format("SOLOS: tile '%s' declares %d row classes (1 to 3)", u.base.c_str(), n));
                    }
                    u.payload[0] = take_unless_handle(primary);
                    for (int c = 0; c < n; ++c) {
                        u.payload[1 + c] = take(u.base + format(".solos.c%d", c));
                    }
                    p.n_payload = 1 + n;
                } break;
                case GGML_SOLOS_TERNARY: {
                    // stored entropy-coded; resident as 2-bit symbols (GGML_SOLOS_ROWLUT), transcoded in finish
                    const int64_t rb = ggml_solos_code_row_bytes(p.in, 2);
                    const bool typed = p.in % 4 == 0;
                    const int64_t ne[3] = { typed ? p.in : rb, p.out, p.n_tiles };
                    ggml_tensor * resident = ggml_new_tensor(ctx, typed ? GGML_TYPE_SOLOS_U2 : GGML_TYPE_I8, stacked ? 3 : 2, ne);
                    ggml_format_name(resident, "%s.solos.rt.sym", u.base.c_str());
                    u.payload[0] = resident;
                    load.ternary.push_back({ u.base, resident, p.out, p.in, p.n_tiles, p.p0, stacked });
                    load.claimed.insert(primary);
                    load.claimed.insert(u.base + ".solos.row");
                    if (stacked) {
                        load.claimed.insert(u.base + ".solos.off");
                    }
                } break;
                default:
                    throw std::runtime_error(format("SOLOS: tile '%s' has the unknown mode %d", u.base.c_str(), u.file_mode));
            }
        }
        if (w.kind == llama_solos_weight::EXPERTS) {
            // the gathers of exl3_parts expert groups (filled in finish from each group's index and the map)
            const int64_t n_expert = solos_meta(ml, w.handle)->ne[1];
            for (auto & u : w.units) {
                if (u.sub < 0 || (!u.sub_cols && u.sub != 0)) {
                    continue;
                }
                u.gather = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, u.sub_cols ? u.params.in : u.n_full, n_expert);
                ggml_format_name(u.gather, "%s.solos.rt.gather%d", u.base.c_str(), u.sub);
                solos.aux.insert(u.gather);
            }
            load.claimed.insert(w.units.front().base + ".solos.index");
            for (const auto & u : w.units) {
                load.claimed.insert(u.base + ".solos.index");
            }
        }
        if (w.composite == GGML_SOLOS_TRELLIS_ROWS || w.composite == GGML_SOLOS_TRELLIS_PARTS) {
            // the index tensors of an exl3_rows / exl3_parts tile, filled in finish from `solos.pos` / `solos.index`
            int64_t stored = 0;
            for (const auto & u : w.units) {
                stored += u.params.out;
            }
            auto index = [&](int64_t n, const std::string & what) {
                ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
                ggml_format_name(t, "%s.solos.rt.%s", w.units.front().base.c_str(), what.c_str());
                solos.aux.insert(t);
                return t;
            };
            const std::string base = w.units.front().base;
            const bool has_pos = ml.get_tensor_meta((base + ".solos.pos").c_str()) != nullptr;
            if (w.composite == GGML_SOLOS_TRELLIS_PARTS && w.cols) {
                for (size_t g = 0; g < w.units.size(); ++g) {
                    w.units[g].in_gather = index(w.units[g].params.in, format("in%zu", g));
                }
            } else if (w.composite == GGML_SOLOS_TRELLIS_PARTS || has_pos || stored != w.out_full || w.tp_rows_out) {
                w.out_gather = index(w.out_full, "out");
                w.pad_zero   = w.composite == GGML_SOLOS_TRELLIS_PARTS;
            }
            if (w.composite == GGML_SOLOS_TRELLIS_ROWS && (w.units.size() > 1 || w.out_gather != nullptr)) {
                for (size_t g = 0; g < w.units.size(); ++g) {
                    w.row_local.push_back(index(w.out_full, format("local%zu", g)));
                }
            }
            for (const char * slot : { ".solos.pos", ".solos.index" }) {
                load.claimed.insert(base + slot);
            }
        }
        for (int k = 1; k < w.n_parts; ++k) {
            // the map of part k of a fused expert weight (part 0's is the handle)
            w.part_maps.push_back(take(w.name.substr(0, w.name.size() - 7) + format(".p%d.solos.map", k)));
        }
        load.claimed.erase(w.handle);
    };
    for (auto & [name, w] : solos.weights) {
        plan_weight(w);
    }
    for (auto & [name, d] : solos.dups) {
        plan_weight(d);
    }

    // every tensor created above follows its weight's handle to that handle's buffer type
    llama_solos_place(solos, ml, ctx, load.place);
    solos_lazy_tables(solos, ml, load);   // --lazy-mode: every tensor of a table read lazily joins its handle
    llama_solos_tp_register(solos);   // -sm tensor: the split state of every SOLOS tensor on the meta device

    // every other SOLOS tensor of the file (shared resources, dictionaries, the sentinel, ...) is accounted for here:
    // llama's loader checks that each tensor of the file was created
    for (const auto & [name, weight] : ml.weights_map) {
        if (name.rfind("solos.", 0) == 0 || name.find(".solos.") != std::string::npos) {
            load.claimed.insert(name);
        }
    }
    for (const auto & [name, w] : solos.weights) {
        load.claimed.erase(w.handle);
    }
    for (const auto & name : load.claimed) {
        const ggml_tensor * meta = ml.get_tensor_meta(name.c_str());
        if (meta == nullptr) {
            continue;
        }
        ml.size_data -= ggml_nbytes(meta);
        ml.n_created++;
    }
}

// ---- 3. data -------------------------------------------------------------------------------------------------------------

static void solos_read(llama_model_loader & ml, const std::string & name, void * dst, size_t size, size_t offset = 0) {
    const auto * weight = ml.get_weight(name.c_str());
    if (weight == nullptr) {
        throw std::runtime_error(format("SOLOS: tensor '%s' is missing from the file", name.c_str()));
    }
    if (offset + size > ggml_nbytes(weight->tensor)) {
        throw std::runtime_error(format("SOLOS: read past the end of tensor '%s'", name.c_str()));
    }
    if (weight->idx >= ml.files.size()) {
        throw std::runtime_error("SOLOS: the model file is not open (a SOLOS model loads from a file)");
    }
    if (ml.use_mmap && weight->idx < ml.mappings.size() && ml.mappings[weight->idx]) {
        // the file is mapped (--mmap): copy from the mapping, no seek and read
        memcpy(dst, (const uint8_t *) ml.mappings[weight->idx]->addr() + weight->offs + offset, size);
        return;
    }
    auto & file = ml.files[weight->idx];
    file->seek(weight->offs + offset, SEEK_SET);
    file->read_raw(dst, size);   // --direct-io: llama_file reads through its aligned staging buffer
}

static std::vector<uint8_t> solos_read_all(llama_model_loader & ml, const std::string & name) {
    std::vector<uint8_t> out(ggml_nbytes(solos_meta(ml, name)));
    solos_read(ml, name, out.data(), out.size());
    return out;
}

// every byte of one tensor of the file (llama-solos-dense.cpp)
std::vector<uint8_t> llama_solos_read_tensor(llama_model_loader & ml, const std::string & name) {
    return solos_read_all(ml, name);
}

static void solos_transcode_ternary(llama_model_loader & ml, const llama_solos::pending::ternary_job & job,
        std::map<int, std::pair<std::vector<uint8_t>, std::vector<uint8_t>>> & dicts) {
    auto it = dicts.find(job.dict_id);
    if (it == dicts.end()) {
        it = dicts.emplace(job.dict_id, std::make_pair(
            solos_read_all(ml, format("solos.dict.%d.sym", job.dict_id)),
            solos_read_all(ml, format("solos.dict.%d.off", job.dict_id)))).first;
    }
    const int8_t  * sym = (const int8_t *)  it->second.first.data();
    const int32_t * off = (const int32_t *) it->second.second.data();
    const int64_t n_codewords = (int64_t) (it->second.second.size() / sizeof(int32_t)) - 1;

    const auto rows  = solos_read_all(ml, job.base + ".solos.row");       // (out + 1) int32 per tile
    const auto words = solos_read_all(ml, job.base + ".weight");          // uint16 codewords, the tiles concatenated
    std::vector<int64_t> starts(job.n_tiles + 1, 0);
    if (job.stacked) {
        const auto offs = solos_read_all(ml, job.base + ".solos.off");
        if (offs.size() != (size_t) (job.n_tiles + 1) * sizeof(int64_t)) {
            throw std::runtime_error(format("SOLOS: '%s.solos.off' has the wrong size", job.base.c_str()));
        }
        memcpy(starts.data(), offs.data(), offs.size());
    } else {
        starts[1] = (int64_t) (words.size() / sizeof(uint16_t));
    }
    if (rows.size() != (size_t) job.n_tiles * (job.out + 1) * sizeof(int32_t)) {
        throw std::runtime_error(format("SOLOS: '%s.solos.row' has the wrong size", job.base.c_str()));
    }

    const size_t tile_bytes = (size_t) job.out * ggml_solos_code_row_bytes(job.in, 2);
    llama_solos_staging stage(job.resident);   // the tensor itself on the host, else staged and sent to its device
    uint8_t * dst = stage.data();
    memset(dst, 0, tile_bytes * job.n_tiles);
    for (int64_t s = 0; s < job.n_tiles; ++s) {
        if (starts[s] < 0 || starts[s + 1] < starts[s] || (size_t) starts[s + 1] * sizeof(uint16_t) > words.size()) {
            throw std::runtime_error(format("SOLOS: '%s.solos.off' is not a partition of the codewords", job.base.c_str()));
        }
        const bool ok = ggml_solos_ternary_transcode(
            (const int32_t *) rows.data() + s * (job.out + 1),
            (const uint16_t *) words.data() + starts[s], starts[s + 1] - starts[s],
            sym, off, n_codewords, job.out, job.in, dst + s * tile_bytes);
        if (!ok) {
            throw std::runtime_error(format("SOLOS: the ternary tile '%s' (slot %d) does not decode", job.base.c_str(), (int) s));
        }
    }
    stage.commit();
}

// The index tensors of a tile of file mode 11 to 13 (llama_solos_load_tensors made them): the gathers of exl3_rows /
// exl3_parts from `solos.pos` / `solos.index`, the rank index of an n-gram table from its row map. A stored index that
// names a row twice or out of range stops the load.
// The gathers of exl3_parts expert groups: from the group's stacked index (`<base>.solos.index`, [kept, n_tiles]) and
// the map (expert -> group, slot). An expert of another group reads the zero row (rows) or column 0 (columns): its
// product is zero there anyway (ggml-solos.h, SOLOS_MUL_MAT_ID).
static void solos_fill_expert_gathers(llama_model_loader & ml, const llama_solos_weight & w) {
    std::map<int, std::vector<int32_t>> maps;   // by row part (a fused expert weight's parts have their own maps)
    for (const auto & u : w.units) {
        if (u.gather == nullptr) {
            continue;
        }
        std::vector<int32_t> & map = maps[u.part];
        if (map.empty()) {
            const auto bytes = solos_read_all(ml, u.part == 0 ? w.handle : w.name.substr(0, w.name.size() - 7) +
                format(".p%d.solos.map", u.part));
            map.assign((const int32_t *) bytes.data(), (const int32_t *) (bytes.data() + bytes.size()));
        }
        const int64_t n_expert = (int64_t) map.size() / 2, n_tiles = u.params.n_tiles;
        const std::string iname = u.base + ".solos.index";
        const std::vector<uint8_t> bytes = solos_read_all(ml, iname);
        const bool narrow = solos_meta(ml, iname)->type == GGML_TYPE_I16;
        auto index = [&](int64_t slot, int64_t j) -> int64_t {
            const size_t at = (size_t) (slot * u.kept + j);
            return narrow ? ((const uint16_t *) bytes.data())[at] : ((const uint32_t *) bytes.data())[at];
        };
        if ((int64_t) bytes.size() != n_tiles * u.kept * (narrow ? 2 : 4)) {
            throw std::runtime_error(format("SOLOS: '%s' holds %zu bytes for %lld experts of %lld kept units",
                iname.c_str(), bytes.size(), (long long) n_tiles, (long long) u.kept));
        }
        int64_t c0 = 0;   // columns: the first stored unit of this part
        for (const auto & v : w.units) {
            if (v.base == u.base && v.sub >= 0 && v.sub < u.sub) {
                c0 += v.params.in;
            }
        }
        const int64_t width = u.gather->ne[0];
        std::vector<int32_t> table((size_t) (width * n_expert), u.sub_cols ? 0 : (int32_t) u.kept);
        for (int64_t e = 0; e < n_expert; ++e) {
            if (map[2 * e] != u.params.group) {
                continue;
            }
            const int64_t slot = map[2 * e + 1];
            for (int64_t j = 0; j < (u.sub_cols ? width : u.kept); ++j) {
                const int64_t v = index(slot, u.sub_cols ? c0 + j : j);
                if (v < 0 || v >= u.n_full) {
                    throw std::runtime_error(format("SOLOS: '%s' names unit %lld of %lld", iname.c_str(), (long long) v,
                        (long long) u.n_full));
                }
                if (u.sub_cols) {
                    table[(size_t) (e * width + j)] = (int32_t) v;
                } else {
                    table[(size_t) (e * width + v)] = (int32_t) j;
                }
            }
        }
        llama_solos_staging stage(u.gather);
        memcpy(stage.data(), table.data(), ggml_nbytes(u.gather));
        stage.commit();
    }
}

static void solos_fill_composite(llama_model_loader & ml, const llama_solos_weight & w) {
    if (w.kind == llama_solos_weight::EXPERTS) {
        solos_fill_expert_gathers(ml, w);
        return;
    }
    if (w.composite == 0) {
        return;
    }
    const std::string base = w.units.front().base;
    auto put = [](ggml_tensor * t, const void * src) {
        llama_solos_staging stage(t);
        memcpy(stage.data(), src, ggml_nbytes(t));
        stage.commit();
    };
    if (w.composite == GGML_SOLOS_TRELLIS_TABLE) {
        const llama_solos_unit & u0 = w.units.front();
        const std::vector<uint8_t> map = solos_read_all(ml, base + ".solos.map");
        std::vector<uint32_t> rank((size_t) (8 * ggml_solos_table_windows((int64_t) map.size())));
        ggml_solos_table_rank(map.data(), (int64_t) map.size(), rank.data());
        int64_t count[8] = { 0 };
        for (const uint8_t c : map) {
            if (c >= w.units.size()) {
                throw std::runtime_error(format("SOLOS: '%s': the row map names class %d of %zu", base.c_str(), c, w.units.size()));
            }
            count[c]++;
        }
        for (size_t c = 0; c < 8; ++c) {
            const int64_t held = c < w.units.size() ? w.units[c].params.out : 0;
            if (count[c] > held || (c < w.units.size() && count[c] + 128 <= held)) {
                throw std::runtime_error(format("SOLOS: '%s': the row map gives class %zu %lld rows, its matrix stores %lld",
                    base.c_str(), c, (long long) count[c], (long long) held));
            }
        }
        put(u0.payload[2], rank.data());
        return;
    }
    const bool rows_form = w.composite == GGML_SOLOS_TRELLIS_ROWS;
    const std::string iname = base + (rows_form ? ".solos.pos" : ".solos.index");
    std::vector<int64_t> idx;
    if (const ggml_tensor * meta = ml.get_tensor_meta(iname.c_str())) {
        const std::vector<uint8_t> bytes = solos_read_all(ml, iname);
        const size_t width = meta->type == GGML_TYPE_I16 ? 2 : 4;
        idx.resize(bytes.size() / width);
        for (size_t i = 0; i < idx.size(); ++i) {
            idx[i] = width == 2 ? (int64_t) ((const uint16_t *) bytes.data())[i] : (int64_t) ((const uint32_t *) bytes.data())[i];
        }
    }
    int64_t stored = 0;
    for (size_t g = 0; g < w.units.size(); ++g) {
        // by columns, the row shards of one matrix (-sm row) read the same columns: counted once
        const bool next_matrix = g == 0 || w.units[g].pname != w.units[g - 1].pname;
        stored += w.cols ? (next_matrix ? w.units[g].params.in : 0) : w.units[g].params.out;
    }
    auto fail = [&](const char * why) {
        throw std::runtime_error(format("SOLOS: '%s' (%s): %s", base.c_str(), ggml_solos_mode_name(w.composite), why));
    };
    if (rows_form) {
        if (idx.empty()) {
            for (int64_t i = 0; i < w.out_full; ++i) {
                idx.push_back(i);
            }
        }
        if ((int64_t) idx.size() != w.out_full) {
            fail("the stored positions are not one a row");
        }
        std::vector<bool> seen((size_t) stored, false);
        for (const int64_t v : idx) {
            if (v < 0 || v >= stored || seen[(size_t) v]) {
                fail("the stored positions are not distinct stored rows");
            }
            seen[(size_t) v] = true;
        }
        std::vector<int32_t> out(idx.begin(), idx.end());
        if (w.out_gather) {
            put(w.out_gather, out.data());
        }
        for (size_t g = 0; g < w.row_local.size(); ++g) {
            const int64_t r0 = w.units[g].row0, r1 = r0 + w.units[g].params.out;
            std::vector<int32_t> local((size_t) w.out_full);
            for (int64_t t = 0; t < w.out_full; ++t) {
                local[(size_t) t] = idx[(size_t) t] >= r0 && idx[(size_t) t] < r1 ? (int32_t) (idx[(size_t) t] - r0) : -1;
            }
            put(w.row_local[g], local.data());
        }
        return;
    }
    // exl3_parts: idx[j] = the row (or the column) of W that stored unit j is
    const int64_t full = w.cols ? w.in_full : w.out_full;
    if ((int64_t) idx.size() != stored) {
        fail("the kept index does not name every stored unit");
    }
    std::vector<int32_t> inverse((size_t) full, (int32_t) stored);   // a unit not stored: the appended zero row
    for (int64_t j = 0; j < stored; ++j) {
        if (idx[(size_t) j] < 0 || idx[(size_t) j] >= full || inverse[(size_t) idx[(size_t) j]] != stored) {
            fail("the kept index names a unit twice or out of range");
        }
        inverse[(size_t) idx[(size_t) j]] = (int32_t) j;
    }
    if (!w.cols) {
        put(w.out_gather, inverse.data());
        return;
    }
    int64_t c0 = 0;
    for (size_t g = 0; g < w.units.size(); ++g) {
        const llama_solos_unit & u = w.units[g];
        if (g > 0 && u.pname != w.units[g - 1].pname) {
            c0 += w.units[g - 1].params.in;   // the next matrix (a matrix's row shards share its columns)
        }
        std::vector<int32_t> cols(idx.begin() + c0, idx.begin() + c0 + u.params.in);
        put(u.in_gather, cols.data());
    }
}

// ---- llama_prefetch_rows on a lazy table ---------------------------------------------------------------------------

static std::mutex g_solos_prefetch_mutex;
static std::unordered_map<const ggml_tensor *, const llama_solos_weight *> g_solos_prefetch;   // handle -> its table

static void solos_register_prefetch(llama_solos & solos, const llama_model_loader & ml) {
    if (ml.no_alloc || !ml.lazy.any()) {
        return;
    }
    std::vector<const ggml_tensor *> handles;
    {
        std::lock_guard<std::mutex> lock(g_solos_prefetch_mutex);
        for (const auto & [t, w] : solos.by_tensor) {
            if (w->kind != llama_solos_weight::EXPERTS && ml.lazy.has(t)) {
                g_solos_prefetch[t] = w;
                handles.push_back(t);
            }
        }
    }
    if (!handles.empty()) {
        solos.prefetch_reg = std::shared_ptr<void>(nullptr, [handles](void *) {
            std::lock_guard<std::mutex> lock(g_solos_prefetch_mutex);
            for (const ggml_tensor * t : handles) {
                g_solos_prefetch.erase(t);
            }
        });
    }
}

static bool solos_on_host(const ggml_tensor * t) {
    return t != nullptr && t->data != nullptr && t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer);
}

bool llama_solos_prefetch_rows(const ggml_tensor * t, const int32_t * rows, size_t n_rows) {
    const llama_solos_weight * w = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_solos_prefetch_mutex);
        const auto it = g_solos_prefetch.find(t);
        if (it == g_solos_prefetch.end()) {
            return false;
        }
        w = it->second;
    }
    if (w->composite != GGML_SOLOS_TRELLIS_TABLE) {
        // another form: mainline's prefetch reads a one-tile row-major handle (a mainline type, integer rows); a
        // handle of any other shape is not prefetched
        const llama_solos_unit & u = w->units.front();
        return !(w->units.size() == 1 && ggml_is_matrix(t) && t->ne[1] == u.params.out);
    }
    // an n-gram table (exl3_table): a row is read where ggml_solos_table_decode_row reads it: its class from the row
    // map, its place in the class from the rank index, then the 8 tile columns of its 128-row block across the input
    // and its scales (the chunk's input scales, the row's output scale)
    const llama_solos_unit & u0 = w->units.front();
    if (!solos_on_host(u0.payload[1]) || !solos_on_host(u0.payload[2])) {
        return true;
    }
    const auto * map  = (const uint8_t *)  u0.payload[1]->data;
    const auto * rank = (const uint32_t *) u0.payload[2]->data;
    const int64_t table_rows = u0.params.p2;
    llama_memory_ranges mr;
    for (size_t i = 0; i < n_rows; ++i) {
        const int64_t r = rows[i];
        if (r < 0 || r >= table_rows || map[r] >= w->units.size()) {
            continue;
        }
        const int cls = map[r];
        const llama_solos_unit & u = w->units[cls];
        const ggml_solos_params & p = u.params;
        if (!solos_on_host(u.payload[0]) || !solos_on_host(u.scales)) {
            continue;
        }
        const int64_t w0 = (r / GGML_SOLOS_RANK_WINDOW) * GGML_SOLOS_RANK_WINDOW;
        int64_t local = rank[8 * (r / GGML_SOLOS_RANK_WINDOW) + cls];
        for (int64_t j = w0; j < r; ++j) {
            local += map[j] == cls;
        }
        if (local >= p.out) {
            continue;
        }
        const int64_t words    = 8 * (int64_t) p.p0;
        const int64_t tn_count = p.out / 16;
        const int64_t tn0      = (local / 128) * 8;
        const int64_t n_tn     = std::min<int64_t>(8, tn_count - tn0);
        const auto * trellis = (const uint16_t *) u.payload[0]->data;
        for (int64_t tk = 0; tk < p.in / 16; ++tk) {
            mr.push_back({ trellis + (tk * tn_count + tn0) * words, (size_t) (n_tn * words) * sizeof(uint16_t) });
        }
        const int64_t chunk    = (int64_t) ((uint32_t) p.p1 >> 8) * 128;
        const int64_t n_chunks = (p.out + chunk - 1) / chunk;
        const auto * scales = (const ggml_fp16_t *) u.scales->data;
        mr.push_back({ scales + (local / chunk) * p.in, (size_t) p.in * sizeof(ggml_fp16_t) });
        mr.push_back({ scales + n_chunks * p.in + local, sizeof(ggml_fp16_t) });
    }
    if (!mr.empty()) {
        llama_prefetch(std::move(mr));
    }
    return true;
}

void llama_solos_finish(
        llama_solos & solos,
        llama_model_loader & ml,
        const std::vector<std::pair<std::string, ggml_tensor *>> & tensors_by_name,
        std::vector<std::unique_ptr<llama_mlock>> * lmlocks) {
    if (!solos.active) {
        return;
    }
    auto & load = *solos.load;

    // --mmap: a tensor read as stored into a host buffer points into the mapping instead (as llama's own host weights
    // do); LLAMA_SOLOS_MMAP=0 reads them into owned memory as before
    // (a table read lazily, --lazy-mode: mapped whatever the load mode says)
    const char * mmap_env = std::getenv("LLAMA_SOLOS_MMAP");
    const bool map_reads = ml.use_mmap && !ml.no_alloc && (mmap_env == nullptr || std::atoi(mmap_env) != 0);
    std::map<uint32_t, std::vector<std::pair<ggml_tensor *, size_t>>> mapped_by_file;   // file -> (tensor, offset)
    if (!ml.no_alloc && (map_reads || ml.lazy.any())) {
        ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
        for (const auto & job : load.reads) {
            if (!map_reads && !ml.lazy.has(job.dst)) {
                continue;
            }
            const auto it = load.place.buft.find(job.dst);
            const auto * weight = ml.get_weight(job.name.c_str());
            if ((it != load.place.buft.end() && it->second != cpu_buft) || weight == nullptr ||
                    weight->idx >= ml.mappings.size() || !ml.mappings[weight->idx] ||
                    ggml_nbytes(weight->tensor) != ggml_nbytes(job.dst)) {
                continue;
            }
            load.place.mapped.insert(job.dst);
            mapped_by_file[weight->idx].emplace_back(job.dst, weight->offs);
        }
    }

    // one buffer per buffer type: every tensor loaded here sits beside its weight's handle (llama-solos-device.h)
    llama_solos_alloc(solos, load.ctx, load.place, ml.no_alloc);

    size_t mapped_bytes = 0;
    for (const auto & [idx, tensors] : mapped_by_file) {
        const auto & mapping = ml.mappings[idx];
        ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(mapping->addr(), mapping->size());
        if (buf == nullptr) {
            throw std::runtime_error("SOLOS: unable to make a buffer of the file's mapping");
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        solos.bufs.emplace_back(buf);
        auto & used = ml.mmaps_used.at(idx);
        for (const auto & [t, offs] : tensors) {
            if (ggml_backend_tensor_alloc(buf, t, (uint8_t *) mapping->addr() + offs) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error(format("SOLOS: failed to map '%s'", ggml_get_name(t)));
            }
            // llama's loader unmaps what no tensor of its own uses once it is done: these ranges are kept
            used.first  = std::min(used.first,  offs);
            used.second = std::max(used.second, offs + ggml_nbytes(t));
            if (lmlocks != nullptr && idx < lmlocks->size() && !ml.lazy.has(t)) {
                (*lmlocks)[idx]->grow_to(offs + ggml_nbytes(t));   // --mlock: locked with the model's own pages
            }
            mapped_bytes += ggml_nbytes(t);
        }
    }
    if (mapped_bytes > 0) {
        solos.memory[ggml_backend_cpu_buffer_type()] += mapped_bytes;
        LLAMA_LOG_INFO("%s: %.2f MiB of SOLOS tensors mapped from the file (%zu tensors)\n", __func__,
            mapped_bytes / 1024.0 / 1024.0, load.place.mapped.size());
    }

    if (!ml.no_alloc) {
        size_t n_invalid = 0;
        for (const auto & job : load.reads) {
            if (load.place.mapped.count(job.dst)) {
                if (ml.check_tensors && !ggml_validate_row_data(job.dst->type, job.dst->data, ggml_nbytes(job.dst))) {
                    LLAMA_LOG_ERROR("%s: SOLOS tensor '%s' has invalid data\n", __func__, job.name.c_str());
                    n_invalid++;
                }
                continue;   // in the mapping already
            }
            llama_solos_staging stage(job.dst);   // the tensor itself on the host, else staged and sent to its device
            solos_read(ml, job.name, stage.data(), ggml_nbytes(job.dst));
            // --check-tensors: the tensors read here are validated as llama's loader validates its own (NaN / inf in
            // a float scale, a bad block scale in a mainline payload; a SOLOS code type has no invalid pattern)
            if (ml.check_tensors && !ggml_validate_row_data(job.dst->type, stage.data(), ggml_nbytes(job.dst))) {
                LLAMA_LOG_ERROR("%s: SOLOS tensor '%s' has invalid data\n", __func__, job.name.c_str());
                n_invalid++;
            }
            stage.commit();
        }
        if (n_invalid > 0) {
            throw std::runtime_error(format("SOLOS: %zu tensor(s) with invalid data (--check-tensors)", n_invalid));
        }
        if (load.nl4_tensor != nullptr) {
            memcpy(load.nl4_tensor->data, load.nl4_codebook.data(), 16);
        }
        for (const auto & job : load.tcq) {
            solos_read(ml, format("solos.shared.%d", job.res_id), job.dst->data, 16 * sizeof(float));
        }
        llama_solos_fill_copies(load.place);   // the codebooks of the weights on a device
        for (const llama_solos_unit * shard : load.shards) {
            llama_solos_fill_shard(ml, *shard);   // -sm row: each shard's rows cut from its stored tile
        }
        for (const llama_solos_unit * u : load.tp) {
            llama_solos_tp_fill(ml, *u);          // -sm tensor: each card's tile cut from the stored one
        }
        std::map<int, std::pair<std::vector<uint8_t>, std::vector<uint8_t>>> dicts;
        for (const auto & job : load.ternary) {
            solos_transcode_ternary(ml, job, dicts);
        }
        solos_reference_decode(solos, ml, load);   // [solos-ref]
        for (const auto & [name, w] : solos.weights) {
            solos_fill_composite(ml, w);
        }
        for (const auto & [name, d] : solos.dups) {
            solos_fill_composite(ml, d);
        }
    }

    // the handles: the tensors llama's loader created for the SOLOS weights (a tied output head is a second tensor:
    // on another buffer type it has its own units, solos.dups; on the same one the loader hands back the first)
    auto resolve_handle = [&](const std::string & name, llama_solos_weight & w, bool dup) {
        const auto dup_buft = solos.dup_buft.find(name);
        const bool has_dup  = solos.dups.count(name) > 0;
        ggml_tensor * first = nullptr;
        for (const auto & [tensor_name, tensor] : tensors_by_name) {
            if (tensor_name != w.handle) {
                continue;
            }
            const bool is_dup = has_dup && tensor->buffer != nullptr &&
                ggml_backend_buffer_get_type(tensor->buffer) == dup_buft->second;
            if (is_dup != dup) {
                continue;
            }
            first = first ? first : tensor;
            solos.by_tensor[tensor] = &w;
            solos.owned.insert(tensor);
        }
        if (first == nullptr) {
            throw std::runtime_error(format(
                "SOLOS: the architecture did not create '%s' (the handle of '%s'%s)", w.handle.c_str(), name.c_str(),
                dup ? ", its second tensor" : ""));
        }
        if (w.kind == llama_solos_weight::EXPERTS) {
            w.map = first;
        } else if (w.units.front().payload[0] == nullptr) {
            w.units.front().payload[0] = first;
        }
    };
    for (auto & [name, w] : solos.weights) {
        resolve_handle(name, w, false);
    }
    for (auto & [name, d] : solos.dups) {
        resolve_handle(name, d, true);
    }
    solos_register_prefetch(solos, ml);   // --lazy-mode: a lazy table answers llama_prefetch_rows
    for (auto & [w, m] : load.tp_maps) {
        w->map = m;   // -sm tensor: the cut experts read their map on the cards
    }
    auto check_units = [&](const llama_solos_weight & w) {
        for (const auto & u : w.units) {
            if (u.tp_axis >= 0) {
                continue;   // -sm tensor byte blocks: each card's tile was sized by its own table (llama-solos-tp.cpp)
            }
            for (int i = 0; i < u.params.n_payload; ++i) {
                if (u.payload[i] == nullptr) {
                    throw std::runtime_error(format("SOLOS: tile '%s' is missing a payload tensor", u.base.c_str()));
                }
            }
            // the tile table against the tensors: a kernel reads by the table, so a short tensor is refused here
            int64_t want[GGML_SOLOS_MAX_PAYLOAD];
            int64_t want_scales = 0;
            if (!ggml_solos_tile_bytes(&u.params, u.payload[0]->type, want, &want_scales)) {
                continue;
            }
            for (int i = 0; i < u.params.n_payload; ++i) {
                if ((int64_t) ggml_nbytes(u.payload[i]) != u.params.n_tiles * want[i]) {
                    throw std::runtime_error(format(
                        "SOLOS: tile '%s' (%s, %d x %d, %d tile(s)): payload %d holds %lld bytes, its table needs %lld",
                        u.base.c_str(), ggml_solos_mode_name(u.params.mode), u.params.out, u.params.in, u.params.n_tiles,
                        i, (long long) ggml_nbytes(u.payload[i]), (long long) (u.params.n_tiles * want[i])));
                }
            }
            const int64_t have_scales = u.scales ? (int64_t) ggml_nbytes(u.scales) : 0;
            if (have_scales != u.params.n_tiles * want_scales) {
                throw std::runtime_error(format(
                    "SOLOS: tile '%s' (%s, %d x %d, %d tile(s)): the scales hold %lld bytes, its table needs %lld",
                    u.base.c_str(), ggml_solos_mode_name(u.params.mode), u.params.out, u.params.in, u.params.n_tiles,
                    (long long) have_scales, (long long) (u.params.n_tiles * want_scales)));
            }
        }
    };
    for (const auto & [name, w] : solos.weights) {
        check_units(w);
    }
    for (const auto & [name, d] : solos.dups) {
        check_units(d);
    }
    for (ggml_tensor * t = ggml_get_first_tensor(load.ctx); t != nullptr; t = ggml_get_next_tensor(load.ctx, t)) {
        if (!solos.aux.count(t)) {
            solos.owned.insert(t);   // the index tensors of modes 11 to 13 are read by ggml_get_rows
        }
    }

    // the re-tiled weights: a SOLOS weight through its handle, a mainline-typed tile through its own tensor
    for (const auto & [name, bits] : solos.gdn_by_name) {
        const auto sw = solos.weights.find(name);
        const std::string & wanted = sw == solos.weights.end() ? name : sw->second.handle;
        bool found = false;
        for (const auto & [tensor_name, tensor] : tensors_by_name) {
            if (tensor_name == wanted) {
                solos.gdn_by_tensor[tensor] = bits;
                found = true;
            }
        }
        if (!found) {
            throw std::runtime_error(format("SOLOS: the architecture did not create '%s' (a re-tiled weight)", wanted.c_str()));
        }
    }

    size_t tiles = 0;
    LLAMA_LOG_INFO("%s: SOLOS model (format %u): file %.4f bits per weight, tile payload %.4f\n",
        __func__, solos.format_version, solos.bpw_file, solos.bpw_payload);
    for (const auto & [codec, row] : solos.census) {
        tiles += row.tiles;
        LLAMA_LOG_INFO("%s:   %-22s %6zu tiles %14zu parameters %12.2f MiB %7.3f bpw\n", __func__, codec.c_str(),
            row.tiles, row.parameters, row.bytes / 1024.0 / 1024.0, row.parameters ? row.bytes * 8.0 / row.parameters : 0.0);
    }
    LLAMA_LOG_INFO("%s:   %zu tiles, %zu SOLOS weights through SOLOS operations, %.2f MiB loaded beside llama's own buffers\n",
        __func__, tiles, solos.weights.size(), solos.resident_bytes / 1024.0 / 1024.0);

    solos.load.reset();
}

// ---- graph ---------------------------------------------------------------------------------------------------------------

// A Factored Trellis unit (GGML_SOLOS_FTRELLIS): y = A (B x) as two TRELLIS nodes, B (rank x in) then A (out x rank),
// each on its own stored trellis and scales; the rank-wide vector between them is an F32 tensor of the graph. W = A B
// is never formed. With `ids` (a codec group of experts) both nodes are MUL_MAT_ID over the same routing: B's result is
// [rank, n_expert_used, n_tokens], zero where another group's expert is routed, and A reads it per routed expert.
static ggml_tensor * solos_ftrellis_mm(ggml_context * ctx, const llama_solos_unit & u, ggml_tensor * cur,
        ggml_tensor * ids, ggml_tensor * map) {
    ggml_solos_params b, a;
    if (!ggml_solos_ftrellis_factor_params(&u.params, 0, &b) || !ggml_solos_ftrellis_factor_params(&u.params, 1, &a)) {
        throw std::runtime_error(format("SOLOS: tile '%s' has no Factored Trellis factors", u.base.c_str()));
    }
    ggml_tensor * pb[GGML_SOLOS_MAX_PAYLOAD] = { u.payload[0], nullptr, nullptr, nullptr };
    ggml_tensor * pa[GGML_SOLOS_MAX_PAYLOAD] = { u.payload[1], nullptr, nullptr, nullptr };
    if (ids == nullptr) {
        ggml_tensor * mid = ggml_solos_mul_mat(ctx, &b, pb, u.scales, nullptr, cur);
        return ggml_solos_mul_mat(ctx, &a, pa, u.payload[2], nullptr, mid);
    }
    ggml_tensor * mid = ggml_solos_mul_mat_id(ctx, &b, pb, u.scales, nullptr, cur, ids, map);
    return ggml_solos_mul_mat_id(ctx, &a, pa, u.payload[2], nullptr, mid, ids, map);
}

static ggml_tensor * solos_unit_mm(ggml_context * ctx, const llama_solos_unit & u, ggml_tensor * cur) {
    if (u.params.mode == GGML_SOLOS_FTRELLIS) {
        return solos_ftrellis_mm(ctx, u, cur, nullptr, nullptr);
    }
    return ggml_solos_mul_mat(ctx, &u.params, const_cast<ggml_tensor **>(u.payload), u.scales, u.extra, cur);
}

// value heads: [head_dim, a, b, rest] -> [head_dim, b, a, rest] on the last v_dim entries of the first axis
static ggml_tensor * solos_gdn_swap(ggml_context * ctx, ggml_tensor * cur, int64_t head_dim, int64_t a, int64_t b) {
    const int64_t v_dim = head_dim * a * b;
    const int64_t n0    = cur->ne[0];
    const int64_t rest  = ggml_nelements(cur) / n0;
    GGML_ASSERT(n0 >= v_dim);
    // a contiguous tensor is reshaped as it is: a copy here is a kernel launch per flagged weight per token for nothing
    ggml_tensor * flat = ggml_reshape_2d(ctx, ggml_is_contiguous(cur) ? cur : ggml_cont(ctx, cur), n0, rest);
    ggml_tensor * tail = n0 == v_dim ? flat :
        ggml_cont(ctx, ggml_view_2d(ctx, flat, v_dim, rest, flat->nb[1], (size_t) (n0 - v_dim) * flat->nb[0]));
    tail = ggml_reshape_4d(ctx, tail, head_dim, a, b, rest);
    tail = ggml_cont(ctx, ggml_permute(ctx, tail, 0, 2, 1, 3));
    tail = ggml_reshape_2d(ctx, tail, v_dim, rest);
    if (n0 != v_dim) {
        ggml_tensor * head = ggml_cont(ctx, ggml_view_2d(ctx, flat, n0 - v_dim, rest, flat->nb[1], 0));
        tail = ggml_concat(ctx, head, tail, 0);
    }
    return ggml_reshape(ctx, tail, cur);
}

ggml_tensor * llama_solos::gdn_in(ggml_context * ctx, ggml_tensor * cur, int bits) const {
    // tiled (v_per_k outer, k inner) -> the checkpoint's grouped order (k outer, v_per_k inner)
    return (bits & LLAMA_SOLOS_GDN_COLS) ? solos_gdn_swap(ctx, cur, gdn_head_dim, gdn_k, gdn_v_per_k) : cur;
}

ggml_tensor * llama_solos::gdn_out(ggml_context * ctx, ggml_tensor * res, int bits) const {
    // grouped -> tiled
    return (bits & LLAMA_SOLOS_GDN_ROWS) ? solos_gdn_swap(ctx, res, gdn_head_dim, gdn_v_per_k, gdn_k) : res;
}

// rows `index` (I32 [n]) of a [S, N] result along its first axis: [n, N]. One column (a decoded token) is a view;
// more are gathered through the transpose (ggml_get_rows takes rows of the second axis).
static ggml_tensor * solos_gather_first(ggml_context * ctx, ggml_tensor * a, ggml_tensor * index, bool split = false) {
    const int64_t n_cols = a->ne[1];
    if (n_cols == 1 && !split) {   // split (-sm tensor): always the transposed form, whose state the meta backend follows
        return ggml_reshape_2d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, a, 1, a->ne[0]), index), index->ne[0], 1);
    }
    ggml_tensor * rows = ggml_get_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, a)), index);   // [N, n]
    return ggml_cont(ctx, ggml_transpose(ctx, rows));
}

// y = W x for a tile of file mode 11 or 12 (ggml-solos.h): TRELLIS products, then a gather of the stacked rows
// (exl3_rows: the stored order back to the weight's; exl3_parts by rows: the dropped rows read a zero row), or
// (exl3_parts by columns) each part on its own columns of the input, the parts summed
static ggml_tensor * solos_composite_mm(ggml_context * ctx, const llama_solos_weight & w, ggml_tensor * cur) {
    const int64_t n_cols = ggml_nelements(cur) / cur->ne[0];
    ggml_tensor * x = ggml_reshape_2d(ctx, cur, cur->ne[0], n_cols);
    ggml_tensor * res = nullptr;
    if (w.cols) {
        ggml_tensor * xt = n_cols == 1 ? nullptr : ggml_cont(ctx, ggml_transpose(ctx, x));   // [N, in]
        // -sm row: a matrix is several row shards in a row (same stored tensor): one gathered input, their rows joined
        for (size_t i = 0; i < w.units.size();) {
            const llama_solos_unit & u = w.units[i];
            ggml_tensor * xg = n_cols == 1 ?
                ggml_reshape_2d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, x, 1, x->ne[0]), u.in_gather), u.params.in, 1) :
                ggml_cont(ctx, ggml_transpose(ctx, ggml_get_rows(ctx, xt, u.in_gather)));
            ggml_tensor * part = nullptr;
            for (; i < w.units.size() && w.units[i].pname == u.pname; ++i) {
                ggml_tensor * shard = solos_unit_mm(ctx, w.units[i], xg);
                part = part ? ggml_concat(ctx, part, shard, 0) : shard;
            }
            res = res ? ggml_add(ctx, res, part) : part;
        }
    } else {
        for (const auto & u : w.units) {
            ggml_tensor * part = solos_unit_mm(ctx, u, x);
            res = res ? ggml_concat(ctx, res, part, 0) : part;
        }
        if (w.out_gather != nullptr) {
            if (w.pad_zero) {
                res = ggml_pad(ctx, res, 1, 0, 0, 0);
            }
            res = solos_gather_first(ctx, res, w.out_gather, w.tp_rows_out);
        }
    }
    return ggml_reshape_4d(ctx, res, w.out_full, cur->ne[1], cur->ne[2], cur->ne[3]);
}

ggml_tensor * llama_solos::build_mm(ggml_context * ctx, const llama_solos_weight & w, ggml_tensor * cur) const {
    if (w.kind == llama_solos_weight::EXPERTS) {
        throw std::runtime_error(format("SOLOS: '%s' holds experts but the graph uses it as one matrix", w.name.c_str()));
    }
    if (!ggml_is_contiguous(cur)) {
        cur = ggml_cont(ctx, cur);
    }
    if (w.composite == GGML_SOLOS_TRELLIS_TABLE) {
        throw std::runtime_error(format("SOLOS: '%s' is an n-gram table: lookups only", w.name.c_str()));
    }
    if (w.composite != 0) {
        return solos_composite_mm(ctx, w, cur);
    }
    ggml_tensor * res = nullptr;
    for (const auto & u : w.units) {
        ggml_tensor * part = solos_unit_mm(ctx, u, cur);
        res = res ? ggml_concat(ctx, res, part, 0) : part;     // fused members, in row order
    }
    return res;
}

// A codec group of exl3_parts experts (the block codec's form): its parts as SOLOS_MUL_MAT_ID TRELLIS nodes over the
// routing, then each routed pair's own gather, picked by its expert id from the group's table: by rows, the stacked
// parts' rows (a dropped neuron reads the zero row); by columns, each part on its own entries of the pair's input,
// the parts summed. The result is zero where an expert of another group is routed.
static ggml_tensor * solos_parts_mm_id(ggml_context * ctx, const llama_solos_weight & w, const llama_solos_unit & first,
        ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * map) {
    const int64_t n_used = ids->ne[0], n_tokens = ids->ne[1], pairs = n_used * n_tokens;
    ggml_tensor * flat_ids = ggml_reshape_1d(ctx, ggml_is_contiguous(ids) ? ids : ggml_cont(ctx, ids), pairs);
    auto mm = [&](const llama_solos_unit & u, ggml_tensor * x) {
        return ggml_solos_mul_mat_id(ctx, &u.params, const_cast<ggml_tensor **>(u.payload), u.scales, u.extra, x, ids, map);
    };
    ggml_tensor * res = nullptr;
    if (first.sub_cols) {
        // the pair's input: [in, n_used or 1, n_tokens] -> one column per pair
        ggml_tensor * x = cur->ne[1] == n_used ? cur : ggml_repeat_4d(ctx, cur, cur->ne[0], n_used, n_tokens, 1);
        x = ggml_reshape_3d(ctx, ggml_is_contiguous(x) ? x : ggml_cont(ctx, x), 1, cur->ne[0], pairs);
        for (const auto & u : w.units) {
            if (u.base != first.base || u.sub < 0 || u.part != first.part) {
                continue;
            }
            ggml_tensor * idx = ggml_get_rows(ctx, u.gather, flat_ids);                         // [n_p, pairs]
            ggml_tensor * xp  = ggml_reshape_3d(ctx, ggml_get_rows(ctx, x, idx), u.params.in, n_used, n_tokens);
            ggml_tensor * part = mm(u, xp);
            res = res ? ggml_add(ctx, res, part) : part;
        }
        return res;
    }
    for (const auto & u : w.units) {
        if (u.base != first.base || u.sub < 0 || u.part != first.part) {
            continue;
        }
        ggml_tensor * part = mm(u, cur);                                                       // [n_p, n_used, n_tokens]
        res = res ? ggml_concat(ctx, res, part, 0) : part;
    }
    res = ggml_pad(ctx, res, 1, 0, 0, 0);                                                      // the zero row
    ggml_tensor * idx = ggml_get_rows(ctx, first.gather, flat_ids);                            // [n_full, pairs]
    ggml_tensor * y = ggml_get_rows(ctx, ggml_reshape_3d(ctx, res, 1, first.kept + 1, pairs), idx);
    return ggml_reshape_3d(ctx, y, first.n_full, n_used, n_tokens);
}

ggml_tensor * llama_solos::build_mm_id(ggml_context * ctx, const llama_solos_weight & w, ggml_tensor * cur, ggml_tensor * ids,
        ggml_backend_sched_t sched, ggml_cgraph * gf) const {
    if (w.kind != llama_solos_weight::EXPERTS) {
        throw std::runtime_error(format("SOLOS: '%s' is one matrix but the graph uses it as experts", w.name.c_str()));
    }
    // the LRU MoE cache reads its banks for small ubatches only (as mainline's cache)
    const bool banks = lru != nullptr && sched != nullptr && gf != nullptr && cur->ne[2] <= 32;
    if (banks && !ggml_is_contiguous(ids)) {
        // the copy callback reads the selected experts as one contiguous block (as mainline's lookup does); computed
        // here, before the bank node, so in the split before the one the bank's map starts
        ids = ggml_cont(ctx, ids);
    }
    ggml_tensor * res = nullptr;
    for (int k = 0; k < w.n_parts; ++k) {
        ggml_tensor * map = k == 0 ? w.map : w.part_maps[k - 1];
        ggml_tensor * sum = nullptr;
        ggml_tensor * dev = nullptr;
        for (const auto & u : w.units) {
            if (u.part != k) {
                continue;
            }
            const llama_solos_lru_bank * b = banks ? llama_solos_lru_bank_of(lru, &u) : nullptr;
            if (b != nullptr) {
                // the banks belong to the context that made them (the cache hangs off the model): another context's
                // scheduler has not this backend, its graph reads the stored group
                bool ours = false;
                for (int i = 0; i < ggml_backend_sched_get_n_backends(sched) && !ours; ++i) {
                    ours = ggml_backend_sched_get_backend(sched, i) == b->backend;
                }
                b = ours ? b : nullptr;
            }
            if (b != nullptr) {
                // the banked experts on the device (the device map, rewritten by the copy callback for each ubatch),
                // the others from the stored group on the host (the host map): each node reads the others as zero
                ggml_tensor * on_dev = ggml_solos_mul_mat_id(ctx, b->params, const_cast<ggml_tensor **>(b->payload), b->scales,
                    b->extra, cur, ids, b->dev_map);
                ggml_backend_sched_set_tensor_backend(sched, on_dev, b->backend);
                dev = dev ? ggml_add(ctx, dev, on_dev) : on_dev;
                ggml_tensor * on_host = ggml_solos_mul_mat_id(ctx, &u.params, const_cast<ggml_tensor **>(u.payload), u.scales,
                    u.extra, cur, ids, b->host_map);
                sum = sum ? ggml_add(ctx, sum, on_host) : on_host;
                continue;
            }
            if (u.sub >= 0) {
                if (u.sub == 0) {   // the whole exl3_parts group, once, from its first part
                    ggml_tensor * part = solos_parts_mm_id(ctx, w, u, cur, ids, map);
                    sum = sum ? ggml_add(ctx, sum, part) : part;
                }
                continue;
            }
            ggml_tensor * part = u.params.mode == GGML_SOLOS_FTRELLIS ? solos_ftrellis_mm(ctx, u, cur, ids, map) :
                ggml_solos_mul_mat_id(ctx, &u.params, const_cast<ggml_tensor **>(u.payload), u.scales, u.extra, cur, ids, map);
            sum = sum ? ggml_add(ctx, sum, part) : part;       // each group is zero where another group's expert is routed
        }
        if (dev != nullptr) {
            // the bank nodes come first in the graph: their split (whose callback writes both maps) runs before the
            // host nodes read the host map
            ggml_build_forward_expand(gf, dev);
            sum = sum ? ggml_add(ctx, dev, sum) : dev;
        }
        res = res ? ggml_concat(ctx, res, sum, 0) : sum;       // a fused weight's parts, in row order
    }
    return res;
}

ggml_tensor * llama_solos::build_rows(ggml_context * ctx, const llama_solos_weight & w, ggml_tensor * ids) const {
    auto lookup = [&](const llama_solos_unit & u, ggml_tensor * rows) {
        return ggml_solos_get_rows(ctx, &u.params, const_cast<ggml_tensor **>(u.payload), u.scales, u.extra, rows);
    };
    if (w.composite == GGML_SOLOS_TRELLIS_TABLE) {
        // every class reads the ids; a row of another class decodes to zeros there (ggml-solos.h)
        ggml_tensor * res = nullptr;
        for (const auto & u : w.units) {
            ggml_tensor * part = lookup(u, ids);
            res = res ? ggml_add(ctx, res, part) : part;
        }
        return res;
    }
    if (w.composite == GGML_SOLOS_TRELLIS_ROWS) {
        if (w.row_local.empty()) {
            return lookup(w.units.front(), ids);
        }
        // each group decodes the ids that are its rows (row_local: -1 elsewhere, a zero row)
        ggml_tensor * res = nullptr;
        for (size_t g = 0; g < w.units.size(); ++g) {
            ggml_tensor * local = ggml_get_rows(ctx, ggml_reshape_2d(ctx, w.row_local[g], 1, w.out_full), ids);
            ggml_tensor * part  = lookup(w.units[g], ggml_reshape_1d(ctx, local, ids->ne[0]));
            res = res ? ggml_add(ctx, res, part) : part;
        }
        return res;
    }
    if (w.kind == llama_solos_weight::SINGLE && w.units.front().params.mode == GGML_SOLOS_TRELLIS) {
        return lookup(w.units.front(), ids);     // a plain EXL3 table: a row from its 128-row block
    }
    if (w.kind != llama_solos_weight::SINGLE || !ggml_solos_mode_is_row(w.units.front().params.mode)) {
        throw std::runtime_error(format("SOLOS: '%s' cannot serve row lookups (its codec does not decode by row)", w.name.c_str()));
    }
    const auto & u = w.units.front();
    return ggml_solos_get_rows(ctx, &u.params, const_cast<ggml_tensor **>(u.payload), u.scales, u.extra, ids);
}

bool llama_solos_lora_target(const llama_solos & solos, const std::string & name, std::string & handle, int64_t ne[2]) {
    const auto it = solos.weights.find(name);
    if (it == solos.weights.end()) {
        return false;
    }
    const llama_solos_weight & w = it->second;
    handle = w.handle;
    ne[0] = w.units.front().params.in;
    ne[1] = 0;
    if (w.composite != 0) {
        ne[0] = w.in_full;    // a tile of EXL3 matrices: the weight's own shape
        ne[1] = w.out_full;
        return true;
    }
    if (w.kind == llama_solos_weight::EXPERTS) {
        // each part's rows once (its groups all have the part's output size); an exl3_parts group stands for its
        // whole weight (n_full: its rows, or its input columns)
        const auto & f = w.units.front();
        ne[0] = f.sub >= 0 && f.sub_cols ? f.n_full : f.params.in;
        for (int k = 0; k < w.n_parts; ++k) {
            for (const auto & u : w.units) {
                if (u.part == k) {
                    ne[1] += u.sub >= 0 && !u.sub_cols ? u.n_full : u.params.out;
                    break;
                }
            }
        }
    } else {
        for (const auto & u : w.units) {
            ne[1] += u.params.out;   // fused members, in row order
        }
    }
    return true;
}

void llama_solos_verify_graph(const llama_solos & solos, const ggml_cgraph * gf) {
    if (!solos.active) {
        return;
    }
    for (int i = 0; i < ggml_graph_n_nodes(const_cast<ggml_cgraph *>(gf)); ++i) {
        const ggml_tensor * node = ggml_graph_node(const_cast<ggml_cgraph *>(gf), i);
        if (ggml_solos_is_op(node->op)) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = node->src[s];
            if (src != nullptr && solos.owned.count(src)) {
                throw std::runtime_error(format(
                    "SOLOS: tensor '%s' is read by the operation %s ('%s'), not by a SOLOS operation: this architecture's "
                    "graph bypasses the SOLOS hook and would compute from packed bytes as if they were weights",
                    src->name, ggml_op_name(node->op), node->name));
            }
        }
    }
}
