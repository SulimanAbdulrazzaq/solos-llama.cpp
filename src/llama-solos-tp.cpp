// -sm tensor with SOLOS weights (LLAMA_SOLOS_TENSOR_SPLIT=1; OFF by default: SOLOS weights stay on the host and run on
// the CPU while mainline weights run tensor-parallel, as before).
//
// llama.cpp's tensor parallelism (ggml-backend-meta.cpp) gives every weight on the meta device a SPLIT STATE by its
// name (llama_meta_device_get_split_state): row-parallel weights (attn_q / k / v / qkv / gate, ffn_gate / up / gate_up
// and their experts) are split by output rows, so each card's product holds its own rows; column-parallel weights
// (attn_output, ffn_down and its experts) are split by input columns, so each card's product is a partial sum that the
// meta backend reduces. A SOLOS weight takes exactly that state, computed by mainline's own function for the weight's
// canonical name at its logical shape, so that its result fits the activations mainline's other weights and caches
// produce. Three routes, chosen when the loader asks for the weight's buffer type (llama_solos_select_buft):
//
//   DIRECT  the weight's packed tensors are themselves split by the meta backend: a row codec whose codes are a typed
//           [in, out (, tiles)] tensor with per-row scales (int_affine, nl4, a mainline type, a resident ternary tile).
//           Rows: the codes and the scales are cut by rows. Columns: the codes are cut at whole code blocks (checked
//           against every card's share), the per-row scales and zero points go whole to every card (each card's
//           partial sum is then exact: the products are linear in the codes).
//   CUT     every card gets its own tile of the weight, cut from the stored bytes as -sm row cuts a shard
//           (llama_solos_cut_rows: row codecs, EXL3 by whole 128-row blocks, the Factored Trellis by A's rows with B
//           whole, NanoQuant by U's rows), or for EXL3 by input columns at whole 128-column blocks (the input Hadamard's
//           span; suh cut, svh whole, the trellis tiles of the card's input tile rows). Each card's tile is stored as a
//           BYTE BLOCK of a tensor I8 [c, out (, tiles)] (rows) or [in, c (, tiles)] (columns) split by the meta backend
//           with mainline's shares: card j holds c x (its rows or columns) bytes, its tile at the start, zero after.
//           The handle stays on the host (mapped, never read), as for -sm row.
//   HOST    anything else: the weight stays on the host, as without the switch, with one log line saying why.
//
// Each card's SOLOS node gets its own output rows and input features in its parameters (ggml_solos_localize_params,
// called where the meta backend makes a card's copy of a node). The SOLOS cases of the meta backend's operation table
// treat a SOLOS product as a matmul on its packed weight's state.
//
// Not split (HOST): fused members, a fused expert weight's parts, the Qwen3.5 re-tiled weights, a tied head, any name
// outside the roles above, a state mainline gives with another axis (the DeepSeek V4 / GLM-5 Next special cases, the
// models mainline replicates whole), CUT on a state with several segments, an EXL3 / Factored Trellis share that is not
// a whole number of 128-row (or 128-column) blocks, a down projection whose gate / up stay on the host (its input
// would be replicated), and a unit the card's backend does not run.
//
// A HOST weight with a row-parallel role gives the meta graph a replicated activation where a split one is expected; by
// reading ggml-backend-meta.cpp that stops the meta backend (the KV cache write of a replicated K, FA with a replicated
// Q). That is today's behaviour too (the switch off); a run that hits it is a finding, with the weight named in the
// HOST log line.

#include "llama-solos.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-model-loader.h"
#include "llama-solos-device.h"

#include <algorithm>
#include <map>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <stdexcept>

enum { SOLOS_TP_HOST = 0, SOLOS_TP_DIRECT = 1, SOLOS_TP_CUT = 2, SOLOS_TP_REPLICATED = 3 };
enum { SOLOS_TP_NONE = -1, SOLOS_TP_COLS = 0, SOLOS_TP_ROWS = 1 };   // a role: the axis of mainline's split

struct llama_solos_tp {
    void *                     ud      = nullptr;   // llama_meta_device_get_split_state_userdata of the model
    const llama_model *        model   = nullptr;
    ggml_backend_buffer_type_t meta_buft = nullptr;
    std::unordered_map<std::string, ggml_tensor> logical;      // canonical name -> a tensor of its logical shape
    std::unordered_map<std::string, int>         route;        // canonical name -> SOLOS_TP_*
    std::unordered_map<std::string, ggml_backend_meta_split_state> main;   // canonical name -> mainline's state
    std::unordered_map<std::string, ggml_backend_meta_split_state> state;  // tensor name -> its state on the meta device
};

static const ggml_backend_meta_split_state SOLOS_TP_MIRRORED = { GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1 };

bool llama_solos_tensor_split_enabled() {
    const char * env = std::getenv("LLAMA_SOLOS_TENSOR_SPLIT");
    return env != nullptr && std::atoi(env) != 0;
}

static int solos_tp_role(const std::string & name) {
    static const std::regex rows("blk\\.\\d+\\.(attn_(q|k|v|qkv|gate)|ffn_(gate|up|gate_up)(_exps)?)\\.weight");
    static const std::regex cols("blk\\.\\d+\\.(attn_output|ffn_down(_exps)?)\\.weight");
    if (std::regex_match(name, rows)) {
        return SOLOS_TP_ROWS;
    }
    if (std::regex_match(name, cols)) {
        return SOLOS_TP_COLS;
    }
    return SOLOS_TP_NONE;
}

// "blk.N." of a block weight's name
static std::string solos_tp_prefix(const std::string & name) {
    const size_t dot = name.find('.', 4);
    return dot == std::string::npos ? std::string() : name.substr(0, dot + 1);
}

void llama_solos_tp_begin(llama_solos & solos, llama_model_loader & ml, void * split_state_ud) {
    solos.tp.reset();
    solos.tp_ml = nullptr;
    if (!solos.active || split_state_ud == nullptr || !llama_solos_tensor_split_enabled()) {
        return;
    }
    auto tp = std::make_shared<llama_solos_tp>();
    tp->ud    = split_state_ud;
    tp->model = ((const llama_meta_device_get_split_state_userdata *) split_state_ud)->model;
    // every SOLOS weight's logical tensor (its canonical name, [in, out (, experts)], the type of its stored primary
    // tensor): what mainline's split rules read when they look a SOLOS weight up as another weight's partner
    for (const auto & [name, w] : solos.weights) {
        const llama_solos_unit & u0 = w.units.front();
        int64_t out = 0, n_expert = 1;
        if (w.kind == llama_solos_weight::EXPERTS) {
            n_expert = 0;
            std::map<int, int64_t> part_out;
            for (const auto & u : w.units) {
                n_expert += u.part == 0 ? u.params.n_tiles : 0;
                part_out[u.part] = u.params.out;
            }
            for (const auto & [part, o] : part_out) {
                out += o;
            }
        } else if (w.composite != 0) {
            out = w.out_full;   // EXL3 matrices with an index: the weight's own shape, not the stored rows
        } else {
            for (const auto & u : w.units) {
                out += u.params.out;
            }
        }
        const ggml_tensor * stored = ml.get_tensor_meta(w.kind == llama_solos_weight::EXPERTS ?
            (u0.base + ".weight").c_str() : w.handle.c_str());
        ggml_tensor t = {};
        t.type  = stored != nullptr ? stored->type : GGML_TYPE_F32;
        t.ne[0] = w.composite != 0 ? w.in_full : u0.params.in;
        t.ne[1] = out;
        t.ne[2] = n_expert;
        t.ne[3] = 1;
        t.nb[0] = ggml_type_size(t.type);
        t.nb[1] = t.nb[0] * (size_t) (t.ne[0] / std::max<int64_t>(1, ggml_blck_size(t.type)));   // the shape is what is read
        t.nb[2] = t.nb[1] * t.ne[1];
        t.nb[3] = t.nb[2] * t.ne[2];
        ggml_set_name(&t, name.c_str());
        tp->logical.emplace(name, t);
    }
    solos.tp    = tp;
    solos.tp_ml = &ml;
    LLAMA_LOG_INFO("%s: LLAMA_SOLOS_TENSOR_SPLIT=1: SOLOS weights take mainline's tensor-parallel split where they can\n", __func__);
}

void llama_solos_tp_end(llama_solos & solos) {
    solos.tp_ml = nullptr;
}

const ggml_tensor * llama_solos_meta_partner(const llama_model & model, const std::string & name) {
    const ggml_tensor * t = model.get_tensor(name.c_str());
    if (t != nullptr || !model.solos.active || !model.solos.tp) {
        return t;
    }
    // a ring: mainline's rules may recurse (a PARTIAL bias asks for its weight's state) while a partner is in use
    static thread_local ggml_tensor ring[8];
    static thread_local int next = 0;
    ggml_tensor & slot = ring[next++ % 8];
    const auto it = model.solos.tp->logical.find(name);
    if (it != model.solos.tp->logical.end()) {
        slot = it->second;
        return &slot;
    }
    if (model.solos.tp_ml != nullptr) {
        // while the weights are being made: a mainline partner the loader has not created yet, as the file holds it
        const ggml_tensor * meta = model.solos.tp_ml->get_tensor_meta(name.c_str());
        if (meta != nullptr) {
            slot = *meta;
            slot.buffer = nullptr;
            slot.data   = nullptr;
            return &slot;
        }
    }
    return nullptr;
}

bool llama_solos_meta_state(const llama_model & model, const ggml_tensor * t, ggml_backend_meta_split_state & out) {
    if (!model.solos.tp) {
        return false;
    }
    const auto it = model.solos.tp->state.find(ggml_get_name(t));
    if (it == model.solos.tp->state.end()) {
        return false;
    }
    out = it->second;
    return true;
}

// ---- the route of a weight -------------------------------------------------------------------------------------------

static int64_t solos_tp_share(const ggml_backend_meta_split_state & s, size_t n_dev, size_t j) {
    int64_t ne = 0;
    for (uint32_t k = 0; k < s.n_segments; ++k) {
        ne += s.ne[k * n_dev + j] * s.nr[k];
    }
    return ne;
}

static size_t solos_tp_n_dev(const llama_solos_tp & tp) {
    return ((const llama_meta_device_get_split_state_userdata *) tp.ud)->n_devices;
}

// a row codec whose codes are a typed [in, out (, tiles)] tensor with per-row scales: the meta backend cuts it itself
static bool solos_tp_direct_unit(const llama_model_loader & ml, const llama_solos_unit & u, ggml_type & code_type) {
    const ggml_solos_params & p = u.params;
    switch (u.file_mode) {
        case GGML_SOLOS_AFFINE: case GGML_SOLOS_CODEBOOK: case GGML_SOLOS_NATIVE:
            break;
        case GGML_SOLOS_TERNARY:
            if (p.in % 4 != 0) {
                return false;   // resident as untyped bytes (llama_solos_load_tensors)
            }
            code_type = GGML_TYPE_SOLOS_U2;
            break;
        default:
            return false;
    }
    if (u.file_mode != GGML_SOLOS_TERNARY) {
        const ggml_tensor * t = ml.get_tensor_meta((u.base + ".weight").c_str());
        if (t == nullptr || t->ne[0] != p.in || t->ne[1] != p.out || t->ne[2] != p.n_tiles || t->ne[3] != 1 ||
                p.in % ggml_blck_size(t->type) != 0) {
            return false;
        }
        code_type = t->type;
    }
    const ggml_tensor * s = ml.get_tensor_meta((u.base + ".solos.scales").c_str());
    // per-row scales only: [k, out (, tiles)] with k <= 2, or [out (, tiles)]
    return s == nullptr || (s->ne[0] <= 2 && s->ne[1] == p.out && s->ne[2] == p.n_tiles && s->ne[3] == 1) ||
           (s->ne[0] == p.out && s->ne[1] == p.n_tiles && s->ne[2] == 1 && s->ne[3] == 1);
}

// the tile of card j: the stored tile's parameters with that card's rows or input columns
static ggml_solos_params solos_tp_card_params(const ggml_solos_params & full, int axis, int64_t ne) {
    ggml_solos_params s = full;
    s.n_tiles = 1;
    if (axis == SOLOS_TP_ROWS) {
        s.out = (int32_t) ne;
    } else {
        s.in = (int32_t) ne;
    }
    return s;
}

// can each card's tile be cut from the stored bytes (llama_solos_cut_rows / solos_tp_cut_cols)? Fills the unit's plan.
static bool solos_tp_cut_unit(llama_solos_unit & u, int axis, const std::vector<int64_t> & ne, std::string & why) {
    const ggml_solos_params & p = u.params;
    const int mode = u.file_mode;
    int64_t g = 1;
    if (axis == SOLOS_TP_ROWS) {
        switch (mode) {
            case GGML_SOLOS_AFFINE: case GGML_SOLOS_AFFINE_GROUPED: case GGML_SOLOS_CODEBOOK: case GGML_SOLOS_TCQ:
            case GGML_SOLOS_SIGN:
                break;
            case GGML_SOLOS_TRELLIS: case GGML_SOLOS_FTRELLIS:
                g = 128;   // the output Hadamard's span
                break;
            default:
                why = format("its %s tiles cannot be cut into byte blocks", ggml_solos_mode_name(mode));
                return false;
        }
    } else {
        if (mode != GGML_SOLOS_TRELLIS) {
            why = format("its %s tiles cannot be cut by input columns", ggml_solos_mode_name(mode));
            return false;
        }
        g = 128;   // the input Hadamard's span
    }
    for (int64_t n : ne) {
        if (n % g != 0) {
            why = format("a card's share of %lld %s is not a whole number of %lld", (long long) n,
                axis == SOLOS_TP_ROWS ? "rows" : "columns", (long long) g);
            return false;
        }
    }
    u.tp_axis = axis;
    u.tp_ne   = ne;
    for (auto & c : u.tp_c) {
        c = 0;
    }
    for (int64_t n : ne) {
        if (n == 0) {
            continue;
        }
        const ggml_solos_params s = solos_tp_card_params(p, axis, n);
        int64_t want[GGML_SOLOS_MAX_PAYLOAD], want_scales = 0;
        if (!ggml_solos_tile_bytes(&s, GGML_TYPE_COUNT, want, &want_scales)) {
            why = format("no size rule for a %s tile of %d x %d", ggml_solos_mode_name(mode), s.out, s.in);
            u.tp_axis = SOLOS_TP_NONE;
            return false;
        }
        for (int i = 0; i < GGML_SOLOS_MAX_PAYLOAD; ++i) {
            u.tp_c[i] = std::max(u.tp_c[i], (want[i] + n - 1) / n);
        }
        u.tp_c[GGML_SOLOS_MAX_PAYLOAD] = std::max(u.tp_c[GGML_SOLOS_MAX_PAYLOAD], (want_scales + n - 1) / n);
    }
    if (mode == GGML_SOLOS_FTRELLIS) {
        // B (rank x in) and its scales are the same for every card: the stored tensors, whole on each card (the B node's
        // result is replicated, as the A node's input must be)
        u.tp_c[0] = 0;
        u.tp_c[GGML_SOLOS_MAX_PAYLOAD] = 0;
    }
    return true;
}

static int solos_tp_route_of(const llama_model_loader & ml, const llama_solos & solos, const std::string & name,
        ggml_backend_dev_t meta_dev);

// ---- REPLICATED: the new forms, whole on every card ------------------------------------------------------------------
//
// A tile of EXL3 matrices with an index (exl3_rows, exl3_parts) or the block codec's experts cannot be cut by cards
// (the index gathers across the matrices), so every card holds it whole (MIRRORED) and computes it whole:
//   - q / k / v / gate / up (rows): the gather of the matrices' rows uses an index split across the cards by mainline's
//     shares, so each card keeps its own rows and the result has mainline's state (the meta backend's get_rows rule);
//   - a block that must run whole (solos_tp_mirror_block): every weight of the layer's MLP or experts is MIRRORED, its
//     input and result whole on every card, as a block on the host would be, computed on the cards;
//   - anything else (attn_output in a new form: its input is split by heads): on the host, with the reason logged.

static bool solos_tp_has_parts(const llama_solos_weight & w) {
    for (const auto & u : w.units) {
        if (u.sub >= 0) {
            return true;
        }
    }
    return false;
}

// The layer's MLP (or experts) runs whole on every card when its down projection needs a whole input (a tile of EXL3
// matrices with an index) or any of its weights holds the block codec's experts (their gathers span the whole
// result). Only when every weight of the block is a SOLOS weight: a mainline weight there is split by the meta backend.
static bool solos_tp_mirror_block(const llama_model_loader & ml, const llama_solos & solos, const std::string & name) {
    if (name.find(".ffn_") == std::string::npos) {
        return false;
    }
    const std::string prefix = solos_tp_prefix(name);
    const std::string exps = name.find("_exps") != std::string::npos ? "_exps" : "";
    bool whole = false;
    for (const char * part : { "ffn_gate", "ffn_up", "ffn_gate_up", "ffn_down" }) {
        const std::string n = prefix + part + exps + ".weight";
        const auto it = solos.weights.find(n);
        if (it == solos.weights.end()) {
            if (ml.get_tensor_meta(n.c_str()) != nullptr) {
                return false;   // a mainline weight of the block
            }
            continue;
        }
        const bool down = strcmp(part, "ffn_down") == 0;
        whole = whole || solos_tp_has_parts(it->second) || (down && it->second.composite != 0);
    }
    return whole;
}

static int solos_tp_decide_replicated(const llama_model_loader & ml, const llama_solos & solos, const std::string & name,
        ggml_backend_dev_t meta_dev, int role, std::string & why) {
    llama_solos_weight & w = const_cast<llama_solos_weight &>(solos.weights.at(name));
    for (const auto & u : w.units) {
        if (u.file_mode == GGML_SOLOS_REFERENCE) {
            why = "a reference-flag tile";
            return SOLOS_TP_HOST;
        }
        if (!llama_solos_dev_runs_unit(meta_dev, w, u, GGML_TYPE_COUNT)) {
            why = format("the cards do not run its %s tiles", ggml_solos_mode_name(u.params.mode));
            return SOLOS_TP_HOST;
        }
    }
    if (solos_tp_mirror_block(ml, solos, name)) {
        w.tp_rows_out = false;
        return SOLOS_TP_REPLICATED;   // the block runs whole on every card
    }
    if (role != SOLOS_TP_ROWS || w.composite == 0 || w.cols || w.kind == llama_solos_weight::EXPERTS) {
        why = "its input is split by heads or columns and its matrices cannot be cut";
        return SOLOS_TP_HOST;
    }
    w.tp_rows_out = true;   // each card's gather keeps its own rows of the result
    return SOLOS_TP_REPLICATED;
}

static int solos_tp_decide(const llama_model_loader & ml, const llama_solos & solos, const std::string & name,
        ggml_backend_dev_t meta_dev, std::string & why) {
    llama_solos_tp & tp = *solos.tp;
    const auto wit = solos.weights.find(name);
    if (wit == solos.weights.end()) {
        why = "not a SOLOS weight";
        return SOLOS_TP_HOST;
    }
    const llama_solos_weight & w = wit->second;
    const int role = solos_tp_role(name);
    if (role == SOLOS_TP_NONE) {
        why = "mainline does not split this name by rows or input columns";
        return SOLOS_TP_HOST;
    }
    // the new forms (EXL3 matrices with an index, the block codec's experts) and the weights of a block that must run
    // whole: held whole on every card (solos_tp_decide_replicated)
    const bool replicated = w.composite != 0 || solos_tp_has_parts(w) || solos_tp_mirror_block(ml, solos, name);
    if ((!replicated && (w.kind == llama_solos_weight::FUSED || w.n_parts != 1)) || w.units.empty() ||
            solos.gdn_by_name.count(name) || solos.dups.count(name) || solos.row_cut.count(name)) {
        why = "fused members, a fused expert weight, a re-tiled or a duplicated weight";
        return SOLOS_TP_HOST;
    }
    for (const auto & u : w.units) {
        if (u.file_mode == GGML_SOLOS_REFERENCE || u.params.n_tiles < 1) {
            why = "a reference-flag tile";
            return SOLOS_TP_HOST;
        }
    }

    // mainline's partner of the role must exist (its rules look it up and stop the program when it does not)
    const std::string prefix = solos_tp_prefix(name);
    const bool attn = name.find(".attn_") != std::string::npos;
    if (role == SOLOS_TP_ROWS || name.find("ffn_down") != std::string::npos) {
        const std::string a = prefix + (attn ? "attn_output.weight" : "ffn_down.weight");
        const std::string b = prefix + (attn ? "ssm_out.weight"     : "ffn_down_exps.weight");
        if (llama_solos_meta_partner(*tp.model, a) == nullptr && llama_solos_meta_partner(*tp.model, b) == nullptr) {
            why = format("its partner '%s' is not in the file", a.c_str());
            return SOLOS_TP_HOST;
        }
    }

    // mainline's split of the canonical name at the weight's logical shape
    const ggml_tensor & logical = tp.logical.at(name);
    const ggml_backend_meta_split_state main = llama_meta_device_get_split_state(&logical, tp.ud);
    const size_t n_dev = solos_tp_n_dev(tp);
    if ((int) main.axis != role) {
        why = format("mainline splits it along %s", ggml_backend_meta_split_axis_name(main.axis));
        return SOLOS_TP_HOST;
    }
    tp.main[name] = main;
    if (replicated) {
        return solos_tp_decide_replicated(ml, solos, name, meta_dev, role, why);
    }
    std::vector<int64_t> ne(n_dev);
    for (size_t j = 0; j < n_dev; ++j) {
        ne[j] = solos_tp_share(main, n_dev, j);
    }

    // the down projection: its input is split only when its gate and up are (a SOLOS one on the host is replicated)
    if (name.find("ffn_down") != std::string::npos) {
        const std::string exps = name.find("_exps") != std::string::npos ? "_exps" : "";
        for (const char * part : { "ffn_gate", "ffn_up", "ffn_gate_up" }) {
            const std::string partner = prefix + part + exps + ".weight";
            if (solos.weights.count(partner) && solos_tp_route_of(ml, solos, partner, meta_dev) == SOLOS_TP_HOST) {
                why = format("'%s' stays on the host, so its input is not split", partner.c_str());
                return SOLOS_TP_HOST;
            }
        }
    }

    // every unit must run on the cards
    for (const auto & u : w.units) {
        ggml_type native = GGML_TYPE_COUNT;
        if (u.params.mode == GGML_SOLOS_NATIVE) {
            const ggml_tensor * m = ml.get_tensor_meta((u.base + ".weight").c_str());
            native = m ? m->type : GGML_TYPE_COUNT;
        }
        if (!llama_solos_dev_runs_unit(meta_dev, w, u, native)) {
            why = format("the cards do not run its %s tiles", ggml_solos_mode_name(u.params.mode));
            return SOLOS_TP_HOST;
        }
    }

    // DIRECT: the meta backend cuts the typed codes itself (rows: any state; columns: at whole code blocks)
    bool direct = true;
    for (const auto & u : w.units) {
        ggml_type code_type = GGML_TYPE_COUNT;
        direct = direct && solos_tp_direct_unit(ml, u, code_type);
        if (direct && role == SOLOS_TP_COLS) {
            for (int64_t n : ne) {
                direct = direct && n % ggml_blck_size(code_type) == 0;
            }
        }
    }
    if (direct) {
        return SOLOS_TP_DIRECT;
    }

    // CUT: each card's tile cut from the stored bytes, one share per card (one segment)
    if (main.n_segments != 1 || main.nr[0] != 1) {
        why = format("mainline's split has %u segments and the tiles are cut by contiguous ranges", main.n_segments);
        return SOLOS_TP_HOST;
    }
    llama_solos_weight & wm = const_cast<llama_solos_weight &>(w);
    for (auto & u : wm.units) {
        if (!solos_tp_cut_unit(u, role, ne, why)) {
            for (auto & v : wm.units) {
                v.tp_axis = SOLOS_TP_NONE;
            }
            return SOLOS_TP_HOST;
        }
    }
    return SOLOS_TP_CUT;
}

static int solos_tp_route_of(const llama_model_loader & ml, const llama_solos & solos, const std::string & name,
        ggml_backend_dev_t meta_dev) {
    llama_solos_tp & tp = *solos.tp;
    auto it = tp.route.find(name);
    if (it == tp.route.end()) {
        std::string why;
        int r = SOLOS_TP_HOST;
        try {
            r = solos_tp_decide(ml, solos, name, meta_dev, why);
        } catch (const std::exception & e) {
            why = e.what();
            r = SOLOS_TP_HOST;
        }
        it = tp.route.emplace(name, r).first;
        if (r == SOLOS_TP_HOST && solos_tp_role(name) != SOLOS_TP_NONE) {
            LLAMA_LOG_WARN("%s: SOLOS -sm tensor: '%s' stays on the host as without LLAMA_SOLOS_TENSOR_SPLIT (%s)\n",
                __func__, name.c_str(), why.c_str());
        }
    }
    return it->second;
}

ggml_backend_buffer_type_t llama_solos_tp_select(const llama_model_loader & ml, const llama_solos & solos,
        const std::string & name, ggml_backend_dev_t meta_dev, ggml_backend_buffer_type_t meta_buft, bool duplicated) {
    if (!solos.tp || duplicated) {
        return nullptr;
    }
    solos.tp->meta_buft = meta_buft;
    switch (solos_tp_route_of(ml, solos, name, meta_dev)) {
        case SOLOS_TP_DIRECT: return meta_buft;
        case SOLOS_TP_REPLICATED: return meta_buft;                    // whole on every card
        case SOLOS_TP_CUT:    return ggml_backend_cpu_buffer_type();   // the handle on the host; the cards' tiles below
        default:              return nullptr;
    }
}

bool llama_solos_tp_cut(const llama_solos & solos, const std::string & name) {
    if (!solos.tp) {
        return false;
    }
    const auto it = solos.tp->route.find(name);
    return it != solos.tp->route.end() && it->second == SOLOS_TP_CUT;
}

ggml_backend_buffer_type_t llama_solos_tp_buft(const llama_solos & solos) {
    return solos.tp ? solos.tp->meta_buft : nullptr;
}

ggml_tensor * llama_solos_tp_tensor(ggml_context * ctx, const llama_solos_unit & u, int slot, const ggml_tensor * stored) {
    const int64_t c = u.tp_c[slot];
    ggml_tensor * t;
    if (c == 0) {
        t = ggml_dup_tensor(ctx, stored);   // whole on every card (read from the file as stored)
    } else if (u.tp_axis == SOLOS_TP_ROWS) {
        t = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, c, u.params.out, u.params.n_tiles);
    } else {
        t = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, u.params.in, c, u.params.n_tiles);
    }
    if (slot == GGML_SOLOS_MAX_PAYLOAD) {
        ggml_format_name(t, "%s.solos.tp.s", u.base.c_str());
    } else {
        ggml_format_name(t, "%s.solos.tp.%d", u.base.c_str(), slot);
    }
    return t;
}

// ---- the split states of the tensors on the meta device ---------------------------------------------------------------

void llama_solos_tp_register(llama_solos & solos) {
    if (!solos.tp) {
        return;
    }
    llama_solos_tp & tp = *solos.tp;
    const size_t n_dev = solos_tp_n_dev(tp);
    auto put = [&](const ggml_tensor * t, const ggml_backend_meta_split_state & s) {
        if (t != nullptr) {
            tp.state[ggml_get_name(t)] = s;
        }
    };
    for (const auto & [name, route] : tp.route) {
        if (route == SOLOS_TP_HOST) {
            continue;
        }
        const llama_solos_weight & w = solos.weights.at(name);
        const ggml_backend_meta_split_state main = tp.main.at(name);
        const bool rows = solos_tp_role(name) == SOLOS_TP_ROWS;
        if (route == SOLOS_TP_REPLICATED) {
            // every tensor whole on every card; the gather index split by mainline's rows when the result is split
            tp.state[w.handle] = SOLOS_TP_MIRRORED;
            for (const auto & u : w.units) {
                for (const ggml_tensor * t : u.payload) {
                    put(t, SOLOS_TP_MIRRORED);
                }
                put(u.scales, SOLOS_TP_MIRRORED);
                put(u.extra, SOLOS_TP_MIRRORED);
                put(u.in_gather, SOLOS_TP_MIRRORED);
                put(u.gather, SOLOS_TP_MIRRORED);
            }
            for (const ggml_tensor * m : w.part_maps) {
                put(m, SOLOS_TP_MIRRORED);
            }
            if (w.out_gather != nullptr) {
                ggml_backend_meta_split_state s = SOLOS_TP_MIRRORED;
                if (w.tp_rows_out) {
                    s = main;                               // [in, out]: rows on axis 1
                    s.axis = GGML_BACKEND_SPLIT_AXIS_0;     // the index [out]: the same rows on axis 0
                }
                put(w.out_gather, s);
            }
            continue;
        }
        if (route == SOLOS_TP_DIRECT) {
            // the handle: the first unit's codes (a single weight whose stored primary is the handle), else replicated
            const bool handle_is_codes = w.kind == llama_solos_weight::SINGLE && w.units.front().payload[0] == nullptr;
            tp.state[w.handle] = handle_is_codes ? main : SOLOS_TP_MIRRORED;
        }
        for (const auto & u : w.units) {
            if (route == SOLOS_TP_DIRECT) {
                put(u.payload[0], main);   // [in, out (, tiles)]: rows on axis 1, columns on axis 0
                if (u.scales != nullptr) {
                    ggml_backend_meta_split_state s = SOLOS_TP_MIRRORED;
                    if (rows) {
                        s = main;
                        s.axis = u.scales->ne[1] == u.params.out && u.scales->ne[0] <= 2 ?
                            GGML_BACKEND_SPLIT_AXIS_1 : GGML_BACKEND_SPLIT_AXIS_0;
                    }
                    put(u.scales, s);
                }
            } else {
                ggml_backend_meta_split_state s = {};
                s.axis       = rows ? GGML_BACKEND_SPLIT_AXIS_1 : GGML_BACKEND_SPLIT_AXIS_0;
                s.n_segments = 1;
                s.nr[0]      = 1;
                for (size_t j = 0; j < n_dev; ++j) {
                    s.ne[j] = u.tp_ne[j];
                }
                for (int i = 0; i < u.params.n_payload; ++i) {
                    put(u.payload[i], u.tp_c[i] ? s : SOLOS_TP_MIRRORED);
                }
                put(u.scales, u.tp_c[GGML_SOLOS_MAX_PAYLOAD] ? s : SOLOS_TP_MIRRORED);
            }
            put(u.extra, SOLOS_TP_MIRRORED);   // a codebook copy, one for every card
        }
        if (w.kind == llama_solos_weight::EXPERTS) {
            // the expert map: the handle (DIRECT), or its copy on the cards (CUT: llama_solos_load_tensors)
            tp.state[route == SOLOS_TP_DIRECT ? w.handle : w.name + ".solos.tp.map"] = SOLOS_TP_MIRRORED;
        }
    }
}

// ---- the byte blocks ---------------------------------------------------------------------------------------------------

// input columns [c0, c1) of an EXL3 tile: the trellis tiles of those input tile rows (contiguous: tile tk * (out / 16)
// + tn), suh cut, svh whole
static void solos_tp_cut_cols(const ggml_solos_params & full, const std::vector<uint8_t> & payload, const std::vector<uint8_t> & scales,
        int64_t c0, int64_t c1, std::vector<uint8_t> & out_payload, std::vector<uint8_t> & out_scales) {
    const int64_t out = full.out, in = full.in;
    const int64_t tile = 16 * (int64_t) full.p0;
    const int64_t row  = (out / 16) * tile;   // one input tile row's bytes
    out_payload.assign(payload.begin() + (c0 / 16) * row, payload.begin() + (c1 / 16) * row);
    const size_t h = sizeof(ggml_fp16_t);
    out_scales.resize((size_t) (c1 - c0 + out) * h);
    memcpy(out_scales.data(), scales.data() + c0 * h, (size_t) (c1 - c0) * h);
    memcpy(out_scales.data() + (c1 - c0) * h, scales.data() + in * h, (size_t) out * h);
}

void llama_solos_tp_fill(llama_model_loader & ml, const llama_solos_unit & u) {
    const ggml_solos_params & p = u.params;
    const int64_t n_tiles = p.n_tiles;
    const auto names = llama_solos_payload_names(u);
    const bool has_scales = u.scales != nullptr;

    // the stored tensors of every slot that is cut (one tile's bytes each: nbytes / n_tiles)
    std::vector<std::vector<uint8_t>> stored(names.size());
    std::vector<uint8_t> stored_scales;
    for (size_t i = 0; i < names.size(); ++i) {
        if (u.tp_c[i] != 0) {
            stored[i] = llama_solos_read_tensor(ml, names[i]);
        }
    }
    if (has_scales && u.tp_c[GGML_SOLOS_MAX_PAYLOAD] != 0) {
        stored_scales = llama_solos_read_tensor(ml, u.base + ".solos.scales");
    }
    // FTRELLIS cuts read every payload slot
    if (p.mode == GGML_SOLOS_FTRELLIS) {
        for (size_t i = 0; i < names.size(); ++i) {
            if (stored[i].empty()) {
                stored[i] = llama_solos_read_tensor(ml, names[i]);
            }
        }
        if (has_scales && stored_scales.empty()) {
            stored_scales = llama_solos_read_tensor(ml, u.base + ".solos.scales");
        }
    }

    const size_t n_slots = GGML_SOLOS_MAX_PAYLOAD + 1;
    std::vector<std::vector<uint8_t>> block(n_slots);
    std::vector<ggml_tensor *> dst(n_slots, nullptr);
    for (int i = 0; i < p.n_payload; ++i) {
        dst[i] = u.tp_c[i] ? u.payload[i] : nullptr;
    }
    dst[GGML_SOLOS_MAX_PAYLOAD] = has_scales && u.tp_c[GGML_SOLOS_MAX_PAYLOAD] ? u.scales : nullptr;
    for (size_t k = 0; k < n_slots; ++k) {
        if (dst[k] != nullptr) {
            block[k].assign(ggml_nbytes(dst[k]), 0);
        }
    }

    const int64_t full_ne = u.tp_axis == 1 ? p.out : p.in;   // the split dimension of the byte-block tensors
    for (int64_t tile = 0; tile < n_tiles; ++tile) {
        std::vector<std::vector<uint8_t>> one(names.size());
        for (size_t i = 0; i < names.size(); ++i) {
            if (!stored[i].empty()) {
                const size_t tb = stored[i].size() / (size_t) n_tiles;
                one[i].assign(stored[i].begin() + tile * tb, stored[i].begin() + (tile + 1) * tb);
            }
        }
        std::vector<uint8_t> one_scales;
        if (!stored_scales.empty()) {
            const size_t sb = stored_scales.size() / (size_t) n_tiles;
            one_scales.assign(stored_scales.begin() + tile * sb, stored_scales.begin() + (tile + 1) * sb);
        }
        int64_t first = 0;   // the card's first row / column
        for (size_t j = 0; j < u.tp_ne.size(); ++j) {
            const int64_t n = u.tp_ne[j];
            if (n == 0) {
                continue;
            }
            std::vector<std::vector<uint8_t>> cut_payload;
            std::vector<uint8_t> cut_scales;
            if (u.tp_axis == 1) {
                ggml_solos_params full = p;
                full.n_tiles = 1;
                llama_solos_cut_rows(full, GGML_TYPE_COUNT, one, one_scales, first, first + n, cut_payload, cut_scales);
            } else {
                cut_payload.resize(names.size());
                solos_tp_cut_cols(p, one[0], one_scales, first, first + n, cut_payload[0], cut_scales);
            }
            for (size_t k = 0; k < n_slots; ++k) {
                if (dst[k] == nullptr) {
                    continue;
                }
                const std::vector<uint8_t> & bytes = k == GGML_SOLOS_MAX_PAYLOAD ? cut_scales : cut_payload[k];
                const int64_t c = u.tp_c[k];
                if ((int64_t) bytes.size() > c * n) {
                    throw std::runtime_error(format("SOLOS: -sm tensor: card %zu's tile of '%s' (slot %zu) holds %zu bytes, its block %lld",
                        j, u.base.c_str(), k, bytes.size(), (long long) (c * n)));
                }
                uint8_t * base = block[k].data() + (size_t) (tile * c * full_ne);
                if (u.tp_axis == 1) {
                    // [c, out]: the card's rows are contiguous, c bytes each
                    memcpy(base + first * c, bytes.data(), bytes.size());
                } else {
                    // [in, c]: row r of the card's block (n bytes) at column `first` of row r of the tensor
                    std::vector<uint8_t> padded((size_t) (c * n), 0);
                    memcpy(padded.data(), bytes.data(), bytes.size());
                    for (int64_t r = 0; r < c; ++r) {
                        memcpy(base + r * full_ne + first, padded.data() + r * n, (size_t) n);
                    }
                }
            }
            first += n;
        }
    }
    for (size_t k = 0; k < n_slots; ++k) {
        if (dst[k] != nullptr) {
            ggml_backend_tensor_set(dst[k], block[k].data(), 0, block[k].size());   // the meta backend sends each card its block
        }
    }
}
