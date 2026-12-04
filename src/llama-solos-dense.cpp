// A SOLOS GGUF as a dense GGUF of mainline types: what llama-quantize reads when its input is a SOLOS file
// (llama-solos.h, llama_solos_quantize). Every SOLOS weight is decoded by the reference decoders (ggml-solos.h:
// ggml_solos_decode_dense, the ternary transcoder) under its canonical name and logical shape, in llama.cpp's own
// order (the Qwen3.5 value-head re-tiling the fork applies to the activations is applied to the weights here), and
// every other tensor is copied as stored. The solos.* keys and tensors are dropped: mainline llama.cpp loads the file.

#include "llama-solos.h"

#include "llama-impl.h"
#include "llama-model-loader.h"

#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <stdexcept>
#include <unordered_set>

bool llama_solos_is_file(const std::string & fname) {
    gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * meta = gguf_init_from_file(fname.c_str(), params);
    if (meta == nullptr) {
        return false;
    }
    const bool solos = gguf_find_key(meta, "solos.format_version") >= 0;
    gguf_free(meta);
    return solos;
}

namespace {

// tiled position t (llama.cpp's order: value head outer, key head inner) -> the checkpoint's grouped position
// (key head outer), on the last k * v_per_k * head_dim entries of an axis of size n (llama_solos::gdn_in / gdn_out)
struct gdn_map {
    int64_t n = 0, k = 0, vpk = 0, hd = 0;
    int64_t src(int64_t t) const {
        const int64_t v_dim = k * vpk * hd;
        if (hd <= 0 || t < n - v_dim) {
            return t;
        }
        const int64_t r  = t - (n - v_dim);
        const int64_t d  = r % hd;
        const int64_t q  = r / hd;
        const int64_t kh = q % k;
        const int64_t vh = q / k;
        return (n - v_dim) + d + hd * (vh + vpk * kh);
    }
};

struct dense_writer {
    llama_model_loader & ml;
    const llama_solos  & solos;
    std::vector<int8_t>  nl4;
    std::map<int, std::vector<uint8_t>> tcq;          // solos.shared.<id>
    std::map<int, std::pair<std::vector<uint8_t>, std::vector<uint8_t>>> dicts;

    std::vector<uint8_t> read(const std::string & name) { return llama_solos_read_tensor(ml, name); }
    bool has(const std::string & name) const { return ml.get_tensor_meta(name.c_str()) != nullptr; }

    // the dense out x in matrix of slot s of a unit, row-major
    void decode_tile(const llama_solos_unit & u, int64_t slot, float * dst) {
        const ggml_solos_params & p = u.params;
        std::vector<std::vector<uint8_t>> payload;
        auto add = [&](const std::string & name) { payload.push_back(read(name)); };
        ggml_solos_tile tile = {};
        tile.mode = p.mode; tile.out = p.out; tile.in = p.in; tile.p0 = p.p0; tile.p1 = p.p1; tile.p2 = p.p2;
        tile.native_type = GGML_TYPE_COUNT;

        switch (u.file_mode) {
            case GGML_SOLOS_NATIVE:
                tile.native_type = ml.get_tensor_meta((u.base + ".weight").c_str())->type;
                add(u.base + ".weight");
                break;
            case GGML_SOLOS_AFFINE: case GGML_SOLOS_AFFINE_GROUPED: case GGML_SOLOS_TRELLIS:
            case GGML_SOLOS_CODEBOOK: case GGML_SOLOS_TCQ:
                add(u.pname.empty() ? u.base + ".weight" : u.pname);   // a matrix of a mode 11 / 12 tile: its own name
                break;
            case GGML_SOLOS_SIGN:
                add(u.base + ".weight"); add(u.base + ".solos.u");
                if (p.p1) { add(u.base + ".solos.rv"); add(u.base + ".solos.ru"); }
                break;
            case GGML_SOLOS_FTRELLIS:
                add(u.base + ".weight"); add(u.base + ".solos.a"); add(u.base + ".solos.scales_a");
                break;
            case GGML_SOLOS_MIXED_ROWS: {
                add(u.base + ".weight");
                for (int c = 0; c < ((p.p1 >> 12) & 0xF); ++c) {
                    add(u.base + format(".solos.c%d", c));
                }
            } break;
            case GGML_SOLOS_TERNARY:
                payload.push_back(ternary(u, slot));
                break;
            default:
                throw std::runtime_error(format("SOLOS: tile '%s' (mode %d) has no reference decoder here%s", u.base.c_str(),
                    u.file_mode, u.file_mode == GGML_SOLOS_REFERENCE ? " (a codec with no packed kernel)" : ""));
        }
        const bool stacked_ternary = u.file_mode == GGML_SOLOS_TERNARY;   // already one slot
        for (size_t i = 0; i < payload.size(); ++i) {
            const size_t each = stacked_ternary ? payload[i].size() : payload[i].size() / p.n_tiles;
            tile.payload[i] = payload[i].data() + (stacked_ternary ? 0 : slot * each);
        }
        std::vector<uint8_t> scales;
        const std::string scales_name = u.sname.empty() ? u.base + ".solos.scales" : u.sname;
        if (has(scales_name)) {
            scales = read(scales_name);
            tile.scales = scales.data() + slot * (scales.size() / p.n_tiles);
        }
        if (u.file_mode == GGML_SOLOS_CODEBOOK) {
            if (nl4.size() != 16) {
                throw std::runtime_error("SOLOS: the file has no 16-value solos.codec.nl4.codebook");
            }
            tile.extra = (const uint8_t *) nl4.data();
        } else if (u.file_mode == GGML_SOLOS_TCQ) {
            auto it = tcq.find(p.p0);
            if (it == tcq.end()) {
                it = tcq.emplace(p.p0, read(format("solos.shared.%d", p.p0))).first;
            }
            tile.extra = it->second.data();
        }
        if (!ggml_solos_decode_dense(&tile, dst)) {
            throw std::runtime_error(format("SOLOS: tile '%s' (%s) does not decode", u.base.c_str(), ggml_solos_mode_name(p.mode)));
        }
    }

    // the stored index of a tile of mode 11 / 12 (`solos.pos` / `solos.index`, u16 or u32); empty when absent
    std::vector<int64_t> index_of(const std::string & name) {
        std::vector<int64_t> idx;
        if (!has(name)) {
            return idx;
        }
        const auto bytes = read(name);
        const bool narrow = ml.get_tensor_meta(name.c_str())->type == GGML_TYPE_I16;
        idx.resize(bytes.size() / (narrow ? 2 : 4));
        for (size_t i = 0; i < idx.size(); ++i) {
            idx[i] = narrow ? (int64_t) ((const uint16_t *) bytes.data())[i] : (int64_t) ((const uint32_t *) bytes.data())[i];
        }
        return idx;
    }

    // exl3_rows / exl3_parts (modes 11, 12): the weight's dense out x in matrix from its matrices and its index
    void decode_composite(const llama_solos_weight & w, float * m) {
        const int64_t out = w.out_full, in = w.in_full;
        const std::string base = w.units.front().base;
        if (w.cols) {
            const auto idx = index_of(base + ".solos.index");
            std::fill(m, m + out * in, 0.0f);
            int64_t c0 = 0;
            for (const auto & u : w.units) {
                std::vector<float> part((size_t) u.params.out * u.params.in);
                decode_tile(u, 0, part.data());
                for (int64_t r = 0; r < out; ++r) {
                    for (int64_t j = 0; j < u.params.in; ++j) {
                        m[r * in + idx[(size_t) (c0 + j)]] = part[(size_t) (r * u.params.in + j)];
                    }
                }
                c0 += u.params.in;
            }
            return;
        }
        int64_t stored = 0;
        for (const auto & u : w.units) {
            stored += u.params.out;
        }
        std::vector<float> st((size_t) stored * in);
        for (const auto & u : w.units) {
            decode_tile(u, 0, st.data() + (size_t) u.row0 * in);
        }
        if (w.composite == GGML_SOLOS_TRELLIS_ROWS) {
            const auto pos = index_of(base + ".solos.pos");
            for (int64_t r = 0; r < out; ++r) {
                const int64_t s = pos.empty() ? r : pos[(size_t) r];
                std::copy(st.begin() + s * in, st.begin() + (s + 1) * in, m + r * in);
            }
            return;
        }
        const auto idx = index_of(base + ".solos.index");          // exl3_parts by rows: the rest of W is zero
        std::fill(m, m + out * in, 0.0f);
        for (size_t j = 0; j < idx.size(); ++j) {
            std::copy(st.begin() + (int64_t) j * in, st.begin() + ((int64_t) j + 1) * in, m + idx[j] * in);
        }
    }

    // expert `slot` of an exl3_parts group (the parts sharing `first`'s base) as its dense out x in matrix
    void decode_parts_expert(const llama_solos_weight & w, const llama_solos_unit & first, int64_t slot, float * m) {
        const auto all = index_of(first.base + ".solos.index");
        const std::vector<int64_t> idx(all.begin() + slot * first.kept, all.begin() + (slot + 1) * first.kept);
        const int64_t n_in = first.sub_cols ? first.n_full : first.params.in;
        const int64_t n_out = first.sub_cols ? first.params.out : first.n_full;
        std::fill(m, m + n_out * n_in, 0.0f);
        int64_t at = 0;
        for (const auto & u : w.units) {
            if (u.base != first.base || u.sub < 0 || u.part != first.part) {
                continue;
            }
            std::vector<float> part((size_t) u.params.out * u.params.in);
            decode_tile(u, slot, part.data());
            for (int64_t r = 0; r < u.params.out; ++r) {
                for (int64_t j = 0; j < u.params.in; ++j) {
                    const float v = part[(size_t) (r * u.params.in + j)];
                    if (first.sub_cols) {
                        m[r * n_in + idx[(size_t) (at + j)]] = v;
                    } else {
                        m[idx[(size_t) (at + r)] * n_in + j] = v;
                    }
                }
            }
            at += first.sub_cols ? u.params.in : u.params.out;
        }
    }

    // 128 stored rows of a table class from block b: its 8 tile columns copied together as one EXL3 matrix of 128 rows
    // (the trellis of a 128-row block of an EXL3 matrix is itself one), the block's chunk's suh, its rows' svh
    void table_block(const llama_solos_unit & u, const std::vector<uint8_t> & trellis, const std::vector<uint8_t> & scales,
            int64_t b, float * dst) {
        const ggml_solos_params & p = u.params;
        const int64_t in = p.in, tn_count = p.out / 16, words = 8 * (int64_t) p.p0;
        const int64_t chunk = (int64_t) ((uint32_t) p.p1 >> 8) * 128, n_chunks = (p.out + chunk - 1) / chunk;
        std::vector<uint16_t> block((size_t) (in / 16 * 8 * words));
        const uint16_t * src = (const uint16_t *) trellis.data();
        for (int64_t tk = 0; tk < in / 16; ++tk) {
            memcpy(block.data() + tk * 8 * words, src + (tk * tn_count + b * 8) * words, (size_t) (8 * words) * sizeof(uint16_t));
        }
        std::vector<uint8_t> sc((size_t) (in + 128) * 2);
        memcpy(sc.data(), scales.data() + 2 * ((b * 128) / chunk) * in, (size_t) in * 2);
        memcpy(sc.data() + 2 * in, scales.data() + 2 * (n_chunks * in + b * 128), 256);
        ggml_solos_tile tile = {};
        tile.mode = GGML_SOLOS_TRELLIS; tile.out = 128; tile.in = (int32_t) in; tile.p0 = p.p0; tile.p1 = p.p1 & 0xF;
        tile.payload[0] = (const uint8_t *) block.data();
        tile.scales = sc.data();
        if (!ggml_solos_decode_dense(&tile, dst)) {
            throw std::runtime_error(format("SOLOS: a block of the table '%s' does not decode", u.base.c_str()));
        }
    }

    // exl3_table (mode 13): the table written a window of rows at a time (Qwen4's is 20 billion values): each class's
    // rows in the window are a run of its stored rows, decoded by whole 128-row blocks
    template <typename Put>
    void decode_table(const llama_solos_weight & w, Put && put_rows) {
        const std::string base = w.units.front().base;
        const auto map = read(base + ".solos.map");
        const int64_t rows = (int64_t) map.size(), in = w.in_full, window = 1 << 16;
        std::vector<std::vector<uint8_t>> trellis, scales;
        for (const auto & u : w.units) {
            trellis.push_back(read(u.pname));
            scales.push_back(read(u.sname));
        }
        std::vector<int64_t> before(w.units.size(), 0);        // the rows of each class before the window
        std::vector<float> m((size_t) (window * in)), blk((size_t) (128 * in));
        for (int64_t r0 = 0; r0 < rows; r0 += window) {
            const int64_t n = std::min(window, rows - r0);
            for (size_t c = 0; c < w.units.size(); ++c) {
                int64_t local = before[c], b_held = -1;
                for (int64_t r = r0; r < r0 + n; ++r) {
                    if (map[(size_t) r] != c) {
                        continue;
                    }
                    if (local / 128 != b_held) {
                        b_held = local / 128;
                        table_block(w.units[c], trellis[c], scales[c], b_held, blk.data());
                    }
                    std::copy(blk.begin() + (local % 128) * in, blk.begin() + (local % 128 + 1) * in, m.begin() + (r - r0) * in);
                    ++local;
                }
                before[c] = local;
            }
            put_rows(m.data(), n);
        }
    }

    // a ternary_dict tile (slot s) as its resident 2-bit symbols (GGML_SOLOS_ROWLUT), as llama_solos_finish makes it
    std::vector<uint8_t> ternary(const llama_solos_unit & u, int64_t slot) {
        const ggml_solos_params & p = u.params;
        auto it = dicts.find(p.p0);
        if (it == dicts.end()) {
            it = dicts.emplace(p.p0, std::make_pair(read(format("solos.dict.%d.sym", p.p0)), read(format("solos.dict.%d.off", p.p0)))).first;
        }
        const auto rows  = read(u.base + ".solos.row");
        const auto words = read(u.base + ".weight");
        int64_t start = 0, end = (int64_t) (words.size() / sizeof(uint16_t));
        if (p.n_tiles > 1 || has(u.base + ".solos.off")) {
            const auto offs = read(u.base + ".solos.off");
            start = ((const int64_t *) offs.data())[slot];
            end   = ((const int64_t *) offs.data())[slot + 1];
        }
        std::vector<uint8_t> out((size_t) p.out * ggml_solos_code_row_bytes(p.in, 2), 0);
        const int64_t n_cw = (int64_t) (it->second.second.size() / sizeof(int32_t)) - 1;
        if (start < 0 || end < start || (size_t) end * sizeof(uint16_t) > words.size() ||
                !ggml_solos_ternary_transcode((const int32_t *) rows.data() + slot * (p.out + 1),
                    (const uint16_t *) words.data() + start, end - start,
                    (const int8_t *) it->second.first.data(), (const int32_t *) it->second.second.data(), n_cw,
                    p.out, p.in, out.data())) {
            throw std::runtime_error(format("SOLOS: the ternary tile '%s' (slot %d) does not decode", u.base.c_str(), (int) slot));
        }
        return out;
    }
};

// one row of `in` floats -> the output type, with the F16 range checked
static void put_row(std::ofstream & file, const float * row, int64_t n, ggml_type type, const std::string & name) {
    if (type == GGML_TYPE_F32) {
        file.write((const char *) row, n * sizeof(float));
        return;
    }
    std::vector<ggml_fp16_t> half(n);
    for (int64_t j = 0; j < n; ++j) {
        if (type == GGML_TYPE_F16 && std::fabs(row[j]) > 65504.0f) {
            throw std::runtime_error(format("SOLOS: '%s' holds %g, outside float16: set LLAMA_SOLOS_DENSE_TYPE=f32", name.c_str(), row[j]));
        }
    }
    if (type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(row, half.data(), n);
    } else {
        ggml_fp32_to_bf16_row(row, (ggml_bf16_t *) half.data(), n);
    }
    file.write((const char *) half.data(), n * sizeof(ggml_fp16_t));
}

static void pad(std::ofstream & file, size_t n) {
    static const char zeros[64] = {};
    while (n > 0) {
        const size_t k = std::min(n, sizeof(zeros));
        file.write(zeros, k);
        n -= k;
    }
}

} // namespace

void llama_solos_write_dense(const std::string & fname_in, const std::string & fname_out, ggml_type type) {
    std::vector<std::string> splits;
    llama_model_loader ml(nullptr, nullptr, nullptr, fname_in, splits, nullptr, LLAMA_LOAD_MODE_NONE,
        /*check_tensors*/ false, /*no_alloc*/ false, /*load_mtp*/ true, nullptr, nullptr);
    if (gguf_find_key(ml.metadata, "solos.loop.start") >= 0) {
        throw std::runtime_error("SOLOS: a file with a SOLOS loop (solos.loop.*) has no mainline form to requantize from: "
            "mainline llama.cpp has no loop for this architecture; requantize from the .usb's dense export instead");
    }
    llama_solos solos;
    llama_solos_load_hparams(solos, ml, ml.arch_name);
    if (!solos.active) {
        throw std::runtime_error(format("%s is not a SOLOS GGUF", fname_in.c_str()));
    }
    dense_writer dw { ml, solos, {}, {}, {} };
    const int cb = gguf_find_key(ml.metadata, "solos.codec.nl4.codebook");
    if (cb >= 0 && gguf_get_kv_type(ml.metadata, cb) == GGUF_TYPE_ARRAY && gguf_get_arr_type(ml.metadata, cb) == GGUF_TYPE_INT8) {
        const int8_t * data = (const int8_t *) gguf_get_arr_data(ml.metadata, cb);
        dw.nl4.assign(data, data + gguf_get_arr_n(ml.metadata, cb));
    }

    // the output's metadata: the file's, without solos.*, with the dense file type
    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, ml.metadata);
    for (int64_t i = gguf_get_n_kv(out) - 1; i >= 0; --i) {
        if (strncmp(gguf_get_key(out, i), "solos.", 6) == 0) {
            gguf_remove_key(out, gguf_get_key(out, i));
        }
    }
    gguf_set_val_u32(out, "general.file_type", type == GGML_TYPE_F32 ? LLAMA_FTYPE_ALL_F32 :
        type == GGML_TYPE_BF16 ? LLAMA_FTYPE_MOSTLY_BF16 : LLAMA_FTYPE_MOSTLY_F16);

    // the tensors: every stored tensor not of a SOLOS tile, then every SOLOS weight under its canonical name
    std::unordered_set<std::string> tile_tensors;
    for (const auto & [name, w] : solos.weights) {
        tile_tensors.insert(w.handle);
        for (const auto & u : w.units) {
            tile_tensors.insert(u.base + ".weight");
            if (!u.pname.empty()) {
                tile_tensors.insert(u.pname);   // a matrix of a mode 11 to 13 tile (its other tensors are `.solos.*`)
            }
        }
    }
    ggml_init_params params = { ggml_tensor_overhead() * (ml.weights_map.size() + solos.weights.size() + 8), nullptr, true };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    ggml_context * ctx = ctx_ptr.get();

    struct item {
        ggml_tensor * t;
        std::string   source;               // a tensor copied (or decoded, if re-tiled) from the file
        const llama_solos_weight * w;       // a SOLOS weight decoded
        int gdn;
    };
    std::vector<item> items;
    for (const auto & [name, weight] : ml.weights_map) {
        if (name.rfind("solos.", 0) == 0 || name.find(".solos.") != std::string::npos || tile_tensors.count(name)) {
            continue;
        }
        const ggml_tensor * meta = weight.tensor;
        const auto g = solos.gdn_by_name.find(name);
        const int gdn = g == solos.gdn_by_name.end() ? 0 : g->second;
        ggml_tensor * t = gdn ? ggml_new_tensor(ctx, type, ggml_n_dims(meta), meta->ne) : ggml_dup_tensor(ctx, meta);
        ggml_set_name(t, name.c_str());
        items.push_back({ t, name, nullptr, gdn });
    }
    for (const auto & [name, w] : solos.weights) {
        std::string handle;
        int64_t ne2[2];
        llama_solos_lora_target(solos, name, handle, ne2);
        ggml_tensor * t;
        if (w.kind == llama_solos_weight::EXPERTS) {
            const int64_t n_expert = ml.get_tensor_meta(w.handle.c_str())->ne[1];
            t = ggml_new_tensor_3d(ctx, type, ne2[0], ne2[1], n_expert);
        } else {
            t = ggml_new_tensor_2d(ctx, type, ne2[0], ne2[1]);
        }
        ggml_set_name(t, name.c_str());
        const auto g = solos.gdn_by_name.find(name);
        items.push_back({ t, "", &w, g == solos.gdn_by_name.end() ? 0 : g->second });
    }
    for (const auto & it : items) {
        gguf_add_tensor(out, it.t);
    }

    std::ofstream file(fname_out, std::ios::binary);
    if (!file) {
        gguf_free(out);
        throw std::runtime_error(format("SOLOS: cannot write %s", fname_out.c_str()));
    }
    std::vector<uint8_t> header(gguf_get_meta_size(out));
    gguf_get_meta_data(out, header.data());
    file.write((const char *) header.data(), header.size());
    const size_t align = gguf_get_alignment(out);
    gguf_free(out);

    gdn_map rows_map, cols_map;
    rows_map.k = cols_map.k = solos.gdn_k; rows_map.vpk = cols_map.vpk = solos.gdn_v_per_k;
    rows_map.hd = cols_map.hd = solos.gdn_head_dim;

    // a matrix (out x in, row-major F32) written in llama.cpp's order
    std::vector<float> row;
    auto put_matrix = [&](const float * m, int64_t n_out, int64_t n_in, int gdn, const std::string & name) {
        gdn_map rm = rows_map, cm = cols_map;
        rm.n = n_out; cm.n = n_in;
        if (!(gdn & LLAMA_SOLOS_GDN_ROWS)) { rm.hd = 0; }
        if (!(gdn & LLAMA_SOLOS_GDN_COLS)) { cm.hd = 0; }
        row.resize(n_in);
        for (int64_t r = 0; r < n_out; ++r) {
            const float * src = m + rm.src(r) * n_in;
            for (int64_t j = 0; j < n_in; ++j) {
                row[j] = src[cm.src(j)];
            }
            put_row(file, row.data(), n_in, type, name);
        }
    };

    size_t n_done = 0;
    for (const auto & it : items) {
        const size_t start = (size_t) file.tellp();
        if (it.w == nullptr && it.gdn == 0) {
            const auto bytes = dw.read(it.source);
            file.write((const char *) bytes.data(), bytes.size());
        } else if (it.w == nullptr) {
            // a mainline-typed tile the converter would have re-tiled: decoded by its type, re-tiled, written dense
            const ggml_tensor * meta = ml.get_tensor_meta(it.source.c_str());
            const auto bytes = dw.read(it.source);
            const int64_t n_in = meta->ne[0], n_rows = ggml_nrows(meta);
            std::vector<float> m((size_t) n_rows * n_in);
            const auto * traits = ggml_get_type_traits(meta->type);
            if (meta->type == GGML_TYPE_F32) {
                memcpy(m.data(), bytes.data(), m.size() * sizeof(float));
            } else if (traits->to_float) {
                traits->to_float(bytes.data(), m.data(), (int64_t) m.size());
            } else {
                throw std::runtime_error(format("SOLOS: '%s' (%s) has no decoder", it.source.c_str(), ggml_type_name(meta->type)));
            }
            put_matrix(m.data(), n_rows, n_in, it.gdn, it.source);
        } else {
            const llama_solos_weight & w = *it.w;
            const int64_t n_in = it.t->ne[0], n_out = it.t->ne[1];
            if (w.composite == GGML_SOLOS_TRELLIS_TABLE) {
                dw.decode_table(w, [&](const float * rows, int64_t n) {
                    for (int64_t r = 0; r < n; ++r) {
                        put_row(file, rows + r * n_in, n_in, type, ggml_get_name(it.t));
                    }
                });
            } else if (w.composite != 0) {
                std::vector<float> m((size_t) n_out * n_in);
                dw.decode_composite(w, m.data());
                put_matrix(m.data(), n_out, n_in, it.gdn, ggml_get_name(it.t));
            }
            std::vector<float> m(w.composite != 0 ? 0 : (size_t) n_out * n_in);
            if (w.composite != 0) {
                // written above
            } else if (w.kind != llama_solos_weight::EXPERTS) {
                for (const auto & u : w.units) {
                    dw.decode_tile(u, 0, m.data() + (size_t) u.row0 * n_in);
                }
                put_matrix(m.data(), n_out, n_in, it.gdn, ggml_get_name(it.t));
            } else {
                // expert e: part k's rows from the group and slot its map names (llama_solos::build_mm_id)
                std::vector<std::vector<int32_t>> maps;
                maps.push_back([&] { auto b = dw.read(w.handle); return std::vector<int32_t>((int32_t *) b.data(), (int32_t *) (b.data() + b.size())); }());
                for (int k = 1; k < w.n_parts; ++k) {
                    auto b = dw.read(w.name.substr(0, w.name.size() - 7) + format(".p%d.solos.map", k));
                    maps.emplace_back((int32_t *) b.data(), (int32_t *) (b.data() + b.size()));
                }
                std::vector<float> tile;
                for (int64_t e = 0; e < it.t->ne[2]; ++e) {
                    for (int k = 0; k < w.n_parts; ++k) {
                        const int32_t group = maps[k][2 * e], slot = maps[k][2 * e + 1];
                        const llama_solos_unit * unit = nullptr;
                        for (const auto & u : w.units) {
                            unit = (u.part == k && u.params.group == group && u.sub <= 0 && unit == nullptr) ? &u : unit;
                        }
                        if (unit == nullptr || slot < 0 || slot >= unit->params.n_tiles) {
                            throw std::runtime_error(format("SOLOS: expert %d of '%s' names group %d slot %d, which the file lacks",
                                (int) e, w.name.c_str(), group, slot));
                        }
                        if (unit->sub >= 0) {
                            dw.decode_parts_expert(w, *unit, slot, m.data() + (size_t) unit->row0 * n_in);
                        } else {
                            dw.decode_tile(*unit, slot, m.data() + (size_t) unit->row0 * n_in);
                        }
                    }
                    put_matrix(m.data(), n_out, n_in, it.gdn, ggml_get_name(it.t));
                }
            }
        }
        const size_t written = (size_t) file.tellp() - start;
        if (written != ggml_nbytes(it.t)) {
            throw std::runtime_error(format("SOLOS: wrote %zu bytes for '%s', %zu expected", written, ggml_get_name(it.t), ggml_nbytes(it.t)));
        }
        pad(file, GGML_PAD(written, align) - written);
        LLAMA_LOG_INFO("\r%s: %zu / %zu tensors", __func__, ++n_done, items.size());
    }
    LLAMA_LOG_INFO("\n");
    if (!file) {
        throw std::runtime_error(format("SOLOS: writing %s failed", fname_out.c_str()));
    }
}

void llama_solos_quantize(const std::string & fname_in, const std::string & fname_out,
        const std::function<void(const std::string &)> & quantize) {
    const char * type_env = std::getenv("LLAMA_SOLOS_DENSE_TYPE");
    const std::string type_name = type_env ? type_env : "f16";
    const ggml_type type = type_name == "f32" ? GGML_TYPE_F32 : type_name == "bf16" ? GGML_TYPE_BF16 : GGML_TYPE_F16;
    const std::string dense = fname_out + ".solos-dense.gguf";
    const char * keep_env = std::getenv("LLAMA_SOLOS_DENSE_KEEP");
    const bool keep = keep_env != nullptr && strcmp(keep_env, "0") != 0;

    LLAMA_LOG_INFO("%s: %s is a SOLOS GGUF: its weights are decoded to %s in %s, which is then quantized\n",
        __func__, fname_in.c_str(), ggml_type_name(type), dense.c_str());
    try {
        llama_solos_write_dense(fname_in, dense, type);
        quantize(dense);
    } catch (...) {
        if (!keep) {
            std::remove(dense.c_str());   // the temporary file this call wrote
        }
        throw;
    }
    if (!keep) {
        std::remove(dense.c_str());
    }
}
