// -sm row with SOLOS weights (llama-solos.h, "row split"): a matrix is cut into row shards, one per device in the
// proportions of --tensor-split (or of free memory), each shard a tile of its own (the rows of the stored tile, re-cut
// from its bytes) on its device; build_mm runs one SOLOS node per shard on the device that holds it and gathers the
// shards' rows with ggml_concat, as mainline's split matmul gathers each device's rows.
//
// Where the cut may fall, by mode (the tile layouts of ggml-solos.h):
//   - row codecs (NATIVE, AFFINE, AFFINE_GROUPED, CODEBOOK, TCQ): any row; a row's codes and its scales are contiguous.
//   - TRELLIS (EXL3): whole 128-row blocks (the output Hadamard's span); the input-side scales (suh) go to every shard,
//     svh is cut, the 16 x 16 tiles of the shard's rows are gathered for every input tile row.
//   - FTRELLIS: A (out x rank) is cut as an EXL3 matrix; B and its scales go whole to every shard.
//   - SIGN (NanoQuant): U's rows (sign bits and the per-row scale u1); V, the rank scales and v2 go to every shard.
// A tile of EXL3 matrices (file modes 11 and 12: exl3_rows, exl3_parts): every matrix is cut as an EXL3 tile (whole
// 128-row blocks; a matrix of fewer rows goes whole to one device), its shards in row order, so the tile's index reads
// the same stacked rows (by columns: a matrix's shards are joined before the matrices are summed).
// Not cut: ternary tiles (transcoded at load), MIXED_ROWS (a lookup table), reference-flag tiles, experts (mainline's
// split buffer type holds no MUL_MAT_ID weight either), a weight created twice, an n-gram table (lookups).

#include "llama-solos.h"

#include "llama-impl.h"
#include "llama-model-loader.h"
#include "llama-solos-device.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

static int64_t solos_shard_granularity(const ggml_solos_params & p) {
    return (p.mode == GGML_SOLOS_TRELLIS || p.mode == GGML_SOLOS_FTRELLIS) ? 128 : 32;
}

static bool solos_mode_cuttable(int file_mode) {
    switch (file_mode) {
        case GGML_SOLOS_NATIVE: case GGML_SOLOS_AFFINE: case GGML_SOLOS_AFFINE_GROUPED: case GGML_SOLOS_CODEBOOK:
        case GGML_SOLOS_TCQ: case GGML_SOLOS_TRELLIS: case GGML_SOLOS_FTRELLIS: case GGML_SOLOS_SIGN:
            return true;
        default:
            return false;
    }
}

void llama_solos_row_split(llama_solos & solos, const std::vector<ggml_backend_dev_t> & devs, const float * tensor_split) {
    solos.row_split.clear();
    std::vector<ggml_backend_dev_t> gpus;
    std::vector<float> share;
    bool given = false;
    for (size_t i = 0; i < devs.size(); ++i) {
        const auto type = ggml_backend_dev_type(devs[i]);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        gpus.push_back(devs[i]);
        const float s = tensor_split ? tensor_split[i] : 0.0f;
        given = given || s > 0.0f;
        share.push_back(s);
    }
    if (!given) {
        // as mainline's default split: by free memory
        for (size_t i = 0; i < gpus.size(); ++i) {
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(gpus[i], &free, &total);
            share[i] = (float) free;
        }
    }
    float sum = 0.0f;
    for (float s : share) {
        sum += s;
    }
    for (size_t i = 0; i < gpus.size(); ++i) {
        if (share[i] > 0.0f && sum > 0.0f) {
            solos.row_split.emplace_back(gpus[i], share[i] / sum);
        }
    }
}

bool llama_solos_row_cuttable(const llama_solos & solos, const llama_model_loader & ml, const llama_solos_weight & w) {
    if (solos.row_split.size() < 2 || w.kind == llama_solos_weight::EXPERTS || w.composite == GGML_SOLOS_TRELLIS_TABLE) {
        return false;
    }
    if (w.composite != 0) {
        // modes 11 and 12: every stored EXL3 matrix is cut by whole 128-row blocks (llama_solos_make_shards), the
        // shards kept in row order so the index reads the same stacked rows; every device must run them
        for (const auto & u : w.units) {
            for (const auto & [dev, frac] : solos.row_split) {
                if (!llama_solos_dev_runs_unit(dev, w, u, GGML_TYPE_COUNT)) {
                    return false;
                }
            }
        }
        return true;
    }
    for (const auto & u : w.units) {
        if (!solos_mode_cuttable(u.file_mode) || u.params.n_tiles != 1 ||
                u.params.out < 2 * solos_shard_granularity(u.params) ||
                (u.params.mode == GGML_SOLOS_TRELLIS && u.params.out % 128 != 0) ||
                (u.params.mode == GGML_SOLOS_FTRELLIS && u.params.out % 128 != 0)) {
            return false;
        }
        ggml_type native = GGML_TYPE_COUNT;
        if (u.params.mode == GGML_SOLOS_NATIVE) {
            const ggml_tensor * meta = ml.get_tensor_meta((u.base + ".weight").c_str());
            native = meta ? meta->type : GGML_TYPE_COUNT;
        }
        for (const auto & [dev, frac] : solos.row_split) {
            if (!llama_solos_dev_runs_unit(dev, w, u, native)) {
                return false;
            }
        }
    }
    return true;
}

void llama_solos_make_shards(llama_solos_weight & w, const llama_solos & solos) {
    std::vector<llama_solos_unit> shards;
    for (const auto & u : w.units) {
        int64_t g = solos_shard_granularity(u.params);
        if (w.composite != 0 && u.params.out % g != 0) {
            g = u.params.out;   // an EXL3 matrix not of whole 128-row blocks: one shard, whole on one device
        }
        const int64_t out = u.params.out;
        int64_t r0 = 0;
        double  acc = 0.0;
        for (size_t d = 0; d < solos.row_split.size(); ++d) {
            acc += solos.row_split[d].second;
            int64_t r1 = d + 1 == solos.row_split.size() ? out : std::min(out, (int64_t) (acc * out / g + 0.5) * g);
            if (r1 <= r0) {
                continue;
            }
            llama_solos_unit s = u;
            s.params.out = (int32_t) (r1 - r0);
            s.row0       = u.row0 + (uint32_t) r0;
            s.shard_r0   = r0;
            s.shard_of   = u.params;
            s.buft       = ggml_backend_dev_buffer_type(solos.row_split[d].first);
            s.base       = u.base;
            for (auto & t : s.payload) {
                t = nullptr;
            }
            s.scales = nullptr;
            s.extra  = nullptr;
            shards.push_back(std::move(s));
            r0 = r1;
        }
    }
    w.units = std::move(shards);
}

// bits [b0, b0 + n) of a most-significant-bit-first stream, to the start of `dst`
static void solos_copy_bits(const uint8_t * src, int64_t b0, int64_t n, uint8_t * dst) {
    if (b0 % 8 == 0) {
        memcpy(dst, src + b0 / 8, (size_t) (n + 7) / 8);
        return;
    }
    memset(dst, 0, (size_t) (n + 7) / 8);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t j = b0 + i;
        if ((src[j >> 3] >> (7 - (j & 7))) & 1) {
            dst[i >> 3] |= (uint8_t) (0x80 >> (i & 7));
        }
    }
}

// the 16 x 16 tiles of output rows [r0, r1) of an EXL3 matrix (tile index tk * (out / 16) + tn, 16 K words each)
static std::vector<uint8_t> solos_cut_trellis(const uint8_t * src, int64_t out, int64_t in, int k2, int64_t r0, int64_t r1) {
    const int64_t tile = 16 * (int64_t) k2;   // bytes: 8 k2 uint16 words
    const int64_t tn_count = out / 16, tn0 = r0 / 16, tn1 = r1 / 16;
    std::vector<uint8_t> dst((size_t) ((in / 16) * (tn1 - tn0) * tile));
    for (int64_t tk = 0; tk < in / 16; ++tk) {
        memcpy(dst.data() + tk * (tn1 - tn0) * tile, src + (tk * tn_count + tn0) * tile, (size_t) ((tn1 - tn0) * tile));
    }
    return dst;
}

// suh (n_in) whole, svh rows [r0, r1)
static std::vector<uint8_t> solos_cut_hadamard_scales(const uint8_t * src, int64_t n_in, int64_t r0, int64_t r1) {
    const size_t h = sizeof(ggml_fp16_t);
    std::vector<uint8_t> dst((size_t) (n_in + r1 - r0) * h);
    memcpy(dst.data(), src, (size_t) n_in * h);
    memcpy(dst.data() + n_in * h, src + (n_in + r0) * h, (size_t) (r1 - r0) * h);
    return dst;
}

void llama_solos_cut_rows(const ggml_solos_params & full, ggml_type native,
        const std::vector<std::vector<uint8_t>> & payload, const std::vector<uint8_t> & scales, int64_t r0, int64_t r1,
        std::vector<std::vector<uint8_t>> & out_payload, std::vector<uint8_t> & out_scales) {
    out_payload.assign(payload.size(), std::vector<uint8_t>());
    out_scales.clear();
    const int64_t out = full.out, in = full.in, n = r1 - r0;
    switch (full.mode) {
        case GGML_SOLOS_TRELLIS:
            out_payload[0] = solos_cut_trellis(payload[0].data(), out, in, full.p0, r0, r1);
            out_scales     = solos_cut_hadamard_scales(scales.data(), in, r0, r1);
            return;
        case GGML_SOLOS_FTRELLIS: {
            ggml_solos_params a;
            if (!ggml_solos_ftrellis_factor_params(&full, 1, &a)) {
                throw std::runtime_error("SOLOS: a Factored Trellis tile with no A factor");
            }
            out_payload[0] = payload[0];                                                         // B whole
            out_payload[1] = solos_cut_trellis(payload[1].data(), out, a.in, a.p0, r0, r1);      // A's rows
            out_payload[2] = solos_cut_hadamard_scales(payload[2].data(), a.in, r0, r1);         // A's scales
            out_scales     = scales;                                                             // B's scales whole
            return;
        }
        case GGML_SOLOS_SIGN: {
            const int64_t rank = full.p0, set = out + 2 * rank + in;
            const size_t  h    = sizeof(ggml_fp16_t);
            const int sets = full.p1 ? 2 : 1;
            out_scales.resize((size_t) sets * (n + 2 * rank + in) * h);
            for (int s = 0; s < sets; ++s) {
                out_payload[2 * s] = payload[2 * s];                                              // sign(V) whole
                out_payload[2 * s + 1].resize((size_t) (n * rank + 7) / 8);
                solos_copy_bits(payload[2 * s + 1].data(), r0 * rank, n * rank, out_payload[2 * s + 1].data());
                uint8_t *       dst = out_scales.data() + s * (n + 2 * rank + in) * h;
                const uint8_t * src = scales.data() + s * set * h;
                memcpy(dst, src + r0 * h, (size_t) n * h);                                         // u1 rows
                memcpy(dst + n * h, src + out * h, (size_t) (2 * rank + in) * h);                  // mid, v2 whole
            }
            return;
        }
        default: {
            // a row codec: a row's codes and its scales are contiguous (the tile's bytes are linear in its rows)
            ggml_solos_params one = full;
            one.out = 1;
            int64_t row_payload[GGML_SOLOS_MAX_PAYLOAD], row_scales = 0;
            int64_t all_payload[GGML_SOLOS_MAX_PAYLOAD], all_scales = 0;
            if (!ggml_solos_tile_bytes(&one, native, row_payload, &row_scales) ||
                    !ggml_solos_tile_bytes(&full, native, all_payload, &all_scales) ||
                    all_payload[0] != out * row_payload[0] || all_scales != out * row_scales ||
                    (int64_t) payload[0].size() != all_payload[0] || (int64_t) scales.size() != all_scales) {
                throw std::runtime_error(format("SOLOS: a %s tile of %d x %d cannot be cut by rows",
                    ggml_solos_mode_name(full.mode), full.out, full.in));
            }
            out_payload[0].assign(payload[0].begin() + r0 * row_payload[0], payload[0].begin() + r1 * row_payload[0]);
            if (row_scales > 0) {
                out_scales.assign(scales.begin() + r0 * row_scales, scales.begin() + r1 * row_scales);
            }
            return;
        }
    }
}

// the file tensors a unit's payload slots read, in slot order (as llama_solos_load_tensors takes them)
std::vector<std::string> llama_solos_payload_names(const llama_solos_unit & u) {
    if (!u.pname.empty()) {
        return { u.pname };   // one EXL3 matrix of a tile of file mode 11 to 13
    }
    switch (u.file_mode) {
        case GGML_SOLOS_SIGN:
            return u.params.p1 ? std::vector<std::string>{ u.base + ".weight", u.base + ".solos.u", u.base + ".solos.rv", u.base + ".solos.ru" }
                               : std::vector<std::string>{ u.base + ".weight", u.base + ".solos.u" };
        case GGML_SOLOS_FTRELLIS:
            return { u.base + ".weight", u.base + ".solos.a", u.base + ".solos.scales_a" };
        default:
            return { u.base + ".weight" };
    }
}

std::string llama_solos_scales_name(const llama_solos_unit & u) {
    return u.sname.empty() ? u.base + ".solos.scales" : u.sname;
}

void llama_solos_fill_shard(llama_model_loader & ml, const llama_solos_unit & shard) {
    const auto names = llama_solos_payload_names(shard);
    std::vector<std::vector<uint8_t>> payload;
    for (const auto & name : names) {
        payload.push_back(llama_solos_read_tensor(ml, name));
    }
    const std::string sname = llama_solos_scales_name(shard);
    const bool has_scales = ml.get_tensor_meta(sname.c_str()) != nullptr;
    const std::vector<uint8_t> scales = has_scales ? llama_solos_read_tensor(ml, sname) : std::vector<uint8_t>();
    const ggml_type native = shard.params.mode == GGML_SOLOS_NATIVE ? ml.get_tensor_meta((shard.base + ".weight").c_str())->type : GGML_TYPE_COUNT;

    std::vector<std::vector<uint8_t>> cut_payload;
    std::vector<uint8_t> cut_scales;
    llama_solos_cut_rows(shard.shard_of, native, payload, scales, shard.shard_r0, shard.shard_r0 + shard.params.out, cut_payload, cut_scales);

    for (size_t i = 0; i < cut_payload.size(); ++i) {
        if (cut_payload[i].size() != ggml_nbytes(shard.payload[i])) {
            throw std::runtime_error(format("SOLOS: shard of '%s' payload %d: %zu bytes cut, %zu held", shard.base.c_str(),
                (int) i, cut_payload[i].size(), ggml_nbytes(shard.payload[i])));
        }
        ggml_backend_tensor_set(shard.payload[i], cut_payload[i].data(), 0, cut_payload[i].size());
    }
    if (shard.scales != nullptr) {
        if (cut_scales.size() != ggml_nbytes(shard.scales)) {
            throw std::runtime_error(format("SOLOS: shard of '%s': %zu scale bytes cut, %zu held", shard.base.c_str(),
                cut_scales.size(), ggml_nbytes(shard.scales)));
        }
        ggml_backend_tensor_set(shard.scales, cut_scales.data(), 0, cut_scales.size());
    }
}
