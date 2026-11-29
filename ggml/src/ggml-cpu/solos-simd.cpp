// The SOLOS kernels of the CPU backend, vectorized (see solos-simd.h for what each one guarantees).
//
// This file is compiled with floating-point contraction OFF (ggml-cpu/CMakeLists.txt): a multiply followed by an add
// stays two operations unless the code says _mm256_fmadd_ps, because the kernels that promise the reference's bits
// depend on it (the reference, ggml-solos.c, is built without FMA).

#include "solos-simd.h"

#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"

#include <cstring>

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)

#include <immintrin.h>

bool ggml_solos_simd_available(void) {
    return true;
}

// ---- small helpers -------------------------------------------------------------------------------------------------

// fp16 bits -> float through F16C's vcvtph2ps (exact). Not _cvtsh_ss: MSVC does not have it (2026-11-28, the
// Windows release build).
static inline float solos_cvtsh(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}

static inline float solos_f16(const uint8_t * p, int64_t i) {
    uint16_t h;
    memcpy(&h, p + 2 * i, sizeof(h));
    return solos_cvtsh(h);                                    // exact, as ggml_fp16_to_fp32
}

static inline float solos_f32(const uint8_t * p, int64_t i) {
    float f;
    memcpy(&f, p + 4 * i, sizeof(f));
    return f;
}

static inline int64_t solos_pad8(int64_t n) {
    return (n + 7) & ~(int64_t) 7;
}

static inline float solos_hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// The columns of one cache-sized block: x of `in` floats each, about 192 KB together.
#define SOLOS_MAX_COL_BLOCK 96
static inline int64_t solos_col_block(int64_t in) {
    int64_t cb = 49152 / (in > 0 ? in : 1);
    cb = cb < 6 ? 6 : cb > SOLOS_MAX_COL_BLOCK ? SOLOS_MAX_COL_BLOCK : cb;
    return cb - cb % 3;
}

// ---- k-bit codes -> 8 x int32 --------------------------------------------------------------------------------------
// A row is k-bit codes, least significant bit first (int_affine._pack_codes). Eight codes are k bytes: the bytes are
// broadcast to both halves, each lane takes the two bytes that hold its code, shifts and masks.

struct solos_unpack {
    __m256i shuf;
    __m256i shift;
    __m256i mask;
};

struct solos_unpack_tables {
    solos_unpack bits[9];
    solos_unpack_tables() {
        for (int k = 1; k <= 8; ++k) {
            alignas(32) uint8_t shuf[32];
            alignas(32) int32_t shift[8];
            for (int j = 0; j < 8; ++j) {
                const int bit = j * k, byte = bit >> 3;
                uint8_t * s = shuf + (j < 4 ? 4 * j : 16 + 4 * (j - 4));
                s[0] = (uint8_t) byte;
                s[1] = (uint8_t) (byte + 1 < 8 ? byte + 1 : 0x80);
                s[2] = 0x80;
                s[3] = 0x80;
                shift[j] = bit & 7;
            }
            bits[k].shuf  = _mm256_load_si256((const __m256i *) shuf);
            bits[k].shift = _mm256_load_si256((const __m256i *) shift);
            bits[k].mask  = _mm256_set1_epi32((1 << k) - 1);
        }
    }
};

static const solos_unpack & solos_unpack_for(int bits) {
    static const solos_unpack_tables tables;
    return tables.bits[bits];
}

// eight codes from p; `end` is the end of the tile's codes (the load is 8 bytes, a row's last ones may be fewer)
static inline __m256i solos_codes8(const uint8_t * p, const uint8_t * end, const solos_unpack & t) {
    __m128i v;
    if (p + 16 <= end) {
        v = _mm_loadu_si128((const __m128i *) p);           // a 16-byte load folds into the broadcast
    } else if (p + 8 <= end) {
        v = _mm_loadl_epi64((const __m128i *) p);
    } else {
        uint8_t tmp[8] = { 0 };
        if (p < end) {
            memcpy(tmp, p, (size_t) (end - p));
        }
        v = _mm_loadl_epi64((const __m128i *) tmp);
    }
    const __m256i s = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(v), t.shuf);
    return _mm256_and_si256(_mm256_srlv_epi32(s, t.shift), t.mask);
}

// dst[j] = weight(codes of columns j .. j + 7, j) for the whole row
template <typename F>
static inline void solos_unpack_row(const uint8_t * row, const uint8_t * end, int bits, int64_t in, float * dst, F && weight) {
    const solos_unpack & t = solos_unpack_for(bits);
    const int64_t n8 = in & ~(int64_t) 7;
    int64_t j = 0;
    for (; j < n8; j += 8, row += bits) {
        _mm256_storeu_ps(dst + j, weight(solos_codes8(row, end, t), j));
    }
    if (j < in) {
        float tmp[8];
        _mm256_storeu_ps(tmp, weight(solos_codes8(row, end, t), j));
        memcpy(dst + j, tmp, (size_t) (in - j) * sizeof(float));
    }
}

// ---- row modes: one row --------------------------------------------------------------------------------------------

void ggml_solos_simd_decode_row(const struct ggml_solos_tile * t, int64_t r, float * dst) {
    const int64_t in = t->in;
    switch (t->mode) {
        case GGML_SOLOS_NATIVE: {
            const uint8_t * row = t->payload[0] + r * ggml_row_size(t->native_type, in);
            if (t->native_type == GGML_TYPE_F32) {
                memcpy(dst, row, (size_t) in * sizeof(float));
            } else if (t->native_type == GGML_TYPE_F16) {
                ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) row, dst, in);
            } else {
                ggml_solos_decode_row(t, r, dst);            // the type's own to_float
            }
        } return;
        case GGML_SOLOS_AFFINE: {
            const int bits = t->p0;
            if (bits < 2 || bits > 8) {
                break;
            }
            const int64_t rb = ggml_solos_code_row_bytes(in, bits);
            const __m256 scale = _mm256_set1_ps(solos_f32(t->scales, 2 * r));
            const __m256 zero  = _mm256_set1_ps(solos_f32(t->scales, 2 * r + 1));
            solos_unpack_row(t->payload[0] + r * rb, t->payload[0] + t->out * rb, bits, in, dst,
                [&](__m256i c, int64_t) { return _mm256_mul_ps(scale, _mm256_sub_ps(_mm256_cvtepi32_ps(c), zero)); });
        } return;
        case GGML_SOLOS_CODEBOOK: {
            const int bits = t->p0;
            if (bits < 2 || bits > 4) {
                break;
            }
            const int64_t rb = ggml_solos_code_row_bytes(in, bits);
            const __m256i cb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) t->extra));
            const __m256 scale = _mm256_set1_ps(solos_f16(t->scales, r));
            solos_unpack_row(t->payload[0] + r * rb, t->payload[0] + t->out * rb, bits, in, dst,
                [&](__m256i c, int64_t) {
                    // byte 0 of every lane becomes codebook[code]; the shifts sign-extend it
                    const __m256i v = _mm256_srai_epi32(_mm256_slli_epi32(_mm256_shuffle_epi8(cb, c), 24), 24);
                    return _mm256_mul_ps(scale, _mm256_cvtepi32_ps(v));
                });
        } return;
        case GGML_SOLOS_ROWLUT: {
            const int64_t rb = ggml_solos_code_row_bytes(in, 2);
            const float lo = solos_f32(t->scales, 2 * r), hi = solos_f32(t->scales, 2 * r + 1);
            const __m256 lut = _mm256_setr_ps(0.0f, lo, hi, 0.0f, 0.0f, lo, hi, 0.0f);
            solos_unpack_row(t->payload[0] + r * rb, t->payload[0] + t->out * rb, 2, in, dst,
                [&](__m256i c, int64_t) { return _mm256_permutevar_ps(lut, c); });
        } return;
        case GGML_SOLOS_AFFINE_GROUPED: {
            const int bits = t->p0;
            const int64_t g = t->p1;
            if (bits < 2 || bits > 8 || g < 8 || (g & (g - 1)) != 0) {
                break;                                      // the group sizes of solos.gspec are 8 .. 256, powers of two
            }
            const int64_t n_groups = (in + g - 1) / g;
            const int64_t rb = ggml_solos_code_row_bytes(in, bits);
            const uint8_t * sp = t->scales + r * n_groups * 4;   // (scale, zero) fp16 pairs of this row
            int log2g = 3;
            while (((int64_t) 1 << log2g) < g) {
                ++log2g;
            }
            int64_t cur = -1;
            __m256 scale = _mm256_setzero_ps(), zero = _mm256_setzero_ps();
            solos_unpack_row(t->payload[0] + r * rb, t->payload[0] + t->out * rb, bits, in, dst,
                [&](__m256i c, int64_t j) {
                    const int64_t grp = j >> log2g;
                    if (grp != cur) {
                        cur   = grp;
                        scale = _mm256_set1_ps(solos_f16(sp, 2 * grp));
                        zero  = _mm256_set1_ps(solos_f16(sp, 2 * grp + 1));
                    }
                    return _mm256_mul_ps(scale, _mm256_sub_ps(_mm256_cvtepi32_ps(c), zero));
                });
        } return;
        case GGML_SOLOS_TCQ: {
            const int64_t rb = ggml_solos_code_row_bytes(in, 4);
            const __m256 tlo = _mm256_loadu_ps((const float *) t->extra);
            const __m256 thi = _mm256_loadu_ps((const float *) t->extra + 8);
            const __m256 s = _mm256_set1_ps(solos_f32(t->scales, r));
            solos_unpack_row(t->payload[0] + r * rb, t->payload[0] + t->out * rb, 4, in, dst,
                [&](__m256i c, int64_t) {
                    const __m256 lo = _mm256_permutevar8x32_ps(tlo, c);
                    const __m256 hi = _mm256_permutevar8x32_ps(thi, c);
                    const __m256 w = _mm256_blendv_ps(lo, hi, _mm256_castsi256_ps(_mm256_slli_epi32(c, 28)));
                    return _mm256_mul_ps(w, s);
                });
        } return;
        default:
            break;
    }
    ggml_solos_decode_row(t, r, dst);                        // a parameter outside the vector paths
}

// ---- a block of decoded rows times a block of columns -------------------------------------------------------------
// y[c][r0 + i] = sum_j w[i * ws + j] x[c][j] for i < n_rows, c < n_cols. Four rows by three columns at a time: twelve
// 8-wide FMA accumulators, every load used four or three times.

static void solos_gemm(
        const float * w, int64_t ws, int64_t n_rows, int64_t in,
        const float * const * x, float * const * y, int64_t n_cols, int64_t r0) {
    const int64_t n8 = in & ~(int64_t) 7;
    int64_t i = 0;
    for (; i + 4 <= n_rows; i += 4) {
        const float * w0 = w + i * ws;
        const float * w1 = w0 + ws;
        const float * w2 = w1 + ws;
        const float * w3 = w2 + ws;
        int64_t c = 0;
        for (; c + 3 <= n_cols; c += 3) {
            const float * xa = x[c];
            const float * xb = x[c + 1];
            const float * xc = x[c + 2];
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            __m256 b0 = a0, b1 = a0, b2 = a0, b3 = a0;
            __m256 c0 = a0, c1 = a0, c2 = a0, c3 = a0;
            for (int64_t j = 0; j < n8; j += 8) {
                const __m256 va = _mm256_loadu_ps(xa + j);
                const __m256 vb = _mm256_loadu_ps(xb + j);
                const __m256 vc = _mm256_loadu_ps(xc + j);
                const __m256 u0 = _mm256_loadu_ps(w0 + j);
                const __m256 u1 = _mm256_loadu_ps(w1 + j);
                const __m256 u2 = _mm256_loadu_ps(w2 + j);
                const __m256 u3 = _mm256_loadu_ps(w3 + j);
                a0 = _mm256_fmadd_ps(u0, va, a0);
                a1 = _mm256_fmadd_ps(u1, va, a1);
                a2 = _mm256_fmadd_ps(u2, va, a2);
                a3 = _mm256_fmadd_ps(u3, va, a3);
                b0 = _mm256_fmadd_ps(u0, vb, b0);
                b1 = _mm256_fmadd_ps(u1, vb, b1);
                b2 = _mm256_fmadd_ps(u2, vb, b2);
                b3 = _mm256_fmadd_ps(u3, vb, b3);
                c0 = _mm256_fmadd_ps(u0, vc, c0);
                c1 = _mm256_fmadd_ps(u1, vc, c1);
                c2 = _mm256_fmadd_ps(u2, vc, c2);
                c3 = _mm256_fmadd_ps(u3, vc, c3);
            }
            float s[12] = { solos_hsum(a0), solos_hsum(a1), solos_hsum(a2), solos_hsum(a3),
                            solos_hsum(b0), solos_hsum(b1), solos_hsum(b2), solos_hsum(b3),
                            solos_hsum(c0), solos_hsum(c1), solos_hsum(c2), solos_hsum(c3) };
            for (int64_t j = n8; j < in; ++j) {
                const float wj[4] = { w0[j], w1[j], w2[j], w3[j] };
                for (int q = 0; q < 4; ++q) {
                    s[q]     += wj[q] * xa[j];
                    s[4 + q] += wj[q] * xb[j];
                    s[8 + q] += wj[q] * xc[j];
                }
            }
            memcpy(y[c]     + r0 + i, s,     4 * sizeof(float));
            memcpy(y[c + 1] + r0 + i, s + 4, 4 * sizeof(float));
            memcpy(y[c + 2] + r0 + i, s + 8, 4 * sizeof(float));
        }
        for (; c < n_cols; ++c) {
            const float * xa = x[c];
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            __m256 b0 = a0, b1 = a0, b2 = a0, b3 = a0;
            int64_t j = 0;
            for (; j + 16 <= n8; j += 16) {
                const __m256 va = _mm256_loadu_ps(xa + j);
                const __m256 vb = _mm256_loadu_ps(xa + j + 8);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + j), va, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + j), va, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + j), va, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + j), va, a3);
                b0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + j + 8), vb, b0);
                b1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + j + 8), vb, b1);
                b2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + j + 8), vb, b2);
                b3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + j + 8), vb, b3);
            }
            for (; j < n8; j += 8) {
                const __m256 va = _mm256_loadu_ps(xa + j);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + j), va, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + j), va, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + j), va, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + j), va, a3);
            }
            float s[4] = { solos_hsum(_mm256_add_ps(a0, b0)), solos_hsum(_mm256_add_ps(a1, b1)),
                           solos_hsum(_mm256_add_ps(a2, b2)), solos_hsum(_mm256_add_ps(a3, b3)) };
            for (; j < in; ++j) {
                s[0] += w0[j] * xa[j];
                s[1] += w1[j] * xa[j];
                s[2] += w2[j] * xa[j];
                s[3] += w3[j] * xa[j];
            }
            memcpy(y[c] + r0 + i, s, 4 * sizeof(float));
        }
    }
    for (; i < n_rows; ++i) {
        const float * w0 = w + i * ws;
        for (int64_t c = 0; c < n_cols; ++c) {
            const float * xa = x[c];
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            int64_t j = 0;
            for (; j + 32 <= n8; j += 32) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + j),      _mm256_loadu_ps(xa + j),      a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + j + 8),  _mm256_loadu_ps(xa + j + 8),  a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + j + 16), _mm256_loadu_ps(xa + j + 16), a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + j + 24), _mm256_loadu_ps(xa + j + 24), a3);
            }
            for (; j < n8; j += 8) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + j), _mm256_loadu_ps(xa + j), a0);
            }
            float s = solos_hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
            for (; j < in; ++j) {
                s += w0[j] * xa[j];
            }
            y[c][r0 + i] = s;
        }
    }
}

// ---- row modes -----------------------------------------------------------------------------------------------------

#define SOLOS_ROW_BLOCK 8

void ggml_solos_simd_rows(
        const struct ggml_solos_tile * t,
        const float * const * x, float * const * y, int64_t n_cols,
        int64_t r0, int64_t r1,
        float * scratch) {
    const int64_t in = t->in;
    const int64_t ws = solos_pad8(in);
    const int64_t rows = in <= 1024 ? SOLOS_ROW_BLOCK : 4;   // the decoded block stays in the first-level cache
    const int64_t cb = solos_col_block(in);
    const bool in_place = t->mode == GGML_SOLOS_NATIVE && t->native_type == GGML_TYPE_F32;
    for (int64_t c0 = 0; c0 < n_cols; c0 += cb) {
        const int64_t nc = n_cols - c0 < cb ? n_cols - c0 : cb;
        for (int64_t r = r0; r < r1; r += rows) {
            const int64_t nr = r1 - r < rows ? r1 - r : rows;
            if (in_place) {
                solos_gemm((const float *) t->payload[0] + r * in, in, nr, in, x + c0, y + c0, nc, r);
                continue;
            }
            for (int64_t i = 0; i < nr; ++i) {
                ggml_solos_simd_decode_row(t, r + i, scratch + i * ws);
            }
            solos_gemm(scratch, ws, nr, in, x + c0, y + c0, nc, r);
        }
    }
}

// ---- NanoQuant -----------------------------------------------------------------------------------------------------
// A sign row is `n` bits, most significant bit first (numpy.packbits); 1 means +1. Eight bits become eight sign
// flips: the byte goes to the top byte of every lane, lane j shifts its bit (7 - j) into the sign position.

static inline __m256 solos_flip8(__m256i top_byte) {
    const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i sign = _mm256_set1_epi32((int) 0x80000000u);
    return _mm256_castsi256_ps(_mm256_andnot_si256(_mm256_sllv_epi32(top_byte, lane), sign));   // set where the bit is clear
}

static inline __m256i solos_byte_to_top(__m256i word, int i) {
    const __m256i sel = _mm256_setr_epi8(
        -128, -128, -128, (char) i, -128, -128, -128, (char) i, -128, -128, -128, (char) i, -128, -128, -128, (char) i,
        -128, -128, -128, (char) i, -128, -128, -128, (char) i, -128, -128, -128, (char) i, -128, -128, -128, (char) i);
    return _mm256_shuffle_epi8(word, sel);
}

static inline int solos_sign_bit(const uint8_t * bits, int64_t i) {
    return (bits[i >> 3] >> (7 - (i & 7))) & 1;
}

// sum over j < n of (bit j ? v[j] : -v[j]); the bits start at a byte
static float solos_signdot1(const uint8_t * bits, int64_t n, const float * v) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    int64_t j = 0;
    for (; j + 32 <= n; j += 32) {
        uint32_t u;
        memcpy(&u, bits + (j >> 3), sizeof(u));
        const __m256i word = _mm256_set1_epi32((int) u);
        a0 = _mm256_add_ps(a0, _mm256_xor_ps(_mm256_loadu_ps(v + j),      solos_flip8(solos_byte_to_top(word, 0))));
        a1 = _mm256_add_ps(a1, _mm256_xor_ps(_mm256_loadu_ps(v + j + 8),  solos_flip8(solos_byte_to_top(word, 1))));
        a2 = _mm256_add_ps(a2, _mm256_xor_ps(_mm256_loadu_ps(v + j + 16), solos_flip8(solos_byte_to_top(word, 2))));
        a3 = _mm256_add_ps(a3, _mm256_xor_ps(_mm256_loadu_ps(v + j + 24), solos_flip8(solos_byte_to_top(word, 3))));
    }
    for (; j + 8 <= n; j += 8) {
        const __m256i top = _mm256_set1_epi32((int) ((uint32_t) bits[j >> 3] << 24));
        a0 = _mm256_add_ps(a0, _mm256_xor_ps(_mm256_loadu_ps(v + j), solos_flip8(top)));
    }
    float tail = 0.0f;
    for (; j < n; ++j) {
        tail += solos_sign_bit(bits, j) ? v[j] : -v[j];
    }
    return solos_hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) + tail;
}

// the same for four vectors at once: the flips are built once per 32 bits
static void solos_signdot4(const uint8_t * bits, int64_t n, const float * const * v, float * out) {
    const float * v0 = v[0];
    const float * v1 = v[1];
    const float * v2 = v[2];
    const float * v3 = v[3];
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    __m256 b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    int64_t j = 0;
    for (; j + 32 <= n; j += 32) {
        uint32_t u;
        memcpy(&u, bits + (j >> 3), sizeof(u));
        const __m256i word = _mm256_set1_epi32((int) u);
        const __m256 f0 = solos_flip8(solos_byte_to_top(word, 0));
        const __m256 f1 = solos_flip8(solos_byte_to_top(word, 1));
        const __m256 f2 = solos_flip8(solos_byte_to_top(word, 2));
        const __m256 f3 = solos_flip8(solos_byte_to_top(word, 3));
        a0 = _mm256_add_ps(a0, _mm256_xor_ps(_mm256_loadu_ps(v0 + j),      f0));
        b0 = _mm256_add_ps(b0, _mm256_xor_ps(_mm256_loadu_ps(v0 + j + 8),  f1));
        a0 = _mm256_add_ps(a0, _mm256_xor_ps(_mm256_loadu_ps(v0 + j + 16), f2));
        b0 = _mm256_add_ps(b0, _mm256_xor_ps(_mm256_loadu_ps(v0 + j + 24), f3));
        a1 = _mm256_add_ps(a1, _mm256_xor_ps(_mm256_loadu_ps(v1 + j),      f0));
        b1 = _mm256_add_ps(b1, _mm256_xor_ps(_mm256_loadu_ps(v1 + j + 8),  f1));
        a1 = _mm256_add_ps(a1, _mm256_xor_ps(_mm256_loadu_ps(v1 + j + 16), f2));
        b1 = _mm256_add_ps(b1, _mm256_xor_ps(_mm256_loadu_ps(v1 + j + 24), f3));
        a2 = _mm256_add_ps(a2, _mm256_xor_ps(_mm256_loadu_ps(v2 + j),      f0));
        b2 = _mm256_add_ps(b2, _mm256_xor_ps(_mm256_loadu_ps(v2 + j + 8),  f1));
        a2 = _mm256_add_ps(a2, _mm256_xor_ps(_mm256_loadu_ps(v2 + j + 16), f2));
        b2 = _mm256_add_ps(b2, _mm256_xor_ps(_mm256_loadu_ps(v2 + j + 24), f3));
        a3 = _mm256_add_ps(a3, _mm256_xor_ps(_mm256_loadu_ps(v3 + j),      f0));
        b3 = _mm256_add_ps(b3, _mm256_xor_ps(_mm256_loadu_ps(v3 + j + 8),  f1));
        a3 = _mm256_add_ps(a3, _mm256_xor_ps(_mm256_loadu_ps(v3 + j + 16), f2));
        b3 = _mm256_add_ps(b3, _mm256_xor_ps(_mm256_loadu_ps(v3 + j + 24), f3));
    }
    for (; j + 8 <= n; j += 8) {
        const __m256 f = solos_flip8(_mm256_set1_epi32((int) ((uint32_t) bits[j >> 3] << 24)));
        a0 = _mm256_add_ps(a0, _mm256_xor_ps(_mm256_loadu_ps(v0 + j), f));
        a1 = _mm256_add_ps(a1, _mm256_xor_ps(_mm256_loadu_ps(v1 + j), f));
        a2 = _mm256_add_ps(a2, _mm256_xor_ps(_mm256_loadu_ps(v2 + j), f));
        a3 = _mm256_add_ps(a3, _mm256_xor_ps(_mm256_loadu_ps(v3 + j), f));
    }
    float tail[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (; j < n; ++j) {
        const int bit = solos_sign_bit(bits, j);
        tail[0] += bit ? v0[j] : -v0[j];
        tail[1] += bit ? v1[j] : -v1[j];
        tail[2] += bit ? v2[j] : -v2[j];
        tail[3] += bit ? v3[j] : -v3[j];
    }
    out[0] = solos_hsum(_mm256_add_ps(a0, b0)) + tail[0];
    out[1] = solos_hsum(_mm256_add_ps(a1, b1)) + tail[1];
    out[2] = solos_hsum(_mm256_add_ps(a2, b2)) + tail[2];
    out[3] = solos_hsum(_mm256_add_ps(a3, b3)) + tail[3];
}

// `n` bits starting at bit `bit0` of a stream, as bytes that start at a byte (a copy in tmp when bit0 is inside a byte)
static inline const uint8_t * solos_sign_row(const uint8_t * bits, int64_t bit0, int64_t n, uint8_t * tmp) {
    const uint8_t * b = bits + (bit0 >> 3);
    const int off = (int) (bit0 & 7);
    if (off == 0) {
        return b;
    }
    const int64_t nbytes = (n + 7) >> 3;
    for (int64_t i = 0; i < nbytes; ++i) {
        uint8_t v = (uint8_t) (b[i] << off);
        if (i * 8 + (8 - off) < n) {                         // the row continues in the next byte
            v |= (uint8_t) (b[i + 1] >> (8 - off));
        }
        tmp[i] = v;
    }
    return tmp;
}

// dots[c] = the sign dot of one row with the vectors v[0 .. nc), nc <= 4
static inline void solos_signdot(const uint8_t * row, int64_t n, const float * const * v, int64_t nc, float * dots) {
    if (nc == 1) {
        dots[0] = solos_signdot1(row, n, v[0]);
        return;
    }
    const float * four[4] = { v[0], v[1], v[nc > 2 ? 2 : 0], v[nc > 3 ? 3 : 0] };
    solos_signdot4(row, n, four, dots);
}

void ggml_solos_simd_sign_stage1(
        const struct ggml_solos_tile * t,
        const float * const * x, int64_t n_cols,
        float * z, int64_t k0, int64_t k1,
        float * scratch) {
    const int64_t out = t->out, in = t->in, rank = t->p0;
    const int64_t zs = ggml_solos_sign_z_size(t);
    const int64_t set_size = out + 2 * rank + in;           // fp16 values per factor pair
    const int n_sets = t->p1 ? 2 : 1;
    const int64_t ws = solos_pad8(in);
    const int64_t n8 = in & ~(int64_t) 7;
    uint8_t * tmp = (uint8_t *) (scratch + 4 * ws);
    for (int s = 0; s < n_sets; ++s) {
        const uint8_t * sv = t->payload[s == 0 ? 0 : 2];
        const uint8_t * u2 = t->scales + 2 * (s * set_size + out);
        const uint8_t * v1 = u2 + 2 * rank;
        const uint8_t * v2 = v1 + 2 * rank;
        for (int64_t c0 = 0; c0 < n_cols; c0 += 4) {
            const int64_t nc = n_cols - c0 < 4 ? n_cols - c0 : 4;
            const float * cols[4];
            for (int64_t i = 0; i < nc; ++i) {               // v2 * x
                float * col = scratch + i * ws;
                const float * xc = x[c0 + i];
                int64_t j = 0;
                for (; j < n8; j += 8) {
                    const __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (v2 + 2 * j)));
                    _mm256_storeu_ps(col + j, _mm256_mul_ps(v, _mm256_loadu_ps(xc + j)));
                }
                for (; j < in; ++j) {
                    col[j] = solos_f16(v2, j) * xc[j];
                }
                cols[i] = col;
            }
            for (int64_t k = k0; k < k1; ++k) {
                float dots[4];
                solos_signdot(solos_sign_row(sv, k * in, in, tmp), in, cols, nc, dots);
                const float mid = solos_f16(v1, k) * solos_f16(u2, k);
                for (int64_t i = 0; i < nc; ++i) {
                    z[(c0 + i) * zs + s * rank + k] = dots[i] * mid;
                }
            }
        }
    }
}

void ggml_solos_simd_sign_stage2(
        const struct ggml_solos_tile * t,
        const float * z, int64_t n_cols,
        float * const * y,
        int64_t r0, int64_t r1,
        float * scratch) {
    const int64_t out = t->out, in = t->in, rank = t->p0;
    const int64_t zs = ggml_solos_sign_z_size(t);
    const int64_t set_size = out + 2 * rank + in;
    const int n_sets = t->p1 ? 2 : 1;
    uint8_t * tmp = (uint8_t *) (scratch + 4 * solos_pad8(in));
    for (int64_t c0 = 0; c0 < n_cols; c0 += 4) {
        const int64_t nc = n_cols - c0 < 4 ? n_cols - c0 : 4;
        for (int64_t r = r0; r < r1; ++r) {
            float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (int s = 0; s < n_sets; ++s) {
                const uint8_t * su = t->payload[s == 0 ? 1 : 3];
                const float u1 = solos_f16(t->scales, s * set_size + r);
                const float * cols[4];
                for (int64_t i = 0; i < nc; ++i) {
                    cols[i] = z + (c0 + i) * zs + s * rank;
                }
                float dots[4];
                solos_signdot(solos_sign_row(su, r * rank, rank, tmp), rank, cols, nc, dots);
                for (int64_t i = 0; i < nc; ++i) {
                    acc[i] += u1 * dots[i];
                }
            }
            for (int64_t i = 0; i < nc; ++i) {
                y[c0 + i][r] = acc[i];
            }
        }
    }
}

// ---- EXL3 ----------------------------------------------------------------------------------------------------------
// One 16 x 16 tile is a ring of 128 * k2 bits (k2 = 2 K): 32-bit words, ring bit 0 the top bit of word 0. Value i of
// the tile is the 16 bits that END at ring position e_i (e_i grows by K bits per value: floor(K), plus one on odd i
// for a half-integer K), through one of three hashes, and it sits at row (t & 3) * 2 + (j & 1) + 8 * ((j >> 1) & 1),
// column (t >> 2) + 8 * (j >> 2) of the tile, t = i >> 3, j = i & 7 (ggml_solos_exl3_tile).
//
// The positions depend on k2 alone, so they are tables: for each group of eight consecutive values, where its 16
// bytes start and how each lane picks and shifts its three bytes. The bytes are read straight from the payload (no
// copy of the tile): only the first one or two groups reach back before bit 0, and they take the tile's last word in
// front of its first twelve bytes. A group's load may run up to 12 bytes past its tile, into the next tile; the last
// tile of a payload is decoded from a padded copy.
//
// Lane j of a decoded group holds value 8 g + j: lanes 0 .. 3 belong to output column c = t >> 2 of the tile and
// input rows 2 u + {0, 1, 8, 9} (u = t & 3), lanes 4 .. 7 to output column c + 8 and the same four rows.
//
// W x is taken in that stream order, with no transpose of the tile:
//   up to SOLOS_EXL3_STREAM_COLS columns   acc[c][m] += group(4 m + u) * X[c][u], X the four input values of the
//                                          group twice (packed once per pass); the eight accumulators of an output
//                                          tile are summed across their halves when the block of 128 rows is done;
//   more columns                           the columns are the vector: Y[o][cols] += w(r, o) * X[r][cols] for each
//                                          weight of the tile, 32 columns to a decode pass, with x transposed once.
// Both walk a block's tiles in storage order (all eight output tiles of one input tile, then the next input tile,
// which is prefetched) and both differ from the reference by rounding only.

#define SOLOS_EXL3_MAX_K2 16
#define SOLOS_EXL3_STREAM_COLS GGML_SOLOS_SIMD_TRELLIS_STREAM_COLS
#define SOLOS_EXL3_COL_BLOCK 32
#define SOLOS_EXL3_PREFETCH_TILES 2

struct solos_exl3_group {
    int32_t base;                                           // byte offset in the tile of the 16 bytes; < 0: wraps
    alignas(32) uint8_t shuf[32];
    alignas(32) int32_t shift[8];
};

struct solos_exl3_table {
    bool ok;
    solos_exl3_group g[32];
};

struct solos_exl3_tables {
    solos_exl3_table k2[SOLOS_EXL3_MAX_K2 + 1];
    solos_exl3_tables() {
        k2[0].ok = false;
        for (int k = 1; k <= SOLOS_EXL3_MAX_K2; ++k) {
            solos_exl3_table & tab = k2[k];
            tab.ok = true;
            const int ka = k / 2;
            const bool half = (k & 1) != 0;
            int start[256];                                 // first bit of window i, counted from the tile's last word
            int e = 0;
            for (int i = 0; i < 256; ++i) {
                e += ka + (half ? ((0xAAAA >> (i & 15)) & 1) : 0);
                start[i] = e + 16;                          // ring bits [e - 16, e), behind a 32-bit prefix
            }
            for (int g = 0; g < 32; ++g) {
                solos_exl3_group & grp = tab.g[g];
                const int base = 4 * ((start[8 * g] >> 3) >> 2);   // in the prefixed stream
                grp.base = base - 4;
                for (int j = 0; j < 8; ++j) {
                    const int a = start[8 * g + j];
                    const int t0 = a >> 3;                  // byte of the most-significant-bit-first stream
                    uint8_t * s = grp.shuf + (j < 4 ? 4 * j : 16 + 4 * (j - 4));
                    for (int b = 0; b < 3; ++b) {
                        const int t = t0 + b;
                        const int raw = 4 * (t >> 2) + 3 - (t & 3) - base;   // the words are little-endian
                        if (raw < 0 || raw > 15) {
                            tab.ok = false;
                        }
                        s[2 - b] = (uint8_t) (raw & 15);
                    }
                    s[3] = 0x80;
                    grp.shift[j] = 8 - (a & 7);
                }
            }
        }
    }
};

static const solos_exl3_table & solos_exl3_table_for(int k2) {
    static const solos_exl3_tables tables;
    return tables.k2[k2 >= 1 && k2 <= SOLOS_EXL3_MAX_K2 ? k2 : 0];
}

static inline __m256 solos_round_f16(__m256 v) {
    return _mm256_cvtph_ps(_mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

// solos_exl3_value of ggml-solos.c on eight 16-bit windows
template <int CODEBOOK>
static inline __m256 solos_exl3_value8(__m256i x) {
    if (CODEBOOK == 2) {
        // mul1: (1024 + the byte sum) * fp16(0x1EEE) + fp16(0xC931), rounded to fp16
        x = _mm256_mullo_epi32(x, _mm256_set1_epi32((int) 0x83DCD12Du));
        const __m256i bsum = _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_set1_epi8(1)), _mm256_set1_epi16(1));
        const __m256 n = _mm256_cvtepi32_ps(_mm256_add_epi32(bsum, _mm256_set1_epi32(1024)));
        const __m256 v = _mm256_add_ps(_mm256_mul_ps(n, _mm256_set1_ps(solos_cvtsh(0x1EEE))), _mm256_set1_ps(solos_cvtsh(0xC931)));
        return solos_round_f16(v);
    }
    if (CODEBOOK == 0) {
        x = _mm256_add_epi32(_mm256_mullo_epi32(x, _mm256_set1_epi32(89226354)), _mm256_set1_epi32(64248484));   // 3inst
    } else {
        x = _mm256_mullo_epi32(x, _mm256_set1_epi32((int) 0xCBAC1FEDu));                                          // mcg
    }
    // Each 16-bit half h of a lane is the fp16 (h & 0x8FFF) ^ 0x3B60: the sign, an exponent field of 12 .. 15 (two
    // free bits) and ten mantissa bits, so +-[0.125, 2) on a grid of 2^-13. Its float32 bits are written directly:
    // sign | 0x3E000000 | ((h & 0xFFF) ^ 0xB60) << 13. An arithmetic shift by 3 puts the twelve bits at 13 .. 24 and
    // leaves the sign at bit 31; one mask keeps both; the xor sets the constant bits. No fp16 conversion.
    const __m256i keep = _mm256_set1_epi32((int) 0x81FFE000u);
    const __m256i bias = _mm256_set1_epi32(0x3F6C0000);
    const __m256 hi = _mm256_castsi256_ps(_mm256_xor_si256(_mm256_and_si256(_mm256_srai_epi32(x, 3), keep), bias));
    const __m256 lo = _mm256_castsi256_ps(_mm256_xor_si256(
        _mm256_and_si256(_mm256_srai_epi32(_mm256_slli_epi32(x, 16), 3), keep), bias));
    const __m256i sum = _mm256_castps_si256(_mm256_add_ps(lo, hi));
    // Rounded to fp16 with integers: drop 13 mantissa bits, ties to even. The sum of the two halves is exact in
    // float32, zero or at least 2^-13, and under 4: a normal fp16 or zero, where this IS the conversion.
    const __m256i tie = _mm256_and_si256(_mm256_srli_epi32(sum, 13), _mm256_set1_epi32(1));
    const __m256i up  = _mm256_add_epi32(_mm256_add_epi32(sum, _mm256_set1_epi32(0x0FFF)), tie);
    return _mm256_castsi256_ps(_mm256_and_si256(up, _mm256_set1_epi32((int) 0xFFFFE000u)));
}

// values 8 g .. 8 g + 7 of the tile at `tile` (nbytes = 16 k2 bytes), lane j the value 8 g + j
template <int CODEBOOK>
static inline __m256 solos_exl3_group8(const uint8_t * tile, size_t nbytes, const solos_exl3_group & grp) {
    __m256i bytes;
    if (grp.base >= 0) {
        bytes = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (tile + grp.base)));   // one load
    } else {
        int32_t last;                                       // the 16 bits before position 0 are its low half
        memcpy(&last, tile + nbytes - 4, sizeof(last));
        bytes = _mm256_broadcastsi128_si256(
            _mm_or_si128(_mm_slli_si128(_mm_loadu_si128((const __m128i *) tile), 4), _mm_cvtsi32_si128(last)));
    }
    const __m256i lanes = _mm256_shuffle_epi8(bytes, _mm256_load_si256((const __m256i *) grp.shuf));
    const __m256i window = _mm256_and_si256(_mm256_srlv_epi32(lanes, _mm256_load_si256((const __m256i *) grp.shift)),
                                            _mm256_set1_epi32(0xFFFF));
    return solos_exl3_value8<CODEBOOK>(window);
}

// the bytes a group load may read past a tile
#define SOLOS_EXL3_OVERREAD 16

// tile[r * 16 + c], r on the input side: the layout of ggml_solos_exl3_tile, from the groups in natural order
static inline void solos_exl3_rows(const __m256 * g, float * tile) {
    for (int u = 0; u < 4; ++u) {
        // lane l of group 4 m + u is row 2 u + (l & 1) + 8 ((l >> 1) & 1), column m + 8 (l >> 2): transpose over m
        const __m256 t0 = _mm256_unpacklo_ps(g[u],      g[4 + u]);
        const __m256 t1 = _mm256_unpackhi_ps(g[u],      g[4 + u]);
        const __m256 t2 = _mm256_unpacklo_ps(g[8 + u],  g[12 + u]);
        const __m256 t3 = _mm256_unpackhi_ps(g[8 + u],  g[12 + u]);
        const __m256 t4 = _mm256_unpacklo_ps(g[16 + u], g[20 + u]);
        const __m256 t5 = _mm256_unpackhi_ps(g[16 + u], g[20 + u]);
        const __m256 t6 = _mm256_unpacklo_ps(g[24 + u], g[28 + u]);
        const __m256 t7 = _mm256_unpackhi_ps(g[24 + u], g[28 + u]);
        const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44);
        const __m256 s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
        const __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44);
        const __m256 s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
        const __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44);
        const __m256 s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
        const __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44);
        const __m256 s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
        // lane l across m = 0 .. 7: l = 0 .. 3 from the low halves, 4 .. 7 from the high halves
        float * r0 = tile + (2 * u) * 16;
        float * r1 = tile + (2 * u + 1) * 16;
        float * r8 = tile + (2 * u + 8) * 16;
        float * r9 = tile + (2 * u + 9) * 16;
        _mm256_storeu_ps(r0,     _mm256_permute2f128_ps(s0, s4, 0x20));
        _mm256_storeu_ps(r1,     _mm256_permute2f128_ps(s1, s5, 0x20));
        _mm256_storeu_ps(r8,     _mm256_permute2f128_ps(s2, s6, 0x20));
        _mm256_storeu_ps(r9,     _mm256_permute2f128_ps(s3, s7, 0x20));
        _mm256_storeu_ps(r0 + 8, _mm256_permute2f128_ps(s0, s4, 0x31));
        _mm256_storeu_ps(r1 + 8, _mm256_permute2f128_ps(s1, s5, 0x31));
        _mm256_storeu_ps(r8 + 8, _mm256_permute2f128_ps(s2, s6, 0x31));
        _mm256_storeu_ps(r9 + 8, _mm256_permute2f128_ps(s3, s7, 0x31));
    }
}

// a tile's bytes where a group load may over-read: the payload itself, or a padded copy of the payload's last tile
struct solos_exl3_source {
    const uint8_t * trellis;
    const uint8_t * last;
    size_t nbytes;
    alignas(32) uint8_t copy[16 * SOLOS_EXL3_MAX_K2 + SOLOS_EXL3_OVERREAD];

    solos_exl3_source(const struct ggml_solos_tile * t) {
        nbytes  = (size_t) 16 * t->p0;
        trellis = t->payload[0];
        last    = trellis + ((size_t) (t->in / 16) * (t->out / 16) - 1) * nbytes;
    }
    inline const uint8_t * at(const uint8_t * tile) {
        if (tile != last) {
            return tile;
        }
        memcpy(copy, tile, nbytes);
        memset(copy + nbytes, 0, SOLOS_EXL3_OVERREAD);
        return copy;
    }
};

template <int CODEBOOK>
static void solos_exl3_tile_as(const struct ggml_solos_tile * t, const solos_exl3_table & tab, int64_t index, float * dst) {
    solos_exl3_source src(t);
    const uint8_t * tile = src.at(src.trellis + (size_t) index * src.nbytes);
    __m256 g[32];
    for (int i = 0; i < 32; ++i) {
        g[i] = solos_exl3_group8<CODEBOOK>(tile, src.nbytes, tab.g[i]);
    }
    solos_exl3_rows(g, dst);
}

bool ggml_solos_simd_exl3_tile(const struct ggml_solos_tile * t, int64_t index, float * dst) {
    const solos_exl3_table & tab = solos_exl3_table_for(t->p0);
    if (!tab.ok) {
        return false;
    }
    switch (t->p1) {
        case 0:  solos_exl3_tile_as<0>(t, tab, index, dst); break;
        case 1:  solos_exl3_tile_as<1>(t, tab, index, dst); break;
        default: solos_exl3_tile_as<2>(t, tab, index, dst); break;
    }
    return true;
}

// in-place 128-point Walsh-Hadamard transform, not normalized: the butterflies of solos_fwht128, eight at a time
static inline void solos_fwht128(float * v) {
    __m256 a[16];
    for (int i = 0; i < 16; ++i) {
        __m256 x = _mm256_loadu_ps(v + 8 * i);
        __m256 t = _mm256_permute_ps(x, _MM_SHUFFLE(2, 3, 0, 1));
        x = _mm256_blend_ps(_mm256_add_ps(x, t), _mm256_sub_ps(t, x), 0xAA);
        t = _mm256_permute_ps(x, _MM_SHUFFLE(1, 0, 3, 2));
        x = _mm256_blend_ps(_mm256_add_ps(x, t), _mm256_sub_ps(t, x), 0xCC);
        t = _mm256_permute2f128_ps(x, x, 0x01);
        a[i] = _mm256_blend_ps(_mm256_add_ps(x, t), _mm256_sub_ps(t, x), 0xF0);
    }
    for (int len = 1; len < 16; len <<= 1) {
        for (int i = 0; i < 16; i += len << 1) {
            for (int j = i; j < i + len; ++j) {
                const __m256 p = a[j];
                const __m256 q = a[j + len];
                a[j]       = _mm256_add_ps(p, q);
                a[j + len] = _mm256_sub_ps(p, q);
            }
        }
    }
    for (int i = 0; i < 16; ++i) {
        _mm256_storeu_ps(v + 8 * i, a[i]);
    }
}

// the same butterflies on 128 rows of `w` floats (w a multiple of 8): row j is v + j * w, one column per lane
static inline void solos_fwht128_rows(float * v, int64_t w) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += len << 1) {
            for (int j = i; j < i + len; ++j) {
                float * p = v + j * w;
                float * q = v + (j + len) * w;
                for (int64_t c = 0; c < w; c += 8) {
                    const __m256 a = _mm256_loadu_ps(p + c);
                    const __m256 b = _mm256_loadu_ps(q + c);
                    _mm256_storeu_ps(p + c, _mm256_add_ps(a, b));
                    _mm256_storeu_ps(q + c, _mm256_sub_ps(a, b));
                }
            }
        }
    }
}

#define SOLOS_INV_SQRT_128 0.08838834764831845f

// the output Hadamard and svh on one block of 128 outputs
static inline void solos_exl3_finish(float * blk, const uint8_t * svh) {
    const __m256 norm = _mm256_set1_ps(SOLOS_INV_SQRT_128);
    solos_fwht128(blk);
    for (int j = 0; j < 128; j += 8) {
        const __m256 s = _mm256_mul_ps(norm, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (svh + 2 * j))));
        _mm256_storeu_ps(blk + j, _mm256_mul_ps(_mm256_loadu_ps(blk + j), s));
    }
}

static inline int64_t solos_exl3_wide(int64_t n_cols) {
    return n_cols > SOLOS_EXL3_STREAM_COLS ? solos_pad8(n_cols) : 0;   // 0: the stream layout
}

size_t ggml_solos_simd_trellis_x_size(const struct ggml_solos_tile * t, int64_t n_cols) {
    const int64_t wide = solos_exl3_wide(n_cols);
    return (size_t) (wide ? wide * t->in : 2 * n_cols * t->in);
}

// xr = H (suh * x) / sqrt(128) per block of 128 inputs, as ggml_solos_trellis_rotate_in computes it, stored for the
// product: the stream layout xs[c * 2 in + tk * 32 + u * 8 + lane] (the four values of group u of input tile tk,
// twice), or the wide layout xs[j * wide + c] (the columns of input j side by side, zero in the padding).
void ggml_solos_simd_trellis_rotate(
        const struct ggml_solos_tile * t,
        const float * const * x, int64_t n_cols,
        float * xs, int64_t j0, int64_t j1) {
    const int64_t in = t->in;
    const uint8_t * suh = t->scales;
    const __m256 norm = _mm256_set1_ps(SOLOS_INV_SQRT_128);
    const int64_t wide = solos_exl3_wide(n_cols);
    if (!solos_exl3_table_for(t->p0).ok) {
        for (int64_t c = 0; c < n_cols; ++c) {              // a K with no table: the reference layout xs[c * in + j]
            for (int64_t jb = j0; jb < j1; ++jb) {
                float * dst = xs + c * in + jb * 128;
                for (int j = 0; j < 128; j += 8) {
                    const __m256 s = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (suh + 2 * (jb * 128 + j))));
                    _mm256_storeu_ps(dst + j, _mm256_mul_ps(s, _mm256_loadu_ps(x[c] + jb * 128 + j)));
                }
                solos_fwht128(dst);
                for (int j = 0; j < 128; j += 8) {
                    _mm256_storeu_ps(dst + j, _mm256_mul_ps(_mm256_loadu_ps(dst + j), norm));
                }
            }
        }
        return;
    }
    if (wide) {
        for (int64_t jb = j0; jb < j1; ++jb) {
            float * blk = xs + jb * 128 * wide;
            for (int j = 0; j < 128; ++j) {
                const float s = solos_f16(suh, jb * 128 + j);
                float * row = blk + j * wide;
                int64_t c = 0;
                for (; c < n_cols; ++c) {
                    row[c] = s * x[c][jb * 128 + j];
                }
                for (; c < wide; ++c) {
                    row[c] = 0.0f;
                }
            }
            solos_fwht128_rows(blk, wide);
            for (int64_t i = 0; i < 128 * wide; i += 8) {
                _mm256_storeu_ps(blk + i, _mm256_mul_ps(_mm256_loadu_ps(blk + i), norm));
            }
        }
        return;
    }
    alignas(32) float buf[128];
    for (int64_t c = 0; c < n_cols; ++c) {
        for (int64_t jb = j0; jb < j1; ++jb) {
            for (int j = 0; j < 128; j += 8) {
                const __m256 s = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (suh + 2 * (jb * 128 + j))));
                _mm256_store_ps(buf + j, _mm256_mul_ps(s, _mm256_loadu_ps(x[c] + jb * 128 + j)));
            }
            solos_fwht128(buf);
            float * dst = xs + c * 2 * in + jb * 8 * 32;
            for (int tk = 0; tk < 8; ++tk) {
                const __m256 lo = _mm256_mul_ps(_mm256_load_ps(buf + tk * 16), norm);
                const __m256 hi = _mm256_mul_ps(_mm256_load_ps(buf + tk * 16 + 8), norm);
                for (int u = 0; u < 4; ++u) {
                    const __m256i idx = _mm256_setr_epi32(2 * u, 2 * u + 1, 2 * u, 2 * u + 1, 2 * u, 2 * u + 1, 2 * u, 2 * u + 1);
                    const __m256 a = _mm256_permutevar8x32_ps(lo, idx);
                    const __m256 b = _mm256_permutevar8x32_ps(hi, idx);
                    _mm256_storeu_ps(dst + tk * 32 + u * 8, _mm256_blend_ps(a, b, 0xCC));   // rows 2u, 2u+1, 2u+8, 2u+9, twice
                }
            }
        }
    }
}

static inline void solos_exl3_prefetch(const uint8_t * p, size_t bytes) {
    for (size_t off = 0; off < bytes; off += 64) {
        _mm_prefetch((const char *) p + off, _MM_HINT_T0);
    }
}

// up to SOLOS_EXL3_STREAM_COLS columns: the products in stream order
template <int CODEBOOK>
static void solos_exl3_stream(
        const struct ggml_solos_tile * t, const solos_exl3_table & tab,
        const float * xs, float * const * y, int64_t n_cols,
        int64_t b0, int64_t b1) {
    const int64_t in = t->in;
    const int64_t tk_count = in / 16, tn_count = t->out / 16;
    const uint8_t * svh = t->scales + 2 * in;
    solos_exl3_source src(t);
    const size_t nbytes = src.nbytes;
    const size_t stride = (size_t) tn_count * nbytes;       // from an input tile to the next
    alignas(32) float acc[SOLOS_EXL3_STREAM_COLS][8][8][8]; // [column][output tile][m][lane]
    for (int64_t b = b0; b < b1; ++b) {
        memset(acc, 0, (size_t) n_cols * sizeof(acc[0]));
        const uint8_t * row = src.trellis + (size_t) (b * 8) * nbytes;
        for (int64_t tk = 0; tk < tk_count; ++tk, row += stride) {
            if (tk + SOLOS_EXL3_PREFETCH_TILES < tk_count) {
                solos_exl3_prefetch(row + SOLOS_EXL3_PREFETCH_TILES * stride, 8 * nbytes);
            }
            for (int q = 0; q < 8; ++q) {
                const uint8_t * tile = src.at(row + (size_t) q * nbytes);
                for (int m = 0; m < 8; ++m) {
                    const __m256 g0 = solos_exl3_group8<CODEBOOK>(tile, nbytes, tab.g[4 * m]);
                    const __m256 g1 = solos_exl3_group8<CODEBOOK>(tile, nbytes, tab.g[4 * m + 1]);
                    const __m256 g2 = solos_exl3_group8<CODEBOOK>(tile, nbytes, tab.g[4 * m + 2]);
                    const __m256 g3 = solos_exl3_group8<CODEBOOK>(tile, nbytes, tab.g[4 * m + 3]);
                    for (int64_t c = 0; c < n_cols; ++c) {
                        const float * xc = xs + c * 2 * in + tk * 32;
                        float * a = acc[c][q][m];
                        __m256 s = _mm256_load_ps(a);
                        s = _mm256_fmadd_ps(g0, _mm256_loadu_ps(xc),      s);
                        s = _mm256_fmadd_ps(g1, _mm256_loadu_ps(xc + 8),  s);
                        s = _mm256_fmadd_ps(g2, _mm256_loadu_ps(xc + 16), s);
                        s = _mm256_fmadd_ps(g3, _mm256_loadu_ps(xc + 24), s);
                        _mm256_store_ps(a, s);
                    }
                }
            }
        }
        for (int64_t c = 0; c < n_cols; ++c) {
            float * blk = y[c] + b * 128;
            for (int q = 0; q < 8; ++q) {
                // lanes 0 .. 3 of accumulator m sum to output m of the tile, lanes 4 .. 7 to output m + 8
                const float * a = acc[c][q][0];
                const __m256 h01 = _mm256_hadd_ps(_mm256_load_ps(a),      _mm256_load_ps(a + 8));
                const __m256 h23 = _mm256_hadd_ps(_mm256_load_ps(a + 16), _mm256_load_ps(a + 24));
                const __m256 h45 = _mm256_hadd_ps(_mm256_load_ps(a + 32), _mm256_load_ps(a + 40));
                const __m256 h67 = _mm256_hadd_ps(_mm256_load_ps(a + 48), _mm256_load_ps(a + 56));
                const __m256 r03 = _mm256_hadd_ps(h01, h23);   // outputs 0 1 2 3 | 8 9 10 11
                const __m256 r47 = _mm256_hadd_ps(h45, h67);   // outputs 4 5 6 7 | 12 13 14 15
                _mm256_storeu_ps(blk + q * 16,     _mm256_permute2f128_ps(r03, r47, 0x20));
                _mm256_storeu_ps(blk + q * 16 + 8, _mm256_permute2f128_ps(r03, r47, 0x31));
            }
            solos_exl3_finish(blk, svh + 2 * b * 128);
        }
    }
}

// one tile times 8 NV columns: yq[o * 8 NV + col] += w(r, o) x[r * xstride + col]; gb holds the 32 groups
template <int NV>
static inline void solos_exl3_tile_fma(const float * gb, const float * xt, int64_t xstride, float * yq) {
    for (int m = 0; m < 8; ++m) {
        for (int h = 0; h < 2; ++h) {
            float * yo = yq + (m + 8 * h) * (8 * NV);
            __m256 acc[NV];
            for (int v = 0; v < NV; ++v) {
                acc[v] = _mm256_load_ps(yo + 8 * v);
            }
            for (int u = 0; u < 4; ++u) {
                for (int l = 0; l < 4; ++l) {
                    const __m256 w = _mm256_broadcast_ss(gb + (4 * m + u) * 8 + 4 * h + l);
                    const float * xr = xt + (2 * u + (l & 1) + 8 * (l >> 1)) * xstride;
                    for (int v = 0; v < NV; ++v) {
                        acc[v] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xr + 8 * v), acc[v]);
                    }
                }
            }
            for (int v = 0; v < NV; ++v) {
                _mm256_store_ps(yo + 8 * v, acc[v]);
            }
        }
    }
}

// more columns: SOLOS_EXL3_COL_BLOCK of them to a decode pass, the columns as the vector
template <int CODEBOOK>
static void solos_exl3_wide_cols(
        const struct ggml_solos_tile * t, const solos_exl3_table & tab,
        const float * xs, float * const * y, int64_t n_cols,
        int64_t b0, int64_t b1) {
    const int64_t in = t->in;
    const int64_t tk_count = in / 16, tn_count = t->out / 16;
    const int64_t wide = solos_exl3_wide(n_cols);
    const uint8_t * svh = t->scales + 2 * in;
    solos_exl3_source src(t);
    const size_t nbytes = src.nbytes;
    const size_t stride = (size_t) tn_count * nbytes;
    alignas(32) float yb[128 * SOLOS_EXL3_COL_BLOCK];       // [output of the block][column of the pass]
    alignas(32) float gb[32 * 8];
    for (int64_t b = b0; b < b1; ++b) {
        for (int64_t c0 = 0; c0 < wide; c0 += SOLOS_EXL3_COL_BLOCK) {
            const int64_t w = wide - c0 < SOLOS_EXL3_COL_BLOCK ? wide - c0 : SOLOS_EXL3_COL_BLOCK;
            memset(yb, 0, (size_t) (128 * w) * sizeof(float));
            const uint8_t * row = src.trellis + (size_t) (b * 8) * nbytes;
            for (int64_t tk = 0; tk < tk_count; ++tk, row += stride) {
                if (tk + SOLOS_EXL3_PREFETCH_TILES < tk_count) {
                    solos_exl3_prefetch(row + SOLOS_EXL3_PREFETCH_TILES * stride, 8 * nbytes);
                }
                const float * xt = xs + tk * 16 * wide + c0;
                for (int q = 0; q < 8; ++q) {
                    const uint8_t * tile = src.at(row + (size_t) q * nbytes);
                    for (int i = 0; i < 32; ++i) {
                        _mm256_store_ps(gb + 8 * i, solos_exl3_group8<CODEBOOK>(tile, nbytes, tab.g[i]));
                    }
                    float * yq = yb + q * 16 * w;
                    switch (w) {
                        case 8:  solos_exl3_tile_fma<1>(gb, xt, wide, yq); break;
                        case 16: solos_exl3_tile_fma<2>(gb, xt, wide, yq); break;
                        case 24: solos_exl3_tile_fma<3>(gb, xt, wide, yq); break;
                        default: solos_exl3_tile_fma<4>(gb, xt, wide, yq); break;
                    }
                }
            }
            // the output Hadamard and svh, the columns side by side; then every column to its own y
            solos_fwht128_rows(yb, w);
            const int64_t real = n_cols - c0 < w ? n_cols - c0 : w;
            for (int o = 0; o < 128; ++o) {
                const float s = SOLOS_INV_SQRT_128 * solos_f16(svh, b * 128 + o);
                const float * row_o = yb + o * w;
                for (int64_t c = 0; c < real; ++c) {
                    y[c0 + c][b * 128 + o] = row_o[c] * s;
                }
            }
        }
    }
}

void ggml_solos_simd_trellis(
        const struct ggml_solos_tile * t,
        const float * xs, float * const * y, int64_t n_cols,
        int64_t b0, int64_t b1) {
    const solos_exl3_table & tab = solos_exl3_table_for(t->p0);
    if (!tab.ok) {
        for (int64_t c = 0; c < n_cols; ++c) {              // a K with no table: the reference, one column at a time
            ggml_solos_trellis_blocks(t, xs + c * t->in, 1, y[c], t->out, b0, b1);
        }
        return;
    }
    const bool stream = solos_exl3_wide(n_cols) == 0;
    switch (t->p1) {
        case 0:
            stream ? solos_exl3_stream<0>(t, tab, xs, y, n_cols, b0, b1) : solos_exl3_wide_cols<0>(t, tab, xs, y, n_cols, b0, b1);
            break;
        case 1:
            stream ? solos_exl3_stream<1>(t, tab, xs, y, n_cols, b0, b1) : solos_exl3_wide_cols<1>(t, tab, xs, y, n_cols, b0, b1);
            break;
        default:
            stream ? solos_exl3_stream<2>(t, tab, xs, y, n_cols, b0, b1) : solos_exl3_wide_cols<2>(t, tab, xs, y, n_cols, b0, b1);
            break;
    }
}

size_t ggml_solos_simd_scratch(const struct ggml_solos_tile * t) {
    const int64_t in = t->in;
    const int64_t ws = solos_pad8(in);
    switch (t->mode) {
        case GGML_SOLOS_SIGN: {
            const int64_t longest = in > t->p0 ? in : t->p0;
            return (size_t) (4 * ws + longest / 32 + 16);   // four scaled columns, one realigned sign row
        }
        case GGML_SOLOS_TRELLIS:
            return (size_t) (2 * SOLOS_EXL3_STREAM_COLS * in + 16);   // a thread's own rotated input (few columns)
        default:
            return (size_t) (SOLOS_ROW_BLOCK * ws + 16);
    }
}

#else   // no AVX2 + FMA + F16C: the backend runs the reference kernels

bool ggml_solos_simd_available(void) {
    return false;
}

size_t ggml_solos_simd_scratch(const struct ggml_solos_tile * tile) {
    GGML_UNUSED(tile);
    return 0;
}

void ggml_solos_simd_decode_row(const struct ggml_solos_tile * tile, int64_t r, float * dst) {
    ggml_solos_decode_row(tile, r, dst);
}

void ggml_solos_simd_rows(
        const struct ggml_solos_tile *, const float * const *, float * const *, int64_t, int64_t, int64_t, float *) {
    GGML_ABORT("ggml_solos_simd_rows: built without AVX2");
}

void ggml_solos_simd_sign_stage1(
        const struct ggml_solos_tile *, const float * const *, int64_t, float *, int64_t, int64_t, float *) {
    GGML_ABORT("ggml_solos_simd_sign_stage1: built without AVX2");
}

void ggml_solos_simd_sign_stage2(
        const struct ggml_solos_tile *, const float *, int64_t, float * const *, int64_t, int64_t, float *) {
    GGML_ABORT("ggml_solos_simd_sign_stage2: built without AVX2");
}

size_t ggml_solos_simd_trellis_x_size(const struct ggml_solos_tile *, int64_t) {
    return 0;
}

void ggml_solos_simd_trellis_rotate(
        const struct ggml_solos_tile *, const float * const *, int64_t, float *, int64_t, int64_t) {
    GGML_ABORT("ggml_solos_simd_trellis_rotate: built without AVX2");
}

void ggml_solos_simd_trellis(
        const struct ggml_solos_tile *, const float *, float * const *, int64_t, int64_t, int64_t) {
    GGML_ABORT("ggml_solos_simd_trellis: built without AVX2");
}

bool ggml_solos_simd_exl3_tile(const struct ggml_solos_tile *, int64_t, float *) {
    return false;
}

#endif
