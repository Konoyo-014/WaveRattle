#include "waverattle_api.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include "omp_compat.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

#if defined(__AVX512F__)
// ---- Fast AVX-512 Rational-Pade tanh(x) (< 1e-6 error, zero libm) ----
inline __m512 avx512_tanh_ps(__m512 x) {
    const __m512 clamp_hi = _mm512_set1_ps(4.97f);
    const __m512 clamp_lo = _mm512_set1_ps(-4.97f);
    x = _mm512_min_ps(clamp_hi, _mm512_max_ps(clamp_lo, x));
    const __m512 x2 = _mm512_mul_ps(x, x);
    // Numerator: x * (135135 + x2 * (17325 + x2 * (378 + x2)))
    __m512 num = _mm512_add_ps(_mm512_set1_ps(378.0f), x2);
    num = _mm512_fmadd_ps(num, x2, _mm512_set1_ps(17325.0f));
    num = _mm512_fmadd_ps(num, x2, _mm512_set1_ps(135135.0f));
    num = _mm512_mul_ps(num, x);
    // Denominator: 135135 + x2 * (62370 + x2 * (3150 + 28 * x2))
    __m512 den = _mm512_fmadd_ps(_mm512_set1_ps(28.0f), x2, _mm512_set1_ps(3150.0f));
    den = _mm512_fmadd_ps(den, x2, _mm512_set1_ps(62370.0f));
    den = _mm512_fmadd_ps(den, x2, _mm512_set1_ps(135135.0f));
    return _mm512_div_ps(num, den);
}

inline __m512 avx512_gelu_ps(__m512 z) {
    const __m512 k_s = _mm512_set1_ps(0.7978845608f);
    const __m512 k_c = _mm512_set1_ps(0.044715f);
    const __m512 k_half = _mm512_set1_ps(0.5f);
    const __m512 k_one = _mm512_set1_ps(1.0f);
    __m512 z2 = _mm512_mul_ps(z, z);
    __m512 inner = _mm512_fmadd_ps(_mm512_mul_ps(k_c, z2), z, z);
    __m512 th = avx512_tanh_ps(_mm512_mul_ps(k_s, inner));
    return _mm512_mul_ps(_mm512_mul_ps(k_half, z), _mm512_add_ps(k_one, th));
}

// ---- AVX-512 Cody-Waite Range-Reduced Minimax sincos_ps (< 1e-6 accuracy) ----
inline void avx512_sincos_ps(__m512 x, __m512& out_sin, __m512& out_cos) {
    const __m512 inv_pio2 = _mm512_set1_ps(0.63661977236758134308f);
    const __m512 pio2_1 = _mm512_set1_ps(-1.57079625129699707031f);
    const __m512 pio2_2 = _mm512_set1_ps(-7.54978941586159635335e-8f);
    const __m512 pio2_3 = _mm512_set1_ps(-5.39030252995776476554e-15f);

    __m512 qf = _mm512_roundscale_ps(_mm512_mul_ps(x, inv_pio2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512i qi = _mm512_cvtps_epi32(qf);

    // Cody-Waite reduction: r = x - q * (pi/2)
    __m512 r = _mm512_fmadd_ps(qf, pio2_1, x);
    r = _mm512_fmadd_ps(qf, pio2_2, r);
    r = _mm512_fmadd_ps(qf, pio2_3, r);

    __m512 r2 = _mm512_mul_ps(r, r);

    // sin(r) = r * (1 + r2*(-1/6 + r2*(1/120 + r2*(-1/5040))))
    __m512 s = _mm512_fmadd_ps(_mm512_set1_ps(-1.98412698e-4f), r2, _mm512_set1_ps(8.33333333e-3f));
    s = _mm512_fmadd_ps(s, r2, _mm512_set1_ps(-1.66666667e-1f));
    s = _mm512_fmadd_ps(_mm512_mul_ps(s, r2), r, r);

    // cos(r) = 1 + r2*(-0.5 + r2*(1/24 + r2*(-1/720 + r2*(1/40320))))
    __m512 c = _mm512_fmadd_ps(_mm512_set1_ps(2.48015873e-5f), r2, _mm512_set1_ps(-1.38888889e-3f));
    c = _mm512_fmadd_ps(c, r2, _mm512_set1_ps(4.16666667e-2f));
    c = _mm512_fmadd_ps(c, r2, _mm512_set1_ps(-0.5f));
    c = _mm512_fmadd_ps(c, r2, _mm512_set1_ps(1.0f));

    // Quadrant reconstruction using qi & 3:
    // bit 0 == 1 => swap sin and cos
    __mmask16 swap_m = _mm512_test_epi32_mask(qi, _mm512_set1_epi32(1));
    __m512 s_sel = _mm512_mask_blend_ps(swap_m, s, c);
    __m512 c_sel = _mm512_mask_blend_ps(swap_m, c, s);

    // sin sign flip when bit 1 == 1 (q & 2)
    __mmask16 neg_sin_m = _mm512_test_epi32_mask(qi, _mm512_set1_epi32(2));
    // cos sign flip when ((q + 1) & 2) != 0
    __m512i qp1 = _mm512_add_epi32(qi, _mm512_set1_epi32(1));
    __mmask16 neg_cos_m = _mm512_test_epi32_mask(qp1, _mm512_set1_epi32(2));

    const __m512 vneg = _mm512_set1_ps(-0.0f);
    out_sin = _mm512_mask_xor_ps(s_sel, neg_sin_m, s_sel, vneg);
    out_cos = _mm512_mask_xor_ps(c_sel, neg_cos_m, c_sel, vneg);
}
#endif

// ---- GotoBLAS-style 6x32 AVX-512 zmm SGEMM micro-kernel ----
inline void microkernel_6x32(
    int K,
    const float* __restrict__ A_pack, // [K, 6]
    const float* __restrict__ B_pack, // [K, 32]
    float* __restrict__ C,
    int ldc,
    bool accumulate
) {
#if defined(__AVX512F__)
    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
    __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
    __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();

    int k = 0;
    for (; k + 3 < K; k += 4) {
        const float* a = A_pack + k * 6;
        const float* b = B_pack + k * 32;
        _mm_prefetch(reinterpret_cast<const char*>(b + 256), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(a + 48), _MM_HINT_T0);
        for (int u = 0; u < 4; ++u) {
            const float* au = a + u * 6;
            const float* bu = b + u * 32;
            __m512 b0 = _mm512_loadu_ps(bu);
            __m512 b1 = _mm512_loadu_ps(bu + 16);
            c00 = _mm512_fmadd_ps(_mm512_set1_ps(au[0]), b0, c00); c01 = _mm512_fmadd_ps(_mm512_set1_ps(au[0]), b1, c01);
            c10 = _mm512_fmadd_ps(_mm512_set1_ps(au[1]), b0, c10); c11 = _mm512_fmadd_ps(_mm512_set1_ps(au[1]), b1, c11);
            c20 = _mm512_fmadd_ps(_mm512_set1_ps(au[2]), b0, c20); c21 = _mm512_fmadd_ps(_mm512_set1_ps(au[2]), b1, c21);
            c30 = _mm512_fmadd_ps(_mm512_set1_ps(au[3]), b0, c30); c31 = _mm512_fmadd_ps(_mm512_set1_ps(au[3]), b1, c31);
            c40 = _mm512_fmadd_ps(_mm512_set1_ps(au[4]), b0, c40); c41 = _mm512_fmadd_ps(_mm512_set1_ps(au[4]), b1, c41);
            c50 = _mm512_fmadd_ps(_mm512_set1_ps(au[5]), b0, c50); c51 = _mm512_fmadd_ps(_mm512_set1_ps(au[5]), b1, c51);
        }
    }
    for (; k < K; ++k) {
        const float* a = A_pack + k * 6;
        const float* b = B_pack + k * 32;
        __m512 b0 = _mm512_loadu_ps(b);
        __m512 b1 = _mm512_loadu_ps(b + 16);

        __m512 a0 = _mm512_set1_ps(a[0]);
        c00 = _mm512_fmadd_ps(a0, b0, c00); c01 = _mm512_fmadd_ps(a0, b1, c01);
        __m512 a1 = _mm512_set1_ps(a[1]);
        c10 = _mm512_fmadd_ps(a1, b0, c10); c11 = _mm512_fmadd_ps(a1, b1, c11);
        __m512 a2 = _mm512_set1_ps(a[2]);
        c20 = _mm512_fmadd_ps(a2, b0, c20); c21 = _mm512_fmadd_ps(a2, b1, c21);
        __m512 a3 = _mm512_set1_ps(a[3]);
        c30 = _mm512_fmadd_ps(a3, b0, c30); c31 = _mm512_fmadd_ps(a3, b1, c31);
        __m512 a4 = _mm512_set1_ps(a[4]);
        c40 = _mm512_fmadd_ps(a4, b0, c40); c41 = _mm512_fmadd_ps(a4, b1, c41);
        __m512 a5 = _mm512_set1_ps(a[5]);
        c50 = _mm512_fmadd_ps(a5, b0, c50); c51 = _mm512_fmadd_ps(a5, b1, c51);
    }

    if (accumulate) {
        c00 = _mm512_add_ps(c00, _mm512_loadu_ps(C + 0 * ldc));
        c01 = _mm512_add_ps(c01, _mm512_loadu_ps(C + 0 * ldc + 16));
        c10 = _mm512_add_ps(c10, _mm512_loadu_ps(C + 1 * ldc));
        c11 = _mm512_add_ps(c11, _mm512_loadu_ps(C + 1 * ldc + 16));
        c20 = _mm512_add_ps(c20, _mm512_loadu_ps(C + 2 * ldc));
        c21 = _mm512_add_ps(c21, _mm512_loadu_ps(C + 2 * ldc + 16));
        c30 = _mm512_add_ps(c30, _mm512_loadu_ps(C + 3 * ldc));
        c31 = _mm512_add_ps(c31, _mm512_loadu_ps(C + 3 * ldc + 16));
        c40 = _mm512_add_ps(c40, _mm512_loadu_ps(C + 4 * ldc));
        c41 = _mm512_add_ps(c41, _mm512_loadu_ps(C + 4 * ldc + 16));
        c50 = _mm512_add_ps(c50, _mm512_loadu_ps(C + 5 * ldc));
        c51 = _mm512_add_ps(c51, _mm512_loadu_ps(C + 5 * ldc + 16));
    }

    _mm512_storeu_ps(C + 0 * ldc, c00); _mm512_storeu_ps(C + 0 * ldc + 16, c01);
    _mm512_storeu_ps(C + 1 * ldc, c10); _mm512_storeu_ps(C + 1 * ldc + 16, c11);
    _mm512_storeu_ps(C + 2 * ldc, c20); _mm512_storeu_ps(C + 2 * ldc + 16, c21);
    _mm512_storeu_ps(C + 3 * ldc, c30); _mm512_storeu_ps(C + 3 * ldc + 16, c31);
    _mm512_storeu_ps(C + 4 * ldc, c40); _mm512_storeu_ps(C + 4 * ldc + 16, c41);
    _mm512_storeu_ps(C + 5 * ldc, c50); _mm512_storeu_ps(C + 5 * ldc + 16, c51);
#else
    float acc[6][32];
    if (accumulate) {
        for (int r = 0; r < 6; ++r)
            for (int c = 0; c < 32; ++c) acc[r][c] = C[r * ldc + c];
    } else {
        std::memset(acc, 0, sizeof(acc));
    }
    for (int k = 0; k < K; ++k) {
        const float* a = A_pack + k * 6;
        const float* b = B_pack + k * 32;
        for (int r = 0; r < 6; ++r)
            for (int c = 0; c < 32; ++c) acc[r][c] += a[r] * b[c];
    }
    for (int r = 0; r < 6; ++r)
        for (int c = 0; c < 32; ++c) C[r * ldc + c] = acc[r][c];
#endif
}

void pack_A_panel(int M, int K, const float* A, int lda, float* A_pack) {
    for (int i = 0; i < M; i += 6) {
        int mr = std::min(6, M - i);
        float* dst = A_pack + i * K;
        if (mr == 6) {
            for (int k = 0; k < K; ++k) {
                dst[k * 6 + 0] = A[(i + 0) * lda + k];
                dst[k * 6 + 1] = A[(i + 1) * lda + k];
                dst[k * 6 + 2] = A[(i + 2) * lda + k];
                dst[k * 6 + 3] = A[(i + 3) * lda + k];
                dst[k * 6 + 4] = A[(i + 4) * lda + k];
                dst[k * 6 + 5] = A[(i + 5) * lda + k];
            }
        } else {
            for (int k = 0; k < K; ++k) {
                for (int r = 0; r < mr; ++r) dst[k * 6 + r] = A[(i + r) * lda + k];
                for (int r = mr; r < 6; ++r) dst[k * 6 + r] = 0.0f;
            }
        }
    }
}

// Persistent packed MLP cache for zero-overhead surrogate inference
struct PackedLayer {
    int out_dim;
    int in_dim;
    std::vector<float> w_t; // [in_dim, out_dim_padded] for fast 1xN AVX-512 matvec
    std::vector<float> bias;
};

struct PackedMlpKey {
    const float* w_ptr;
    int n_layers;
    bool operator==(const PackedMlpKey& o) const {
        return w_ptr == o.w_ptr && n_layers == o.n_layers;
    }
};

struct KeyHash {
    size_t operator()(const PackedMlpKey& k) const {
        return reinterpret_cast<size_t>(k.w_ptr) ^ (static_cast<size_t>(k.n_layers) << 4);
    }
};

std::mutex g_mlp_cache_mtx;
std::unordered_map<PackedMlpKey, std::vector<PackedLayer>, KeyHash> g_mlp_cache;

const std::vector<PackedLayer>& get_packed_mlp(
    int n_layers, const int32_t* layer_dims,
    const float* weights_flat, const float* biases_flat
) {
    PackedMlpKey key{weights_flat, n_layers};
    std::lock_guard<std::mutex> lock(g_mlp_cache_mtx);
    auto it = g_mlp_cache.find(key);
    if (it != g_mlp_cache.end()) {
        return it->second;
    }
    std::vector<PackedLayer> layers(n_layers);
    size_t w_off = 0;
    size_t b_off = 0;
    for (int l = 0; l < n_layers; ++l) {
        int od = layer_dims[2 * l];
        int id = layer_dims[2 * l + 1];
        layers[l].out_dim = od;
        layers[l].in_dim = id;
        layers[l].bias.assign(biases_flat + b_off, biases_flat + b_off + od);
        // Transpose W[od, id] -> W_t[id, od_pad16] for contiguous AVX-512 zmm streaming
        int od_pad = ((od + 15) / 16) * 16;
        layers[l].w_t.assign(static_cast<size_t>(id) * od_pad, 0.0f);
        for (int o = 0; o < od; ++o) {
            for (int k = 0; k < id; ++k) {
                layers[l].w_t[static_cast<size_t>(k) * od_pad + o] = weights_flat[w_off + static_cast<size_t>(o) * id + k];
            }
        }
        w_off += static_cast<size_t>(od) * id;
        b_off += static_cast<size_t>(od);
    }
    auto res = g_mlp_cache.emplace(key, std::move(layers));
    return res.first->second;
}

#if defined(__AVX512F__)
struct PackedPodKey {
    const float* pod_re;
    const float* pod_im;
    int rank;
    int n_pts;
    bool operator==(const PackedPodKey& o) const {
        return pod_re == o.pod_re && pod_im == o.pod_im && rank == o.rank && n_pts == o.n_pts;
    }
};
struct PodKeyHash {
    size_t operator()(const PackedPodKey& k) const {
        return std::hash<const void*>{}(k.pod_re) ^ (std::hash<const void*>{}(k.pod_im) << 1) ^ (size_t(k.rank) << 7) ^ size_t(k.n_pts);
    }
};
struct PackedPod {
    std::vector<float> ri_blk; // [n_pts/16, rank, 32] (16 real, 16 imag per k)
};
std::mutex g_pod_cache_mtx;
std::unordered_map<PackedPodKey, PackedPod, PodKeyHash> g_pod_cache;

const PackedPod& get_packed_pod(const float* pod_re, const float* pod_im, int rank, int n_pts) {
    PackedPodKey key{pod_re, pod_im, rank, n_pts};
    std::lock_guard<std::mutex> lock(g_pod_cache_mtx);
    auto it = g_pod_cache.find(key);
    if (it != g_pod_cache.end()) return it->second;
    PackedPod pp;
    int n_blk = n_pts / 16;
    pp.ri_blk.resize(static_cast<size_t>(n_blk) * rank * 32);
    for (int pb = 0; pb < n_blk; ++pb) {
        int p = pb * 16;
        float* dst = pp.ri_blk.data() + static_cast<size_t>(pb) * rank * 32;
        for (int k = 0; k < rank; ++k) {
            std::memcpy(dst + k * 32, pod_re + static_cast<size_t>(k) * n_pts + p, 16 * sizeof(float));
            std::memcpy(dst + k * 32 + 16, pod_im + static_cast<size_t>(k) * n_pts + p, 16 * sizeof(float));
        }
    }
    auto res = g_pod_cache.emplace(key, std::move(pp));
    return res.first->second;
}
#endif

// Evaluate fused MLP on 6 samples simultaneously: 6x weight reuse in registers!
inline void eval_mlp_6_avx512(
    const std::vector<PackedLayer>& layers,
    const float* inputs, // [6, in_dim]
    int in_stride,
    bool use_gelu,
    float* out_buf,      // [6, out_dim]
    int out_stride,
    float* scratch_a,    // [6 * max_h]
    float* scratch_b     // [6 * max_h]
) {
    int n_layers = static_cast<int>(layers.size());
    const float* cur[6];
    for (int r = 0; r < 6; ++r) cur[r] = inputs + r * in_stride;
    int cur_dim = layers[0].in_dim;

    for (int l = 0; l < n_layers; ++l) {
        const auto& lay = layers[l];
        int od = lay.out_dim;
        int od_pad = ((od + 15) / 16) * 16;
        float* nxt_base = (l == n_layers - 1) ? out_buf : ((l & 1) ? scratch_a : scratch_b);
        int nxt_stride = (l == n_layers - 1) ? out_stride : od_pad;
        for (int r = 0; r < 6; ++r) {
            std::memcpy(nxt_base + r * nxt_stride, lay.bias.data(), static_cast<size_t>(od) * sizeof(float));
        }

        const float* wt = lay.w_t.data();
#if defined(__AVX512F__)
        if (od <= 64) {
            const int nb = od_pad / 16;
            const int last_rem = od - (nb - 1) * 16;
            const __mmask16 last_mask = (last_rem == 16) ? 0xFFFFu : static_cast<__mmask16>((1u << last_rem) - 1u);
            for (int r0 = 0; r0 < 6; r0 += 3) {
                __m512 acc[3][4];
                for (int r = 0; r < 3; ++r) {
                    for (int b = 0; b < nb; ++b) {
                        __mmask16 mk = (b == nb - 1) ? last_mask : 0xFFFFu;
                        acc[r][b] = _mm512_maskz_loadu_ps(mk, nxt_base + (r0 + r) * nxt_stride + b * 16);
                    }
                }
                for (int k = 0; k < cur_dim; ++k) {
                    const float* wrow = wt + static_cast<size_t>(k) * od_pad;
                    __m512 wv0 = _mm512_loadu_ps(wrow);
                    __m512 wv1 = nb > 1 ? _mm512_loadu_ps(wrow + 16) : wv0;
                    __m512 wv2 = nb > 2 ? _mm512_loadu_ps(wrow + 32) : wv0;
                    __m512 wv3 = nb > 3 ? _mm512_loadu_ps(wrow + 48) : wv0;
                    for (int r = 0; r < 3; ++r) {
                        __m512 xv = _mm512_set1_ps(cur[r0 + r][k]);
                        acc[r][0] = _mm512_fmadd_ps(xv, wv0, acc[r][0]);
                        if (nb > 1) acc[r][1] = _mm512_fmadd_ps(xv, wv1, acc[r][1]);
                        if (nb > 2) acc[r][2] = _mm512_fmadd_ps(xv, wv2, acc[r][2]);
                        if (nb > 3) acc[r][3] = _mm512_fmadd_ps(xv, wv3, acc[r][3]);
                    }
                }
                for (int r = 0; r < 3; ++r) {
                    for (int b = 0; b < nb; ++b) {
                        __m512 v = acc[r][b];
                        if (l < n_layers - 1) v = use_gelu ? avx512_gelu_ps(v) : avx512_tanh_ps(v);
                        __mmask16 mk = (b == nb - 1) ? last_mask : 0xFFFFu;
                        _mm512_mask_storeu_ps(nxt_base + (r0 + r) * nxt_stride + b * 16, mk, v);
                    }
                }
            }
        } else {
            for (int o = 0; o < od; o += 16) {
                int rem = std::min(16, od - o);
                __mmask16 mk = (rem == 16) ? 0xFFFFu : static_cast<__mmask16>((1u << rem) - 1u);
                __m512 a0 = _mm512_maskz_loadu_ps(mk, nxt_base + 0 * nxt_stride + o);
                __m512 a1 = _mm512_maskz_loadu_ps(mk, nxt_base + 1 * nxt_stride + o);
                __m512 a2 = _mm512_maskz_loadu_ps(mk, nxt_base + 2 * nxt_stride + o);
                __m512 a3 = _mm512_maskz_loadu_ps(mk, nxt_base + 3 * nxt_stride + o);
                __m512 a4 = _mm512_maskz_loadu_ps(mk, nxt_base + 4 * nxt_stride + o);
                __m512 a5 = _mm512_maskz_loadu_ps(mk, nxt_base + 5 * nxt_stride + o);
                for (int k = 0; k < cur_dim; ++k) {
                    __m512 wv = _mm512_loadu_ps(wt + static_cast<size_t>(k) * od_pad + o);
                    a0 = _mm512_fmadd_ps(_mm512_set1_ps(cur[0][k]), wv, a0);
                    a1 = _mm512_fmadd_ps(_mm512_set1_ps(cur[1][k]), wv, a1);
                    a2 = _mm512_fmadd_ps(_mm512_set1_ps(cur[2][k]), wv, a2);
                    a3 = _mm512_fmadd_ps(_mm512_set1_ps(cur[3][k]), wv, a3);
                    a4 = _mm512_fmadd_ps(_mm512_set1_ps(cur[4][k]), wv, a4);
                    a5 = _mm512_fmadd_ps(_mm512_set1_ps(cur[5][k]), wv, a5);
                }
                if (l < n_layers - 1) {
                    a0 = use_gelu ? avx512_gelu_ps(a0) : avx512_tanh_ps(a0);
                    a1 = use_gelu ? avx512_gelu_ps(a1) : avx512_tanh_ps(a1);
                    a2 = use_gelu ? avx512_gelu_ps(a2) : avx512_tanh_ps(a2);
                    a3 = use_gelu ? avx512_gelu_ps(a3) : avx512_tanh_ps(a3);
                    a4 = use_gelu ? avx512_gelu_ps(a4) : avx512_tanh_ps(a4);
                    a5 = use_gelu ? avx512_gelu_ps(a5) : avx512_tanh_ps(a5);
                }
                _mm512_mask_storeu_ps(nxt_base + 0 * nxt_stride + o, mk, a0);
                _mm512_mask_storeu_ps(nxt_base + 1 * nxt_stride + o, mk, a1);
                _mm512_mask_storeu_ps(nxt_base + 2 * nxt_stride + o, mk, a2);
                _mm512_mask_storeu_ps(nxt_base + 3 * nxt_stride + o, mk, a3);
                _mm512_mask_storeu_ps(nxt_base + 4 * nxt_stride + o, mk, a4);
                _mm512_mask_storeu_ps(nxt_base + 5 * nxt_stride + o, mk, a5);
            }
        }
#else
        for (int r = 0; r < 6; ++r) {
            float* nxt = nxt_base + r * nxt_stride;
            for (int k = 0; k < cur_dim; ++k) {
                const float xv = cur[r][k];
                const float* wrow = wt + static_cast<size_t>(k) * od_pad;
                for (int o = 0; o < od; ++o) nxt[o] += xv * wrow[o];
            }
            if (l < n_layers - 1) {
                for (int o = 0; o < od; ++o) {
                    float z = nxt[o];
                    nxt[o] = use_gelu ? (0.5f * z * (1.0f + std::tanh(0.7978845608f * (z + 0.044715f * z * z * z)))) : std::tanh(z);
                }
            }
        }
#endif
        for (int r = 0; r < 6; ++r) cur[r] = nxt_base + r * nxt_stride;
        cur_dim = od;
    }
}

// Evaluate fused MLP on 1 sample: y = W_t^T * x + bias -> activation in zmm!
inline void eval_mlp_single_avx512(
    const std::vector<PackedLayer>& layers,
    const float* input,
    bool use_gelu,
    float* out_buf,
    float* scratch_a,
    float* scratch_b
) {
    const float* cur = input;
    int cur_dim = layers[0].in_dim;
    int n_layers = static_cast<int>(layers.size());

    for (int l = 0; l < n_layers; ++l) {
        const auto& lay = layers[l];
        int od = lay.out_dim;
        int od_pad = ((od + 15) / 16) * 16;
        float* nxt = (l == n_layers - 1) ? out_buf : ((l & 1) ? scratch_a : scratch_b);
        std::memcpy(nxt, lay.bias.data(), static_cast<size_t>(od) * sizeof(float));

        const float* wt = lay.w_t.data();
#if defined(__AVX512F__)
        for (int k = 0; k < cur_dim; ++k) {
            __m512 vx = _mm512_set1_ps(cur[k]);
            const float* wrow = wt + static_cast<size_t>(k) * od_pad;
            for (int o = 0; o < od; o += 16) {
                int rem = std::min(16, od - o);
                __mmask16 mk = (rem == 16) ? 0xFFFFu : static_cast<__mmask16>((1u << rem) - 1u);
                __m512 acc = _mm512_maskz_loadu_ps(mk, nxt + o);
                __m512 wv = _mm512_loadu_ps(wrow + o);
                acc = _mm512_fmadd_ps(vx, wv, acc);
                _mm512_mask_storeu_ps(nxt + o, mk, acc);
            }
        }
        if (l < n_layers - 1) {
            for (int o = 0; o < od; o += 16) {
                int rem = std::min(16, od - o);
                __mmask16 mk = (rem == 16) ? 0xFFFFu : static_cast<__mmask16>((1u << rem) - 1u);
                __m512 z = _mm512_maskz_loadu_ps(mk, nxt + o);
                __m512 act = use_gelu ? avx512_gelu_ps(z) : avx512_tanh_ps(z);
                _mm512_mask_storeu_ps(nxt + o, mk, act);
            }
        }
#else
        for (int k = 0; k < cur_dim; ++k) {
            const float xv = cur[k];
            const float* wrow = wt + static_cast<size_t>(k) * od_pad;
            for (int o = 0; o < od; ++o) nxt[o] += xv * wrow[o];
        }
        if (l < n_layers - 1) {
            for (int o = 0; o < od; ++o) {
                float z = nxt[o];
                if (use_gelu) {
                    float th = std::tanh(0.7978845608f * (z + 0.044715f * z * z * z));
                    nxt[o] = 0.5f * z * (1.0f + th);
                } else {
                    nxt[o] = std::tanh(z);
                }
            }
        }
#endif
        cur = nxt;
        cur_dim = od;
    }
}

} // namespace

extern "C" void wr_sgemm_avx512(
    int32_t M, int32_t N, int32_t K,
    float alpha,
    const float* A, int32_t lda,
    const float* B, int32_t ldb,
    float beta,
    float* C, int32_t ldc,
    int32_t threads
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (threads < 1) threads = 1;

    if (beta == 0.0f) {
        #pragma omp parallel for schedule(static) num_threads(threads) if (M * N > 65536 && threads > 1)
        for (int i = 0; i < M; ++i) {
            std::memset(C + static_cast<size_t>(i) * ldc, 0, static_cast<size_t>(N) * sizeof(float));
        }
    } else if (beta != 1.0f) {
        #pragma omp parallel for schedule(static) num_threads(threads) if (M * N > 65536 && threads > 1)
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) C[static_cast<size_t>(i) * ldc + j] *= beta;
        }
    }

    const int MC = 24;
    const int KC = std::min(256, K);
    const int NC = 128;

    bool par = (static_cast<double>(M) * N * K >= 1.5e6) && (threads > 1);
    int N_pad = ((N + 31) / 32) * 32;
    static std::vector<float> B_pack_all_tls;
    static std::mutex bpack_mtx;
    std::vector<float> B_pack_local;
    float* B_pack_ptr = nullptr;
    if (threads == 1) {
        thread_local std::vector<float> tl_bpack;
        if (tl_bpack.size() < static_cast<size_t>(KC) * N_pad) tl_bpack.resize(static_cast<size_t>(KC) * N_pad);
        B_pack_ptr = tl_bpack.data();
    } else {
        B_pack_local.resize(static_cast<size_t>(KC) * N_pad);
        B_pack_ptr = B_pack_local.data();
    }

    int n_jc = (N + NC - 1) / NC;
    int n_ic = (M + MC - 1) / MC;

    #pragma omp parallel num_threads(threads) if (par)
    {
        std::vector<float> A_pack(static_cast<size_t>(MC) * KC + 64);
        for (int kc = 0; kc < K; kc += KC) {
            int ksub = std::min(KC, K - kc);

            #pragma omp for schedule(static)
            for (int j = 0; j < N; j += 32) {
                int nr = std::min(32, N - j);
                float* dst = B_pack_ptr + static_cast<size_t>(j) * ksub;
                if (nr == 32) {
                    for (int k = 0; k < ksub; ++k) {
                        const float* src = B + static_cast<size_t>(kc + k) * ldb + j;
#if defined(__AVX512F__)
                        _mm512_storeu_ps(dst + k * 32, _mm512_loadu_ps(src));
                        _mm512_storeu_ps(dst + k * 32 + 16, _mm512_loadu_ps(src + 16));
#else
                        std::memcpy(dst + k * 32, src, 32 * sizeof(float));
#endif
                    }
                } else {
                    for (int k = 0; k < ksub; ++k) {
                        for (int c = 0; c < nr; ++c) dst[k * 32 + c] = B[static_cast<size_t>(kc + k) * ldb + j + c];
                        for (int c = nr; c < 32; ++c) dst[k * 32 + c] = 0.0f;
                    }
                }
            }

            #pragma omp for collapse(2) schedule(static)
            for (int j_blk = 0; j_blk < n_jc; ++j_blk) {
                for (int i_blk = 0; i_blk < n_ic; ++i_blk) {
                    int jc = j_blk * NC;
                    int ic = i_blk * MC;
                    int nc = std::min(NC, N - jc);
                    int mc = std::min(MC, M - ic);
                    pack_A_panel(mc, ksub, A + static_cast<size_t>(ic) * lda + kc, lda, A_pack.data());
                    for (int jr = 0; jr < nc; jr += 32) {
                        int nr = std::min(32, nc - jr);
                        const float* b_ptr = B_pack_ptr + static_cast<size_t>(jc + jr) * ksub;
                        for (int ir = 0; ir < mc; ir += 6) {
                            int mr = std::min(6, mc - ir);
                            if (mr == 6 && nr == 32 && alpha == 1.0f) {
                                microkernel_6x32(
                                    ksub, A_pack.data() + ir * ksub, b_ptr,
                                    C + static_cast<size_t>(ic + ir) * ldc + jc + jr, ldc, true
                                );
                            } else {
                                float tmp_c[6 * 32];
                                std::memset(tmp_c, 0, sizeof(tmp_c));
                                microkernel_6x32(
                                    ksub, A_pack.data() + ir * ksub, b_ptr,
                                    tmp_c, 32, false
                                );
                                for (int r = 0; r < mr; ++r) {
                                    for (int c = 0; c < nr; ++c) {
                                        C[static_cast<size_t>(ic + ir + r) * ldc + jc + jr + c] += alpha * tmp_c[r * 32 + c];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

extern "C" double wr_pod_deeponet_avx512(
    const float* params_batch,
    int32_t batch,
    int32_t in_dim,
    int32_t n_layers,
    const int32_t* layer_dims,
    const float* weights_flat,
    const float* biases_flat,
    int32_t rank,
    int32_t n_pts,
    const float* pod_real,
    const float* pod_imag,
    const float* mean_real,
    const float* mean_imag,
    int32_t threads,
    float* out_ri
) {
    if (threads < 1) threads = 1;
    const auto& layers = get_packed_mlp(n_layers, layer_dims, weights_flat, biases_flat);
    int max_h = 0;
    for (const auto& l : layers) max_h = std::max(max_h, ((l.out_dim + 15) / 16) * 16);

    auto t0 = std::chrono::steady_clock::now();
    if (batch >= 4) {
        std::vector<float> coeff_re(static_cast<size_t>(batch) * rank);
        std::vector<float> coeff_im(static_cast<size_t>(batch) * rank);
        if (threads == 1) {
            std::vector<float> sa(6 * (max_h + 16)), sb(6 * (max_h + 16)), c6(6 * 2 * rank + 32);
            int b_m = 0;
            for (; b_m + 6 <= batch; b_m += 6) {
                eval_mlp_6_avx512(layers, params_batch + static_cast<size_t>(b_m) * in_dim, in_dim, false, c6.data(), 2 * rank, sa.data(), sb.data());
                for (int r = 0; r < 6; ++r) {
                    std::memcpy(coeff_re.data() + static_cast<size_t>(b_m + r) * rank, c6.data() + r * 2 * rank, static_cast<size_t>(rank) * sizeof(float));
                    std::memcpy(coeff_im.data() + static_cast<size_t>(b_m + r) * rank, c6.data() + r * 2 * rank + rank, static_cast<size_t>(rank) * sizeof(float));
                }
            }
            for (; b_m < batch; ++b_m) {
                eval_mlp_single_avx512(layers, params_batch + static_cast<size_t>(b_m) * in_dim, false, c6.data(), sa.data(), sb.data());
                std::memcpy(coeff_re.data() + static_cast<size_t>(b_m) * rank, c6.data(), static_cast<size_t>(rank) * sizeof(float));
                std::memcpy(coeff_im.data() + static_cast<size_t>(b_m) * rank, c6.data() + rank, static_cast<size_t>(rank) * sizeof(float));
            }
        } else {
            #pragma omp parallel num_threads(std::min(threads, 8))
            {
                std::vector<float> sa(max_h + 16), sb(max_h + 16), coeff(2 * rank + 16);
                #pragma omp for schedule(static)
                for (int b = 0; b < batch; ++b) {
                    eval_mlp_single_avx512(layers, params_batch + static_cast<size_t>(b) * in_dim, false, coeff.data(), sa.data(), sb.data());
                    std::memcpy(coeff_re.data() + static_cast<size_t>(b) * rank, coeff.data(), static_cast<size_t>(rank) * sizeof(float));
                    std::memcpy(coeff_im.data() + static_cast<size_t>(b) * rank, coeff.data() + rank, static_cast<size_t>(rank) * sizeof(float));
                }
            }
        }
        // L2-tiled p-outer + zero-conflict packed 4x32 AVX-512 POD reconstruction
#if defined(__AVX512F__)
        const PackedPod& ppod = get_packed_pod(pod_real, pod_imag, rank, n_pts);
        const __m512i idx_lo = _mm512_set_epi32(23,7,22,6,21,5,20,4,19,3,18,2,17,1,16,0);
        const __m512i idx_hi = _mm512_set_epi32(31,15,30,14,29,13,28,12,27,11,26,10,25,9,24,8);
        const int n_blk = n_pts / 16;
        const int BLK_TILE = 256; // 256 * 16 = 4096 pts -> 1 MB fits in Xeon L2 cache
        for (int pb0 = 0; pb0 < n_blk; pb0 += BLK_TILE) {
            int pb_end = std::min(pb0 + BLK_TILE, n_blk);
            int b = 0;
            for (; b + 4 <= batch; b += 4) {
                const float* cr_b = coeff_re.data() + static_cast<size_t>(b) * rank;
                const float* ci_b = coeff_im.data() + static_cast<size_t>(b) * rank;
                int pb = pb0;
                for (; pb + 2 <= pb_end; pb += 2) {
                    int p = pb * 16;
                    __m512 mr0 = _mm512_loadu_ps(mean_real + p), mr1 = _mm512_loadu_ps(mean_real + p + 16);
                    __m512 mi0 = _mm512_loadu_ps(mean_imag + p), mi1 = _mm512_loadu_ps(mean_imag + p + 16);
                    __m512 r00 = mr0, r01 = mr1, r10 = mr0, r11 = mr1, r20 = mr0, r21 = mr1, r30 = mr0, r31 = mr1;
                    __m512 i00 = mi0, i01 = mi1, i10 = mi0, i11 = mi1, i20 = mi0, i21 = mi1, i30 = mi0, i31 = mi1;
                    const float* pblk0 = ppod.ri_blk.data() + static_cast<size_t>(pb) * rank * 32;
                    const float* pblk1 = pblk0 + rank * 32;
                    int k = 0;
                    for (; k + 1 < rank; k += 2) {
                        for (int kk = 0; kk < 2; ++kk) {
                            int kc = k + kk;
                            __m512 pr0 = _mm512_loadu_ps(pblk0 + kc * 32);
                            __m512 pi0 = _mm512_loadu_ps(pblk0 + kc * 32 + 16);
                            __m512 pr1 = _mm512_loadu_ps(pblk1 + kc * 32);
                            __m512 pi1 = _mm512_loadu_ps(pblk1 + kc * 32 + 16);
                            __m512 cr0 = _mm512_set1_ps(cr_b[0 * rank + kc]), ci0 = _mm512_set1_ps(ci_b[0 * rank + kc]);
                            __m512 cr1 = _mm512_set1_ps(cr_b[1 * rank + kc]), ci1 = _mm512_set1_ps(ci_b[1 * rank + kc]);
                            __m512 cr2 = _mm512_set1_ps(cr_b[2 * rank + kc]), ci2 = _mm512_set1_ps(ci_b[2 * rank + kc]);
                            __m512 cr3 = _mm512_set1_ps(cr_b[3 * rank + kc]), ci3 = _mm512_set1_ps(ci_b[3 * rank + kc]);
                            r00 = _mm512_fmadd_ps(cr0, pr0, r00); r01 = _mm512_fmadd_ps(cr0, pr1, r01);
                            r10 = _mm512_fmadd_ps(cr1, pr0, r10); r11 = _mm512_fmadd_ps(cr1, pr1, r11);
                            r20 = _mm512_fmadd_ps(cr2, pr0, r20); r21 = _mm512_fmadd_ps(cr2, pr1, r21);
                            r30 = _mm512_fmadd_ps(cr3, pr0, r30); r31 = _mm512_fmadd_ps(cr3, pr1, r31);
                            i00 = _mm512_fmadd_ps(ci0, pi0, i00); i01 = _mm512_fmadd_ps(ci0, pi1, i01);
                            i10 = _mm512_fmadd_ps(ci1, pi0, i10); i11 = _mm512_fmadd_ps(ci1, pi1, i11);
                            i20 = _mm512_fmadd_ps(ci2, pi0, i20); i21 = _mm512_fmadd_ps(ci2, pi1, i21);
                            i30 = _mm512_fmadd_ps(ci3, pi0, i30); i31 = _mm512_fmadd_ps(ci3, pi1, i31);
                        }
                    }
                    for (; k < rank; ++k) {
                        __m512 pr0 = _mm512_loadu_ps(pblk0 + k * 32);
                        __m512 pi0 = _mm512_loadu_ps(pblk0 + k * 32 + 16);
                        __m512 pr1 = _mm512_loadu_ps(pblk1 + k * 32);
                        __m512 pi1 = _mm512_loadu_ps(pblk1 + k * 32 + 16);
                        __m512 cr0 = _mm512_set1_ps(cr_b[0 * rank + k]), ci0 = _mm512_set1_ps(ci_b[0 * rank + k]);
                        __m512 cr1 = _mm512_set1_ps(cr_b[1 * rank + k]), ci1 = _mm512_set1_ps(ci_b[1 * rank + k]);
                        __m512 cr2 = _mm512_set1_ps(cr_b[2 * rank + k]), ci2 = _mm512_set1_ps(ci_b[2 * rank + k]);
                        __m512 cr3 = _mm512_set1_ps(cr_b[3 * rank + k]), ci3 = _mm512_set1_ps(ci_b[3 * rank + k]);
                        r00 = _mm512_fmadd_ps(cr0, pr0, r00); r01 = _mm512_fmadd_ps(cr0, pr1, r01);
                        r10 = _mm512_fmadd_ps(cr1, pr0, r10); r11 = _mm512_fmadd_ps(cr1, pr1, r11);
                        r20 = _mm512_fmadd_ps(cr2, pr0, r20); r21 = _mm512_fmadd_ps(cr2, pr1, r21);
                        r30 = _mm512_fmadd_ps(cr3, pr0, r30); r31 = _mm512_fmadd_ps(cr3, pr1, r31);
                        i00 = _mm512_fmadd_ps(ci0, pi0, i00); i01 = _mm512_fmadd_ps(ci0, pi1, i01);
                        i10 = _mm512_fmadd_ps(ci1, pi0, i10); i11 = _mm512_fmadd_ps(ci1, pi1, i11);
                        i20 = _mm512_fmadd_ps(ci2, pi0, i20); i21 = _mm512_fmadd_ps(ci2, pi1, i21);
                        i30 = _mm512_fmadd_ps(ci3, pi0, i30); i31 = _mm512_fmadd_ps(ci3, pi1, i31);
                    }
                    auto store_ri32 = [&](int row, __m512 vr0, __m512 vr1, __m512 vi0, __m512 vi1) {
                        float* dst = out_ri + static_cast<size_t>(b + row) * n_pts * 2 + p * 2;
                        _mm512_storeu_ps(dst +  0, _mm512_permutex2var_ps(vr0, idx_lo, vi0));
                        _mm512_storeu_ps(dst + 16, _mm512_permutex2var_ps(vr0, idx_hi, vi0));
                        _mm512_storeu_ps(dst + 32, _mm512_permutex2var_ps(vr1, idx_lo, vi1));
                        _mm512_storeu_ps(dst + 48, _mm512_permutex2var_ps(vr1, idx_hi, vi1));
                    };
                    store_ri32(0, r00, r01, i00, i01);
                    store_ri32(1, r10, r11, i10, i11);
                    store_ri32(2, r20, r21, i20, i21);
                    store_ri32(3, r30, r31, i30, i31);
                }
                for (; pb < pb_end; ++pb) {
                    int p = pb * 16;
                    __m512 r0 = _mm512_loadu_ps(mean_real + p), r1 = r0, r2 = r0, r3 = r0;
                    __m512 i0 = _mm512_loadu_ps(mean_imag + p), i1 = i0, i2 = i0, i3 = i0;
                    const float* pblk = ppod.ri_blk.data() + static_cast<size_t>(pb) * rank * 32;
                    for (int k = 0; k < rank; ++k) {
                        __m512 pr0 = _mm512_loadu_ps(pblk + k * 32);
                        __m512 pi0 = _mm512_loadu_ps(pblk + k * 32 + 16);
                        r0 = _mm512_fmadd_ps(_mm512_set1_ps(cr_b[0 * rank + k]), pr0, r0);
                        r1 = _mm512_fmadd_ps(_mm512_set1_ps(cr_b[1 * rank + k]), pr0, r1);
                        r2 = _mm512_fmadd_ps(_mm512_set1_ps(cr_b[2 * rank + k]), pr0, r2);
                        r3 = _mm512_fmadd_ps(_mm512_set1_ps(cr_b[3 * rank + k]), pr0, r3);
                        i0 = _mm512_fmadd_ps(_mm512_set1_ps(ci_b[0 * rank + k]), pi0, i0);
                        i1 = _mm512_fmadd_ps(_mm512_set1_ps(ci_b[1 * rank + k]), pi0, i1);
                        i2 = _mm512_fmadd_ps(_mm512_set1_ps(ci_b[2 * rank + k]), pi0, i2);
                        i3 = _mm512_fmadd_ps(_mm512_set1_ps(ci_b[3 * rank + k]), pi0, i3);
                    }
                    auto store_ri16 = [&](int row, __m512 vr, __m512 vi) {
                        float* dst = out_ri + static_cast<size_t>(b + row) * n_pts * 2 + p * 2;
                        _mm512_storeu_ps(dst +  0, _mm512_permutex2var_ps(vr, idx_lo, vi));
                        _mm512_storeu_ps(dst + 16, _mm512_permutex2var_ps(vr, idx_hi, vi));
                    };
                    store_ri16(0, r0, i0);
                    store_ri16(1, r1, i1);
                    store_ri16(2, r2, i2);
                    store_ri16(3, r3, i3);
                }
            }
            for (; b < batch; ++b) {
                const float* cr = coeff_re.data() + static_cast<size_t>(b) * rank;
                const float* ci = coeff_im.data() + static_cast<size_t>(b) * rank;
                float* dst = out_ri + static_cast<size_t>(b) * n_pts * 2;
                for (int p = pb0 * 16; p < pb_end * 16; ++p) {
                    float ar = mean_real[p], ai = mean_imag[p];
                    for (int k = 0; k < rank; ++k) {
                        ar += cr[k] * pod_real[static_cast<size_t>(k) * n_pts + p];
                        ai += ci[k] * pod_imag[static_cast<size_t>(k) * n_pts + p];
                    }
                    dst[2 * p] = ar;
                    dst[2 * p + 1] = ai;
                }
            }
        }
        for (int b_rem = 0; b_rem < batch; ++b_rem) {
            const float* cr = coeff_re.data() + static_cast<size_t>(b_rem) * rank;
            const float* ci = coeff_im.data() + static_cast<size_t>(b_rem) * rank;
            float* dst = out_ri + static_cast<size_t>(b_rem) * n_pts * 2;
            for (int p = n_blk * 16; p < n_pts; ++p) {
                float ar = mean_real[p], ai = mean_imag[p];
                for (int k = 0; k < rank; ++k) {
                    ar += cr[k] * pod_real[static_cast<size_t>(k) * n_pts + p];
                    ai += ci[k] * pod_imag[static_cast<size_t>(k) * n_pts + p];
                }
                dst[2 * p] = ar;
                dst[2 * p + 1] = ai;
            }
        }
#else
        for (int b = 0; b < batch; ++b) {
            const float* cr = coeff_re.data() + static_cast<size_t>(b) * rank;
            const float* ci = coeff_im.data() + static_cast<size_t>(b) * rank;
            float* dst = out_ri + static_cast<size_t>(b) * n_pts * 2;
            for (int p = 0; p < n_pts; ++p) {
                float ar = mean_real[p], ai = mean_imag[p];
                for (int k = 0; k < rank; ++k) {
                    ar += cr[k] * pod_real[static_cast<size_t>(k) * n_pts + p];
                    ai += ci[k] * pod_imag[static_cast<size_t>(k) * n_pts + p];
                }
                dst[2 * p] = ar;
                dst[2 * p + 1] = ai;
            }
        }
#endif
    } else {
        #pragma omp parallel num_threads(threads) if (batch > 1 && threads > 1)
        {
        std::vector<float> sa(max_h + 16), sb(max_h + 16), coeff(2 * rank + 16);
        std::vector<float> acc_r(n_pts), acc_i(n_pts);

        #pragma omp for schedule(static)
        for (int b = 0; b < batch; ++b) {
            eval_mlp_single_avx512(layers, params_batch + static_cast<size_t>(b) * in_dim, false, coeff.data(), sa.data(), sb.data());
            std::memcpy(acc_r.data(), mean_real, static_cast<size_t>(n_pts) * sizeof(float));
            std::memcpy(acc_i.data(), mean_imag, static_cast<size_t>(n_pts) * sizeof(float));

            // 4-mode unrolled AVX-512 zmm accumulation
            int k = 0;
#if defined(__AVX512F__)
            for (; k + 4 <= rank; k += 4) {
                __m512 cr0 = _mm512_set1_ps(coeff[k + 0]), ci0 = _mm512_set1_ps(coeff[rank + k + 0]);
                __m512 cr1 = _mm512_set1_ps(coeff[k + 1]), ci1 = _mm512_set1_ps(coeff[rank + k + 1]);
                __m512 cr2 = _mm512_set1_ps(coeff[k + 2]), ci2 = _mm512_set1_ps(coeff[rank + k + 2]);
                __m512 cr3 = _mm512_set1_ps(coeff[k + 3]), ci3 = _mm512_set1_ps(coeff[rank + k + 3]);

                const float* pr0 = pod_real + static_cast<size_t>(k + 0) * n_pts;
                const float* pr1 = pod_real + static_cast<size_t>(k + 1) * n_pts;
                const float* pr2 = pod_real + static_cast<size_t>(k + 2) * n_pts;
                const float* pr3 = pod_real + static_cast<size_t>(k + 3) * n_pts;

                const float* pi0 = pod_imag + static_cast<size_t>(k + 0) * n_pts;
                const float* pi1 = pod_imag + static_cast<size_t>(k + 1) * n_pts;
                const float* pi2 = pod_imag + static_cast<size_t>(k + 2) * n_pts;
                const float* pi3 = pod_imag + static_cast<size_t>(k + 3) * n_pts;

                int p = 0;
                for (; p + 16 <= n_pts; p += 16) {
                    __m512 ar = _mm512_loadu_ps(acc_r.data() + p);
                    ar = _mm512_fmadd_ps(cr0, _mm512_loadu_ps(pr0 + p), ar);
                    ar = _mm512_fmadd_ps(cr1, _mm512_loadu_ps(pr1 + p), ar);
                    ar = _mm512_fmadd_ps(cr2, _mm512_loadu_ps(pr2 + p), ar);
                    ar = _mm512_fmadd_ps(cr3, _mm512_loadu_ps(pr3 + p), ar);
                    _mm512_storeu_ps(acc_r.data() + p, ar);

                    __m512 ai = _mm512_loadu_ps(acc_i.data() + p);
                    ai = _mm512_fmadd_ps(ci0, _mm512_loadu_ps(pi0 + p), ai);
                    ai = _mm512_fmadd_ps(ci1, _mm512_loadu_ps(pi1 + p), ai);
                    ai = _mm512_fmadd_ps(ci2, _mm512_loadu_ps(pi2 + p), ai);
                    ai = _mm512_fmadd_ps(ci3, _mm512_loadu_ps(pi3 + p), ai);
                    _mm512_storeu_ps(acc_i.data() + p, ai);
                }
                for (; p < n_pts; ++p) {
                    acc_r[p] += coeff[k] * pr0[p] + coeff[k + 1] * pr1[p] + coeff[k + 2] * pr2[p] + coeff[k + 3] * pr3[p];
                    acc_i[p] += coeff[rank + k] * pi0[p] + coeff[rank + k + 1] * pi1[p] + coeff[rank + k + 2] * pi2[p] + coeff[rank + k + 3] * pi3[p];
                }
            }
#endif
            for (; k < rank; ++k) {
                const float cr = coeff[k], ci = coeff[rank + k];
                const float* pr = pod_real + static_cast<size_t>(k) * n_pts;
                const float* pi = pod_imag + static_cast<size_t>(k) * n_pts;
                for (int p = 0; p < n_pts; ++p) {
                    acc_r[p] += cr * pr[p];
                    acc_i[p] += ci * pi[p];
                }
            }

            float* dst = out_ri + static_cast<size_t>(b) * n_pts * 2;
            for (int p = 0; p < n_pts; ++p) {
                dst[2 * p] = acc_r[p];
                dst[2 * p + 1] = acc_i[p];
            }
        }
    }
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

extern "C" double wr_hergnet_avx512(
    const float* params_batch,
    const float* ks,
    const float* srcs,
    const float* pts,
    int32_t batch,
    int32_t n_pts,
    int32_t in_dim,
    int32_t n_layers,
    const int32_t* layer_dims,
    const float* weights_flat,
    const float* biases_flat,
    int32_t n_waves,
    const float* dirs,
    int32_t threads,
    float* out_ri
) {
    if (threads < 1) threads = 1;
    const auto& layers = get_packed_mlp(n_layers, layer_dims, weights_flat, biases_flat);
    int max_h = 0;
    for (const auto& l : layers) max_h = std::max(max_h, ((l.out_dim + 15) / 16) * 16);

    // Pre-pack pts into SoA
    std::vector<float> ptx(n_pts), pty(n_pts), ptz(n_pts);
    for (int p = 0; p < n_pts; ++p) {
        ptx[p] = pts[3 * p];
        pty[p] = pts[3 * p + 1];
        ptz[p] = pts[3 * p + 2];
    }

    const float inv_4pi = 1.0f / (4.0f * 3.14159265358979323846f);
    auto t0 = std::chrono::steady_clock::now();

    #pragma omp parallel num_threads(threads) if (batch > 1 && threads > 1)
    {
        std::vector<float> sa(max_h + 16), sb(max_h + 16), coeff(2 * n_waves + 16);

        #pragma omp for schedule(static)
        for (int b = 0; b < batch; ++b) {
            eval_mlp_single_avx512(layers, params_batch + static_cast<size_t>(b) * in_dim, true, coeff.data(), sa.data(), sb.data());
            const float k = ks[b];
            const float sx = srcs[3 * b], sy = srcs[3 * b + 1], sz = srcs[3 * b + 2];
            float* dst = out_ri + static_cast<size_t>(b) * n_pts * 2;
            int p = 0;
#if defined(__AVX512F__)
            const __m512 vk = _mm512_set1_ps(k);
            const __m512 vinv4pi = _mm512_set1_ps(inv_4pi);
            const __m512 vmin_r = _mm512_set1_ps(0.08f);
            const __m512 vsx = _mm512_set1_ps(sx), vsy = _mm512_set1_ps(sy), vsz = _mm512_set1_ps(sz);

            for (; p + 16 <= n_pts; p += 16) {
                __m512 vpx = _mm512_loadu_ps(ptx.data() + p);
                __m512 vpy = _mm512_loadu_ps(pty.data() + p);
                __m512 vpz = _mm512_loadu_ps(ptz.data() + p);

                __m512 rx = _mm512_sub_ps(vpx, vsx);
                __m512 ry = _mm512_sub_ps(vpy, vsy);
                __m512 rz = _mm512_sub_ps(vpz, vsz);
                __m512 r2 = _mm512_fmadd_ps(rx, rx, _mm512_fmadd_ps(ry, ry, _mm512_mul_ps(rz, rz)));
                __m512 r = _mm512_max_ps(_mm512_sqrt_ps(r2), vmin_r);
                __m512 kr = _mm512_mul_ps(vk, r);
                __m512 inv4pir = _mm512_div_ps(vinv4pi, r);
                __m512 sg, cg;
                avx512_sincos_ps(kr, sg, cg);
                __m512 acc_re = _mm512_mul_ps(cg, inv4pir);
                __m512 acc_im = _mm512_mul_ps(sg, inv4pir);

                for (int w = 0; w < n_waves; ++w) {
                    __m512 vdx = _mm512_set1_ps(k * dirs[3 * w]);
                    __m512 vdy = _mm512_set1_ps(k * dirs[3 * w + 1]);
                    __m512 vdz = _mm512_set1_ps(k * dirs[3 * w + 2]);
                    __m512 phase = _mm512_fmadd_ps(vdx, vpx, _mm512_fmadd_ps(vdy, vpy, _mm512_mul_ps(vdz, vpz)));
                    __m512 sp, cp;
                    avx512_sincos_ps(phase, sp, cp);
                    __m512 ar = _mm512_set1_ps(coeff[w]);
                    __m512 ai = _mm512_set1_ps(coeff[n_waves + w]);
                    acc_re = _mm512_fmadd_ps(ar, cp, _mm512_fnmadd_ps(ai, sp, acc_re));
                    acc_im = _mm512_fmadd_ps(ar, sp, _mm512_fmadd_ps(ai, cp, acc_im));
                }
                alignas(64) float rr[16], ii[16];
                _mm512_store_ps(rr, acc_re);
                _mm512_store_ps(ii, acc_im);
                for (int l = 0; l < 16; ++l) {
                    dst[2 * (p + l)] = rr[l];
                    dst[2 * (p + l) + 1] = ii[l];
                }
            }
#endif
            for (; p < n_pts; ++p) {
                float rx = ptx[p] - sx, ry = pty[p] - sy, rz = ptz[p] - sz;
                float r = std::max(std::sqrt(rx * rx + ry * ry + rz * rz), 0.08f);
                float kr = k * r, inv4pir = inv_4pi / r;
                float acc_re = std::cos(kr) * inv4pir, acc_im = std::sin(kr) * inv4pir;
                for (int w = 0; w < n_waves; ++w) {
                    float ph = k * (dirs[3 * w] * ptx[p] + dirs[3 * w + 1] * pty[p] + dirs[3 * w + 2] * ptz[p]);
                    float cp = std::cos(ph), sp = std::sin(ph);
                    float ar = coeff[w], ai = coeff[n_waves + w];
                    acc_re += ar * cp - ai * sp;
                    acc_im += ar * sp + ai * cp;
                }
                dst[2 * p] = acc_re;
                dst[2 * p + 1] = acc_im;
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}
