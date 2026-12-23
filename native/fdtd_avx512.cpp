#include "wave_ultra_api.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include "omp_compat.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

inline float* alloc_aligned_f32(size_t n) {
    size_t bytes = ((n * sizeof(float) + 63) / 64) * 64;
    void* ptr = std::aligned_alloc(64, bytes);
    return static_cast<float*>(ptr);
}

inline void first_touch_zero(float* ptr, size_t n, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (size_t i = 0; i < n; ++i) {
        ptr[i] = 0.0f;
    }
}

// Compute 1D separable x-stencil: dst[x] = src[x-1] + 2*src[x] + src[x+1] for x in 1..nx-1
inline void sx_row_avx512(const float* __restrict__ src, float* __restrict__ dst, int nx) {
    int x = 1;
#if defined(__AVX512F__)
    const __m512 vtwo = _mm512_set1_ps(2.0f);
    for (; x + 16 <= nx - 1; x += 16) {
        __m512 xm = _mm512_loadu_ps(src + x - 1);
        __m512 xc = _mm512_loadu_ps(src + x);
        __m512 xp = _mm512_loadu_ps(src + x + 1);
        __m512 s = _mm512_fmadd_ps(vtwo, xc, _mm512_add_ps(xm, xp));
        _mm512_storeu_ps(dst + x, s);
    }
#endif
    for (; x < nx - 1; ++x) {
        dst[x] = src[x - 1] + 2.0f * src[x] + src[x + 1];
    }
}

// Combine 3 Sx-rows into Sy(Sx) row: dst[x] = r0[x] + 2*r1[x] + r2[x]
inline void sy_combine_avx512(
    const float* __restrict__ r0,
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    float* __restrict__ dst,
    int nx
) {
    int x = 1;
#if defined(__AVX512F__)
    const __m512 vtwo = _mm512_set1_ps(2.0f);
    for (; x + 16 <= nx - 1; x += 16) {
        __m512 a = _mm512_loadu_ps(r0 + x);
        __m512 b = _mm512_loadu_ps(r1 + x);
        __m512 c = _mm512_loadu_ps(r2 + x);
        __m512 s = _mm512_fmadd_ps(vtwo, b, _mm512_add_ps(a, c));
        _mm512_storeu_ps(dst + x, s);
    }
#endif
    for (; x < nx - 1; ++x) {
        dst[x] = r0[x] + 2.0f * r1[x] + r2[x];
    }
}

// 7-point row AVX-512 kernel
inline void step7_row_avx512(
    const float* __restrict__ pc,
    const float* __restrict__ pp,
    float* __restrict__ pn,
    int nx, size_t sy, size_t sz,
    float c0, float l2
) {
    int x = 1;
#if defined(__AVX512F__)
    const __m512 vc0 = _mm512_set1_ps(c0);
    const __m512 vl2 = _mm512_set1_ps(l2);
    for (; x + 16 <= nx - 1; x += 16) {
        __m512 xm = _mm512_loadu_ps(pc + x - 1);
        __m512 xp = _mm512_loadu_ps(pc + x + 1);
        __m512 ym = _mm512_loadu_ps(pc + x - sy);
        __m512 yp = _mm512_loadu_ps(pc + x + sy);
        __m512 zm = _mm512_loadu_ps(pc + x - sz);
        __m512 zp = _mm512_loadu_ps(pc + x + sz);
        __m512 xc = _mm512_loadu_ps(pc + x);
        __m512 xprev = _mm512_loadu_ps(pp + x);
        __m512 sum6 = _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(xm, xp), _mm512_add_ps(ym, yp)), _mm512_add_ps(zm, zp));
        __m512 res = _mm512_fmsub_ps(vc0, xc, xprev);
        res = _mm512_fmadd_ps(vl2, sum6, res);
        _mm512_storeu_ps(pn + x, res);
    }
#endif
    for (; x < nx - 1; ++x) {
        float sum6 = pc[x - 1] + pc[x + 1] + pc[x - sy] + pc[x + sy] + pc[x - sz] + pc[x + sz];
        pn[x] = c0 * pc[x] + l2 * sum6 - pp[x];
    }
}

// Separable 27-point IWB update for row (y, z) using precomputed Sx rows on planes z-1, z, z+1
// L27_iwb(p) = (1/16) * Sz(Sy(Sx(p))) - 4*p => pn = (2 - 4*lambda2)*pc + (lambda2/16)*SzSySx(pc) - pp
inline void step27_sep_final_row_avx512(
    const float* __restrict__ pc,
    const float* __restrict__ pp,
    float* __restrict__ pn,
    const float* __restrict__ sy_zm,
    const float* __restrict__ sy_zc,
    const float* __restrict__ sy_zp,
    int nx,
    float c_center,
    float w16
) {
    int x = 1;
#if defined(__AVX512F__)
    const __m512 vcc = _mm512_set1_ps(c_center);
    const __m512 vw = _mm512_set1_ps(w16);
    const __m512 vtwo = _mm512_set1_ps(2.0f);
    for (; x + 16 <= nx - 1; x += 16) {
        __m512 szm = _mm512_loadu_ps(sy_zm + x);
        __m512 szc = _mm512_loadu_ps(sy_zc + x);
        __m512 szp = _mm512_loadu_ps(sy_zp + x);
        __m512 sz_val = _mm512_fmadd_ps(vtwo, szc, _mm512_add_ps(szm, szp));
        __m512 xc = _mm512_loadu_ps(pc + x);
        __m512 xprev = _mm512_loadu_ps(pp + x);
        __m512 res = _mm512_fmsub_ps(vcc, xc, xprev);
        res = _mm512_fmadd_ps(vw, sz_val, res);
        _mm512_storeu_ps(pn + x, res);
    }
#endif
    for (; x < nx - 1; ++x) {
        float sz_val = sy_zm[x] + 2.0f * sy_zc[x] + sy_zp[x];
        pn[x] = c_center * pc[x] + w16 * sz_val - pp[x];
    }
}

inline void step27_direct_row_avx512(
    const float* __restrict__ pc,
    const float* __restrict__ pp,
    float* __restrict__ pn,
    int nx, size_t sy, size_t sz,
    float c0, float wa, float we, float wc
) {
    int x = 1;
#if defined(__AVX512F__)
    const __m512 vc0 = _mm512_set1_ps(c0);
    const __m512 vwa = _mm512_set1_ps(wa);
    const __m512 vwe = _mm512_set1_ps(we);
    const __m512 vwc = _mm512_set1_ps(wc);
    for (; x + 16 <= nx - 1; x += 16) {
        const float* p = pc + x;
        __m512 sa = _mm512_add_ps(
            _mm512_add_ps(_mm512_loadu_ps(p - 1), _mm512_loadu_ps(p + 1)),
            _mm512_add_ps(
                _mm512_add_ps(_mm512_loadu_ps(p - sy), _mm512_loadu_ps(p + sy)),
                _mm512_add_ps(_mm512_loadu_ps(p - sz), _mm512_loadu_ps(p + sz))
            )
        );
        __m512 se = _mm512_add_ps(
            _mm512_add_ps(
                _mm512_add_ps(_mm512_loadu_ps(p - sy - 1), _mm512_loadu_ps(p - sy + 1)),
                _mm512_add_ps(_mm512_loadu_ps(p + sy - 1), _mm512_loadu_ps(p + sy + 1))
            ),
            _mm512_add_ps(
                _mm512_add_ps(
                    _mm512_add_ps(_mm512_loadu_ps(p - sz - 1), _mm512_loadu_ps(p - sz + 1)),
                    _mm512_add_ps(_mm512_loadu_ps(p + sz - 1), _mm512_loadu_ps(p + sz + 1))
                ),
                _mm512_add_ps(
                    _mm512_add_ps(_mm512_loadu_ps(p - sz - sy), _mm512_loadu_ps(p - sz + sy)),
                    _mm512_add_ps(_mm512_loadu_ps(p + sz - sy), _mm512_loadu_ps(p + sz + sy))
                )
            )
        );
        __m512 sc = _mm512_add_ps(
            _mm512_add_ps(
                _mm512_add_ps(_mm512_loadu_ps(p - sz - sy - 1), _mm512_loadu_ps(p - sz - sy + 1)),
                _mm512_add_ps(_mm512_loadu_ps(p - sz + sy - 1), _mm512_loadu_ps(p - sz + sy + 1))
            ),
            _mm512_add_ps(
                _mm512_add_ps(_mm512_loadu_ps(p + sz - sy - 1), _mm512_loadu_ps(p + sz - sy + 1)),
                _mm512_add_ps(_mm512_loadu_ps(p + sz + sy - 1), _mm512_loadu_ps(p + sz + sy + 1))
            )
        );
        __m512 res = _mm512_fmsub_ps(vc0, _mm512_loadu_ps(p), _mm512_loadu_ps(pp + x));
        res = _mm512_fmadd_ps(vwa, sa, res);
        res = _mm512_fmadd_ps(vwe, se, res);
        res = _mm512_fmadd_ps(vwc, sc, res);
        _mm512_storeu_ps(pn + x, res);
    }
#endif
    for (; x < nx - 1; ++x) {
        const float* p = pc + x;
        float sa = p[-1] + p[1] + p[-sy] + p[sy] + p[-sz] + p[sz];
        float se = p[-sy-1] + p[-sy+1] + p[sy-1] + p[sy+1]
                 + p[-sz-1] + p[-sz+1] + p[sz-1] + p[sz+1]
                 + p[-sz-sy] + p[-sz+sy] + p[sz-sy] + p[sz+sy];
        float sc = p[-sz-sy-1] + p[-sz-sy+1] + p[-sz+sy-1] + p[-sz+sy+1]
                 + p[sz-sy-1] + p[sz-sy+1] + p[sz+sy-1] + p[sz+sy+1];
        pn[x] = c0 * p[0] + wa * sa + we * se + wc * sc - pp[x];
    }
}

// Ghost-point locally-reacting Robin boundary + optional multi-pole ADE auxiliary update
void apply_robin_or_ade_boundaries(
    const float* __restrict__ pc,
    const float* __restrict__ pp,
    float* __restrict__ pn,
    int nx, int ny, int nz,
    size_t sy, size_t sz,
    float lambda, float robin_alpha,
    int n_ade_poles, const float* ade_a, const float* ade_b,
    std::vector<float>& ade_mem
) {
    const float refl = std::sqrt(std::max(0.0f, 1.0f - robin_alpha));
    const float beta = (1.0f - refl) / (1.0f + refl + 1e-12f);
    const float l2 = lambda * lambda;
    const float lb = lambda * beta;

    float ade_gain = 0.0f;
    if (n_ade_poles > 0 && ade_a && ade_b) {
        for (int p = 0; p < n_ade_poles; ++p) {
            ade_gain += ade_b[p];
        }
    }

    #pragma omp for schedule(static)
    for (int z = 0; z < nz; ++z) {
        bool z_bnd = (z == 0 || z == nz - 1);
        for (int y = 0; y < ny; ++y) {
            bool y_bnd = (y == 0 || y == ny - 1);
            int x_step = (z_bnd || y_bnd) ? 1 : std::max(1, nx - 1);
            for (int x = 0; x < nx; x += x_step) {
                if (!z_bnd && !y_bnd && x > 0 && x < nx - 1) {
                    continue;
                }
                size_t i = static_cast<size_t>(z) * sz + static_cast<size_t>(y) * sy + static_cast<size_t>(x);
                float n_faces = 0.0f;
                float sum_x = (x == 0) ? (n_faces += 1.0f, 2.0f * pc[i + 1])
                            : (x + 1 == nx) ? (n_faces += 1.0f, 2.0f * pc[i - 1])
                            : (pc[i - 1] + pc[i + 1]);
                float sum_y = (y == 0) ? (n_faces += 1.0f, 2.0f * pc[i + sy])
                            : (y + 1 == ny) ? (n_faces += 1.0f, 2.0f * pc[i - sy])
                            : (pc[i - sy] + pc[i + sy]);
                float sum_z = (z == 0) ? (n_faces += 1.0f, 2.0f * pc[i + sz])
                            : (z + 1 == nz) ? (n_faces += 1.0f, 2.0f * pc[i - sz])
                            : (pc[i - sz] + pc[i + sz]);

                float lb_eff = lb + lambda * ade_gain;
                float k_lb = n_faces * lb_eff;
                float ade_src = 0.0f;
                if (n_ade_poles > 0 && !ade_mem.empty()) {
                    size_t base = i * static_cast<size_t>(n_ade_poles);
                    for (int p = 0; p < n_ade_poles; ++p) {
                        ade_src += ade_a[p] * ade_mem[base + p];
                    }
                }
                float num = 2.0f * pc[i] + l2 * (sum_x + sum_y + sum_z - 6.0f * pc[i]) + (k_lb - 1.0f) * pp[i] - n_faces * lambda * ade_src;
                float p_new = num / (1.0f + k_lb);
                pn[i] = p_new;
                if (n_ade_poles > 0 && !ade_mem.empty()) {
                    float dp = 0.5f * (p_new - pp[i]);
                    size_t base = i * static_cast<size_t>(n_ade_poles);
                    for (int p = 0; p < n_ade_poles; ++p) {
                        ade_mem[base + p] = ade_a[p] * ade_mem[base + p] + ade_b[p] * dp;
                    }
                }
            }
        }
    }
}

// True 3D Staggered Velocity-Pressure CFS-CPML (Roden & Gedney 2000)
double run_cfs_cpml_staggered(
    int nx, int ny, int nz, int steps,
    float dx, float dt, float c,
    int sx, int sy_i, int sz_i,
    int rx, int ry_i, int rz_i,
    int pml_layers, int threads,
    float* out_rec
) {
    const size_t sy = static_cast<size_t>(nx);
    const size_t sz = static_cast<size_t>(nx) * static_cast<size_t>(ny);
    const size_t total = sz * static_cast<size_t>(nz);
    const float rho = 1.21f;
    const float K_bulk = rho * c * c;
    const float dt_rho_dx = dt / (rho * dx);
    const float dt_K_dx = (K_bulk * dt) / dx;

    std::vector<float> p(total, 0.0f), vx(total, 0.0f), vy(total, 0.0f), vz(total, 0.0f);
    std::vector<float> psi_vx(total, 0.0f), psi_vy(total, 0.0f), psi_vz(total, 0.0f);
    std::vector<float> psi_px(total, 0.0f), psi_py(total, 0.0f), psi_pz(total, 0.0f);

    // Build 1D CFS-CPML coefficients per axis: b_e, c_e, inv_kappa (offset=0 for p-nodes, 0.5 for v-nodes)
    auto build_axis_cpml = [&](int n, float offset, std::vector<float>& b, std::vector<float>& c_arr, std::vector<float>& inv_k) {
        b.assign(n, 0.0f);
        c_arr.assign(n, 0.0f);
        inv_k.assign(n, 1.0f);
        if (pml_layers <= 0) return;
        const float m = static_cast<float>(pml_layers);
        const float sigma_opt = (3.0f + 1.0f) * c * 13.8155f / (2.0f * m * dx);
        const float kappa_max = 1.5f;
        const float alpha_max = 0.08f * (c / dx);
        for (int i = 0; i < n; ++i) {
            float pos = static_cast<float>(i) + offset;
            float d = 0.0f;
            if (pos < m) d = (m - pos) / m;
            else if (pos > static_cast<float>(n - 1) - m) d = (pos - (static_cast<float>(n - 1) - m)) / m;
            d = std::max(0.0f, std::min(1.0f, d));
            if (d > 0.0f) {
                float d3 = d * d * d;
                float sigma = sigma_opt * d3;
                float kappa = 1.0f + (kappa_max - 1.0f) * d3;
                float alpha = alpha_max * (1.0f - d);
                float sig_k = sigma / kappa + alpha;
                float b_val = std::exp(-sig_k * dt);
                b[i] = b_val;
                c_arr[i] = (sig_k > 1e-12f) ? (sigma / (kappa * (sigma + kappa * alpha))) * (b_val - 1.0f) : 0.0f;
                inv_k[i] = 1.0f / kappa;
            }
        }
    };

    std::vector<float> bx_p, cx_p, ikx_p, by_p, cy_p, iky_p, bz_p, cz_p, ikz_p;
    std::vector<float> bx_v, cx_v, ikx_v, by_v, cy_v, iky_v, bz_v, cz_v, ikz_v;
    build_axis_cpml(nx, 0.0f, bx_p, cx_p, ikx_p);
    build_axis_cpml(ny, 0.0f, by_p, cy_p, iky_p);
    build_axis_cpml(nz, 0.0f, bz_p, cz_p, ikz_p);
    build_axis_cpml(nx, 0.5f, bx_v, cx_v, ikx_v);
    build_axis_cpml(ny, 0.5f, by_v, cy_v, iky_v);
    build_axis_cpml(nz, 0.5f, bz_v, cz_v, ikz_v);

    const size_t src_idx = static_cast<size_t>(sz_i) * sz + static_cast<size_t>(sy_i) * sy + static_cast<size_t>(sx);
    const size_t rec_idx = static_cast<size_t>(rz_i) * sz + static_cast<size_t>(ry_i) * sy + static_cast<size_t>(rx);

    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel num_threads(threads)
    {
        for (int t = 0; t < steps; ++t) {
            // Update velocities vx, vy, vz
            #pragma omp for schedule(static)
            for (int z = 0; z < nz - 1; ++z) {
                for (int y = 0; y < ny - 1; ++y) {
                    size_t row = static_cast<size_t>(z) * sz + static_cast<size_t>(y) * sy;
                    for (int x = 0; x < nx - 1; ++x) {
                        size_t i = row + x;
                        float dpx = p[i + 1] - p[i];
                        psi_vx[i] = bx_v[x] * psi_vx[i] + cx_v[x] * dpx;
                        vx[i] -= dt_rho_dx * (ikx_v[x] * dpx + psi_vx[i]);

                        float dpy = p[i + sy] - p[i];
                        psi_vy[i] = by_v[y] * psi_vy[i] + cy_v[y] * dpy;
                        vy[i] -= dt_rho_dx * (iky_v[y] * dpy + psi_vy[i]);

                        float dpz = p[i + sz] - p[i];
                        psi_vz[i] = bz_v[z] * psi_vz[i] + cz_v[z] * dpz;
                        vz[i] -= dt_rho_dx * (ikz_v[z] * dpz + psi_vz[i]);
                    }
                }
            }
            // Update pressure p
            #pragma omp for schedule(static)
            for (int z = 1; z < nz - 1; ++z) {
                for (int y = 1; y < ny - 1; ++y) {
                    size_t row = static_cast<size_t>(z) * sz + static_cast<size_t>(y) * sy;
                    for (int x = 1; x < nx - 1; ++x) {
                        size_t i = row + x;
                        float dvx = vx[i] - vx[i - 1];
                        psi_px[i] = bx_p[x] * psi_px[i] + cx_p[x] * dvx;
                        float dvy = vy[i] - vy[i - sy];
                        psi_py[i] = by_p[y] * psi_py[i] + cy_p[y] * dvy;
                        float dvz = vz[i] - vz[i - sz];
                        psi_pz[i] = bz_p[z] * psi_pz[i] + cz_p[z] * dvz;
                        p[i] -= dt_K_dx * ((ikx_p[x] * dvx + psi_px[i]) + (iky_p[y] * dvy + psi_py[i]) + (ikz_p[z] * dvz + psi_pz[i]));
                    }
                }
            }
            #pragma omp single
            {
                float d = static_cast<float>(t - 30);
                p[src_idx] += std::exp(-0.02f * d * d);
                out_rec[t] = p[rec_idx];
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

} // namespace

extern "C" double wr_fdtd_avx512(
    int32_t nx, int32_t ny, int32_t nz,
    int32_t steps,
    float dx, float dt, float c,
    int32_t sx, int32_t sy_i, int32_t sz_i,
    int32_t rx, int32_t ry_i, int32_t rz_i,
    int32_t scheme,
    int32_t boundary_mode,
    float robin_alpha,
    int32_t pml_layers,
    int32_t n_ade_poles,
    const float* ade_a,
    const float* ade_b,
    const uint8_t* solid_mask,
    int32_t threads,
    float* out_rec
) {
    if (nx < 3 || ny < 3 || nz < 3 || steps <= 0) return 0.0;
    if (sx < 0 || sx >= nx || sy_i < 0 || sy_i >= ny || sz_i < 0 || sz_i >= nz) return 0.0;
    if (rx < 0 || rx >= nx || ry_i < 0 || ry_i >= ny || rz_i < 0 || rz_i >= nz) return 0.0;
    if (threads < 1) threads = 1;

    if (boundary_mode == 3) {
        return run_cfs_cpml_staggered(nx, ny, nz, steps, dx, dt, c, sx, sy_i, sz_i, rx, ry_i, rz_i, pml_layers >= 0 ? pml_layers : 8, threads, out_rec);
    }

    const size_t sy = static_cast<size_t>(nx);
    const size_t sz = static_cast<size_t>(nx) * static_cast<size_t>(ny);
    const size_t total = sz * static_cast<size_t>(nz);

    float* p_prev = alloc_aligned_f32(total);
    float* p_curr = alloc_aligned_f32(total);
    float* p_next = alloc_aligned_f32(total);

    std::vector<float> ade_mem;
    if (boundary_mode == 4 && n_ade_poles > 0) {
        ade_mem.assign(total * static_cast<size_t>(n_ade_poles), 0.0f);
    }

    const float lambda = (c * dt) / dx;
    const float lambda2 = lambda * lambda;
    const float c0_7 = 2.0f - 6.0f * lambda2;
    const float c0_27 = 2.0f - 4.0f * lambda2;
    const float w16 = lambda2 * 0.0625f;

    const size_t src_idx = static_cast<size_t>(sz_i) * sz + static_cast<size_t>(sy_i) * sy + static_cast<size_t>(sx);
    const size_t rec_idx = static_cast<size_t>(rz_i) * sz + static_cast<size_t>(ry_i) * sy + static_cast<size_t>(rx);

    auto t0 = std::chrono::steady_clock::now();

    if (scheme == 0) {
        // 7-point AVX-512 zmm FDTD with row-level first-touch & 1 barrier per step
        const int y_inner = ny - 2;
        const int n_rows = (nz - 2) * y_inner;
        const int src_row_id = (sz_i - 1) * y_inner + (sy_i - 1);
        const int rec_row_id = (rz_i - 1) * y_inner + (ry_i - 1);
        const bool src_in_inner = (sz_i >= 1 && sz_i < nz - 1 && sy_i >= 1 && sy_i < ny - 1);
        const bool rec_in_inner = (rz_i >= 1 && rz_i < nz - 1 && ry_i >= 1 && ry_i < ny - 1);

        #pragma omp parallel num_threads(threads)
        {
            int tid = omp_get_thread_num();
            int nthr = omp_get_num_threads();
            int row_beg = (tid * n_rows) / nthr;
            int row_end = ((tid + 1) * n_rows) / nthr;
            if (tid == 0) {
                std::memset(p_prev, 0, sz * sizeof(float));
                std::memset(p_curr, 0, sz * sizeof(float));
                std::memset(p_next, 0, sz * sizeof(float));
                size_t top_off = static_cast<size_t>(nz - 1) * sz;
                std::memset(p_prev + top_off, 0, sz * sizeof(float));
                std::memset(p_curr + top_off, 0, sz * sizeof(float));
                std::memset(p_next + top_off, 0, sz * sizeof(float));
            }
            for (int r = row_beg; r < row_end; ++r) {
                int z = 1 + r / y_inner;
                int y = 1 + r % y_inner;
                size_t row = static_cast<size_t>(z) * sz + static_cast<size_t>(y) * sy;
                std::memset(p_prev + row, 0, sy * sizeof(float));
                std::memset(p_curr + row, 0, sy * sizeof(float));
                std::memset(p_next + row, 0, sy * sizeof(float));
                if (y == 1) {
                    std::memset(p_prev + static_cast<size_t>(z) * sz, 0, sy * sizeof(float));
                    std::memset(p_curr + static_cast<size_t>(z) * sz, 0, sy * sizeof(float));
                    std::memset(p_next + static_cast<size_t>(z) * sz, 0, sy * sizeof(float));
                    size_t yb = static_cast<size_t>(z) * sz + static_cast<size_t>(ny - 1) * sy;
                    std::memset(p_prev + yb, 0, sy * sizeof(float));
                    std::memset(p_curr + yb, 0, sy * sizeof(float));
                    std::memset(p_next + yb, 0, sy * sizeof(float));
                }
            }
            #pragma omp barrier
            if (tid == 0) {
                p_curr[src_idx] += std::exp(-0.02f * 30.0f * 30.0f);
            }
            #pragma omp barrier

            bool owns_rec = rec_in_inner ? (rec_row_id >= row_beg && rec_row_id < row_end) : (tid == 0);
            bool owns_src = src_in_inner ? (src_row_id >= row_beg && src_row_id < row_end) : (tid == 0);
            bool need_bnd = (boundary_mode == 1 || boundary_mode == 2 || boundary_mode == 4);
            float* pp = p_prev;
            float* pc = p_curr;
            float* pn = p_next;

            for (int t = 0; t < steps; ++t) {
                for (int r = row_beg; r < row_end; ++r) {
                    int z = 1 + r / y_inner;
                    int y = 1 + r % y_inner;
                    size_t row = static_cast<size_t>(z) * sz + static_cast<size_t>(y) * sy;
                    step7_row_avx512(pc + row, pp + row, pn + row, nx, sy, sz, c0_7, lambda2);
                    if (boundary_mode == 5 && solid_mask) {
                        for (int x = 1; x < nx - 1; ++x) {
                            if (solid_mask[row + x]) pn[row + x] = 0.0f;
                        }
                    }
                }

                if (need_bnd) {
                    #pragma omp barrier
                    float alpha_eff = (boundary_mode == 1) ? 0.0f : robin_alpha;
                    apply_robin_or_ade_boundaries(
                        pc, pp, pn, nx, ny, nz, sy, sz, lambda, alpha_eff,
                        (boundary_mode == 4) ? n_ade_poles : 0, ade_a, ade_b, ade_mem
                    );
                }

                if (owns_rec) out_rec[t] = pn[rec_idx];
                if (owns_src && t + 1 < steps) {
                    float d = static_cast<float>((t + 1) - 30);
                    pn[src_idx] += std::exp(-0.02f * d * d);
                }
                #pragma omp barrier
                float* tmp = pp;
                pp = pc;
                pc = pn;
                pn = tmp;
            }
        }
    } else if (nz <= 128) {
        // Direct AVX-512 27-pt IWB kernel with row-level first-touch & 1 barrier per step
        const float c0_dir = 2.0f - 3.5f * lambda2;
        const float wa = 0.25f * lambda2;
        const float we = 0.125f * lambda2;
        const float wc = 0.0625f * lambda2;
        const int y_inner = ny - 2;
        const int n_rows = (nz - 2) * y_inner;
        const int src_row_id = (sz_i - 1) * y_inner + (sy_i - 1);
        const int rec_row_id = (rz_i - 1) * y_inner + (ry_i - 1);
        const bool src_in_inner = (sz_i >= 1 && sz_i < nz - 1 && sy_i >= 1 && sy_i < ny - 1);
        const bool rec_in_inner = (rz_i >= 1 && rz_i < nz - 1 && ry_i >= 1 && ry_i < ny - 1);

        #pragma omp parallel num_threads(threads)
        {
            int tid = omp_get_thread_num();
            int nthr = omp_get_num_threads();
            int row_beg = (tid * n_rows) / nthr;
            int row_end = ((tid + 1) * n_rows) / nthr;
            if (tid == 0) {
                std::memset(p_prev, 0, sz * sizeof(float));
                std::memset(p_curr, 0, sz * sizeof(float));
                std::memset(p_next, 0, sz * sizeof(float));
                size_t top_off = static_cast<size_t>(nz - 1) * sz;
                std::memset(p_prev + top_off, 0, sz * sizeof(float));
                std::memset(p_curr + top_off, 0, sz * sizeof(float));
                std::memset(p_next + top_off, 0, sz * sizeof(float));
            }
            for (int r = row_beg; r < row_end; ++r) {
                int z = 1 + r / y_inner;
                int y = 1 + r % y_inner;
                size_t row = static_cast<size_t>(z) * sz + static_cast<size_t>(y) * sy;
                std::memset(p_prev + row, 0, sy * sizeof(float));
                std::memset(p_curr + row, 0, sy * sizeof(float));
                std::memset(p_next + row, 0, sy * sizeof(float));
                if (y == 1) {
                    std::memset(p_prev + static_cast<size_t>(z) * sz, 0, sy * sizeof(float));
                    std::memset(p_curr + static_cast<size_t>(z) * sz, 0, sy * sizeof(float));
                    std::memset(p_next + static_cast<size_t>(z) * sz, 0, sy * sizeof(float));
                    size_t yb = static_cast<size_t>(z) * sz + static_cast<size_t>(ny - 1) * sy;
                    std::memset(p_prev + yb, 0, sy * sizeof(float));
                    std::memset(p_curr + yb, 0, sy * sizeof(float));
                    std::memset(p_next + yb, 0, sy * sizeof(float));
                }
            }
            #pragma omp barrier
            if (tid == 0) {
                p_curr[src_idx] += std::exp(-0.02f * 30.0f * 30.0f);
            }
            #pragma omp barrier

            bool owns_rec = rec_in_inner ? (rec_row_id >= row_beg && rec_row_id < row_end) : (tid == 0);
            bool owns_src = src_in_inner ? (src_row_id >= row_beg && src_row_id < row_end) : (tid == 0);
            bool need_bnd = (boundary_mode == 1 || boundary_mode == 2 || boundary_mode == 4);
            float* pp = p_prev;
            float* pc = p_curr;
            float* pn = p_next;

            for (int t = 0; t < steps; ++t) {
                for (int r = row_beg; r < row_end; ++r) {
                    int z = 1 + r / y_inner;
                    int y = 1 + r % y_inner;
                    size_t row = static_cast<size_t>(z) * sz + static_cast<size_t>(y) * sy;
                    step27_direct_row_avx512(pc + row, pp + row, pn + row, nx, sy, sz, c0_dir, wa, we, wc);
                    if (boundary_mode == 5 && solid_mask) {
                        for (int x = 1; x < nx - 1; ++x) {
                            if (solid_mask[row + x]) pn[row + x] = 0.0f;
                        }
                    }
                }
                if (need_bnd) {
                    #pragma omp barrier
                    float alpha_eff = (boundary_mode == 1) ? 0.0f : robin_alpha;
                    apply_robin_or_ade_boundaries(
                        pc, pp, pn, nx, ny, nz, sy, sz, lambda, alpha_eff,
                        (boundary_mode == 4) ? n_ade_poles : 0, ade_a, ade_b, ade_mem
                    );
                }
                if (owns_rec) out_rec[t] = pn[rec_idx];
                if (owns_src && t + 1 < steps) {
                    float d = static_cast<float>((t + 1) - 30);
                    pn[src_idx] += std::exp(-0.02f * d * d);
                }
                #pragma omp barrier
                float* tmp = pp;
                pp = pc;
                pc = pn;
                pn = tmp;
            }
        }
    } else {
        // Separable-Factorized 27-pt IWB AVX-512 zmm FDTD with 1 barrier per step
        first_touch_zero(p_prev, total, threads);
        first_touch_zero(p_curr, total, threads);
        first_touch_zero(p_next, total, threads);
        p_curr[src_idx] += std::exp(-0.02f * 30.0f * 30.0f);
        #pragma omp parallel num_threads(threads)
        {
            int tid = omp_get_thread_num();
            int nthr = omp_get_num_threads();
            int z_inner = nz - 2;
            int z_beg = 1 + (tid * z_inner) / nthr;
            int z_end = 1 + ((tid + 1) * z_inner) / nthr;
            bool owns_rec = (rz_i >= z_beg && rz_i < z_end) || ((rz_i == 0 || rz_i == nz - 1) && tid == 0);
            bool owns_src = (sz_i >= z_beg && sz_i < z_end) || ((sz_i == 0 || sz_i == nz - 1) && tid == 0);
            bool need_bnd = (boundary_mode == 1 || boundary_mode == 2 || boundary_mode == 4);
            float* pp = p_prev;
            float* pc = p_curr;
            float* pn = p_next;

            size_t plane_elems = static_cast<size_t>(ny) * static_cast<size_t>(nx);
            std::vector<float> sx_buf(3 * static_cast<size_t>(nx), 0.0f);
            std::vector<float> sy_planes(3 * plane_elems, 0.0f);

            auto compute_sy_plane = [&](int z_plane, float* dst_sy_plane) {
                const float* p_z = pc + static_cast<size_t>(z_plane) * sz;
                float* r0 = sx_buf.data();
                float* r1 = sx_buf.data() + nx;
                float* r2 = sx_buf.data() + 2 * nx;
                sx_row_avx512(p_z, r0, nx);
                sx_row_avx512(p_z + sy, r1, nx);
                for (int y = 1; y < ny - 1; ++y) {
                    sx_row_avx512(p_z + static_cast<size_t>(y + 1) * sy, r2, nx);
                    sy_combine_avx512(r0, r1, r2, dst_sy_plane + static_cast<size_t>(y) * nx, nx);
                    float* tmp = r0; r0 = r1; r1 = r2; r2 = tmp;
                }
            };

            for (int t = 0; t < steps; ++t) {
                if (z_beg < z_end) {
                    float* p0 = sy_planes.data();
                    float* p1 = sy_planes.data() + plane_elems;
                    float* p2 = sy_planes.data() + 2 * plane_elems;
                    compute_sy_plane(z_beg - 1, p0);
                    compute_sy_plane(z_beg, p1);
                    for (int z = z_beg; z < z_end; ++z) {
                        compute_sy_plane(z + 1, p2);
                        size_t z_off = static_cast<size_t>(z) * sz;
                        for (int y = 1; y < ny - 1; ++y) {
                            size_t y_off = static_cast<size_t>(y) * sy;
                            size_t row = z_off + y_off;
                            step27_sep_final_row_avx512(
                                pc + row, pp + row, pn + row,
                                p0 + y_off, p1 + y_off, p2 + y_off,
                                nx, c0_27, w16
                            );
                            if (boundary_mode == 5 && solid_mask) {
                                for (int x = 1; x < nx - 1; ++x) {
                                    if (solid_mask[row + x]) pn[row + x] = 0.0f;
                                }
                            }
                        }
                        float* tmp = p0; p0 = p1; p1 = p2; p2 = tmp;
                    }
                }

                if (need_bnd) {
                    #pragma omp barrier
                    float alpha_eff = (boundary_mode == 1) ? 0.0f : robin_alpha;
                    apply_robin_or_ade_boundaries(
                        pc, pp, pn, nx, ny, nz, sy, sz, lambda, alpha_eff,
                        (boundary_mode == 4) ? n_ade_poles : 0, ade_a, ade_b, ade_mem
                    );
                }

                if (owns_rec) out_rec[t] = pn[rec_idx];
                if (owns_src && t + 1 < steps) {
                    float d = static_cast<float>((t + 1) - 30);
                    pn[src_idx] += std::exp(-0.02f * d * d);
                }
                #pragma omp barrier
                float* tmp = pp;
                pp = pc;
                pc = pn;
                pn = tmp;
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    std::free(p_prev);
    std::free(p_curr);
    std::free(p_next);
    return std::chrono::duration<double>(t1 - t0).count();
}

extern "C" double wr_fdtd_batch_recs(
    int32_t nx, int32_t ny, int32_t nz,
    int32_t steps,
    float dx, float dt, float c,
    int32_t sx, int32_t sy_i, int32_t sz_i,
    int32_t n_recs,
    const int32_t* rec_ijk,
    float robin_alpha,
    const uint8_t* solid_mask,
    int32_t ambisonics_order,
    int32_t use_gpu,
    int32_t threads,
    float* out_recs
) {
    if (nx < 3 || ny < 3 || nz < 3 || steps <= 0 || n_recs <= 0 || !rec_ijk || !out_recs) return -1.0;
    if (use_gpu && wr_cuda_available()) {
        double gdt = wr_cuda_fdtd_batch_recs(
            nx, ny, nz, steps, dx, dt, c, sx, sy_i, sz_i,
            n_recs, rec_ijk, robin_alpha, solid_mask, ambisonics_order, out_recs
        );
        if (gdt >= 0.0) return gdt;
    }
    if (threads < 1) threads = 1;
    const int n_ch = (ambisonics_order >= 1) ? 4 : 1;
    const size_t sy = static_cast<size_t>(nx);
    const size_t sz = sy * static_cast<size_t>(ny);
    const size_t total = sz * static_cast<size_t>(nz);

    float* p_prev = alloc_aligned_f32(total);
    float* p_curr = alloc_aligned_f32(total);
    float* p_next = alloc_aligned_f32(total);
    if (!p_prev || !p_curr || !p_next) {
        std::free(p_prev);
        std::free(p_curr);
        std::free(p_next);
        return -1.0;
    }
    first_touch_zero(p_prev, total, threads);
    first_touch_zero(p_curr, total, threads);
    first_touch_zero(p_next, total, threads);

    const float lambda = std::min(0.50f, (c * dt) / dx);
    const float lambda2 = lambda * lambda;
    // Convert diffuse Sabine absorption to normal-incidence locally-reacting impedance (Paris factor ~0.5)
    const float alpha_norm = std::min(0.99f, 0.5f * robin_alpha);
    const float refl = std::sqrt(std::max(0.0f, 1.0f - alpha_norm));
    const float beta = (1.0f - refl) / (1.0f + refl + 1e-12f);
    // Symmetric Finite-Volume (Bilbao 2013 / Hamilton 2016) Robin boundary coefficient
    const float lb_half = 0.5f * lambda * beta;
    const float rho = 1.21f;
    const float vel_scale = dt / (rho * dx);
    const float z_gain = rho * c;
    constexpr int FDTD_SRC_T0 = 24;

    sx = std::max(1, std::min(nx - 2, sx));
    sy_i = std::max(1, std::min(ny - 2, sy_i));
    sz_i = std::max(1, std::min(nz - 2, sz_i));
    const size_t src_idx = static_cast<size_t>(sz_i) * sz + static_cast<size_t>(sy_i) * sy + sx;

    std::vector<int32_t> rx_v(n_recs), ry_v(n_recs), rz_v(n_recs);
    std::vector<size_t> ridx_v(n_recs);
    for (int r = 0; r < n_recs; ++r) {
        int rx = std::max(1, std::min(nx - 2, rec_ijk[3 * r + 0]));
        int ry = std::max(1, std::min(ny - 2, rec_ijk[3 * r + 1]));
        int rz = std::max(1, std::min(nz - 2, rec_ijk[3 * r + 2]));
        rx_v[r] = rx; ry_v[r] = ry; rz_v[r] = rz;
        ridx_v[r] = static_cast<size_t>(rz) * sz + static_cast<size_t>(ry) * sy + rx;
    }
    std::vector<float> vx(n_recs, 0.0f), vy(n_recs, 0.0f), vz(n_recs, 0.0f);

    auto t0 = std::chrono::steady_clock::now();
    float* pp = p_prev;
    float* pc = p_curr;
    float* pn = p_next;

    #pragma omp parallel num_threads(threads)
    {
        for (int t = 0; t < steps; ++t) {
            #pragma omp for schedule(static)
            for (int z = 1; z < nz - 1; ++z) {
                size_t z_off = static_cast<size_t>(z) * sz;
                for (int y = 1; y < ny - 1; ++y) {
                    size_t row = z_off + static_cast<size_t>(y) * sy;
                    for (int x = 1; x < nx - 1; ++x) {
                        size_t i = row + x;
                        if (solid_mask && solid_mask[i]) {
                            pn[i] = 0.0f;
                            continue;
                        }
                        float pc_i = pc[i];
                        float sum_diff = 0.0f;
                        int n_solid = 0;
                        if (!solid_mask || !solid_mask[i - 1])  sum_diff += pc[i - 1]  - pc_i; else n_solid++;
                        if (!solid_mask || !solid_mask[i + 1])  sum_diff += pc[i + 1]  - pc_i; else n_solid++;
                        if (!solid_mask || !solid_mask[i - sy]) sum_diff += pc[i - sy] - pc_i; else n_solid++;
                        if (!solid_mask || !solid_mask[i + sy]) sum_diff += pc[i + sy] - pc_i; else n_solid++;
                        if (!solid_mask || !solid_mask[i - sz]) sum_diff += pc[i - sz] - pc_i; else n_solid++;
                        if (!solid_mask || !solid_mask[i + sz]) sum_diff += pc[i + sz] - pc_i; else n_solid++;
                        float k_lb = static_cast<float>(n_solid) * lb_half;
                        pn[i] = (2.0f * pc_i + lambda2 * sum_diff + (k_lb - 1.0f) * pp[i]) / (1.0f + k_lb);
                    }
                }
            }
            #pragma omp single
            {
                float d_t = static_cast<float>(t - FDTD_SRC_T0);
                if (std::fabs(d_t) < 20.0f && (!solid_mask || !solid_mask[src_idx])) {
                    pn[src_idx] += -0.14f * d_t * std::exp(-0.035f * d_t * d_t);
                }
                for (int r = 0; r < n_recs; ++r) {
                    size_t ri = ridx_v[r];
                    float* dst_r = out_recs + static_cast<size_t>(r) * n_ch * steps;
                    if (solid_mask && solid_mask[ri]) {
                        for (int ch = 0; ch < n_ch; ++ch) {
                            dst_r[static_cast<size_t>(ch) * steps + t] = 0.0f;
                        }
                        continue;
                    }
                    float p_val = pn[ri];
                    dst_r[t] = p_val;
                    if (n_ch == 4) {
                        auto grad_1d = [&](size_t nm, size_t np) -> float {
                            bool sm = (solid_mask && solid_mask[nm]);
                            bool sp = (solid_mask && solid_mask[np]);
                            if (!sm && !sp) return 0.5f * (pn[np] - pn[nm]);
                            if (!sp) return pn[np] - p_val;
                            if (!sm) return p_val - pn[nm];
                            return 0.0f;
                        };
                        vx[r] -= vel_scale * grad_1d(ri - 1, ri + 1);
                        vy[r] -= vel_scale * grad_1d(ri - sy, ri + sy);
                        vz[r] -= vel_scale * grad_1d(ri - sz, ri + sz);
                        // ACN/SN3D: 0=W, 1=Y, 2=Z, 3=X; negative rho*c*v points toward +source
                        dst_r[static_cast<size_t>(1) * steps + t] = -z_gain * vy[r];
                        dst_r[static_cast<size_t>(2) * steps + t] = -z_gain * vz[r];
                        dst_r[static_cast<size_t>(3) * steps + t] = -z_gain * vx[r];
                    }
                }
                float* tmp = pp;
                pp = pc;
                pc = pn;
                pn = tmp;
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    std::free(p_prev);
    std::free(p_curr);
    std::free(p_next);
    return std::chrono::duration<double>(t1 - t0).count();
}
