#include "waverattle_api.h"

#include "omp_compat.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace {

using cdouble = std::complex<double>;
constexpr double PI_D = 3.14159265358979323846;

struct FaceKey {
    int32_t a, b, c;
    bool operator==(const FaceKey& o) const { return a == o.a && b == o.b && c == o.c; }
};
struct FaceHash {
    size_t operator()(const FaceKey& k) const {
        return (static_cast<size_t>(k.a) * 73856093u) ^ (static_cast<size_t>(k.b) * 19349663u) ^ (static_cast<size_t>(k.c) * 83492791u);
    }
};

// Complex Bessel J_0(z) and J_1(z) for Stinson/Kirchhoff circular micro-tube thermo-viscous model
inline void bessel_j0_j1(cdouble z, cdouble& j0, cdouble& j1) {
    if (std::abs(z) < 12.0) {
        cdouble z2 = -0.25 * z * z;
        cdouble t0(1.0, 0.0), s0(1.0, 0.0);
        cdouble t1 = 0.5 * z, s1 = 0.5 * z;
        for (int k = 1; k <= 30; ++k) {
            t0 *= z2 / static_cast<double>(k * k);
            s0 += t0;
            t1 *= z2 / static_cast<double>(k * (k + 1));
            s1 += t1;
            if (std::abs(t0) < 1e-16 && std::abs(t1) < 1e-16) break;
        }
        j0 = s0;
        j1 = s1;
    } else {
        // Ensure Im(z) >= 0 symmetry for cos/sin asymptotic
        cdouble coeff = std::sqrt(2.0 / (PI_D * z));
        j0 = coeff * std::cos(z - 0.25 * PI_D);
        j1 = coeff * std::cos(z - 0.75 * PI_D);
    }
}

struct CsrMat {
    int n;
    std::vector<int32_t> row_ptr, col_idx;
    std::vector<cdouble> vals, diag;
};

CsrMat build_csr(int n, const std::vector<std::vector<int32_t>>& adj_in) {
    CsrMat mat;
    mat.n = n;
    mat.row_ptr.resize(n + 1, 0);
    std::vector<std::vector<int32_t>> adj = adj_in;
    for (int i = 0; i < n; ++i) {
        std::sort(adj[i].begin(), adj[i].end());
        adj[i].erase(std::unique(adj[i].begin(), adj[i].end()), adj[i].end());
        mat.row_ptr[i + 1] = mat.row_ptr[i] + static_cast<int32_t>(adj[i].size());
    }
    mat.col_idx.resize(mat.row_ptr[n]);
    for (int i = 0; i < n; ++i) std::copy(adj[i].begin(), adj[i].end(), mat.col_idx.begin() + mat.row_ptr[i]);
    mat.vals.assign(mat.row_ptr[n], 0.0);
    mat.diag.assign(n, 0.0);
    return mat;
}

inline void csr_add(CsrMat& mat, int32_t r, int32_t c, cdouble v) {
    auto it = std::lower_bound(mat.col_idx.begin() + mat.row_ptr[r], mat.col_idx.begin() + mat.row_ptr[r + 1], c);
    if (it != mat.col_idx.begin() + mat.row_ptr[r + 1] && *it == c) {
        mat.vals[it - mat.col_idx.begin()] += v;
    }
}

void solve_csr_bicgstab_jacobi(const CsrMat& A, const std::vector<cdouble>& b, std::vector<cdouble>& x, double tol, int max_iter) {
    int n = A.n;
    x.assign(n, 0.0);
    std::vector<cdouble> r = b, r0 = b, p(n, 0.0), v(n, 0.0), s(n, 0.0), t(n, 0.0), y(n, 0.0), z(n, 0.0);
    double b_norm = 0.0;
    for (int i = 0; i < n; ++i) b_norm += std::norm(b[i]);
    b_norm = std::sqrt(b_norm);
    if (b_norm < 1e-30) return;

    auto mv = [&](const std::vector<cdouble>& in, std::vector<cdouble>& out) {
        for (int i = 0; i < n; ++i) {
            cdouble acc(0.0, 0.0);
            for (int ptr = A.row_ptr[i]; ptr < A.row_ptr[i + 1]; ++ptr) acc += A.vals[ptr] * in[A.col_idx[ptr]];
            out[i] = acc;
        }
    };
    auto prec = [&](const std::vector<cdouble>& in, std::vector<cdouble>& out) {
        for (int i = 0; i < n; ++i) out[i] = (std::norm(A.diag[i]) > 1e-30) ? (in[i] / A.diag[i]) : in[i];
    };

    cdouble rho(1.0, 0.0), alpha(1.0, 0.0), omega(1.0, 0.0);
    for (int it = 0; it < max_iter; ++it) {
        cdouble rho_new(0.0, 0.0);
        for (int i = 0; i < n; ++i) rho_new += std::conj(r0[i]) * r[i];
        if (std::norm(rho_new) < 1e-60) break;
        cdouble beta = (it == 0) ? cdouble(0.0, 0.0) : (rho_new / rho) * (alpha / omega);
        for (int i = 0; i < n; ++i) p[i] = r[i] + beta * (p[i] - omega * v[i]);
        prec(p, y);
        mv(y, v);
        cdouble r0v(0.0, 0.0);
        for (int i = 0; i < n; ++i) r0v += std::conj(r0[i]) * v[i];
        if (std::norm(r0v) < 1e-60) break;
        alpha = rho_new / r0v;
        double sn2 = 0.0;
        for (int i = 0; i < n; ++i) { s[i] = r[i] - alpha * v[i]; sn2 += std::norm(s[i]); }
        if (std::sqrt(sn2) / b_norm < tol) {
            for (int i = 0; i < n; ++i) x[i] += alpha * y[i];
            break;
        }
        prec(s, z);
        mv(z, t);
        double tt = 0.0; cdouble ts(0.0, 0.0);
        for (int i = 0; i < n; ++i) { tt += std::norm(t[i]); ts += std::conj(t[i]) * s[i]; }
        if (tt < 1e-60) break;
        omega = ts / tt;
        if (std::norm(omega) < 1e-60) break;
        double rn2 = 0.0;
        for (int i = 0; i < n; ++i) {
            x[i] += alpha * y[i] + omega * z[i];
            r[i] = s[i] - omega * t[i];
            rn2 += std::norm(r[i]);
        }
        rho = rho_new;
        if (std::sqrt(rn2) / b_norm < tol) break;
    }
}

} // namespace

// ---- 1. Unstructured 3D Tetrahedral Nodal DGTD (4 nodes/tet, LS-RK4, Upwind Riemann Flux) ----
extern "C" double wr_dgtd_3d(
    const float* nodes, int32_t n_nodes,
    const int32_t* tets, int32_t n_tets,
    float c, float rho,
    float wall_refl,
    float sx, float sy, float sz,
    float rx, float ry, float rz,
    float dt, int32_t steps,
    int32_t threads,
    float* out_rec
) {
    if (n_nodes <= 0 || n_tets <= 0 || steps <= 0) return 0.0;
    if (threads < 1) threads = 1;

    const float Z0 = rho * c;
    const float K_bulk = rho * c * c;
    const float inv_rho = 1.0f / rho;

    struct TetDG {
        float gx[4], gy[4], gz[4];
        float vol;
        int32_t nb_tet[4];       // -1 if boundary
        int32_t nb_face[4];      // local face index in neighbor
        float f_area[4];
        float f_nrm[4][3];
        int32_t f_nodes[4][3];   // local node indices 0..3
        int32_t nb_fnodes[4][3]; // matching local node indices in neighbor tet
    };
    std::vector<TetDG> dg(n_tets);

    // Precompute geometry & volume gradients
    static const int tf[4][3] = {{0,2,1}, {0,1,3}, {1,2,3}, {0,3,2}};
    struct FEntry { int32_t tet, f; int32_t gnodes[3]; };
    std::unordered_map<FaceKey, FEntry, FaceHash> fmap;
    fmap.reserve(static_cast<size_t>(n_tets) * 2);

    int32_t src_tet = 0, rec_tet = 0;
    float best_sd2 = 1e30f, best_rd2 = 1e30f;

    for (int t = 0; t < n_tets; ++t) {
        const int32_t* tv = tets + 4 * t;
        float x[4], y[4], z[4];
        float cx = 0, cy = 0, cz = 0;
        for (int i = 0; i < 4; ++i) {
            x[i] = nodes[3 * tv[i] + 0]; y[i] = nodes[3 * tv[i] + 1]; z[i] = nodes[3 * tv[i] + 2];
            cx += x[i]; cy += y[i]; cz += z[i];
        }
        cx *= 0.25f; cy *= 0.25f; cz *= 0.25f;
        float sd2 = (cx-sx)*(cx-sx) + (cy-sy)*(cy-sy) + (cz-sz)*(cz-sz);
        float rd2 = (cx-rx)*(cx-rx) + (cy-ry)*(cy-ry) + (cz-rz)*(cz-rz);
        if (sd2 < best_sd2) { best_sd2 = sd2; src_tet = t; }
        if (rd2 < best_rd2) { best_rd2 = rd2; rec_tet = t; }

        double j00 = x[1]-x[0], j01 = x[2]-x[0], j02 = x[3]-x[0];
        double j10 = y[1]-y[0], j11 = y[2]-y[0], j12 = y[3]-y[0];
        double j20 = z[1]-z[0], j21 = z[2]-z[0], j22 = z[3]-z[0];
        double det = j00*(j11*j22 - j12*j21) - j01*(j10*j22 - j12*j20) + j02*(j10*j21 - j11*j20);
        dg[t].vol = static_cast<float>(std::fabs(det) / 6.0);
        double inv_det = (std::fabs(det) > 1e-18) ? (1.0 / det) : 0.0;

        dg[t].gx[1] = static_cast<float>((j11*j22 - j12*j21)*inv_det);
        dg[t].gy[1] = static_cast<float>((j02*j21 - j01*j22)*inv_det);
        dg[t].gz[1] = static_cast<float>((j01*j12 - j02*j11)*inv_det);
        dg[t].gx[2] = static_cast<float>((j12*j20 - j10*j22)*inv_det);
        dg[t].gy[2] = static_cast<float>((j00*j22 - j02*j20)*inv_det);
        dg[t].gz[2] = static_cast<float>((j02*j10 - j00*j12)*inv_det);
        dg[t].gx[3] = static_cast<float>((j10*j21 - j11*j20)*inv_det);
        dg[t].gy[3] = static_cast<float>((j01*j20 - j00*j21)*inv_det);
        dg[t].gz[3] = static_cast<float>((j00*j11 - j01*j10)*inv_det);
        dg[t].gx[0] = -(dg[t].gx[1] + dg[t].gx[2] + dg[t].gx[3]);
        dg[t].gy[0] = -(dg[t].gy[1] + dg[t].gy[2] + dg[t].gy[3]);
        dg[t].gz[0] = -(dg[t].gz[1] + dg[t].gz[2] + dg[t].gz[3]);

        for (int f = 0; f < 4; ++f) {
            dg[t].nb_tet[f] = -1;
            int l0 = tf[f][0], l1 = tf[f][1], l2 = tf[f][2];
            dg[t].f_nodes[f][0] = l0; dg[t].f_nodes[f][1] = l1; dg[t].f_nodes[f][2] = l2;
            float e1x = x[l1]-x[l0], e1y = y[l1]-y[l0], e1z = z[l1]-z[l0];
            float e2x = x[l2]-x[l0], e2y = y[l2]-y[l0], e2z = z[l2]-z[l0];
            float nx = e1y*e2z - e1z*e2y, ny = e1z*e2x - e1x*e2z, nz = e1x*e2y - e1y*e2x;
            float nlen = std::sqrt(nx*nx + ny*ny + nz*nz);
            dg[t].f_area[f] = 0.5f * nlen;
            float sgn = ((x[l0]-cx)*nx + (y[l0]-cy)*ny + (z[l0]-cz)*nz) >= 0.0f ? 1.0f : -1.0f;
            float inv_l = sgn / std::max(nlen, 1e-12f);
            dg[t].f_nrm[f][0] = nx * inv_l;
            dg[t].f_nrm[f][1] = ny * inv_l;
            dg[t].f_nrm[f][2] = nz * inv_l;

            int32_t s[3] = {tv[l0], tv[l1], tv[l2]};
            std::sort(s, s + 3);
            FaceKey key{s[0], s[1], s[2]};
            auto it = fmap.find(key);
            if (it == fmap.end()) {
                fmap.emplace(key, FEntry{t, f, {tv[l0], tv[l1], tv[l2]}});
            } else {
                int32_t ot = it->second.tet, of = it->second.f;
                dg[t].nb_tet[f] = ot;
                dg[t].nb_face[f] = of;
                dg[ot].nb_tet[of] = t;
                dg[ot].nb_face[of] = f;
                for (int k = 0; k < 3; ++k) {
                    int32_t g_id = tv[dg[t].f_nodes[f][k]];
                    for (int m = 0; m < 3; ++m) {
                        if (tets[4 * ot + dg[ot].f_nodes[of][m]] == g_id) dg[t].nb_fnodes[f][k] = dg[ot].f_nodes[of][m];
                        if (tv[dg[t].f_nodes[f][m]] == tets[4 * ot + dg[ot].f_nodes[of][k]]) dg[ot].nb_fnodes[of][k] = dg[t].f_nodes[f][m];
                    }
                }
            }
        }
    }

    // 4 fields * 4 nodes per tet = 16 floats/tet
    size_t n_dof = static_cast<size_t>(n_tets) * 4;
    std::vector<float> p(n_dof, 0.0f), vx(n_dof, 0.0f), vy(n_dof, 0.0f), vz(n_dof, 0.0f);
    std::vector<float> rp(n_dof, 0.0f), rvx(n_dof, 0.0f), rvy(n_dof, 0.0f), rvz(n_dof, 0.0f);

    // P1 reference M^{-1} * M_face lift factor on tet: for nodal P1, M = V/20*(I + 1), M^{-1} = (5/V)*(4*I - 1)
    // Surface mass M_f / 12*(I + 1) => lift_f[a][b] = area_f / (3*vol) * (4*delta_{ab} - 1)? Wait:
    // Actually M_ij = V/20 * (1 + delta_ij), M_f_ab = A/12 * (1 + delta_ab).
    // For weak-form DG: M * dq/dt = + int_V (grad N . F) dV - int_dV N * F_num . n dS.
    // Using lumped mass M_lump = V/4 * I (standard stable acoustic nodal/lumped DGTD, CFL ~ 0.35):
    // dq_i/dt = (4/V) * (sum_j (V/4) * grad_j - sum_face (A/3) * F_num)!
    // Even cleaner: exact M^{-1} for linear tet! Wait: M^{-1}_{ab} * (V) = 20*(delta_{ab}*1 - 1/5) = 20*delta - 4.
    // Check: sum_b (20*delta_{ab} - 4) * (1 + delta_{bc})/20 = (20*(1+delta_{ac}) - 4*(5))/20 = delta_{ac}! EXACT!

    // Carpenter-Kennedy LS-RK4 coefficients
    static const float rk_a[5] = {0.0f, -567301805773.0f/1357537059087.0f, -2404267990393.0f/2016746695238.0f, -3550918686646.0f/2091501179385.0f, -1275806237668.0f/842570457699.0f};
    static const float rk_b[5] = {1432997174477.0f/9575080441755.0f, 5161836677717.0f/13612068292357.0f, 1720146321549.0f/2090206949498.0f, 3134564353537.0f/4481467310338.0f, 2277821191437.0f/14882151754819.0f};
    static const float rk_c[5] = {0.0f, 1432997174477.0f/9575080441755.0f, 2526269341429.0f/6820363962896.0f, 2006345519317.0f/3224310063776.0f, 2802321613138.0f/2924317926251.0f};

    std::vector<float> rhs_p(n_dof), rhs_vx(n_dof), rhs_vy(n_dof), rhs_vz(n_dof);
    auto t0 = std::chrono::steady_clock::now();

    #pragma omp parallel num_threads(threads)
    {
        for (int step = 0; step < steps; ++step) {
            float t_cur = step * dt;
            for (int st = 0; st < 5; ++st) {
                float t_stg = t_cur + rk_c[st] * dt;
                float d_src = (t_stg / dt) - 30.0f;
                float src_val = 100.0f * std::exp(-0.02f * d_src * d_src);

                #pragma omp for schedule(static)
                for (int t = 0; t < n_tets; ++t) {
                    const TetDG& elem = dg[t];
                    const float* pe = p.data() + 4 * t;
                    const float* vxe = vx.data() + 4 * t;
                    const float* vye = vy.data() + 4 * t;
                    const float* vze = vz.data() + 4 * t;

                    // Constant volume gradients across P1 element
                    float dpx = 0, dpy = 0, dpz = 0, div_v = 0;
                    for (int a = 0; a < 4; ++a) {
                        dpx += pe[a] * elem.gx[a];
                        dpy += pe[a] * elem.gy[a];
                        dpz += pe[a] * elem.gz[a];
                        div_v += vxe[a]*elem.gx[a] + vye[a]*elem.gy[a] + vze[a]*elem.gz[a];
                    }

                    // Accumulate nodal strong-form RHS = -vol/4 * grad + surface penalty lift
                    float fp[4], fvx[4], fvy[4], fvz[4];
                    float v4 = elem.vol * 0.25f;
                    for (int a = 0; a < 4; ++a) {
                        fp[a] = -K_bulk * div_v * v4;
                        fvx[a] = -inv_rho * dpx * v4;
                        fvy[a] = -inv_rho * dpy * v4;
                        fvz[a] = -inv_rho * dpz * v4;
                    }
                    if (t == src_tet) {
                        for (int a = 0; a < 4; ++a) fp[a] += src_val * 0.25f;
                    }

                    // Face upwind Riemann flux with exact P1 face mass M_f = (A/12)*(I + 11^T)
                    for (int f = 0; f < 4; ++f) {
                        float nx = elem.f_nrm[f][0], ny = elem.f_nrm[f][1], nz = elem.f_nrm[f][2];
                        float a12 = elem.f_area[f] / 12.0f;
                        int nb = elem.nb_tet[f];
                        float p_j[3], v_j[3];
                        for (int k = 0; k < 3; ++k) {
                            int la = elem.f_nodes[f][k];
                            float p_in = pe[la];
                            float vn_in = vxe[la]*nx + vye[la]*ny + vze[la]*nz;
                            if (nb >= 0) {
                                int lb = elem.nb_fnodes[f][k];
                                float p_out = p[4 * nb + lb];
                                float vn_out = vx[4 * nb + lb]*nx + vy[4 * nb + lb]*ny + vz[4 * nb + lb]*nz;
                                p_j[k] = 0.5f * (p_in - p_out) - 0.5f * Z0 * (vn_in - vn_out);
                                v_j[k] = 0.5f * (vn_in - vn_out) - (0.5f / Z0) * (p_in - p_out);
                            } else {
                                float p_out = wall_refl * p_in;
                                float vn_out = -wall_refl * vn_in;
                                p_j[k] = 0.5f * (p_in - p_out) - 0.5f * Z0 * (vn_in - vn_out);
                                v_j[k] = 0.5f * (vn_in - vn_out) - (0.5f / Z0) * (p_in - p_out);
                            }
                        }
                        float sp_j = p_j[0] + p_j[1] + p_j[2];
                        float sv_j = v_j[0] + v_j[1] + v_j[2];
                        for (int k = 0; k < 3; ++k) {
                            int la = elem.f_nodes[f][k];
                            float mp = a12 * (sp_j + p_j[k]);
                            float mv = a12 * (sv_j + v_j[k]);
                            fp[la] += K_bulk * mv;
                            fvx[la] += inv_rho * mp * nx;
                            fvy[la] += inv_rho * mp * ny;
                            fvz[la] += inv_rho * mp * nz;
                        }
                    }

                    // Apply exact M^{-1} = (1/vol)*(20*I - 4*11^T)
                    float inv_v = 1.0f / std::max(elem.vol, 1e-18f);
                    float sp = fp[0]+fp[1]+fp[2]+fp[3];
                    float svx = fvx[0]+fvx[1]+fvx[2]+fvx[3];
                    float svy = fvy[0]+fvy[1]+fvy[2]+fvy[3];
                    float svz = fvz[0]+fvz[1]+fvz[2]+fvz[3];
                    for (int a = 0; a < 4; ++a) {
                        rhs_p[4*t + a] = inv_v * (20.0f * fp[a] - 4.0f * sp);
                        rhs_vx[4*t + a] = inv_v * (20.0f * fvx[a] - 4.0f * svx);
                        rhs_vy[4*t + a] = inv_v * (20.0f * fvy[a] - 4.0f * svy);
                        rhs_vz[4*t + a] = inv_v * (20.0f * fvz[a] - 4.0f * svz);
                    }
                }

                #pragma omp for schedule(static)
                for (size_t i = 0; i < n_dof; ++i) {
                    rp[i] = rk_a[st] * rp[i] + dt * rhs_p[i];
                    rvx[i] = rk_a[st] * rvx[i] + dt * rhs_vx[i];
                    rvy[i] = rk_a[st] * rvy[i] + dt * rhs_vy[i];
                    rvz[i] = rk_a[st] * rvz[i] + dt * rhs_vz[i];
                    p[i] += rk_b[st] * rp[i];
                    vx[i] += rk_b[st] * rvx[i];
                    vy[i] += rk_b[st] * rvy[i];
                    vz[i] += rk_b[st] * rvz[i];
                }
            }
            #pragma omp single
            {
                out_rec[step] = 0.25f * (p[4*rec_tet] + p[4*rec_tet+1] + p[4*rec_tet+2] + p[4*rec_tet+3]);
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

// ---- 2. Vibro-Acoustics FSI (Monolithic 3D Elasticity + Acoustic Fluid FEM) ----
extern "C" double wr_vibro_fsi_3d(
    const float* nodes, int32_t n_nodes,
    const int32_t* tets, int32_t n_tets,
    const int32_t* elem_domain,
    const float* freqs, int32_t n_freqs,
    float rho_f, float c_f,
    float E_young, float nu_poisson, float rho_s, float eta_loss,
    float force_x, float force_y, float force_z,
    int32_t src_node,
    int32_t threads,
    float* out_p_fluid_ri,
    float* out_u_solid_ri
) {
    if (n_nodes <= 0 || n_tets <= 0 || n_freqs <= 0) return 0.0;
    if (threads < 1) threads = 1;

    // 4 DOFs per node: (ux, uy, uz, p) -> monolithic coupled system
    const int n_dof = n_nodes * 4;
    std::vector<std::vector<int32_t>> adj(n_dof);
    for (int t = 0; t < n_tets; ++t) {
        const int32_t* tv = tets + 4 * t;
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
                for (int da = 0; da < 4; ++da) {
                    for (int db = 0; db < 4; ++db) {
                        adj[4 * tv[a] + da].push_back(4 * tv[b] + db);
                    }
                }
            }
        }
    }
    CsrMat base_A = build_csr(n_dof, adj);

    // Detect FSI interface faces between fluid (0) and solid (1)
    struct FsiFace { int32_t n[3]; double area; double nrm[3]; };
    std::vector<FsiFace> fsi_faces;
    static const int tf[4][3] = {{0,2,1}, {0,1,3}, {1,2,3}, {0,3,2}};
    struct FInf { int32_t t, f; };
    std::unordered_map<FaceKey, FInf, FaceHash> fmap;
    for (int t = 0; t < n_tets; ++t) {
        const int32_t* tv = tets + 4 * t;
        for (int f = 0; f < 4; ++f) {
            int32_t s[3] = {tv[tf[f][0]], tv[tf[f][1]], tv[tf[f][2]]};
            std::sort(s, s + 3);
            FaceKey key{s[0], s[1], s[2]};
            auto it = fmap.find(key);
            if (it == fmap.end()) {
                fmap.emplace(key, FInf{t, f});
            } else {
                int ot = it->second.t;
                if (elem_domain[t] != elem_domain[ot]) {
                    int fluid_t = (elem_domain[t] == 0) ? t : ot;
                    int fluid_f = (elem_domain[t] == 0) ? f : it->second.f;
                    const int32_t* ftv = tets + 4 * fluid_t;
                    int32_t n0 = ftv[tf[fluid_f][0]], n1 = ftv[tf[fluid_f][1]], n2 = ftv[tf[fluid_f][2]];
                    double x0 = nodes[3*n0], y0 = nodes[3*n0+1], z0 = nodes[3*n0+2];
                    double e1x = nodes[3*n1]-x0, e1y = nodes[3*n1+1]-y0, e1z = nodes[3*n1+2]-z0;
                    double e2x = nodes[3*n2]-x0, e2y = nodes[3*n2+1]-y0, e2z = nodes[3*n2+2]-z0;
                    double nx = e1y*e2z - e1z*e2y, ny = e1z*e2x - e1x*e2z, nz = e1x*e2y - e1y*e2x;
                    double len = std::sqrt(nx*nx + ny*ny + nz*nz);
                    double cx = 0.25*(nodes[3*ftv[0]]+nodes[3*ftv[1]]+nodes[3*ftv[2]]+nodes[3*ftv[3]]);
                    double cy = 0.25*(nodes[3*ftv[0]+1]+nodes[3*ftv[1]+1]+nodes[3*ftv[2]+1]+nodes[3*ftv[3]+1]);
                    double cz = 0.25*(nodes[3*ftv[0]+2]+nodes[3*ftv[1]+2]+nodes[3*ftv[2]+2]+nodes[3*ftv[3]+2]);
                    double sgn = ((x0-cx)*nx + (y0-cy)*ny + (z0-cz)*nz) >= 0.0 ? 1.0 : -1.0;
                    fsi_faces.push_back({{n0, n1, n2}, 0.5 * len, {sgn*nx/len, sgn*ny/len, sgn*nz/len}});
                }
            }
        }
    }

    double lam_s = (E_young * nu_poisson) / ((1.0 + nu_poisson) * (1.0 - 2.0 * nu_poisson));
    double mu_s = E_young / (2.0 * (1.0 + nu_poisson));

    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int f_i = 0; f_i < n_freqs; ++f_i) {
        double omega = 2.0 * PI_D * static_cast<double>(freqs[f_i]);
        double omega2 = omega * omega;
        CsrMat A = base_A;

        for (int t = 0; t < n_tets; ++t) {
            const int32_t* tv = tets + 4 * t;
            double x[4], y[4], z[4];
            for (int i = 0; i < 4; ++i) { x[i]=nodes[3*tv[i]]; y[i]=nodes[3*tv[i]+1]; z[i]=nodes[3*tv[i]+2]; }
            double j00=x[1]-x[0], j01=x[2]-x[0], j02=x[3]-x[0];
            double j10=y[1]-y[0], j11=y[2]-y[0], j12=y[3]-y[0];
            double j20=z[1]-z[0], j21=z[2]-z[0], j22=z[3]-z[0];
            double det = j00*(j11*j22-j12*j21)-j01*(j10*j22-j12*j20)+j02*(j10*j21-j11*j20);
            double vol = std::fabs(det) / 6.0;
            if (vol < 1e-18) continue;
            double inv_det = 1.0 / det;
            double gx[4], gy[4], gz[4];
            gx[1]=(j11*j22-j12*j21)*inv_det; gy[1]=(j02*j21-j01*j22)*inv_det; gz[1]=(j01*j12-j02*j11)*inv_det;
            gx[2]=(j12*j20-j10*j22)*inv_det; gy[2]=(j00*j22-j02*j20)*inv_det; gz[2]=(j02*j10-j00*j12)*inv_det;
            gx[3]=(j10*j21-j11*j20)*inv_det; gy[3]=(j01*j20-j00*j21)*inv_det; gz[3]=(j00*j11-j01*j10)*inv_det;
            gx[0]=-(gx[1]+gx[2]+gx[3]); gy[0]=-(gy[1]+gy[2]+gy[3]); gz[0]=-(gz[1]+gz[2]+gz[3]);

            if (elem_domain[t] == 0) {
                double inv_c2 = 1.0 / (static_cast<double>(c_f) * c_f);
                for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) {
                    double k_ab = vol * (gx[a]*gx[b] + gy[a]*gy[b] + gz[a]*gz[b]);
                    double m_ab = (a == b ? 0.1 : 0.05) * vol;
                    csr_add(A, 4*tv[a]+3, 4*tv[b]+3, (k_ab - omega2 * inv_c2 * m_ab) / rho_f);
                }
            } else {
                cdouble damp(1.0, static_cast<double>(eta_loss));
                for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) {
                    double m_ab = (a == b ? 0.1 : 0.05) * vol * rho_s;
                    double ga[3] = {gx[a], gy[a], gz[a]}, gb[3] = {gx[b], gy[b], gz[b]};
                    double gdot = ga[0]*gb[0] + ga[1]*gb[1] + ga[2]*gb[2];
                    for (int d1 = 0; d1 < 3; ++d1) {
                        for (int d2 = 0; d2 < 3; ++d2) {
                            double k_ij = vol * (lam_s * ga[d1] * gb[d2] + mu_s * ga[d2] * gb[d1] + (d1 == d2 ? mu_s * gdot : 0.0));
                            cdouble val = damp * k_ij - ((d1 == d2) ? omega2 * m_ab : 0.0);
                            csr_add(A, 4*tv[a]+d1, 4*tv[b]+d2, val);
                        }
                    }
                }
            }
        }

        // FSI interface coupling: -int_FSI N_u^T n N_p dS and +omega^2 * int_FSI N_p N_u . n dS
        for (const auto& fc : fsi_faces) {
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    double w = fc.area * ((a == b) ? (1.0 / 6.0) : (1.0 / 12.0));
                    for (int d = 0; d < 3; ++d) {
                        double q = w * fc.nrm[d];
                        csr_add(A, 4*fc.n[a]+d, 4*fc.n[b]+3, -q);
                        csr_add(A, 4*fc.n[b]+3, 4*fc.n[a]+d, -omega2 * q);
                    }
                }
            }
        }

        // Pin unused DOFs (pure-fluid nodes have no u, pure-solid nodes have no p) to identity=1
        for (int i = 0; i < n_dof; ++i) {
            for (int p = A.row_ptr[i]; p < A.row_ptr[i + 1]; ++p) {
                if (A.col_idx[p] == i) {
                    if (std::norm(A.vals[p]) < 1e-30) A.vals[p] = 1.0;
                    A.diag[i] = A.vals[p];
                    break;
                }
            }
        }

        std::vector<cdouble> rhs(n_dof, 0.0), sol;
        if (src_node >= 0 && src_node < n_nodes) {
            rhs[4 * src_node + 0] = force_x;
            rhs[4 * src_node + 1] = force_y;
            rhs[4 * src_node + 2] = force_z;
        }
        bool solved_cudss = false;
        if (n_dof >= 2000 && wr_cuda_cudss_available()) {
            int32_t nnz = static_cast<int32_t>(A.col_idx.size());
            std::vector<double> vre(nnz), vim(nnz), rre(n_dof), rim(n_dof), ore(n_dof), oim(n_dof);
            for (int32_t i = 0; i < nnz; ++i) { vre[i] = A.vals[i].real(); vim[i] = A.vals[i].imag(); }
            for (int i = 0; i < n_dof; ++i) { rre[i] = rhs[i].real(); rim[i] = rhs[i].imag(); }
            if (wr_cuda_sparse_solve_c64(n_dof, nnz, A.row_ptr.data(), A.col_idx.data(), vre.data(), vim.data(), rre.data(), rim.data(), 1, 0, (n_dof >= 60000) ? 1 : 0, ore.data(), oim.data()) >= 0.0) {
                sol.resize(n_dof);
                for (int i = 0; i < n_dof; ++i) sol[i] = cdouble(ore[i], oim[i]);
                solved_cudss = true;
            }
        }
        if (!solved_cudss) {
            solve_csr_bicgstab_jacobi(A, rhs, sol, 1e-6, 1500);
        }

        float* pf = out_p_fluid_ri + static_cast<size_t>(f_i) * n_nodes * 2;
        float* us = out_u_solid_ri + static_cast<size_t>(f_i) * n_nodes * 6;
        for (int i = 0; i < n_nodes; ++i) {
            pf[2*i+0] = static_cast<float>(sol[4*i+3].real());
            pf[2*i+1] = static_cast<float>(sol[4*i+3].imag());
            for (int d = 0; d < 3; ++d) {
                us[6*i + 2*d + 0] = static_cast<float>(sol[4*i+d].real());
                us[6*i + 2*d + 1] = static_cast<float>(sol[4*i+d].imag());
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

// ---- 3. Thermo-Viscous Acoustics (Stinson / Kirchhoff Circular Tube & Narrow Slit) ----
extern "C" double wr_thermoviscous_3d(
    int32_t geom_kind,
    float geom_param,
    float length_m,
    const float* freqs, int32_t n_freqs,
    float rho0, float c0, float mu, float kappa_th, float cp, float gamma_gas,
    float* out_k_re, float* out_k_im,
    float* out_z_re, float* out_z_im
) {
    auto t0 = std::chrono::steady_clock::now();
    double nu_visc = static_cast<double>(mu) / rho0;
    double alpha_th = static_cast<double>(kappa_th) / (rho0 * cp);
    double P0_bulk = static_cast<double>(rho0) * c0 * c0 / gamma_gas;

    for (int i = 0; i < n_freqs; ++i) {
        double omega = 2.0 * PI_D * static_cast<double>(freqs[i]);
        cdouble kv = std::sqrt(cdouble(0.0, -omega / nu_visc));
        cdouble kt = std::sqrt(cdouble(0.0, -omega / alpha_th));
        cdouble F_v, F_t;
        if (geom_kind == 0) {
            cdouble j0v, j1v, j0t, j1t;
            cdouble zv = kv * static_cast<double>(geom_param);
            cdouble zt = kt * static_cast<double>(geom_param);
            bessel_j0_j1(zv, j0v, j1v);
            bessel_j0_j1(zt, j0t, j1t);
            F_v = (2.0 * j1v) / (zv * j0v);
            F_t = (2.0 * j1t) / (zt * j0t);
        } else {
            cdouble zv = kv * static_cast<double>(geom_param);
            cdouble zt = kt * static_cast<double>(geom_param);
            F_v = std::tanh(zv) / zv;
            F_t = std::tanh(zt) / zt;
        }
        cdouble rho_eff = static_cast<double>(rho0) / (1.0 - F_v);
        cdouble K_eff = (gamma_gas * P0_bulk) / (1.0 + (gamma_gas - 1.0) * F_t);
        cdouble k_c = omega * std::sqrt(rho_eff / K_eff);
        cdouble Z_c = std::sqrt(rho_eff * K_eff);
        if (k_c.imag() > 0.0) { /* e^{i(wt - kx)} attenuation requires Im(k) <= 0 or exp(-Im*x) */ }
        out_k_re[i] = static_cast<float>(k_c.real());
        out_k_im[i] = static_cast<float>(std::fabs(k_c.imag()));
        out_z_re[i] = static_cast<float>(Z_c.real());
        out_z_im[i] = static_cast<float>(Z_c.imag());
    }
    (void)length_m;
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

// ---- 4. Aero-Acoustics: 3D Convected Wave Equation (Linearized Euler + Mean Flow u0 + RK4) ----
extern "C" double wr_aero_convected_3d(
    int32_t nx, int32_t ny, int32_t nz,
    int32_t steps, float dx, float dt, float c0,
    float u0x, float u0y, float u0z,
    int32_t sx, int32_t sy_i, int32_t sz_i,
    int32_t rx, int32_t ry_i, int32_t rz_i,
    int32_t pml_layers, int32_t threads,
    float* out_rec
) {
    if (nx < 5 || ny < 5 || nz < 5 || steps <= 0) return 0.0;
    const size_t sy = static_cast<size_t>(nx);
    const size_t sz = sy * static_cast<size_t>(ny);
    const size_t total = sz * static_cast<size_t>(nz);
    const float rho0 = 1.21f;
    const float K0 = rho0 * c0 * c0;
    const float inv_2dx = 0.5f / dx;
    const float inv_12dx = 1.0f / (12.0f * dx);

    std::vector<float> p(total, 0.0f), vx(total, 0.0f), vy(total, 0.0f), vz(total, 0.0f);
    std::vector<float> dp(total, 0.0f), dvx(total, 0.0f), dvy(total, 0.0f), dvz(total, 0.0f);
    std::vector<float> p0(total), vx0(total), vy0(total), vz0(total);
    std::vector<float> kp(total), kvx(total), kvy(total), kvz(total);

    const size_t rec_idx = static_cast<size_t>(rz_i)*sz + static_cast<size_t>(ry_i)*sy + rx;

    auto eval_rhs = [&](const std::vector<float>& cp, const std::vector<float>& cvx, const std::vector<float>& cvy, const std::vector<float>& cvz,
                        std::vector<float>& rp, std::vector<float>& rvx, std::vector<float>& rvy, std::vector<float>& rvz, float src_v) {
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (int z = 2; z < nz - 2; ++z) {
            float dz = (pml_layers > 0 && z < pml_layers) ? float(pml_layers - z)/pml_layers : (pml_layers > 0 && z >= nz - pml_layers) ? float(z - (nz - 1 - pml_layers))/pml_layers : 0.0f;
            for (int y = 2; y < ny - 2; ++y) {
                float dy = (pml_layers > 0 && y < pml_layers) ? float(pml_layers - y)/pml_layers : (pml_layers > 0 && y >= ny - pml_layers) ? float(y - (ny - 1 - pml_layers))/pml_layers : 0.0f;
                size_t row = static_cast<size_t>(z) * sz + static_cast<size_t>(y) * sy;
                for (int x = 2; x < nx - 2; ++x) {
                    size_t i = row + x;
                    float dx_p = (pml_layers > 0 && x < pml_layers) ? float(pml_layers - x)/pml_layers : (pml_layers > 0 && x >= nx - pml_layers) ? float(x - (nx - 1 - pml_layers))/pml_layers : 0.0f;
                    float damp = 200.0f * (dx_p*dx_p + dy*dy + dz*dz);

                    auto d4_x = [&](const std::vector<float>& f) { return (-f[i+2] + 8.0f*f[i+1] - 8.0f*f[i-1] + f[i-2]) * inv_12dx; };
                    auto d4_y = [&](const std::vector<float>& f) { return (-f[i+2*sy] + 8.0f*f[i+sy] - 8.0f*f[i-sy] + f[i-2*sy]) * inv_12dx; };
                    auto d4_z = [&](const std::vector<float>& f) { return (-f[i+2*sz] + 8.0f*f[i+sz] - 8.0f*f[i-sz] + f[i-2*sz]) * inv_12dx; };
                    auto adv_f = [&](const std::vector<float>& f) {
                        float ax = u0x >= 0 ? u0x*(3.0f*f[i] - 4.0f*f[i-1] + f[i-2])*inv_2dx : u0x*(-3.0f*f[i] + 4.0f*f[i+1] - f[i+2])*inv_2dx;
                        float ay = u0y >= 0 ? u0y*(3.0f*f[i] - 4.0f*f[i-sy] + f[i-2*sy])*inv_2dx : u0y*(-3.0f*f[i] + 4.0f*f[i+sy] - f[i+2*sy])*inv_2dx;
                        float az = u0z >= 0 ? u0z*(3.0f*f[i] - 4.0f*f[i-sz] + f[i-2*sz])*inv_2dx : u0z*(-3.0f*f[i] + 4.0f*f[i+sz] - f[i+2*sz])*inv_2dx;
                        return ax + ay + az;
                    };

                    float div_v = d4_x(cvx) + d4_y(cvy) + d4_z(cvz);
                    rp[i] = -adv_f(cp) - K0 * div_v - damp * cp[i];
                    rvx[i] = -adv_f(cvx) - (1.0f/rho0) * d4_x(cp) - damp * cvx[i];
                    rvy[i] = -adv_f(cvy) - (1.0f/rho0) * d4_y(cp) - damp * cvy[i];
                    rvz[i] = -adv_f(cvz) - (1.0f/rho0) * d4_z(cp) - damp * cvz[i];
                }
            }
        }
        for (int dz = -3; dz <= 3; ++dz) {
            int zz = sz_i + dz;
            if (zz < 1 || zz >= nz - 1) continue;
            for (int dy = -3; dy <= 3; ++dy) {
                int yy = sy_i + dy;
                if (yy < 1 || yy >= ny - 1) continue;
                for (int dx_s = -3; dx_s <= 3; ++dx_s) {
                    int xx = sx + dx_s;
                    if (xx < 1 || xx >= nx - 1) continue;
                    float w = std::exp(-0.5f * (dx_s*dx_s + dy*dy + dz*dz) / (1.8f * 1.8f));
                    rp[static_cast<size_t>(zz)*sz + static_cast<size_t>(yy)*sy + xx] += src_v * w;
                }
            }
        }
    };

    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < steps; ++t) {
        float d = static_cast<float>(t - 30);
        float src_v = 1e4f * std::exp(-0.02f * d * d);
        p0 = p; vx0 = vx; vy0 = vy; vz0 = vz;

        eval_rhs(p, vx, vy, vz, kp, kvx, kvy, kvz, src_v);
        for (size_t i = 0; i < total; ++i) {
            dp[i]=kp[i]; dvx[i]=kvx[i]; dvy[i]=kvy[i]; dvz[i]=kvz[i];
            p[i]=p0[i]+0.5f*dt*kp[i]; vx[i]=vx0[i]+0.5f*dt*kvx[i]; vy[i]=vy0[i]+0.5f*dt*kvy[i]; vz[i]=vz0[i]+0.5f*dt*kvz[i];
        }
        eval_rhs(p, vx, vy, vz, kp, kvx, kvy, kvz, src_v);
        for (size_t i = 0; i < total; ++i) {
            dp[i]+=2*kp[i]; dvx[i]+=2*kvx[i]; dvy[i]+=2*kvy[i]; dvz[i]+=2*kvz[i];
            p[i]=p0[i]+0.5f*dt*kp[i]; vx[i]=vx0[i]+0.5f*dt*kvx[i]; vy[i]=vy0[i]+0.5f*dt*kvy[i]; vz[i]=vz0[i]+0.5f*dt*kvz[i];
        }
        eval_rhs(p, vx, vy, vz, kp, kvx, kvy, kvz, src_v);
        for (size_t i = 0; i < total; ++i) {
            dp[i]+=2*kp[i]; dvx[i]+=2*kvx[i]; dvy[i]+=2*kvy[i]; dvz[i]+=2*kvz[i];
            p[i]=p0[i]+dt*kp[i]; vx[i]=vx0[i]+dt*kvx[i]; vy[i]=vy0[i]+dt*kvy[i]; vz[i]=vz0[i]+dt*kvz[i];
        }
        eval_rhs(p, vx, vy, vz, kp, kvx, kvy, kvz, src_v);
        float dt6 = dt / 6.0f;
        for (size_t i = 0; i < total; ++i) {
            p[i] = p0[i] + dt6 * (dp[i] + kp[i]);
            vx[i] = vx0[i] + dt6 * (dvx[i] + kvx[i]);
            vy[i] = vy0[i] + dt6 * (dvy[i] + kvy[i]);
            vz[i] = vz0[i] + dt6 * (dvz[i] + kvz[i]);
        }
        out_rec[t] = p[rec_idx];
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

// ---- 5. Nonlinear Acoustics: 3D Westervelt Equation ----
extern "C" double wr_nonlinear_westervelt_3d(
    int32_t nx, int32_t ny, int32_t nz,
    int32_t steps, float dx, float dt,
    float c0, float rho0, float beta_nl, float delta_diff,
    float freq_hz, float amp_pa,
    int32_t sx, int32_t sy_i, int32_t sz_i,
    int32_t rx, int32_t ry_i, int32_t rz_i,
    int32_t pml_layers, int32_t threads,
    float* out_rec
) {
    if (nx < 5 || ny < 5 || nz < 5 || steps <= 0) return 0.0;
    const size_t sy = static_cast<size_t>(nx);
    const size_t sz = sy * static_cast<size_t>(ny);
    const size_t total = sz * static_cast<size_t>(nz);

    std::vector<float> p_pp(total, 0.0f), p_p(total, 0.0f), p_c(total, 0.0f), p_n(total, 0.0f);
    const float l2 = (c0 * dt / dx) * (c0 * dt / dx);
    const float nl_fac = beta_nl / (rho0 * c0 * c0);
    const float diff_fac = delta_diff * dt / (dx * dx);
    const float omega = 2.0f * static_cast<float>(PI_D) * freq_hz;

    const size_t src_idx = static_cast<size_t>(sz_i)*sz + static_cast<size_t>(sy_i)*sy + sx;
    const size_t rec_idx = static_cast<size_t>(rz_i)*sz + static_cast<size_t>(ry_i)*sy + rx;

    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel num_threads(threads)
    {
        for (int t = 0; t < steps; ++t) {
            #pragma omp single
            {
                float ramp = std::min(1.0f, static_cast<float>(t) / 40.0f);
                p_c[src_idx] += ramp * amp_pa * std::sin(omega * (t * dt));
            }
            #pragma omp for schedule(static)
            for (int z = 1; z < nz - 1; ++z) {
                float dz = (pml_layers > 0 && z < pml_layers) ? float(pml_layers-z)/pml_layers : (pml_layers > 0 && z >= nz-pml_layers) ? float(z-(nz-1-pml_layers))/pml_layers : 0.0f;
                for (int y = 1; y < ny - 1; ++y) {
                    float dy = (pml_layers > 0 && y < pml_layers) ? float(pml_layers-y)/pml_layers : (pml_layers > 0 && y >= ny-pml_layers) ? float(y-(ny-1-pml_layers))/pml_layers : 0.0f;
                    size_t row = static_cast<size_t>(z)*sz + static_cast<size_t>(y)*sy;
                    for (int x = 1; x < nx - 1; ++x) {
                        size_t i = row + x;
                        float dx_p = (pml_layers > 0 && x < pml_layers) ? float(pml_layers-x)/pml_layers : (pml_layers > 0 && x >= nx-pml_layers) ? float(x-(nx-1-pml_layers))/pml_layers : 0.0f;
                        float lap = p_c[i-1] + p_c[i+1] + p_c[i-sy] + p_c[i+sy] + p_c[i-sz] + p_c[i+sz] - 6.0f * p_c[i];
                        float d2_p2 = p_c[i]*p_c[i] - 2.0f*p_p[i]*p_p[i] + p_pp[i]*p_pp[i];
                        float diff_t = diff_fac * (lap - (p_p[i-1]+p_p[i+1]+p_p[i-sy]+p_p[i+sy]+p_p[i-sz]+p_p[i+sz]-6.0f*p_p[i]));
                        float p_next = (2.0f * p_c[i] - p_p[i] + l2 * lap + diff_t + nl_fac * d2_p2);
                        float sig = 0.8f * (dx_p*dx_p + dy*dy + dz*dz);
                        if (sig > 0.0f) p_next = (p_next + sig * p_p[i]) / (1.0f + sig);
                        p_n[i] = p_next;
                    }
                }
            }
            #pragma omp single
            {
                out_rec[t] = p_n[rec_idx];
                p_pp.swap(p_p);
                p_p.swap(p_c);
                p_c.swap(p_n);
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

#include <unordered_map>

extern "C" double wr_thermoviscous_fem_3d(
    const float* nodes, int32_t n_nodes,
    const int32_t* tets, int32_t n_tets,
    float freq_hz,
    float rho0, float c0, float mu, float kappa_th, float cp, float gamma_gas,
    int32_t threads,
    float* out_p_ri
) {
    auto t0 = std::chrono::steady_clock::now();
    if (threads <= 0) threads = 1;
    const int ndof = 5 * n_nodes;
    const double omega = 2.0 * PI_D * static_cast<double>(freq_hz);
    const std::complex<double> jw(0.0, omega);

    double z_min = 1e30, z_max = -1e30;
    for (int i = 0; i < n_nodes; ++i) {
        double z = nodes[3 * i + 2];
        z_min = std::min(z_min, z);
        z_max = std::max(z_max, z);
    }
    const double z_len = std::max(1e-6, z_max - z_min);
    const double z_tol = 1e-3 * z_len;

    struct FaceKey {
        int32_t a, b, c;
        bool operator==(const FaceKey& o) const { return a == o.a && b == o.b && c == o.c; }
    };
    struct FaceHash {
        size_t operator()(const FaceKey& k) const {
            return (static_cast<size_t>(k.a) * 73856093u) ^ (static_cast<size_t>(k.b) * 19349663u) ^ (static_cast<size_t>(k.c) * 83492791u);
        }
    };
    struct FaceInfo { int count; int32_t v[3]; };
    std::unordered_map<FaceKey, FaceInfo, FaceHash> f_map;
    f_map.reserve(static_cast<size_t>(n_tets) * 2);
    const int f_local[4][3] = {{0,1,2},{0,1,3},{0,2,3},{1,2,3}};
    for (int e = 0; e < n_tets; ++e) {
        const int32_t* tv = tets + 4 * e;
        for (int f = 0; f < 4; ++f) {
            int32_t v[3] = {tv[f_local[f][0]], tv[f_local[f][1]], tv[f_local[f][2]]};
            int32_t s[3] = {v[0], v[1], v[2]};
            std::sort(s, s + 3);
            FaceKey fk{s[0], s[1], s[2]};
            auto it = f_map.find(fk);
            if (it == f_map.end()) f_map.emplace(fk, FaceInfo{1, {v[0], v[1], v[2]}});
            else it->second.count++;
        }
    }

    std::vector<uint8_t> is_wall(n_nodes, 0), is_inlet(n_nodes, 0);
    struct OutFace { int32_t v[3]; double area; };
    std::vector<OutFace> outlet_faces;
    for (const auto& kv : f_map) {
        if (kv.second.count != 1) continue;
        const int32_t* fv = kv.second.v;
        double cz = (nodes[3*fv[0]+2] + nodes[3*fv[1]+2] + nodes[3*fv[2]+2]) / 3.0;
        if (cz <= z_min + z_tol) {
            for (int k = 0; k < 3; ++k) is_inlet[fv[k]] = 1;
        } else if (cz >= z_max - z_tol) {
            double ax = nodes[3*fv[1]] - nodes[3*fv[0]], ay = nodes[3*fv[1]+1] - nodes[3*fv[0]+1], az = nodes[3*fv[1]+2] - nodes[3*fv[0]+2];
            double bx = nodes[3*fv[2]] - nodes[3*fv[0]], by = nodes[3*fv[2]+1] - nodes[3*fv[0]+1], bz = nodes[3*fv[2]+2] - nodes[3*fv[0]+2];
            double nx_f = ay*bz - az*by, ny_f = az*bx - ax*bz, nz_f = ax*by - ay*bx;
            double area = 0.5 * std::sqrt(nx_f*nx_f + ny_f*ny_f + nz_f*nz_f);
            outlet_faces.push_back({{fv[0], fv[1], fv[2]}, area});
        } else {
            for (int k = 0; k < 3; ++k) is_wall[fv[k]] = 1;
        }
    }

    std::vector<std::vector<int32_t>> nbrs(n_nodes);
    for (int e = 0; e < n_tets; ++e) {
        const int32_t* tv = tets + 4 * e;
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) nbrs[tv[a]].push_back(tv[b]);
        }
    }
    std::vector<int32_t> row_ptr(ndof + 1, 0);
    for (int i = 0; i < n_nodes; ++i) {
        auto& nb = nbrs[i];
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
        int row_nnz = static_cast<int>(nb.size()) * 5;
        for (int d = 0; d < 5; ++d) row_ptr[5 * i + d + 1] = row_nnz;
    }
    for (int r = 0; r < ndof; ++r) row_ptr[r + 1] += row_ptr[r];
    int nnz = row_ptr[ndof];
    std::vector<int32_t> col_idx(nnz);
    for (int i = 0; i < n_nodes; ++i) {
        const auto& nb = nbrs[i];
        for (int d = 0; d < 5; ++d) {
            int base = row_ptr[5 * i + d];
            int k = 0;
            for (int32_t j : nb) {
                for (int d2 = 0; d2 < 5; ++d2) col_idx[base + k++] = 5 * j + d2;
            }
        }
    }

    auto find_slot = [&](int r, int c) -> int {
        int lo = row_ptr[r], hi = row_ptr[r + 1] - 1;
        while (lo <= hi) {
            int mid = (lo + hi) >> 1;
            int mc = col_idx[mid];
            if (mc == c) return mid;
            if (mc < c) lo = mid + 1;
            else hi = mid - 1;
        }
        return -1;
    };

    std::vector<double> val_re(nnz, 0.0), val_im(nnz, 0.0);
    std::vector<double> rhs_re(ndof, 0.0), rhs_im(ndof, 0.0);

    const double c0_2 = static_cast<double>(c0) * c0;
    const double rho_d = rho0, mu_d = mu, kap_d = kappa_th, cp_d = cp, gam_d = gamma_gas;
    const std::complex<double> c_pp = jw * (gam_d / (rho_d * c0_2));
    const std::complex<double> c_pt = -jw * ((gam_d - 1.0) * cp_d / c0_2);
    const std::complex<double> c_tt = jw * (rho_d * cp_d);

    for (int e = 0; e < n_tets; ++e) {
        const int32_t* tv = tets + 4 * e;
        double x[4], y[4], z[4];
        for (int k = 0; k < 4; ++k) {
            x[k] = nodes[3 * tv[k]]; y[k] = nodes[3 * tv[k] + 1]; z[k] = nodes[3 * tv[k] + 2];
        }
        double x10 = x[1]-x[0], y10 = y[1]-y[0], z10 = z[1]-z[0];
        double x20 = x[2]-x[0], y20 = y[2]-y[0], z20 = z[2]-z[0];
        double x30 = x[3]-x[0], y30 = y[3]-y[0], z30 = z[3]-z[0];
        double det = x10*(y20*z30 - y30*z20) - y10*(x20*z30 - x30*z20) + z10*(x20*y30 - x30*y20);
        double vol = std::fabs(det) / 6.0;
        if (vol < 1e-18) continue;

        double inv_det = 1.0 / det;
        double gx[4], gy[4], gz[4];
        for (int a = 0; a < 4; ++a) {
            int i1 = (a + 1) & 3, i2 = (a + 2) & 3, i3 = (a + 3) & 3;
            double sgn = (a & 1) ? 1.0 : -1.0;
            double dx1 = x[i2] - x[i1], dy1 = y[i2] - y[i1], dz1 = z[i2] - z[i1];
            double dx2 = x[i3] - x[i1], dy2 = y[i3] - y[i1], dz2 = z[i3] - z[i1];
            gx[a] = sgn * (dy1 * dz2 - dz1 * dy2) * inv_det;
            gy[a] = sgn * (dz1 * dx2 - dx1 * dz2) * inv_det;
            gz[a] = sgn * (dx1 * dy2 - dy1 * dx2) * inv_det;
        }
        std::complex<double> tau_pspg(0.0, -0.005 / (omega * rho_d + 1e-12));

        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
                double m_ab = (a == b ? 0.1 : 0.05) * vol;
                double k_ab = (gx[a]*gx[b] + gy[a]*gy[b] + gz[a]*gz[b]) * vol;
                double g_mat[3][3] = {
                    {gx[a]*gx[b]*vol, gx[a]*gy[b]*vol, gx[a]*gz[b]*vol},
                    {gy[a]*gx[b]*vol, gy[a]*gy[b]*vol, gy[a]*gz[b]*vol},
                    {gz[a]*gx[b]*vol, gz[a]*gy[b]*vol, gz[a]*gz[b]*vol}
                };
                double n_ab_grad[3] = {0.25 * vol * gx[b], 0.25 * vol * gy[b], 0.25 * vol * gz[b]};
                double n_ba_grad[3] = {0.25 * vol * gx[a], 0.25 * vol * gy[a], 0.25 * vol * gz[a]};

                auto add_entry = [&](int d1, int d2, std::complex<double> val) {
                    int s = find_slot(5 * tv[a] + d1, 5 * tv[b] + d2);
                    val_re[s] += val.real();
                    val_im[s] += val.imag();
                };
                for (int d1 = 0; d1 < 3; ++d1) {
                    for (int d2 = 0; d2 < 3; ++d2) {
                        std::complex<double> v = (mu_d / 3.0) * g_mat[d1][d2];
                        if (d1 == d2) v += jw * (rho_d * m_ab) + mu_d * k_ab;
                        add_entry(d1, d2, v);
                    }
                    add_entry(d1, 4, n_ab_grad[d1]);
                }
                add_entry(3, 3, c_tt * m_ab + kap_d * k_ab);
                add_entry(3, 4, -jw * m_ab);
                for (int d2 = 0; d2 < 3; ++d2) add_entry(4, d2, -n_ba_grad[d2]);
                add_entry(4, 3, c_pt * m_ab);
                add_entry(4, 4, c_pp * m_ab + tau_pspg * k_ab);
            }
        }
    }

    const double adm_out = 1.0 / (rho_d * c0);
    for (const auto& of : outlet_faces) {
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                double m_f = (a == b ? 1.0 / 6.0 : 1.0 / 12.0) * of.area;
                int s = find_slot(5 * of.v[a] + 4, 5 * of.v[b] + 4);
                val_re[s] += adm_out * m_f;
            }
        }
    }

    auto apply_dirichlet = [&](int r, double re_v, double im_v) {
        for (int idx = row_ptr[r]; idx < row_ptr[r + 1]; ++idx) {
            if (col_idx[idx] == r) { val_re[idx] = 1.0; val_im[idx] = 0.0; }
            else { val_re[idx] = 0.0; val_im[idx] = 0.0; }
        }
        rhs_re[r] = re_v;
        rhs_im[r] = im_v;
    };
    for (int i = 0; i < n_nodes; ++i) {
        if (is_wall[i]) {
            apply_dirichlet(5 * i + 0, 0.0, 0.0);
            apply_dirichlet(5 * i + 1, 0.0, 0.0);
            apply_dirichlet(5 * i + 2, 0.0, 0.0);
            apply_dirichlet(5 * i + 3, 0.0, 0.0);
        }
        if (is_inlet[i]) apply_dirichlet(5 * i + 4, 1.0, 0.0);
    }

    std::vector<double> sol_re(ndof, 0.0), sol_im(ndof, 0.0);
    int cudss_ok = 0;
    if (wr_cuda_cudss_available()) {
        double dt_cu = wr_cuda_sparse_solve_c64(
            ndof, nnz, row_ptr.data(), col_idx.data(),
            val_re.data(), val_im.data(), rhs_re.data(), rhs_im.data(),
            1, 0, (ndof >= 60000 ? 1 : 0),
            sol_re.data(), sol_im.data()
        );
        if (dt_cu >= 0.0) cudss_ok = 1;
    }
    if (!cudss_ok) {
        std::vector<std::complex<double>> x(ndof, 0.0), r(ndof), r0(ndof), p(ndof), v(ndof), s(ndof), t(ndof), inv_d(ndof, 1.0);
        for (int i = 0; i < ndof; ++i) {
            int d = find_slot(i, i);
            std::complex<double> dv = (d >= 0) ? std::complex<double>(val_re[d], val_im[d]) : std::complex<double>(1.0, 0.0);
            inv_d[i] = (std::abs(dv) > 1e-18) ? (1.0 / dv) : 1.0;
            r[i] = std::complex<double>(rhs_re[i], rhs_im[i]);
            r0[i] = r[i];
        }
        auto matvec = [&](const std::vector<std::complex<double>>& vec, std::vector<std::complex<double>>& out) {
            #pragma omp parallel for num_threads(threads) schedule(static)
            for (int row = 0; row < ndof; ++row) {
                std::complex<double> sum(0.0, 0.0);
                for (int k = row_ptr[row]; k < row_ptr[row + 1]; ++k) {
                    sum += std::complex<double>(val_re[k], val_im[k]) * vec[col_idx[k]];
                }
                out[row] = sum;
            }
        };
        std::complex<double> rho_old(1.0, 0.0), alpha(1.0, 0.0), omega_bi(1.0, 0.0);
        for (int it = 0; it < 2000; ++it) {
            std::complex<double> rho_new(0.0, 0.0);
            for (int i = 0; i < ndof; ++i) rho_new += std::conj(r0[i]) * r[i];
            if (std::abs(rho_new) < 1e-30 || std::abs(rho_old) < 1e-30 || std::abs(omega_bi) < 1e-30) break;
            std::complex<double> beta = (rho_new / rho_old) * (alpha / omega_bi);
            for (int i = 0; i < ndof; ++i) p[i] = r[i] + beta * (p[i] - omega_bi * v[i]);
            std::vector<std::complex<double>> ph(ndof);
            for (int i = 0; i < ndof; ++i) ph[i] = inv_d[i] * p[i];
            matvec(ph, v);
            std::complex<double> den(0.0, 0.0);
            for (int i = 0; i < ndof; ++i) den += std::conj(r0[i]) * v[i];
            if (std::abs(den) < 1e-30) break;
            alpha = rho_new / den;
            double sn = 0.0;
            for (int i = 0; i < ndof; ++i) { s[i] = r[i] - alpha * v[i]; sn += std::norm(s[i]); }
            if (std::sqrt(sn) < 1e-8) { for (int i = 0; i < ndof; ++i) x[i] += alpha * ph[i]; break; }
            std::vector<std::complex<double>> sh(ndof);
            for (int i = 0; i < ndof; ++i) sh[i] = inv_d[i] * s[i];
            matvec(sh, t);
            std::complex<double> num_w(0.0, 0.0), den_w(0.0, 0.0);
            for (int i = 0; i < ndof; ++i) { num_w += std::conj(t[i]) * s[i]; den_w += std::conj(t[i]) * t[i]; }
            if (std::abs(den_w) < 1e-30) break;
            omega_bi = num_w / den_w;
            double rn = 0.0;
            for (int i = 0; i < ndof; ++i) {
                x[i] += alpha * ph[i] + omega_bi * sh[i];
                r[i] = s[i] - omega_bi * t[i];
                rn += std::norm(r[i]);
            }
            if (std::sqrt(rn) < 1e-8) break;
            rho_old = rho_new;
        }
        for (int i = 0; i < ndof; ++i) { sol_re[i] = x[i].real(); sol_im[i] = x[i].imag(); }
    }

    for (int i = 0; i < n_nodes; ++i) {
        out_p_ri[2 * i] = static_cast<float>(sol_re[5 * i + 4]);
        out_p_ri[2 * i + 1] = static_cast<float>(sol_im[5 * i + 4]);
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

extern "C" double wr_aero_convected_nonuniform_3d(
    int32_t nx, int32_t ny, int32_t nz,
    int32_t steps, float dx, float dt,
    float c0,
    const float* u0x_field, const float* u0y_field, const float* u0z_field,
    int32_t sx, int32_t sy_i, int32_t sz_i,
    int32_t rx, int32_t ry_i, int32_t rz_i,
    int32_t pml_layers, int32_t threads,
    float* out_rec
) {
    if (threads <= 0) threads = 1;
    const size_t n = static_cast<size_t>(nx) * ny * nz;
    const size_t sy = nx, sz = static_cast<size_t>(nx) * ny;
    std::vector<float> p_p(n, 0.0f), p_c(n, 0.0f), p_n(n, 0.0f);
    const float c2_dt2 = (c0 * dt) * (c0 * dt);
    const float inv_dx2 = 1.0f / (dx * dx);
    const float inv_2dx = 1.0f / (2.0f * dx);
    const size_t src_idx = static_cast<size_t>(sz_i)*sz + static_cast<size_t>(sy_i)*sy + sx;
    const size_t rec_idx = static_cast<size_t>(rz_i)*sz + static_cast<size_t>(ry_i)*sy + rx;

    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel num_threads(threads)
    {
        for (int t = 0; t < steps; ++t) {
            #pragma omp single
            {
                float tau = (t - 18.0f) / 6.0f;
                p_c[src_idx] += std::exp(-0.5f * tau * tau) * (-tau);
            }
            #pragma omp for schedule(static)
            for (int z = 1; z < nz - 1; ++z) {
                float dz = (pml_layers > 0 && z < pml_layers) ? float(pml_layers-z)/pml_layers : (pml_layers > 0 && z >= nz-pml_layers) ? float(z-(nz-1-pml_layers))/pml_layers : 0.0f;
                for (int y = 1; y < ny - 1; ++y) {
                    float dy = (pml_layers > 0 && y < pml_layers) ? float(pml_layers-y)/pml_layers : (pml_layers > 0 && y >= ny-pml_layers) ? float(y-(ny-1-pml_layers))/pml_layers : 0.0f;
                    size_t row = static_cast<size_t>(z)*sz + static_cast<size_t>(y)*sy;
                    for (int x = 1; x < nx - 1; ++x) {
                        size_t i = row + x;
                        float dx_p = (pml_layers > 0 && x < pml_layers) ? float(pml_layers-x)/pml_layers : (pml_layers > 0 && x >= nx-pml_layers) ? float(x-(nx-1-pml_layers))/pml_layers : 0.0f;
                        float ux = u0x_field[i], uy = u0y_field[i], uz = u0z_field[i];
                        float px = (p_c[i+1] - p_c[i-1]) * inv_2dx;
                        float py = (p_c[i+sy] - p_c[i-sy]) * inv_2dx;
                        float pz = (p_c[i+sz] - p_c[i-sz]) * inv_2dx;
                        float ppx = (p_p[i+1] - p_p[i-1]) * inv_2dx;
                        float ppy = (p_p[i+sy] - p_p[i-sy]) * inv_2dx;
                        float ppz = (p_p[i+sz] - p_p[i-sz]) * inv_2dx;
                        float u_grad_dt = (ux*(px - ppx) + uy*(py - ppy) + uz*(pz - ppz));
                        float pxx = (p_c[i+1] - 2.0f*p_c[i] + p_c[i-1]) * inv_dx2;
                        float pyy = (p_c[i+sy] - 2.0f*p_c[i] + p_c[i-sy]) * inv_dx2;
                        float pzz = (p_c[i+sz] - 2.0f*p_c[i] + p_c[i-sz]) * inv_dx2;
                        float conv2 = (ux*ux*pxx + uy*uy*pyy + uz*uz*pzz) * (dt * dt);
                        float lap = pxx + pyy + pzz;
                        float p_next = 2.0f * p_c[i] - p_p[i] - 2.0f * dt * u_grad_dt + c2_dt2 * lap - conv2;
                        float sig = 0.6f * (dx_p*dx_p + dy*dy + dz*dz);
                        if (sig > 0.0f) p_next = (p_next + sig * p_p[i]) / (1.0f + sig);
                        p_n[i] = p_next;
                    }
                }
            }
            #pragma omp single
            {
                out_rec[t] = p_n[rec_idx];
                p_p.swap(p_c);
                p_c.swap(p_n);
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}
