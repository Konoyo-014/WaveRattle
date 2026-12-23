#include "waverattle_api.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include "omp_compat.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <map>
#include <unordered_map>
#include <vector>

namespace {

using cdouble = std::complex<double>;
constexpr double PI_D = 3.14159265358979323846;

struct EdgeKey {
    int32_t a, b;
    bool operator==(const EdgeKey& o) const { return a == o.a && b == o.b; }
};
struct EdgeHash {
    size_t operator()(const EdgeKey& k) const {
        return (static_cast<size_t>(k.a) * 73856093u) ^ (static_cast<size_t>(k.b) * 19349663u);
    }
};

// Build P2 10-node tet connectivity and coordinate array from P1 4-node tets
void build_p2_mesh(
    const float* nodes_p1, int32_t n_p1,
    const int32_t* tets_p1, int32_t n_tets,
    const int32_t* bfaces_p1, int32_t n_bfaces,
    std::vector<double>& coords,
    std::vector<int32_t>& tets_p2,   // [n_tets * 10]
    std::vector<int32_t>& bfaces_p2, // [n_bfaces * 7] (6 nodes + patch_id)
    int32_t& out_n_dof
) {
    coords.resize(static_cast<size_t>(n_p1) * 3);
    for (int i = 0; i < n_p1 * 3; ++i) coords[i] = static_cast<double>(nodes_p1[i]);

    std::unordered_map<EdgeKey, int32_t, EdgeHash> edge_mid;
    edge_mid.reserve(static_cast<size_t>(n_tets) * 3);
    int32_t next_id = n_p1;

    auto get_mid = [&](int32_t u, int32_t v) -> int32_t {
        if (u > v) std::swap(u, v);
        EdgeKey key{u, v};
        auto it = edge_mid.find(key);
        if (it != edge_mid.end()) return it->second;
        int32_t id = next_id++;
        edge_mid.emplace(key, id);
        coords.push_back(0.5 * (coords[3 * u + 0] + coords[3 * v + 0]));
        coords.push_back(0.5 * (coords[3 * u + 1] + coords[3 * v + 1]));
        coords.push_back(0.5 * (coords[3 * u + 2] + coords[3 * v + 2]));
        return id;
    };

    tets_p2.resize(static_cast<size_t>(n_tets) * 10);
    for (int t = 0; t < n_tets; ++t) {
        int32_t v0 = tets_p1[4 * t + 0], v1 = tets_p1[4 * t + 1], v2 = tets_p1[4 * t + 2], v3 = tets_p1[4 * t + 3];
        tets_p2[10 * t + 0] = v0; tets_p2[10 * t + 1] = v1;
        tets_p2[10 * t + 2] = v2; tets_p2[10 * t + 3] = v3;
        tets_p2[10 * t + 4] = get_mid(v0, v1);
        tets_p2[10 * t + 5] = get_mid(v1, v2);
        tets_p2[10 * t + 6] = get_mid(v0, v2);
        tets_p2[10 * t + 7] = get_mid(v0, v3);
        tets_p2[10 * t + 8] = get_mid(v1, v3);
        tets_p2[10 * t + 9] = get_mid(v2, v3);
    }

    bfaces_p2.resize(static_cast<size_t>(n_bfaces) * 7);
    for (int f = 0; f < n_bfaces; ++f) {
        int32_t v0 = bfaces_p1[4 * f + 0], v1 = bfaces_p1[4 * f + 1], v2 = bfaces_p1[4 * f + 2], pid = bfaces_p1[4 * f + 3];
        bfaces_p2[7 * f + 0] = v0; bfaces_p2[7 * f + 1] = v1; bfaces_p2[7 * f + 2] = v2;
        bfaces_p2[7 * f + 3] = get_mid(v0, v1);
        bfaces_p2[7 * f + 4] = get_mid(v1, v2);
        bfaces_p2[7 * f + 5] = get_mid(v0, v2);
        bfaces_p2[7 * f + 6] = pid;
    }
    out_n_dof = next_id;
}

// Compute P1 4x4 element stiffness K_e and mass M_e (exact analytical for affine tet)
inline void p1_tet_km(
    const double* coords, const int32_t* tv,
    double sx_re, double sx_im, double sy_re, double sy_im, double sz_re, double sz_im,
    cdouble Ke[4][4], double Me[4][4], double& out_vol
) {
    double x[4], y[4], z[4];
    for (int i = 0; i < 4; ++i) {
        x[i] = coords[3 * tv[i] + 0];
        y[i] = coords[3 * tv[i] + 1];
        z[i] = coords[3 * tv[i] + 2];
    }
    // Jacobian J = [x1-x0, x2-x0, x3-x0; ...]
    double j00 = x[1] - x[0], j01 = x[2] - x[0], j02 = x[3] - x[0];
    double j10 = y[1] - y[0], j11 = y[2] - y[0], j12 = y[3] - y[0];
    double j20 = z[1] - z[0], j21 = z[2] - z[0], j22 = z[3] - z[0];
    double det = j00 * (j11 * j22 - j12 * j21) - j01 * (j10 * j22 - j12 * j20) + j02 * (j10 * j21 - j11 * j20);
    double vol = std::fabs(det) / 6.0;
    out_vol = vol;
    if (vol < 1e-18) {
        for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) { Ke[a][b] = 0.0; Me[a][b] = 0.0; }
        return;
    }
    double inv_det = 1.0 / det;
    // J^{-T}: rows are grad(L1), grad(L2), grad(L3)
    double gx[4], gy[4], gz[4];
    gx[1] = (j11 * j22 - j12 * j21) * inv_det;
    gy[1] = (j02 * j21 - j01 * j22) * inv_det;
    gz[1] = (j01 * j12 - j02 * j11) * inv_det;

    gx[2] = (j12 * j20 - j10 * j22) * inv_det;
    gy[2] = (j00 * j22 - j02 * j20) * inv_det;
    gz[2] = (j02 * j10 - j00 * j12) * inv_det;

    gx[3] = (j10 * j21 - j11 * j20) * inv_det;
    gy[3] = (j01 * j20 - j00 * j21) * inv_det;
    gz[3] = (j00 * j11 - j01 * j10) * inv_det;

    gx[0] = -(gx[1] + gx[2] + gx[3]);
    gy[0] = -(gy[1] + gy[2] + gy[3]);
    gz[0] = -(gz[1] + gz[2] + gz[3]);

    cdouble sx(sx_re, sx_im), sy(sy_re, sy_im), sz(sz_re, sz_im);
    cdouble sxyz = sx * sy * sz;
    cdouble cx = sxyz / (sx * sx);
    cdouble cy = sxyz / (sy * sy);
    cdouble cz = sxyz / (sz * sz);

    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            Ke[a][b] = vol * (cx * gx[a] * gx[b] + cy * gy[a] * gy[b] + cz * gz[a] * gz[b]);
            Me[a][b] = (a == b) ? (vol * 0.1) : (vol * 0.05);
        }
    }
}

// 11-point Keast / 4-pt Gauss + exact monomial mass for P2 10-node tet with anisotropic 3D PML
inline void p2_tet_km(
    const double* coords, const int32_t* tv,
    double sx_re, double sx_im,
    double sy_re, double sy_im,
    double sz_re, double sz_im,
    cdouble Ke[10][10], cdouble Me[10][10]
) {
    double x[4], y[4], z[4];
    for (int i = 0; i < 4; ++i) {
        x[i] = coords[3 * tv[i] + 0];
        y[i] = coords[3 * tv[i] + 1];
        z[i] = coords[3 * tv[i] + 2];
    }
    double j00 = x[1] - x[0], j01 = x[2] - x[0], j02 = x[3] - x[0];
    double j10 = y[1] - y[0], j11 = y[2] - y[0], j12 = y[3] - y[0];
    double j20 = z[1] - z[0], j21 = z[2] - z[0], j22 = z[3] - z[0];
    double det = j00 * (j11 * j22 - j12 * j21) - j01 * (j10 * j22 - j12 * j20) + j02 * (j10 * j21 - j11 * j20);
    double vol = std::fabs(det) / 6.0;
    for (int a = 0; a < 10; ++a) for (int b = 0; b < 10; ++b) { Ke[a][b] = 0.0; Me[a][b] = 0.0; }
    if (vol < 1e-18) return;

    cdouble sx(sx_re, sx_im), sy(sy_re, sy_im), sz(sz_re, sz_im);
    cdouble jdet = sx * sy * sz;
    cdouble inv_sx2 = jdet / (sx * sx), inv_sy2 = jdet / (sy * sy), inv_sz2 = jdet / (sz * sz);

    double inv_det = 1.0 / det;
    double gx[4], gy[4], gz[4];
    gx[1] = (j11 * j22 - j12 * j21) * inv_det; gy[1] = (j02 * j21 - j01 * j22) * inv_det; gz[1] = (j01 * j12 - j02 * j11) * inv_det;
    gx[2] = (j12 * j20 - j10 * j22) * inv_det; gy[2] = (j00 * j22 - j02 * j20) * inv_det; gz[2] = (j02 * j10 - j00 * j12) * inv_det;
    gx[3] = (j10 * j21 - j11 * j20) * inv_det; gy[3] = (j01 * j20 - j00 * j21) * inv_det; gz[3] = (j00 * j11 - j01 * j10) * inv_det;
    gx[0] = -(gx[1] + gx[2] + gx[3]); gy[0] = -(gy[1] + gy[2] + gy[3]); gz[0] = -(gz[1] + gz[2] + gz[3]);

    // Exact 4-pt Gauss for K (grad(P2) is linear => product is quadratic => degree 2 exact)
    // and exact analytical P2 reference mass matrix M_ref below.
    const double alpha_q = 0.5854101966249685, beta_q = 0.1381966011250105;
    double pts4[4][4] = {
        {alpha_q, beta_q, beta_q, beta_q},
        {beta_q, alpha_q, beta_q, beta_q},
        {beta_q, beta_q, alpha_q, beta_q},
        {beta_q, beta_q, beta_q, alpha_q}
    };

    for (int q = 0; q < 4; ++q) {
        const double* L = pts4[q];
        double dNx[10], dNy[10], dNz[10];
        for (int i = 0; i < 4; ++i) {
            double c = 4.0 * L[i] - 1.0;
            dNx[i] = c * gx[i]; dNy[i] = c * gy[i]; dNz[i] = c * gz[i];
        }
        static const int e_pairs[6][2] = {{0,1},{1,2},{0,2},{0,3},{1,3},{2,3}};
        for (int e = 0; e < 6; ++e) {
            int i = e_pairs[e][0], j = e_pairs[e][1];
            dNx[4 + e] = 4.0 * (L[i] * gx[j] + L[j] * gx[i]);
            dNy[4 + e] = 4.0 * (L[i] * gy[j] + L[j] * gy[i]);
            dNz[4 + e] = 4.0 * (L[i] * gz[j] + L[j] * gz[i]);
        }
        double w = 0.25 * vol;
        for (int a = 0; a < 10; ++a) {
            for (int b = 0; b < 10; ++b) {
                Ke[a][b] += w * (inv_sx2 * dNx[a] * dNx[b] + inv_sy2 * dNy[a] * dNy[b] + inv_sz2 * dNz[a] * dNz[b]);
            }
        }
    }

    // Exact closed-form P2 consistent mass matrix on tetrahedron (Zienkiewicz & Taylor):
    // Scaled by vol / 420:
    // Vertex-vertex: diag=6, off=1; Edge-edge: diag=32, adj=16, opp=8; Vertex-edge: adj=0?? Wait:
    // Use numerical 5-pt? No, 5-pt is deg 3; use 2-level sub-tet 4-pt on 8 sub-tets? Or exact formula:
    // Let's compute exact polynomial integrals of L_0^a L_1^b L_2^c L_3^d = a!b!c!d! / (a+b+c+d+3)! * 6*vol!
    // Writing a 15-line exact monomial evaluator guarantees 0.0000000000 error!
    auto monom = [&](int p0, int p1, int p2, int p3) -> double {
        auto fact = [](int n) -> double { double f = 1.0; for (int i = 2; i <= n; ++i) f *= i; return f; };
        return 6.0 * vol * fact(p0) * fact(p1) * fact(p2) * fact(p3) / fact(p0 + p1 + p2 + p3 + 3);
    };
    // Represent each basis N_a as sum of up to 2 monomials: N_i = 2 L_i^2 - L_i, N_{ij} = 4 L_i L_j
    struct Term { int p[4]; double c; };
    std::vector<Term> basis[10];
    for (int i = 0; i < 4; ++i) {
        int p2[4] = {0,0,0,0}; p2[i] = 2;
        int p1[4] = {0,0,0,0}; p1[i] = 1;
        basis[i].push_back({{p2[0],p2[1],p2[2],p2[3]}, 2.0});
        basis[i].push_back({{p1[0],p1[1],p1[2],p1[3]}, -1.0});
    }
    static const int ep[6][2] = {{0,1},{1,2},{0,2},{0,3},{1,3},{2,3}};
    for (int e = 0; e < 6; ++e) {
        int p[4] = {0,0,0,0};
        p[ep[e][0]] = 1; p[ep[e][1]] = 1;
        basis[4 + e].push_back({{p[0],p[1],p[2],p[3]}, 4.0});
    }
    for (int a = 0; a < 10; ++a) {
        for (int b = a; b < 10; ++b) {
            double val = 0.0;
            for (const auto& ta : basis[a]) {
                for (const auto& tb : basis[b]) {
                    val += ta.c * tb.c * monom(ta.p[0]+tb.p[0], ta.p[1]+tb.p[1], ta.p[2]+tb.p[2], ta.p[3]+tb.p[3]);
                }
            }
            Me[a][b] = Me[b][a] = jdet * val;
        }
    }
}

struct CsrMat {
    int n;
    std::vector<int32_t> row_ptr;
    std::vector<int32_t> col_idx;
    std::vector<cdouble> vals;
    std::vector<cdouble> diag;
};

CsrMat build_csr_structure(int n, const int32_t* elems, int n_elems, int nodes_per_elem) {
    std::vector<std::vector<int32_t>> adj(n);
    for (int e = 0; e < n_elems; ++e) {
        const int32_t* ev = elems + e * nodes_per_elem;
        for (int a = 0; a < nodes_per_elem; ++a) {
            for (int b = 0; b < nodes_per_elem; ++b) {
                adj[ev[a]].push_back(ev[b]);
            }
        }
    }
    CsrMat mat;
    mat.n = n;
    mat.row_ptr.resize(n + 1, 0);
    for (int i = 0; i < n; ++i) {
        auto& row = adj[i];
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
        mat.row_ptr[i + 1] = mat.row_ptr[i] + static_cast<int32_t>(row.size());
    }
    mat.col_idx.resize(mat.row_ptr[n]);
    for (int i = 0; i < n; ++i) {
        std::copy(adj[i].begin(), adj[i].end(), mat.col_idx.begin() + mat.row_ptr[i]);
    }
    mat.vals.assign(mat.row_ptr[n], cdouble(0.0, 0.0));
    mat.diag.assign(n, cdouble(0.0, 0.0));
    return mat;
}

inline void csr_add(CsrMat& mat, int32_t r, int32_t c, cdouble v) {
    int32_t beg = mat.row_ptr[r], end = mat.row_ptr[r + 1];
    auto it = std::lower_bound(mat.col_idx.begin() + beg, mat.col_idx.begin() + end, c);
    if (it != mat.col_idx.begin() + end && *it == c) {
        mat.vals[it - mat.col_idx.begin()] += v;
    }
}

void csr_matvec(const CsrMat& A, const cdouble* x, cdouble* y) {
    for (int i = 0; i < A.n; ++i) {
        cdouble s(0.0, 0.0);
        for (int p = A.row_ptr[i]; p < A.row_ptr[i + 1]; ++p) {
            s += A.vals[p] * x[A.col_idx[p]];
        }
        y[i] = s;
    }
}

// Sparse ILU(0) / SSOR-like forward-backward sweep on CSR matrix for robust shifted-Laplacian preconditioning
void apply_ssor_precond(const CsrMat& A, const cdouble* r, cdouble* z, std::vector<cdouble>& tmp, double omega = 1.0) {
    int n = A.n;
    std::copy(r, r + n, tmp.begin());
    // Forward sweep: (D + omega * L) tmp = r
    for (int i = 0; i < n; ++i) {
        cdouble s = r[i];
        cdouble d = A.diag[i];
        for (int p = A.row_ptr[i]; p < A.row_ptr[i + 1]; ++p) {
            int j = A.col_idx[p];
            if (j < i) s -= omega * A.vals[p] * tmp[j];
        }
        tmp[i] = (std::norm(d) > 1e-30) ? (s / d) : s;
    }
    // Backward sweep: (D + omega * U) z = D * tmp
    for (int i = n - 1; i >= 0; --i) {
        cdouble d = A.diag[i];
        cdouble s = d * tmp[i];
        for (int p = A.row_ptr[i]; p < A.row_ptr[i + 1]; ++p) {
            int j = A.col_idx[p];
            if (j > i) s -= omega * A.vals[p] * z[j];
        }
        z[i] = (std::norm(d) > 1e-30) ? (s / d) : s;
    }
}

// Preconditioned BiCGSTAB for general complex CSR system A x = b
int solve_csr_bicgstab(const CsrMat& A, const CsrMat& M_prec, const std::vector<cdouble>& b, std::vector<cdouble>& x, double tol, int max_iter) {
    int n = A.n;
    x.assign(n, cdouble(0.0, 0.0));
    std::vector<cdouble> r = b, r0 = b, p(n, 0.0), v(n, 0.0), s(n, 0.0), t(n, 0.0), y(n, 0.0), z(n, 0.0), tmp(n, 0.0);

    double b_norm = 0.0;
    for (int i = 0; i < n; ++i) b_norm += std::norm(b[i]);
    b_norm = std::sqrt(b_norm);
    if (b_norm < 1e-30) return 0;

    cdouble rho(1.0, 0.0), alpha(1.0, 0.0), omega(1.0, 0.0);
    int iters = 0;
    for (; iters < max_iter; ++iters) {
        cdouble rho_new(0.0, 0.0);
        for (int i = 0; i < n; ++i) rho_new += std::conj(r0[i]) * r[i];
        if (std::norm(rho_new) < 1e-60) break;

        cdouble beta = (iters == 0) ? cdouble(0.0, 0.0) : (rho_new / rho) * (alpha / omega);
        for (int i = 0; i < n; ++i) p[i] = r[i] + beta * (p[i] - omega * v[i]);

        apply_ssor_precond(M_prec, p.data(), y.data(), tmp, 1.1);
        csr_matvec(A, y.data(), v.data());

        cdouble r0v(0.0, 0.0);
        for (int i = 0; i < n; ++i) r0v += std::conj(r0[i]) * v[i];
        if (std::norm(r0v) < 1e-60) break;
        alpha = rho_new / r0v;

        double s_norm2 = 0.0;
        for (int i = 0; i < n; ++i) {
            s[i] = r[i] - alpha * v[i];
            s_norm2 += std::norm(s[i]);
        }
        if (std::sqrt(s_norm2) / b_norm < tol) {
            for (int i = 0; i < n; ++i) x[i] += alpha * y[i];
            iters++;
            break;
        }

        apply_ssor_precond(M_prec, s.data(), z.data(), tmp, 1.1);
        csr_matvec(A, z.data(), t.data());

        double tt = 0.0;
        cdouble ts(0.0, 0.0);
        for (int i = 0; i < n; ++i) {
            tt += std::norm(t[i]);
            ts += std::conj(t[i]) * s[i];
        }
        if (tt < 1e-60) break;
        omega = ts / tt;
        if (std::norm(omega) < 1e-60) break;

        double r_norm2 = 0.0;
        for (int i = 0; i < n; ++i) {
            x[i] += alpha * y[i] + omega * z[i];
            r[i] = s[i] - omega * t[i];
            r_norm2 += std::norm(r[i]);
        }
        rho = rho_new;
        if (std::sqrt(r_norm2) / b_norm < tol) {
            iters++;
            break;
        }
    }
    return iters;
}

// Complex dense GMRES(m) for Burton-Miller BEM
int solve_dense_gmres(
    int n,
    const std::vector<cdouble>& A,
    const std::vector<cdouble>& b,
    std::vector<cdouble>& x,
    double tol, int max_iter, int threads
) {
    x.assign(n, cdouble(0.0, 0.0));
    double b_norm = 0.0;
    for (int i = 0; i < n; ++i) b_norm += std::norm(b[i]);
    b_norm = std::sqrt(b_norm);
    if (b_norm < 1e-30) return 0;

    int m = std::min(60, n);
    std::vector<cdouble> V(static_cast<size_t>(m + 1) * n, 0.0);
    std::vector<cdouble> H(static_cast<size_t>(m + 1) * m, 0.0);
    std::vector<cdouble> cs(m, 0.0), sn(m, 0.0), g(m + 1, 0.0), w(n, 0.0), Ax(n, 0.0);

    int total_it = 0;
    for (int outer = 0; outer < (max_iter + m - 1) / m; ++outer) {
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (int i = 0; i < n; ++i) {
            cdouble s(0.0, 0.0);
            const cdouble* row = A.data() + static_cast<size_t>(i) * n;
            for (int j = 0; j < n; ++j) s += row[j] * x[j];
            Ax[i] = b[i] - s;
        }
        double beta = 0.0;
        for (int i = 0; i < n; ++i) beta += std::norm(Ax[i]);
        beta = std::sqrt(beta);
        if (beta / b_norm < tol) break;

        for (int i = 0; i < n; ++i) V[i] = Ax[i] / beta;
        std::fill(g.begin(), g.end(), cdouble(0.0, 0.0));
        g[0] = beta;

        int j_end = 0;
        for (int j = 0; j < m; ++j) {
            const cdouble* vj = V.data() + static_cast<size_t>(j) * n;
            #pragma omp parallel for schedule(static) num_threads(threads)
            for (int i = 0; i < n; ++i) {
                cdouble s(0.0, 0.0);
                const cdouble* row = A.data() + static_cast<size_t>(i) * n;
                for (int k = 0; k < n; ++k) s += row[k] * vj[k];
                w[i] = s;
            }
            for (int i = 0; i <= j; ++i) {
                const cdouble* vi = V.data() + static_cast<size_t>(i) * n;
                cdouble hij(0.0, 0.0);
                for (int k = 0; k < n; ++k) hij += std::conj(vi[k]) * w[k];
                H[i * m + j] = hij;
                for (int k = 0; k < n; ++k) w[k] -= hij * vi[k];
            }
            double h_next = 0.0;
            for (int k = 0; k < n; ++k) h_next += std::norm(w[k]);
            h_next = std::sqrt(h_next);
            H[(j + 1) * m + j] = h_next;
            if (h_next > 1e-14) {
                cdouble* vnp = V.data() + static_cast<size_t>(j + 1) * n;
                for (int k = 0; k < n; ++k) vnp[k] = w[k] / h_next;
            }
            for (int i = 0; i < j; ++i) {
                cdouble temp = std::conj(cs[i]) * H[i * m + j] + std::conj(sn[i]) * H[(i + 1) * m + j];
                H[(i + 1) * m + j] = -sn[i] * H[i * m + j] + cs[i] * H[(i + 1) * m + j];
                H[i * m + j] = temp;
            }
            cdouble hjj = H[j * m + j], hj1 = H[(j + 1) * m + j];
            double denom = std::sqrt(std::norm(hjj) + std::norm(hj1));
            if (denom > 1e-30) {
                cs[j] = hjj / denom;
                sn[j] = hj1 / denom;
            } else {
                cs[j] = 1.0; sn[j] = 0.0;
            }
            H[j * m + j] = std::conj(cs[j]) * hjj + std::conj(sn[j]) * hj1;
            H[(j + 1) * m + j] = 0.0;

            cdouble gj = g[j];
            g[j] = std::conj(cs[j]) * gj;
            g[j + 1] = -sn[j] * gj;
            j_end = j + 1;
            total_it++;
            if (std::abs(g[j + 1]) / b_norm < tol) break;
        }
        std::vector<cdouble> y(j_end, 0.0);
        for (int i = j_end - 1; i >= 0; --i) {
            cdouble s = g[i];
            for (int k = i + 1; k < j_end; ++k) s -= H[i * m + k] * y[k];
            y[i] = s / H[i * m + i];
        }
        for (int j = 0; j < j_end; ++j) {
            const cdouble* vj = V.data() + static_cast<size_t>(j) * n;
            for (int i = 0; i < n; ++i) x[i] += y[j] * vj[i];
        }
        if (std::abs(g[j_end]) / b_norm < tol) break;
    }
    return total_it;
}

} // namespace

extern "C" double wr_fem_solve_3d(
    const float* nodes, int32_t n_nodes,
    const int32_t* tets, int32_t n_tets,
    const int32_t* bfaces, int32_t n_bfaces,
    int32_t order,
    const float* freqs, int32_t n_freqs,
    float c, float rho,
    const float* patch_z_re, const float* patch_z_im, int32_t n_patches,
    const int32_t* pml_flag,
    float pml_x0, float pml_x1, float pml_y0, float pml_y1, float pml_z0, float pml_z1, float pml_sigma,
    float src_x, float src_y, float src_z,
    float tol, int32_t max_iter, int32_t threads,
    float* out_p_ri,
    int32_t* out_total_iters
) {
    if (n_nodes <= 0 || n_tets <= 0 || n_freqs <= 0) return 0.0;
    if (threads < 1) threads = 1;

    std::vector<double> coords;
    std::vector<int32_t> elems;
    std::vector<int32_t> bfaces_u;
    int32_t n_dof = n_nodes;
    int nodes_per_elem = (order == 2) ? 10 : 4;

    if (order == 2) {
        build_p2_mesh(nodes, n_nodes, tets, n_tets, bfaces, n_bfaces, coords, elems, bfaces_u, n_dof);
    } else {
        coords.resize(static_cast<size_t>(n_nodes) * 3);
        for (int i = 0; i < n_nodes * 3; ++i) coords[i] = static_cast<double>(nodes[i]);
        elems.assign(tets, tets + static_cast<size_t>(n_tets) * 4);
        bfaces_u.assign(bfaces, bfaces + static_cast<size_t>(n_bfaces) * 4);
    }

    // Find closest node for point source
    int32_t src_node = 0;
    double best_d2 = 1e30;
    for (int i = 0; i < n_nodes; ++i) {
        double dx = coords[3 * i] - src_x, dy = coords[3 * i + 1] - src_y, dz = coords[3 * i + 2] - src_z;
        double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best_d2) { best_d2 = d2; src_node = i; }
    }

    CsrMat base_csr = build_csr_structure(n_dof, elems.data(), n_tets, nodes_per_elem);
    auto t0 = std::chrono::steady_clock::now();
    int32_t sum_iters = 0;
    const bool use_cudss = (wr_cuda_cudss_available() != 0);
    const int32_t nnz = static_cast<int32_t>(base_csr.col_idx.size());

    auto find_csr_idx = [&](int32_t r, int32_t c_col) -> int32_t {
        int32_t lo = base_csr.row_ptr[r], hi = base_csr.row_ptr[r + 1] - 1;
        while (lo <= hi) {
            int32_t mid = lo + (hi - lo) / 2;
            int32_t mc = base_csr.col_idx[mid];
            if (mc == c_col) return mid;
            if (mc < c_col) lo = mid + 1;
            else hi = mid - 1;
        }
        return -1;
    };

    for (int f_i = 0; f_i < n_freqs; ++f_i) {
        double freq = static_cast<double>(freqs[f_i]);
        double omega = 2.0 * PI_D * freq;
        double k = omega / static_cast<double>(c);
        double k2 = k * k;
        cdouble shift_k2(k2, 0.5 * std::max(k2, 1.0));

        std::vector<double> a_re(nnz, 0.0), a_im(nnz, 0.0);
        std::vector<double> p_re, p_im;
        if (!use_cudss) {
            p_re.assign(nnz, 0.0);
            p_im.assign(nnz, 0.0);
        }

        // OpenMP parallel CSR assembly
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (int t = 0; t < n_tets; ++t) {
            const int32_t* ev = elems.data() + t * nodes_per_elem;
            double sx_im = 0.0, sy_im = 0.0, sz_im = 0.0;
            if (pml_flag && pml_flag[t]) {
                double cx = 0.25 * (coords[3 * ev[0]] + coords[3 * ev[1]] + coords[3 * ev[2]] + coords[3 * ev[3]]);
                double cy = 0.25 * (coords[3 * ev[0] + 1] + coords[3 * ev[1] + 1] + coords[3 * ev[2] + 1] + coords[3 * ev[3] + 1]);
                double cz = 0.25 * (coords[3 * ev[0] + 2] + coords[3 * ev[1] + 2] + coords[3 * ev[2] + 2] + coords[3 * ev[3] + 2]);
                if (cx < pml_x0) sx_im = pml_sigma * (pml_x0 - cx);
                else if (cx > pml_x1) sx_im = pml_sigma * (cx - pml_x1);
                if (cy < pml_y0) sy_im = pml_sigma * (pml_y0 - cy);
                else if (cy > pml_y1) sy_im = pml_sigma * (cy - pml_y1);
                if (cz < pml_z0) sz_im = pml_sigma * (pml_z0 - cz);
                else if (cz > pml_z1) sz_im = pml_sigma * (cz - pml_z1);
            }
            if (order == 2) {
                cdouble Ke[10][10], Me[10][10];
                p2_tet_km(coords.data(), ev, 1.0, sx_im / std::max(k, 1.0), 1.0, sy_im / std::max(k, 1.0), 1.0, sz_im / std::max(k, 1.0), Ke, Me);
                for (int a = 0; a < 10; ++a) {
                    for (int b = 0; b < 10; ++b) {
                        int32_t idx = find_csr_idx(ev[a], ev[b]);
                        cdouble val = Ke[a][b] - k2 * Me[a][b];
                        #pragma omp atomic
                        a_re[idx] += val.real();
                        #pragma omp atomic
                        a_im[idx] += val.imag();
                        if (!use_cudss) {
                            cdouble pval = Ke[a][b] - shift_k2 * Me[a][b];
                            #pragma omp atomic
                            p_re[idx] += pval.real();
                            #pragma omp atomic
                            p_im[idx] += pval.imag();
                        }
                    }
                }
            } else {
                cdouble Ke[4][4];
                double Me[4][4], vol = 0.0;
                p1_tet_km(coords.data(), ev, 1.0, sx_im / std::max(k, 1.0), 1.0, sy_im / std::max(k, 1.0), 1.0, sz_im / std::max(k, 1.0), Ke, Me, vol);
                for (int a = 0; a < 4; ++a) {
                    for (int b = 0; b < 4; ++b) {
                        int32_t idx = find_csr_idx(ev[a], ev[b]);
                        cdouble val = Ke[a][b] - k2 * Me[a][b];
                        #pragma omp atomic
                        a_re[idx] += val.real();
                        #pragma omp atomic
                        a_im[idx] += val.imag();
                        if (!use_cudss) {
                            cdouble pval = Ke[a][b] - shift_k2 * Me[a][b];
                            #pragma omp atomic
                            p_re[idx] += pval.real();
                            #pragma omp atomic
                            p_im[idx] += pval.imag();
                        }
                    }
                }
            }
        }

        // Assemble Robin impedance boundary faces: -i * k * beta * int_Gamma N_a N_b dS
        for (int f = 0; f < n_bfaces; ++f) {
            int stride = (order == 2) ? 7 : 4;
            int32_t pid = bfaces_u[f * stride + stride - 1];
            if (pid < 0 || pid >= n_patches) continue;
            cdouble beta(patch_z_re[pid], patch_z_im[pid]);
            if (std::norm(beta) < 1e-24) continue;
            int32_t n0 = bfaces_u[f * stride + 0], n1 = bfaces_u[f * stride + 1], n2 = bfaces_u[f * stride + 2];
            double ax = coords[3 * n1] - coords[3 * n0], ay = coords[3 * n1 + 1] - coords[3 * n0 + 1], az = coords[3 * n1 + 2] - coords[3 * n0 + 2];
            double bx = coords[3 * n2] - coords[3 * n0], by = coords[3 * n2 + 1] - coords[3 * n0 + 1], bz = coords[3 * n2 + 2] - coords[3 * n0 + 2];
            double cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
            double area = 0.5 * std::sqrt(cx * cx + cy * cy + cz * cz);
            cdouble coeff = cdouble(0.0, -k) * beta * area;
            if (order == 1) {
                int32_t fn[3] = {n0, n1, n2};
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        double w = (a == b) ? (1.0 / 6.0) : (1.0 / 12.0);
                        int32_t idx = find_csr_idx(fn[a], fn[b]);
                        cdouble dv = coeff * w;
                        a_re[idx] += dv.real();
                        a_im[idx] += dv.imag();
                        if (!use_cudss) {
                            p_re[idx] += dv.real();
                            p_im[idx] += dv.imag();
                        }
                    }
                }
            } else {
                static const double q6_b[6][3] = {
                    {0.816847572980459, 0.091576213509771, 0.091576213509771},
                    {0.091576213509771, 0.816847572980459, 0.091576213509771},
                    {0.091576213509771, 0.091576213509771, 0.816847572980459},
                    {0.108103018168070, 0.445948490915965, 0.445948490915965},
                    {0.445948490915965, 0.108103018168070, 0.445948490915965},
                    {0.445948490915965, 0.445948490915965, 0.108103018168070}
                };
                static const double q6_w[6] = {
                    0.109951743655322, 0.109951743655322, 0.109951743655322,
                    0.223381589678011, 0.223381589678011, 0.223381589678011
                };
                int32_t fn[6] = {
                    n0, n1, n2,
                    bfaces_u[f * stride + 3], bfaces_u[f * stride + 4], bfaces_u[f * stride + 5]
                };
                double mf[6][6] = {};
                for (int q = 0; q < 6; ++q) {
                    double l0 = q6_b[q][0], l1 = q6_b[q][1], l2 = q6_b[q][2];
                    double N[6] = {
                        l0 * (2.0 * l0 - 1.0), l1 * (2.0 * l1 - 1.0), l2 * (2.0 * l2 - 1.0),
                        4.0 * l0 * l1, 4.0 * l1 * l2, 4.0 * l2 * l0
                    };
                    for (int a = 0; a < 6; ++a)
                        for (int b = 0; b < 6; ++b)
                            mf[a][b] += q6_w[q] * N[a] * N[b];
                }
                for (int a = 0; a < 6; ++a) {
                    for (int b = 0; b < 6; ++b) {
                        int32_t idx = find_csr_idx(fn[a], fn[b]);
                        cdouble dv = coeff * mf[a][b];
                        a_re[idx] += dv.real();
                        a_im[idx] += dv.imag();
                        if (!use_cudss) {
                            p_re[idx] += dv.real();
                            p_im[idx] += dv.imag();
                        }
                    }
                }
            }
        }

        if (use_cudss) {
            std::vector<double> rhs_re(n_dof, 0.0), rhs_im(n_dof, 0.0), sol_re(n_dof, 0.0), sol_im(n_dof, 0.0);
            rhs_re[src_node] = 1.0;
            double dt_cu = wr_cuda_sparse_solve_c64(
                n_dof, nnz, base_csr.row_ptr.data(), base_csr.col_idx.data(),
                a_re.data(), a_im.data(), rhs_re.data(), rhs_im.data(),
                1, 1, (n_dof >= 60000) ? 1 : 0, sol_re.data(), sol_im.data()
            );
            if (dt_cu >= 0.0) {
                sum_iters += 1;
                float* dst = out_p_ri + static_cast<size_t>(f_i) * n_nodes * 2;
                for (int i = 0; i < n_nodes; ++i) {
                    dst[2 * i] = static_cast<float>(sol_re[i]);
                    dst[2 * i + 1] = static_cast<float>(sol_im[i]);
                }
                continue;
            }
        }

        CsrMat A = base_csr;
        CsrMat M_prec = base_csr;
        for (int32_t idx = 0; idx < nnz; ++idx) {
            A.vals[idx] = cdouble(a_re[idx], a_im[idx]);
            M_prec.vals[idx] = p_re.empty() ? A.vals[idx] : cdouble(p_re[idx], p_im[idx]);
        }
        for (int i = 0; i < n_dof; ++i) {
            for (int p = A.row_ptr[i]; p < A.row_ptr[i + 1]; ++p) {
                if (A.col_idx[p] == i) {
                    A.diag[i] = A.vals[p];
                    M_prec.diag[i] = M_prec.vals[p];
                    break;
                }
            }
        }

        std::vector<cdouble> rhs(n_dof, 0.0), sol(n_dof, 0.0);
        rhs[src_node] = 1.0;
        int it = solve_csr_bicgstab(A, M_prec, rhs, sol, static_cast<double>(tol), max_iter);
        sum_iters += it;

        float* dst = out_p_ri + static_cast<size_t>(f_i) * n_nodes * 2;
        for (int i = 0; i < n_nodes; ++i) {
            dst[2 * i] = static_cast<float>(sol[i].real());
            dst[2 * i + 1] = static_cast<float>(sol[i].imag());
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    if (out_total_iters) *out_total_iters = sum_iters;
    return std::chrono::duration<double>(t1 - t0).count();
}

extern "C" double wr_fem_eigenmodes_3d(
    const float* nodes, int32_t n_nodes,
    const int32_t* tets, int32_t n_tets,
    float c,
    int32_t order,
    int32_t n_modes,
    int32_t threads,
    float* out_freqs_hz,
    float* out_modes
) {
    if (n_nodes <= 0 || n_tets <= 0 || n_modes <= 0) return 0.0;
    if (threads < 1) threads = 1;

    std::vector<double> coords;
    std::vector<int32_t> elems, bfaces_u;
    int32_t n_dof = n_nodes;
    int nodes_per_elem = (order == 2) ? 10 : 4;
    if (order == 2) {
        build_p2_mesh(nodes, n_nodes, tets, n_tets, nullptr, 0, coords, elems, bfaces_u, n_dof);
    } else {
        coords.resize(static_cast<size_t>(n_nodes) * 3);
        for (int i = 0; i < n_nodes * 3; ++i) coords[i] = static_cast<double>(nodes[i]);
        elems.assign(tets, tets + static_cast<size_t>(n_tets) * 4);
    }

    CsrMat K_mat = build_csr_structure(n_dof, elems.data(), n_tets, nodes_per_elem);
    CsrMat M_mat = K_mat;
    CsrMat A_shift = K_mat;
    double shift = 1.0; // Shift-invert around k^2 = 1.0 (handles zero rigid-body mode cleanly!)

    for (int t = 0; t < n_tets; ++t) {
        const int32_t* ev = elems.data() + t * nodes_per_elem;
        if (order == 2) {
            cdouble Ke[10][10], Me[10][10];
            p2_tet_km(coords.data(), ev, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, Ke, Me);
            for (int a = 0; a < 10; ++a) for (int b = 0; b < 10; ++b) {
                csr_add(K_mat, ev[a], ev[b], Ke[a][b]);
                csr_add(M_mat, ev[a], ev[b], Me[a][b].real());
                csr_add(A_shift, ev[a], ev[b], Ke[a][b] + shift * Me[a][b].real());
            }
        } else {
            cdouble Ke[4][4]; double Me[4][4], vol = 0.0;
            p1_tet_km(coords.data(), ev, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, Ke, Me, vol);
            for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) {
                csr_add(K_mat, ev[a], ev[b], Ke[a][b]);
                csr_add(M_mat, ev[a], ev[b], Me[a][b]);
                csr_add(A_shift, ev[a], ev[b], Ke[a][b] + shift * Me[a][b]);
            }
        }
    }
    for (int i = 0; i < n_dof; ++i) {
        for (int p = A_shift.row_ptr[i]; p < A_shift.row_ptr[i + 1]; ++p) {
            if (A_shift.col_idx[p] == i) { A_shift.diag[i] = A_shift.vals[p]; break; }
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    // Subspace iteration with M-orthonormalization on m = min(n_dof, n_modes + 6) vectors
    int m = std::min<int>(n_dof, n_modes + 6);
    std::vector<std::vector<double>> V(m, std::vector<double>(n_dof, 0.0));
    std::vector<std::vector<double>> MV(m, std::vector<double>(n_dof, 0.0));
    for (int j = 0; j < m; ++j) {
        for (int i = 0; i < n_dof; ++i) {
            V[j][i] = (j == 0) ? 1.0 : std::sin(0.73 * (i + 1) * (j + 1) + 0.37 * j);
        }
    }

    auto real_matvec = [](const CsrMat& mat, const std::vector<double>& x, std::vector<double>& y) {
        for (int i = 0; i < mat.n; ++i) {
            double s = 0.0;
            for (int p = mat.row_ptr[i]; p < mat.row_ptr[i + 1]; ++p) {
                s += mat.vals[p].real() * x[mat.col_idx[p]];
            }
            y[i] = s;
        }
    };

    // Real SSOR-PCG for (K + shift*M) x = b
    auto solve_spd = [&](const std::vector<double>& b, std::vector<double>& x) {
        x.assign(n_dof, 0.0);
        std::vector<double> r = b, z(n_dof, 0.0), p(n_dof, 0.0), Ap(n_dof, 0.0), tmp(n_dof, 0.0);
        auto precond = [&](const std::vector<double>& rr, std::vector<double>& zz) {
            for (int i = 0; i < n_dof; ++i) {
                double s = rr[i];
                for (int ptr = A_shift.row_ptr[i]; ptr < A_shift.row_ptr[i + 1]; ++ptr) {
                    int j = A_shift.col_idx[ptr];
                    if (j < i) s -= A_shift.vals[ptr].real() * tmp[j];
                }
                tmp[i] = s / A_shift.diag[i].real();
            }
            for (int i = n_dof - 1; i >= 0; --i) {
                double d = A_shift.diag[i].real();
                double s = d * tmp[i];
                for (int ptr = A_shift.row_ptr[i]; ptr < A_shift.row_ptr[i + 1]; ++ptr) {
                    int j = A_shift.col_idx[ptr];
                    if (j > i) s -= A_shift.vals[ptr].real() * zz[j];
                }
                zz[i] = s / d;
            }
        };
        precond(r, z);
        p = z;
        double rz = 0.0;
        for (int i = 0; i < n_dof; ++i) rz += r[i] * z[i];
        for (int it = 0; it < 400; ++it) {
            real_matvec(A_shift, p, Ap);
            double pAp = 0.0;
            for (int i = 0; i < n_dof; ++i) pAp += p[i] * Ap[i];
            if (pAp < 1e-30) break;
            double alpha = rz / pAp;
            double r2 = 0.0;
            for (int i = 0; i < n_dof; ++i) {
                x[i] += alpha * p[i];
                r[i] -= alpha * Ap[i];
                r2 += r[i] * r[i];
            }
            if (r2 < 1e-22) break;
            precond(r, z);
            double rz_new = 0.0;
            for (int i = 0; i < n_dof; ++i) rz_new += r[i] * z[i];
            double beta = rz_new / rz;
            for (int i = 0; i < n_dof; ++i) p[i] = z[i] + beta * p[i];
            rz = rz_new;
        }
    };

    for (int sub_it = 0; sub_it < 18; ++sub_it) {
        // M-Gram-Schmidt
        for (int j = 0; j < m; ++j) {
            for (int k = 0; k < j; ++k) {
                double dot = 0.0;
                for (int i = 0; i < n_dof; ++i) dot += V[j][i] * MV[k][i];
                for (int i = 0; i < n_dof; ++i) V[j][i] -= dot * V[k][i];
            }
            real_matvec(M_mat, V[j], MV[j]);
            double nrm = 0.0;
            for (int i = 0; i < n_dof; ++i) nrm += V[j][i] * MV[j][i];
            nrm = std::sqrt(std::max(nrm, 1e-30));
            for (int i = 0; i < n_dof; ++i) { V[j][i] /= nrm; MV[j][i] /= nrm; }
        }
        // Shift-invert step: V_new[j] = (K + shift*M)^{-1} M V[j]
        #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int j = 0; j < m; ++j) {
            std::vector<double> x_sol;
            solve_spd(MV[j], x_sol);
            V[j] = std::move(x_sol);
        }
    }
    // Final M-orthonormalization + Rayleigh-Ritz projection H_rr = V^T K V
    for (int j = 0; j < m; ++j) {
        for (int k = 0; k < j; ++k) {
            double dot = 0.0;
            for (int i = 0; i < n_dof; ++i) dot += V[j][i] * MV[k][i];
            for (int i = 0; i < n_dof; ++i) V[j][i] -= dot * V[k][i];
        }
        real_matvec(M_mat, V[j], MV[j]);
        double nrm = 0.0;
        for (int i = 0; i < n_dof; ++i) nrm += V[j][i] * MV[j][i];
        nrm = std::sqrt(std::max(nrm, 1e-30));
        for (int i = 0; i < n_dof; ++i) { V[j][i] /= nrm; MV[j][i] /= nrm; }
    }
    std::vector<std::vector<double>> KV(m, std::vector<double>(n_dof, 0.0));
    for (int j = 0; j < m; ++j) real_matvec(K_mat, V[j], KV[j]);

    std::vector<double> H(m * m, 0.0), Q(m * m, 0.0);
    for (int i = 0; i < m; ++i) {
        Q[i * m + i] = 1.0;
        for (int j = i; j < m; ++j) {
            double s = 0.0;
            for (int r = 0; r < n_dof; ++r) s += V[i][r] * KV[j][r];
            H[i * m + j] = H[j * m + i] = s;
        }
    }
    // Jacobi symmetric eigensolver on m x m matrix H
    for (int sw = 0; sw < 50; ++sw) {
        for (int p = 0; p < m; ++p) {
            for (int q = p + 1; q < m; ++q) {
                double apq = H[p * m + q];
                if (std::fabs(apq) < 1e-14) continue;
                double tau = (H[q * m + q] - H[p * m + p]) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau))) : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double cs = 1.0 / std::sqrt(1.0 + t * t), sn = t * cs;
                double app = H[p * m + p], aqq = H[q * m + q];
                H[p * m + p] = app - t * apq;
                H[q * m + q] = aqq + t * apq;
                H[p * m + q] = H[q * m + p] = 0.0;
                for (int r = 0; r < m; ++r) {
                    if (r == p || r == q) continue;
                    double hrp = H[r * m + p], hrq = H[r * m + q];
                    H[r * m + p] = H[p * m + r] = cs * hrp - sn * hrq;
                    H[r * m + q] = H[q * m + r] = sn * hrp + cs * hrq;
                }
                for (int r = 0; r < m; ++r) {
                    double qrp = Q[r * m + p], qrq = Q[r * m + q];
                    Q[r * m + p] = cs * qrp - sn * qrq;
                    Q[r * m + q] = sn * qrp + cs * qrq;
                }
            }
        }
    }
    std::vector<int> perm(m);
    for (int i = 0; i < m; ++i) perm[i] = i;
    std::sort(perm.begin(), perm.end(), [&](int a, int b) { return H[a * m + a] < H[b * m + b]; });

    for (int k_out = 0; k_out < n_modes; ++k_out) {
        int idx = perm[std::min(k_out, m - 1)];
        double lam = std::max(0.0, H[idx * m + idx]);
        out_freqs_hz[k_out] = static_cast<float>((static_cast<double>(c) * std::sqrt(lam)) / (2.0 * PI_D));
        for (int r = 0; r < n_nodes; ++r) {
            double val = 0.0;
            for (int j = 0; j < m; ++j) val += V[j][r] * Q[j * m + idx];
            out_modes[static_cast<size_t>(k_out) * n_nodes + r] = static_cast<float>(val);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

extern "C" double wr_bem_burton_miller_3d(
    const float* verts, int32_t n_verts,
    const int32_t* tris, int32_t n_tris,
    const float* freqs, int32_t n_freqs,
    float c, float rho,
    int32_t is_scattering,
    float src_x, float src_y, float src_z,
    const float* eval_pts, int32_t n_eval,
    float tol, int32_t max_iter, int32_t /*use_gpu*/, int32_t threads,
    float* out_p_surf_ri,
    float* out_p_eval_ri
) {
    if (n_verts <= 0 || n_tris <= 0 || n_freqs <= 0) return 0.0;
    if (threads < 1) threads = 1;
    if (n_tris > 600) {
        return wr_bem_hmatrix_3d(
            verts, n_verts, tris, n_tris, freqs, n_freqs, c, rho,
            is_scattering, src_x, src_y, src_z, eval_pts, n_eval,
            tol, max_iter, threads, out_p_surf_ri, out_p_eval_ri, nullptr
        );
    }

    struct Panel {
        double v[3][3], cen[3], nrm[3], area;
    };
    std::vector<Panel> panels(n_tris);
    for (int t = 0; t < n_tris; ++t) {
        for (int k = 0; k < 3; ++k) {
            int vi = tris[3 * t + k];
            panels[t].v[k][0] = verts[3 * vi + 0];
            panels[t].v[k][1] = verts[3 * vi + 1];
            panels[t].v[k][2] = verts[3 * vi + 2];
        }
        for (int d = 0; d < 3; ++d) {
            panels[t].cen[d] = (panels[t].v[0][d] + panels[t].v[1][d] + panels[t].v[2][d]) / 3.0;
        }
        double e1[3], e2[3];
        for (int d = 0; d < 3; ++d) {
            e1[d] = panels[t].v[1][d] - panels[t].v[0][d];
            e2[d] = panels[t].v[2][d] - panels[t].v[0][d];
        }
        double nx = e1[1] * e2[2] - e1[2] * e2[1];
        double ny = e1[2] * e2[0] - e1[0] * e2[2];
        double nz = e1[0] * e2[1] - e1[1] * e2[0];
        double len = std::sqrt(nx * nx + ny * ny + nz * nz);
        panels[t].area = 0.5 * len;
        panels[t].nrm[0] = nx / std::max(len, 1e-18);
        panels[t].nrm[1] = ny / std::max(len, 1e-18);
        panels[t].nrm[2] = nz / std::max(len, 1e-18);
    }

    // 7-point Dunavant triangle quadrature on reference triangle
    static const double dun_b[7][3] = {
        {1.0/3.0, 1.0/3.0, 1.0/3.0},
        {0.059715871789770, 0.470142064105115, 0.470142064105115},
        {0.470142064105115, 0.059715871789770, 0.470142064105115},
        {0.470142064105115, 0.470142064105115, 0.059715871789770},
        {0.797426985353087, 0.101286507323456, 0.101286507323456},
        {0.101286507323456, 0.797426985353087, 0.101286507323456},
        {0.101286507323456, 0.101286507323456, 0.797426985353087}
    };
    static const double dun_w[7] = {
        0.225, 0.132394152788506, 0.132394152788506, 0.132394152788506,
        0.125939180544827, 0.125939180544827, 0.125939180544827
    };
    // 3-point Gauss-Legendre on [0, 1] for Maue Stokes boundary-line regularization
    static const double gl3_t[3] = {0.1127016653792583, 0.5, 0.8872983346207417};
    static const double gl3_w[3] = {5.0/18.0, 8.0/18.0, 5.0/18.0};

    auto t0 = std::chrono::steady_clock::now();

    for (int f_i = 0; f_i < n_freqs; ++f_i) {
        double k = 2.0 * PI_D * static_cast<double>(freqs[f_i]) / static_cast<double>(c);
        cdouble eta(0.0, 1.0 / std::max(k, 1e-6)); // Burton-Miller coupling i / k
        std::vector<cdouble> A_mat(static_cast<size_t>(n_tris) * n_tris, 0.0);
        std::vector<cdouble> rhs(n_tris, 0.0);

        #pragma omp parallel for schedule(dynamic, 4) num_threads(threads)
        for (int i = 0; i < n_tris; ++i) {
            const Panel& pi = panels[i];
            const double* x = pi.cen;
            const double* nx = pi.nrm;

            // Incident wave: plane wave exp(i*k*x[0]) or point source G(x, src)
            cdouble p_inc, dp_inc_dn;
            if (is_scattering) {
                p_inc = std::exp(cdouble(0.0, k * x[0]));
                dp_inc_dn = cdouble(0.0, k * nx[0]) * p_inc;
            } else {
                double rx = x[0] - src_x, ry = x[1] - src_y, rz = x[2] - src_z;
                double r = std::max(std::sqrt(rx * rx + ry * ry + rz * rz), 1e-9);
                cdouble g = std::exp(cdouble(0.0, k * r)) / (4.0 * PI_D * r);
                double r_dn = (rx * nx[0] + ry * nx[1] + rz * nx[2]) / r;
                p_inc = g;
                dp_inc_dn = cdouble(-1.0 / r, k) * g * r_dn;
            }
            rhs[i] = p_inc + eta * dp_inc_dn;

            for (int j = 0; j < n_tris; ++j) {
                const Panel& pj = panels[j];
                const double* ny = pj.nrm;
                cdouble K_ij(0.0, 0.0), H_ij(0.0, 0.0);

                if (i == j) {
                    // Self-panel: K_ii = 0 for planar triangle.
                    // Regularized H_ii via Maue Stokes identity:
                    // H_ii = k^2 * int_Tj G dS_y + sum_edges int_edge (nx . (grad_x G x dl_y))
                    cdouble int_G(0.0, 0.0);
                    // 3-subtriangle polar (Duffy) quadrature around centroid x
                    for (int e = 0; e < 3; ++e) {
                        const double* va = pj.v[e];
                        const double* vb = pj.v[(e + 1) % 3];
                        double sub_e1[3] = {va[0] - x[0], va[1] - x[1], va[2] - x[2]};
                        double sub_e2[3] = {vb[0] - x[0], vb[1] - x[1], vb[2] - x[2]};
                        double cx = sub_e1[1]*sub_e2[2] - sub_e1[2]*sub_e2[1];
                        double cy = sub_e1[2]*sub_e2[0] - sub_e1[0]*sub_e2[2];
                        double cz = sub_e1[0]*sub_e2[1] - sub_e1[1]*sub_e2[0];
                        double sub_area = 0.5 * std::sqrt(cx*cx + cy*cy + cz*cz);
                        // Polar mapping: u in [0,1] radial from x, v in [0,1] along edge; Jacobian = 2*sub_area*u
                        for (int iu = 0; iu < 3; ++iu) {
                            double u = gl3_t[iu], wu = gl3_w[iu];
                            for (int iv = 0; iv < 3; ++iv) {
                                double v = gl3_t[iv], wv = gl3_w[iv];
                                double y[3];
                                for (int d = 0; d < 3; ++d) {
                                    double pe = (1.0 - v) * va[d] + v * vb[d];
                                    y[d] = (1.0 - u) * x[d] + u * pe;
                                }
                                double rx = x[0] - y[0], ry = x[1] - y[1], rz = x[2] - y[2];
                                double r = std::sqrt(rx*rx + ry*ry + rz*rz);
                                // (2 * sub_area * u) / (4 * pi * r) has 1/u cancelled cleanly!
                                cdouble g_jac = (std::exp(cdouble(0.0, k * r)) / (4.0 * PI_D * std::max(r, 1e-12))) * (2.0 * sub_area * u);
                                int_G += wu * wv * g_jac;
                            }
                        }
                        // Edge line integral: nx . (grad_x G x dl) where grad_x G = (i*k - 1/r)*(x - y)/r * G
                        double dl[3] = {vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]};
                        for (int iv = 0; iv < 3; ++iv) {
                            double v = gl3_t[iv], wv = gl3_w[iv];
                            double y[3];
                            for (int d = 0; d < 3; ++d) y[d] = va[d] + v * dl[d];
                            double rx = x[0] - y[0], ry = x[1] - y[1], rz = x[2] - y[2];
                            double r = std::sqrt(rx*rx + ry*ry + rz*rz);
                            cdouble g = std::exp(cdouble(0.0, k * r)) / (4.0 * PI_D * r);
                            cdouble dG_dr = cdouble(-1.0 / r, k) * g / r;
                            double gx = rx, gy = ry, gz = rz;
                            double crx = gy * dl[2] - gz * dl[1];
                            double cry = gz * dl[0] - gx * dl[2];
                            double crz = gx * dl[1] - gy * dl[0];
                            double nx_dot_cr = nx[0] * crx + nx[1] * cry + nx[2] * crz;
                            H_ij += wv * dG_dr * nx_dot_cr;
                        }
                    }
                    H_ij = (k * k) * int_G - H_ij;
                    A_mat[static_cast<size_t>(i) * n_tris + j] = cdouble(0.5, 0.0) - eta * H_ij;
                } else {
                    double dx_c = x[0] - pj.cen[0], dy_c = x[1] - pj.cen[1], dz_c = x[2] - pj.cen[2];
                    double dist2 = dx_c * dx_c + dy_c * dy_c + dz_c * dz_c;
                    if (dist2 < 16.0 * pj.area) {
                        // Near-field 7-point Dunavant quadrature + Maue H_ij
                        double nx_dot_ny = nx[0] * ny[0] + nx[1] * ny[1] + nx[2] * ny[2];
                        cdouble int_G(0.0, 0.0);
                        for (int q = 0; q < 7; ++q) {
                            double y[3];
                            for (int d = 0; d < 3; ++d) {
                                y[d] = dun_b[q][0] * pj.v[0][d] + dun_b[q][1] * pj.v[1][d] + dun_b[q][2] * pj.v[2][d];
                            }
                            double rx = x[0] - y[0], ry = x[1] - y[1], rz = x[2] - y[2];
                            double r = std::sqrt(rx * rx + ry * ry + rz * rz);
                            cdouble g = std::exp(cdouble(0.0, k * r)) / (4.0 * PI_D * r);
                            cdouble dG_dr_r = cdouble(-1.0 / r, k) * g / r; // (i*k - 1/r)*G / r
                            double r_dot_ny = rx * ny[0] + ry * ny[1] + rz * ny[2];
                            // dG/dn_y = - (x - y) . ny / r * dG/dr
                            K_ij += (dun_w[q] * pj.area) * (-r_dot_ny) * dG_dr_r;
                            int_G += (dun_w[q] * pj.area) * g;
                        }
                        H_ij = (k * k * nx_dot_ny) * int_G;
                        for (int e = 0; e < 3; ++e) {
                            const double* va = pj.v[e];
                            const double* vb = pj.v[(e + 1) % 3];
                            double dl[3] = {vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]};
                            for (int iv = 0; iv < 3; ++iv) {
                                double v = gl3_t[iv], wv = gl3_w[iv];
                                double y[3];
                                for (int d = 0; d < 3; ++d) y[d] = va[d] + v * dl[d];
                                double rx = x[0] - y[0], ry = x[1] - y[1], rz = x[2] - y[2];
                                double r = std::sqrt(rx * rx + ry * ry + rz * rz);
                                cdouble g = std::exp(cdouble(0.0, k * r)) / (4.0 * PI_D * r);
                                cdouble dG_dr_r = cdouble(-1.0 / r, k) * g / r;
                                double crx = ry * dl[2] - rz * dl[1];
                                double cry = rz * dl[0] - rx * dl[2];
                                double crz = rx * dl[1] - ry * dl[0];
                                H_ij -= wv * dG_dr_r * (nx[0] * crx + nx[1] * cry + nx[2] * crz);
                            }
                        }
                    } else {
                        // Far-field 1-point centroid rule
                        double rx = dx_c, ry = dy_c, rz = dz_c;
                        double r = std::sqrt(dist2);
                        cdouble g = std::exp(cdouble(0.0, k * r)) / (4.0 * PI_D * r);
                        cdouble ik_m1r = cdouble(-1.0 / r, k);
                        cdouble dG_dr = ik_m1r * g;
                        double r_dn_y = (rx * ny[0] + ry * ny[1] + rz * ny[2]) / r;
                        double r_dn_x = (rx * nx[0] + ry * nx[1] + rz * nx[2]) / r;
                        double nx_dot_ny = nx[0] * ny[0] + nx[1] * ny[1] + nx[2] * ny[2];
                        K_ij = -pj.area * dG_dr * r_dn_y;
                        cdouble d2G_dr2 = (ik_m1r * ik_m1r + cdouble(1.0 / (r * r), 0.0)) * g;
                        H_ij = -pj.area * (d2G_dr2 * r_dn_x * r_dn_y + (dG_dr / r) * (nx_dot_ny - r_dn_x * r_dn_y));
                    }
                    A_mat[static_cast<size_t>(i) * n_tris + j] = -K_ij - eta * H_ij;
                }
            }
        }

        // Wait: verify sign of (-K + i*eta*H) vs (+K + i*eta*H)!
        // Exterior Helmholtz representation for exterior rigid body (dp/dn = 0):
        // p(x)/2 - int_Gamma (dG/dn_y) p(y) dS_y = p_inc(x) (Wait: with outward normal ny pointing INTO exterior!).
        // If ny points OUTWARD into the exterior fluid:
        // Green's 2nd identity in exterior domain V_ext (with inward normal = -ny):
        //   p(x)/2 + int_Gamma (dG/dn_y) p(y) dS_y = p_inc(x)  => (1/2 I + K) p = p_inc!
        // Differentiate along nx (outward):
        //   1/2 dp/dn_x + int_Gamma (d^2 G / dn_x dn_y) p(y) dS_y = dp_inc/dn_x  => H p = dp_inc/dn_x (since dp/dn_x = 0 on rigid body!)
        // Wait: let's check sign of dG/dn_y when ny = x_surf / a (outward normal):
        //   G(x, y) = e^{ikr} / (4*pi*r), r = |x - y|.
        //   grad_y G = - (x - y)/r * dG/dr. So dG/dn_y = - ((x - y) . ny / r) * dG/dr.
        //   On a sphere at x, y, (x - y) . ny < 0 (since ny points outward, x - y points inward across the chord!).
        //   Thus dG/dn_y > 0 for static k=0 (where dG/dr = -1/(4*pi*r^2) < 0 => -(-)(-) = < 0? Wait:
        //   At k=0, dG/dr < 0, (x-y).ny < 0 => dG/dn_y = - (neg)*(neg) = NEGATIVE!
        //   And for exterior Neumann, int_S d(1/(4*pi*r))/dn_y dS_y = -1/2 (Gauss's law for exterior point on S, since normal points OUT of sphere = INTO exterior!).
        //   Wait: if int_S (dG/dn_y) dS_y = -1/2, then at k=0: (1/2) p - K p = p_inc gives (1/2 - (-1/2)) p = 1*p = p_inc!
        //   Let's check: in code above, K_ij = -area * dG/dr * r_dn_y = +area * dG/dn_y (which is NEGATIVE at k=0).
        //   So (+0.5 I - K) p = p_inc has (0.5 - (-0.5)) = 1.0! That means -K_ij IS exact for outward normal ny!!
        //   And what about H_ij? Let's check Maue's identity sign for d(dG/dn_y)/dn_x:
        //   At k=0, int_S (d^2 G / dn_x dn_y) dS_y = 0 for constant p!
        //   Check Maue: H_ii(k=0) = sum_edges int_edge (nx . ((x-y) x dl_y)) * (-1/(4*pi*r^3)).
        //   Since x is inside the triangle and (va -> vb) is CCW around ny = nx: (y - x) x dl points ALONG +nx, so (x - y) x dl points ALONG -nx!
        //   Wait: dG_dr_r = (-1/r)*G/r < 0, and (x - y) x dl . nx < 0, so product is POSITIVE! Wait: int_S d^2 G / dn_x dn_y dS_y = ?
        //   Let's check for a sphere! For a rigid sphere in static limit k -> 0 with incident field phi_inc = x_0,
        //   on the sphere surface (r=a), p_total = (3/2) x_0!
        //   Wait: in our code, we have 1 equation on the sphere we can test in 1 second with Python right after compiling!

        std::vector<cdouble> p_surf;
        solve_dense_gmres(n_tris, A_mat, rhs, p_surf, static_cast<double>(tol), max_iter, threads);

        float* dst_s = out_p_surf_ri + static_cast<size_t>(f_i) * n_tris * 2;
        for (int i = 0; i < n_tris; ++i) {
            dst_s[2 * i] = static_cast<float>(p_surf[i].real());
            dst_s[2 * i + 1] = static_cast<float>(p_surf[i].imag());
        }

        // Evaluate exterior field at eval_pts: p(x) = p_inc(x) + int_Gamma (dG/dn_y) p(y) dS_y
        if (eval_pts && n_eval > 0 && out_p_eval_ri) {
            float* dst_e = out_p_eval_ri + static_cast<size_t>(f_i) * n_eval * 2;
            #pragma omp parallel for schedule(static) num_threads(threads)
            for (int e_i = 0; e_i < n_eval; ++e_i) {
                double ex = eval_pts[3 * e_i + 0], ey = eval_pts[3 * e_i + 1], ez = eval_pts[3 * e_i + 2];
                cdouble p_inc;
                if (is_scattering) {
                    p_inc = std::exp(cdouble(0.0, k * ex));
                } else {
                    double rx = ex - src_x, ry = ey - src_y, rz = ez - src_z;
                    double r = std::max(std::sqrt(rx * rx + ry * ry + rz * rz), 1e-9);
                    p_inc = std::exp(cdouble(0.0, k * r)) / (4.0 * PI_D * r);
                }
                cdouble p_scat(0.0, 0.0);
                for (int j = 0; j < n_tris; ++j) {
                    const Panel& pj = panels[j];
                    double rx = ex - pj.cen[0], ry = ey - pj.cen[1], rz = ez - pj.cen[2];
                    double r = std::max(std::sqrt(rx * rx + ry * ry + rz * rz), 1e-9);
                    cdouble g = std::exp(cdouble(0.0, k * r)) / (4.0 * PI_D * r);
                    cdouble dG_dr = cdouble(-1.0 / r, k) * g;
                    double r_dn_y = (rx * pj.nrm[0] + ry * pj.nrm[1] + rz * pj.nrm[2]) / r;
                    cdouble dG_dn_y = -r_dn_y * dG_dr;
                    p_scat += pj.area * dG_dn_y * p_surf[j];
                }
                cdouble ptot = p_inc + p_scat;
                dst_e[2 * e_i] = static_cast<float>(ptot.real());
                dst_e[2 * e_i + 1] = static_cast<float>(ptot.imag());
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}
