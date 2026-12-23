#include "wave_ultra_api.h"

#include "omp_compat.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {

using cdouble = std::complex<double>;
constexpr double PI_D = 3.14159265358979323846;

struct BemPanel {
    double v[3][3], cen[3], nrm[3], area;
};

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
static const double gl3_t[3] = {0.1127016653792583, 0.5, 0.8872983346207417};
static const double gl3_w[3] = {5.0/18.0, 8.0/18.0, 5.0/18.0};

inline cdouble eval_bm_entry(
    const BemPanel& pi, const BemPanel& pj,
    int i, int j, double k, cdouble eta
) {
    const double* x = pi.cen;
    const double* nx = pi.nrm;
    const double* ny = pj.nrm;

    if (i == j) {
        cdouble int_G(0.0, 0.0), H_edge(0.0, 0.0);
        for (int e = 0; e < 3; ++e) {
            const double* va = pj.v[e];
            const double* vb = pj.v[(e + 1) % 3];
            double sub_e1[3] = {va[0] - x[0], va[1] - x[1], va[2] - x[2]};
            double sub_e2[3] = {vb[0] - x[0], vb[1] - x[1], vb[2] - x[2]};
            double cx = sub_e1[1]*sub_e2[2] - sub_e1[2]*sub_e2[1];
            double cy = sub_e1[2]*sub_e2[0] - sub_e1[0]*sub_e2[2];
            double cz = sub_e1[0]*sub_e2[1] - sub_e1[1]*sub_e2[0];
            double sub_area = 0.5 * std::sqrt(cx*cx + cy*cy + cz*cz);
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
                    cdouble g_jac = (std::exp(cdouble(0.0, k * r)) / (4.0 * PI_D * std::max(r, 1e-12))) * (2.0 * sub_area * u);
                    int_G += wu * wv * g_jac;
                }
            }
            double dl[3] = {vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]};
            for (int iv = 0; iv < 3; ++iv) {
                double v = gl3_t[iv], wv = gl3_w[iv];
                double y[3];
                for (int d = 0; d < 3; ++d) y[d] = va[d] + v * dl[d];
                double rx = x[0] - y[0], ry = x[1] - y[1], rz = x[2] - y[2];
                double r = std::max(std::sqrt(rx*rx + ry*ry + rz*rz), 1e-12);
                cdouble g = std::exp(cdouble(0.0, k * r)) / (4.0 * PI_D * r);
                cdouble dG_dr = cdouble(-1.0 / r, k) * g / r;
                double crx = ry * dl[2] - rz * dl[1];
                double cry = rz * dl[0] - rx * dl[2];
                double crz = rx * dl[1] - ry * dl[0];
                H_edge += wv * dG_dr * (nx[0]*crx + nx[1]*cry + nx[2]*crz);
            }
        }
        cdouble H_ij = (k * k) * int_G - H_edge;
        return cdouble(0.5, 0.0) - eta * H_ij;
    }

    double dx_c = x[0] - pj.cen[0], dy_c = x[1] - pj.cen[1], dz_c = x[2] - pj.cen[2];
    double dist2 = dx_c * dx_c + dy_c * dy_c + dz_c * dz_c;
    cdouble K_ij(0.0, 0.0), H_ij(0.0, 0.0);

    if (dist2 < 16.0 * pj.area) {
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
            cdouble dG_dr_r = cdouble(-1.0 / r, k) * g / r;
            double r_dot_ny = rx * ny[0] + ry * ny[1] + rz * ny[2];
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
        double r = std::sqrt(dist2);
        cdouble g = std::exp(cdouble(0.0, k * r)) / (4.0 * PI_D * r);
        cdouble ik_m1r = cdouble(-1.0 / r, k);
        cdouble dG_dr = ik_m1r * g;
        double r_dn_y = (dx_c * ny[0] + dy_c * ny[1] + dz_c * ny[2]) / r;
        double r_dn_x = (dx_c * nx[0] + dy_c * nx[1] + dz_c * nx[2]) / r;
        double nx_dot_ny = nx[0] * ny[0] + nx[1] * ny[1] + nx[2] * ny[2];
        K_ij = -pj.area * dG_dr * r_dn_y;
        cdouble d2G_dr2 = (ik_m1r * ik_m1r + cdouble(1.0 / (r * r), 0.0)) * g;
        H_ij = -pj.area * (d2G_dr2 * r_dn_x * r_dn_y + (dG_dr / r) * (nx_dot_ny - r_dn_x * r_dn_y));
    }
    return -K_ij - eta * H_ij;
}

struct ClusterNode {
    int begin, end;
    double bmin[3], bmax[3], diam;
    int left = -1, right = -1;
};

int build_cluster_tree(std::vector<BemPanel>& panels, std::vector<int>& perm, std::vector<ClusterNode>& nodes, int begin, int end, int leaf_size) {
    int nid = static_cast<int>(nodes.size());
    nodes.emplace_back();
    ClusterNode& nd = nodes[nid];
    nd.begin = begin;
    nd.end = end;
    for (int d = 0; d < 3; ++d) { nd.bmin[d] = 1e30; nd.bmax[d] = -1e30; }
    for (int i = begin; i < end; ++i) {
        const BemPanel& p = panels[i];
        for (int k = 0; k < 3; ++k) {
            for (int d = 0; d < 3; ++d) {
                nd.bmin[d] = std::min(nd.bmin[d], p.v[k][d]);
                nd.bmax[d] = std::max(nd.bmax[d], p.v[k][d]);
            }
        }
    }
    double dx = nd.bmax[0] - nd.bmin[0], dy = nd.bmax[1] - nd.bmin[1], dz = nd.bmax[2] - nd.bmin[2];
    nd.diam = std::sqrt(dx*dx + dy*dy + dz*dz);

    int count = end - begin;
    if (count <= leaf_size) return nid;

    int axis = (dx >= dy && dx >= dz) ? 0 : (dy >= dz ? 1 : 2);
    int mid = begin + count / 2;
    std::vector<int> idx(count);
    std::iota(idx.begin(), idx.end(), begin);
    std::nth_element(idx.begin(), idx.begin() + count / 2, idx.end(), [&](int a, int b) {
        return panels[a].cen[axis] < panels[b].cen[axis];
    });
    std::vector<BemPanel> tmp_p(count);
    std::vector<int> tmp_perm(count);
    for (int k = 0; k < count; ++k) {
        tmp_p[k] = panels[idx[k]];
        tmp_perm[k] = perm[idx[k]];
    }
    for (int k = 0; k < count; ++k) {
        panels[begin + k] = tmp_p[k];
        perm[begin + k] = tmp_perm[k];
    }

    int lch = build_cluster_tree(panels, perm, nodes, begin, mid, leaf_size);
    int rch = build_cluster_tree(panels, perm, nodes, mid, end, leaf_size);
    nodes[nid].left = lch;
    nodes[nid].right = rch;
    return nid;
}

double cluster_dist(const ClusterNode& a, const ClusterNode& b) {
    double d2 = 0.0;
    for (int d = 0; d < 3; ++d) {
        double gap = 0.0;
        if (a.bmax[d] < b.bmin[d]) gap = b.bmin[d] - a.bmax[d];
        else if (b.bmax[d] < a.bmin[d]) gap = a.bmin[d] - b.bmax[d];
        d2 += gap * gap;
    }
    return std::sqrt(d2);
}

struct NearBlock {
    int r0, r1, c0, c1;
    std::vector<cdouble> data; // row-major [(r1-r0) * (c1-c0)]
};

struct LowRankBlock {
    int r0, r1, c0, c1, rank = 0;
    std::vector<cdouble> U; // [(r1-r0) * rank]
    std::vector<cdouble> V; // [rank * (c1-c0)]
};

void build_block_tree(
    const std::vector<ClusterNode>& tree, int nx, int ny, double eta_adm,
    std::vector<NearBlock>& near_blocks, std::vector<LowRankBlock>& lr_blocks
) {
    const ClusterNode& cx = tree[nx];
    const ClusterNode& cy = tree[ny];
    int mx = cx.end - cx.begin, my = cy.end - cy.begin;
    double dist = cluster_dist(cx, cy);

    if (nx != ny && std::min(cx.diam, cy.diam) <= eta_adm * dist && mx >= 24 && my >= 24) {
        lr_blocks.push_back({cx.begin, cx.end, cy.begin, cy.end, 0, {}, {}});
        return;
    }
    bool leaf_x = (cx.left < 0);
    bool leaf_y = (cy.left < 0);
    if (leaf_x && leaf_y) {
        near_blocks.push_back({cx.begin, cx.end, cy.begin, cy.end, {}});
        return;
    }
    if (!leaf_x && (leaf_y || cx.diam >= cy.diam)) {
        build_block_tree(tree, cx.left, ny, eta_adm, near_blocks, lr_blocks);
        build_block_tree(tree, cx.right, ny, eta_adm, near_blocks, lr_blocks);
    } else {
        build_block_tree(tree, nx, cy.left, eta_adm, near_blocks, lr_blocks);
        build_block_tree(tree, nx, cy.right, eta_adm, near_blocks, lr_blocks);
    }
}

void aca_compress(
    LowRankBlock& blk, const std::vector<BemPanel>& panels,
    double k, cdouble eta_bm, double aca_tol, int max_rank
) {
    blk.rank = 0;
    int m = blk.r1 - blk.r0;
    int n = blk.c1 - blk.c0;
    int rmax = std::min({max_rank, m, n});
    std::vector<bool> used_r(m, false), used_c(n, false);
    std::vector<cdouble> U_cols, V_rows;
    U_cols.reserve(static_cast<size_t>(m) * rmax);
    V_rows.reserve(static_cast<size_t>(rmax) * n);

    double frob2 = 0.0;
    int row = 0;
    std::vector<cdouble> rvec(n), cvec(m);

    for (int rk = 0; rk < rmax; ++rk) {
        used_r[row] = true;
        for (int j = 0; j < n; ++j) {
            cdouble val = eval_bm_entry(panels[blk.r0 + row], panels[blk.c0 + j], blk.r0 + row, blk.c0 + j, k, eta_bm);
            for (int l = 0; l < rk; ++l) val -= U_cols[static_cast<size_t>(l) * m + row] * V_rows[static_cast<size_t>(l) * n + j];
            rvec[j] = val;
        }
        int col = -1;
        double max_v = -1.0;
        for (int j = 0; j < n; ++j) {
            if (!used_c[j]) {
                double av = std::abs(rvec[j]);
                if (av > max_v) { max_v = av; col = j; }
            }
        }
        if (col < 0 || max_v < 1e-14) break;
        used_c[col] = true;

        cdouble inv_piv = 1.0 / rvec[col];
        for (int j = 0; j < n; ++j) rvec[j] *= inv_piv;

        for (int i = 0; i < m; ++i) {
            cdouble val = eval_bm_entry(panels[blk.r0 + i], panels[blk.c0 + col], blk.r0 + i, blk.c0 + col, k, eta_bm);
            for (int l = 0; l < rk; ++l) val -= U_cols[static_cast<size_t>(l) * m + i] * V_rows[static_cast<size_t>(l) * n + col];
            cvec[i] = val;
        }

        double u2 = 0.0, v2 = 0.0;
        for (int i = 0; i < m; ++i) u2 += std::norm(cvec[i]);
        for (int j = 0; j < n; ++j) v2 += std::norm(rvec[j]);
        double step2 = u2 * v2;

        cdouble cross(0.0, 0.0);
        for (int l = 0; l < rk; ++l) {
            cdouble su(0.0, 0.0), sv(0.0, 0.0);
            for (int i = 0; i < m; ++i) su += std::conj(U_cols[static_cast<size_t>(l) * m + i]) * cvec[i];
            for (int j = 0; j < n; ++j) sv += std::conj(V_rows[static_cast<size_t>(l) * n + j]) * rvec[j];
            cross += su * sv;
        }
        frob2 += step2 + 2.0 * cross.real();

        U_cols.insert(U_cols.end(), cvec.begin(), cvec.end());
        V_rows.insert(V_rows.end(), rvec.begin(), rvec.end());
        blk.rank = rk + 1;

        if (frob2 > 1e-30 && step2 <= aca_tol * aca_tol * frob2) break;

        int next_r = -1;
        double max_c = -1.0;
        for (int i = 0; i < m; ++i) {
            if (!used_r[i]) {
                double av = std::abs(cvec[i]);
                if (av > max_c) { max_c = av; next_r = i; }
            }
        }
        if (next_r < 0) break;
        row = next_r;
    }

    blk.U.resize(static_cast<size_t>(m) * blk.rank);
    for (int i = 0; i < m; ++i) {
        for (int l = 0; l < blk.rank; ++l) {
            blk.U[static_cast<size_t>(i) * blk.rank + l] = U_cols[static_cast<size_t>(l) * m + i];
        }
    }
    blk.V = std::move(V_rows);
}

struct DiagBlockLU {
    int r0, m;
    std::vector<cdouble> lu;
    std::vector<int> piv;
};

void factor_diag_lu(DiagBlockLU& db) {
    int m = db.m;
    db.piv.resize(m);
    for (int k = 0; k < m; ++k) {
        int piv = k;
        double maxv = std::abs(db.lu[k * m + k]);
        for (int i = k + 1; i < m; ++i) {
            double v = std::abs(db.lu[i * m + k]);
            if (v > maxv) { maxv = v; piv = i; }
        }
        db.piv[k] = piv;
        if (piv != k) {
            for (int j = 0; j < m; ++j) std::swap(db.lu[k * m + j], db.lu[piv * m + j]);
        }
        cdouble diag = db.lu[k * m + k];
        if (std::abs(diag) < 1e-18) continue;
        for (int i = k + 1; i < m; ++i) {
            cdouble f = db.lu[i * m + k] / diag;
            db.lu[i * m + k] = f;
            for (int j = k + 1; j < m; ++j) db.lu[i * m + j] -= f * db.lu[k * m + j];
        }
    }
}

void apply_diag_lu(const DiagBlockLU& db, const cdouble* in, cdouble* out) {
    int m = db.m;
    for (int i = 0; i < m; ++i) out[i] = in[i];
    for (int k = 0; k < m; ++k) {
        if (db.piv[k] != k) std::swap(out[k], out[db.piv[k]]);
    }
    for (int i = 0; i < m; ++i) {
        cdouble s = out[i];
        for (int j = 0; j < i; ++j) s -= db.lu[i * m + j] * out[j];
        out[i] = s;
    }
    for (int i = m - 1; i >= 0; --i) {
        cdouble s = out[i];
        for (int j = i + 1; j < m; ++j) s -= db.lu[i * m + j] * out[j];
        cdouble d = db.lu[i * m + i];
        out[i] = (std::abs(d) > 1e-18) ? (s / d) : s;
    }
}

} // namespace

extern "C" double wr_bem_hmatrix_3d(
    const float* verts, int32_t n_verts,
    const int32_t* tris, int32_t n_tris,
    const float* freqs, int32_t n_freqs,
    float c, float rho,
    int32_t is_scattering,
    float src_x, float src_y, float src_z,
    const float* eval_pts, int32_t n_eval,
    float tol, int32_t max_iter, int32_t threads,
    float* out_p_surf_ri,
    float* out_p_eval_ri,
    float* out_compression_ratio
) {
    (void)rho;
    if (n_verts <= 0 || n_tris <= 0 || n_freqs <= 0) return 0.0;
    if (threads < 1) threads = 1;

    std::vector<BemPanel> panels(n_tris);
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
        double nx = e1[1]*e2[2] - e1[2]*e2[1], ny = e1[2]*e2[0] - e1[0]*e2[2], nz = e1[0]*e2[1] - e1[1]*e2[0];
        double len = std::sqrt(nx*nx + ny*ny + nz*nz);
        panels[t].area = 0.5 * len;
        panels[t].nrm[0] = nx / std::max(len, 1e-18);
        panels[t].nrm[1] = ny / std::max(len, 1e-18);
        panels[t].nrm[2] = nz / std::max(len, 1e-18);
    }

    std::vector<int> perm(n_tris);
    std::iota(perm.begin(), perm.end(), 0);
    std::vector<ClusterNode> tree;
    tree.reserve(n_tris);
    build_cluster_tree(panels, perm, tree, 0, n_tris, 64);

    std::vector<NearBlock> near_blocks;
    std::vector<LowRankBlock> lr_blocks;
    build_block_tree(tree, 0, 0, 0.8, near_blocks, lr_blocks);

    auto t0 = std::chrono::steady_clock::now();
    double last_ratio = 1.0;

    for (int f_i = 0; f_i < n_freqs; ++f_i) {
        double k = 2.0 * PI_D * static_cast<double>(freqs[f_i]) / static_cast<double>(c);
        cdouble eta_bm(0.0, 1.0 / std::max(k, 1e-6));

        std::vector<cdouble> rhs(n_tris, 0.0);
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (int i = 0; i < n_tris; ++i) {
            const BemPanel& pi = panels[i];
            const double* x = pi.cen;
            const double* nx = pi.nrm;
            cdouble p_inc, dp_inc_dn;
            if (is_scattering) {
                p_inc = std::exp(cdouble(0.0, k * x[0]));
                dp_inc_dn = cdouble(0.0, k * nx[0]) * p_inc;
            } else {
                double rx = x[0] - src_x, ry = x[1] - src_y, rz = x[2] - src_z;
                double r = std::max(std::sqrt(rx*rx + ry*ry + rz*rz), 1e-9);
                cdouble g = std::exp(cdouble(0.0, k * r)) / (4.0 * PI_D * r);
                double r_dn = (rx*nx[0] + ry*nx[1] + rz*nx[2]) / r;
                p_inc = g;
                dp_inc_dn = cdouble(-1.0 / r, k) * g * r_dn;
            }
            rhs[i] = p_inc + eta_bm * dp_inc_dn;
        }

        // Assemble near-field dense blocks in parallel
        std::vector<DiagBlockLU> diag_lus;
        for (size_t bi = 0; bi < near_blocks.size(); ++bi) {
            if (near_blocks[bi].r0 == near_blocks[bi].c0 && near_blocks[bi].r1 == near_blocks[bi].c1) {
                diag_lus.push_back({near_blocks[bi].r0, near_blocks[bi].r1 - near_blocks[bi].r0, {}, {}});
            }
        }

        #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int bi = 0; bi < static_cast<int>(near_blocks.size()); ++bi) {
            NearBlock& nb = near_blocks[bi];
            int m = nb.r1 - nb.r0, n = nb.c1 - nb.c0;
            nb.data.resize(static_cast<size_t>(m) * n);
            for (int ii = 0; ii < m; ++ii) {
                for (int jj = 0; jj < n; ++jj) {
                    nb.data[static_cast<size_t>(ii) * n + jj] = eval_bm_entry(panels[nb.r0 + ii], panels[nb.c0 + jj], nb.r0 + ii, nb.c0 + jj, k, eta_bm);
                }
            }
        }

        for (size_t bi = 0, di = 0; bi < near_blocks.size(); ++bi) {
            if (near_blocks[bi].r0 == near_blocks[bi].c0 && near_blocks[bi].r1 == near_blocks[bi].c1) {
                diag_lus[di].lu = near_blocks[bi].data;
                di++;
            }
        }
        #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int di = 0; di < static_cast<int>(diag_lus.size()); ++di) {
            factor_diag_lu(diag_lus[di]);
        }

        // Compress far-field admissible blocks with ACA in parallel
        #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int bi = 0; bi < static_cast<int>(lr_blocks.size()); ++bi) {
            aca_compress(lr_blocks[bi], panels, k, eta_bm, 1e-4, 48);
        }

        size_t stored = 0;
        for (const auto& nb : near_blocks) stored += nb.data.size();
        for (const auto& lb : lr_blocks) stored += lb.U.size() + lb.V.size();
        last_ratio = static_cast<double>(stored) / (static_cast<double>(n_tris) * n_tris);

        auto apply_prec = [&](const std::vector<cdouble>& in, std::vector<cdouble>& out) {
            out.resize(n_tris);
            #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
            for (int di = 0; di < static_cast<int>(diag_lus.size()); ++di) {
                apply_diag_lu(diag_lus[di], in.data() + diag_lus[di].r0, out.data() + diag_lus[di].r0);
            }
        };

        auto h_matvec = [&](const std::vector<cdouble>& x, std::vector<cdouble>& y) {
            y.assign(n_tris, cdouble(0.0, 0.0));
            #pragma omp parallel num_threads(threads)
            {
                std::vector<cdouble> y_loc(n_tris, cdouble(0.0, 0.0));
                std::vector<cdouble> tmp;
                #pragma omp for schedule(dynamic, 1) nowait
                for (int bi = 0; bi < static_cast<int>(near_blocks.size()); ++bi) {
                    const NearBlock& nb = near_blocks[bi];
                    int m = nb.r1 - nb.r0, n = nb.c1 - nb.c0;
                    for (int ii = 0; ii < m; ++ii) {
                        cdouble s(0.0, 0.0);
                        const cdouble* row = nb.data.data() + static_cast<size_t>(ii) * n;
                        for (int jj = 0; jj < n; ++jj) s += row[jj] * x[nb.c0 + jj];
                        y_loc[nb.r0 + ii] += s;
                    }
                }
                #pragma omp for schedule(dynamic, 1) nowait
                for (int bi = 0; bi < static_cast<int>(lr_blocks.size()); ++bi) {
                    const LowRankBlock& lb = lr_blocks[bi];
                    int m = lb.r1 - lb.r0, n = lb.c1 - lb.c0, rk = lb.rank;
                    if (rk == 0) continue;
                    tmp.assign(rk, cdouble(0.0, 0.0));
                    for (int l = 0; l < rk; ++l) {
                        cdouble s(0.0, 0.0);
                        const cdouble* vr = lb.V.data() + static_cast<size_t>(l) * n;
                        for (int j = 0; j < n; ++j) s += vr[j] * x[lb.c0 + j];
                        tmp[l] = s;
                    }
                    for (int i = 0; i < m; ++i) {
                        cdouble s(0.0, 0.0);
                        const cdouble* ur = lb.U.data() + static_cast<size_t>(i) * rk;
                        for (int l = 0; l < rk; ++l) s += ur[l] * tmp[l];
                        y_loc[lb.r0 + i] += s;
                    }
                }
                #pragma omp critical
                {
                    for (int i = 0; i < n_tris; ++i) y[i] += y_loc[i];
                }
            }
        };

        // Right-preconditioned restarted GMRES
        std::vector<cdouble> x(n_tris, 0.0);
        double b_norm = 0.0;
        for (int i = 0; i < n_tris; ++i) b_norm += std::norm(rhs[i]);
        b_norm = std::sqrt(b_norm);
        if (b_norm > 1e-30) {
            int m = std::min(50, n_tris);
            std::vector<cdouble> V(static_cast<size_t>(m + 1) * n_tris, 0.0);
            std::vector<cdouble> Z(static_cast<size_t>(m) * n_tris, 0.0);
            std::vector<cdouble> H(static_cast<size_t>(m + 1) * m, 0.0);
            std::vector<cdouble> cs(m, 0.0), sn(m, 0.0), g(m + 1, 0.0), r0(n_tris), ztmp(n_tris), w(n_tris);

            for (int outer = 0; outer < (max_iter + m - 1) / m; ++outer) {
                h_matvec(x, w);
                double beta = 0.0;
                for (int i = 0; i < n_tris; ++i) {
                    r0[i] = rhs[i] - w[i];
                    beta += std::norm(r0[i]);
                }
                beta = std::sqrt(beta);
                if (beta / b_norm < tol) break;
                for (int i = 0; i < n_tris; ++i) V[i] = r0[i] / beta;
                std::fill(g.begin(), g.end(), cdouble(0.0, 0.0));
                g[0] = beta;

                int j_end = 0;
                for (int j = 0; j < m; ++j) {
                    std::vector<cdouble> vj(V.begin() + static_cast<size_t>(j) * n_tris, V.begin() + static_cast<size_t>(j + 1) * n_tris);
                    apply_prec(vj, ztmp);
                    std::copy(ztmp.begin(), ztmp.end(), Z.begin() + static_cast<size_t>(j) * n_tris);
                    h_matvec(ztmp, w);
                    for (int i = 0; i <= j; ++i) {
                        const cdouble* vi = V.data() + static_cast<size_t>(i) * n_tris;
                        cdouble hij(0.0, 0.0);
                        for (int q = 0; q < n_tris; ++q) hij += std::conj(vi[q]) * w[q];
                        H[i * m + j] = hij;
                        for (int q = 0; q < n_tris; ++q) w[q] -= hij * vi[q];
                    }
                    double h_next = 0.0;
                    for (int q = 0; q < n_tris; ++q) h_next += std::norm(w[q]);
                    h_next = std::sqrt(h_next);
                    H[(j + 1) * m + j] = h_next;
                    if (h_next > 1e-14) {
                        cdouble* vnp = V.data() + static_cast<size_t>(j + 1) * n_tris;
                        for (int q = 0; q < n_tris; ++q) vnp[q] = w[q] / h_next;
                    }
                    for (int i = 0; i < j; ++i) {
                        cdouble tmp_h = std::conj(cs[i]) * H[i * m + j] + std::conj(sn[i]) * H[(i + 1) * m + j];
                        H[(i + 1) * m + j] = -sn[i] * H[i * m + j] + cs[i] * H[(i + 1) * m + j];
                        H[i * m + j] = tmp_h;
                    }
                    cdouble hjj = H[j * m + j], hj1 = H[(j + 1) * m + j];
                    double denom = std::sqrt(std::norm(hjj) + std::norm(hj1));
                    if (denom > 1e-30) { cs[j] = hjj / denom; sn[j] = hj1 / denom; }
                    else { cs[j] = 1.0; sn[j] = 0.0; }
                    H[j * m + j] = std::conj(cs[j]) * hjj + std::conj(sn[j]) * hj1;
                    H[(j + 1) * m + j] = 0.0;
                    cdouble gj = g[j];
                    g[j] = std::conj(cs[j]) * gj;
                    g[j + 1] = -sn[j] * gj;
                    j_end = j + 1;
                    if (std::abs(g[j + 1]) / b_norm < tol) break;
                }
                std::vector<cdouble> y(j_end, 0.0);
                for (int i = j_end - 1; i >= 0; --i) {
                    cdouble s = g[i];
                    for (int q = i + 1; q < j_end; ++q) s -= H[i * m + q] * y[q];
                    y[i] = s / H[i * m + i];
                }
                for (int j = 0; j < j_end; ++j) {
                    const cdouble* zj = Z.data() + static_cast<size_t>(j) * n_tris;
                    for (int i = 0; i < n_tris; ++i) x[i] += y[j] * zj[i];
                }
                if (std::abs(g[j_end]) / b_norm < tol) break;
            }
        }

        // Unpermute back to original triangle ordering
        if (out_p_surf_ri) {
            float* dst_s = out_p_surf_ri + static_cast<size_t>(f_i) * n_tris * 2;
            for (int i = 0; i < n_tris; ++i) {
                int orig = perm[i];
                dst_s[2 * orig] = static_cast<float>(x[i].real());
                dst_s[2 * orig + 1] = static_cast<float>(x[i].imag());
            }
        }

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
                    double r = std::max(std::sqrt(rx*rx + ry*ry + rz*rz), 1e-9);
                    p_inc = std::exp(cdouble(0.0, k * r)) / (4.0 * PI_D * r);
                }
                cdouble p_scat(0.0, 0.0);
                for (int j = 0; j < n_tris; ++j) {
                    const BemPanel& pj = panels[j];
                    double rx = ex - pj.cen[0], ry = ey - pj.cen[1], rz = ez - pj.cen[2];
                    double r = std::max(std::sqrt(rx*rx + ry*ry + rz*rz), 1e-9);
                    cdouble g = std::exp(cdouble(0.0, k * r)) / (4.0 * PI_D * r);
                    cdouble dG_dr = cdouble(-1.0 / r, k) * g;
                    double r_dn_y = (rx*pj.nrm[0] + ry*pj.nrm[1] + rz*pj.nrm[2]) / r;
                    p_scat += pj.area * (-r_dn_y * dG_dr) * x[j];
                }
                cdouble ptot = p_inc + p_scat;
                dst_e[2 * e_i] = static_cast<float>(ptot.real());
                dst_e[2 * e_i + 1] = static_cast<float>(ptot.imag());
            }
        }
    }

    if (out_compression_ratio) *out_compression_ratio = static_cast<float>(last_ratio);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

namespace {

inline void eval_gk_entry(
    const BemPanel& pi, const BemPanel& pj,
    int i, int j, double k,
    cdouble& out_G, cdouble& out_Kp
) {
    const double* x = pi.cen;
    const double* nx = pi.nrm;
    if (i == j) {
        cdouble int_G(0.0, 0.0);
        for (int e = 0; e < 3; ++e) {
            const double* va = pj.v[e];
            const double* vb = pj.v[(e + 1) % 3];
            double sub_e1[3] = {va[0] - x[0], va[1] - x[1], va[2] - x[2]};
            double sub_e2[3] = {vb[0] - x[0], vb[1] - x[1], vb[2] - x[2]};
            double cx = sub_e1[1]*sub_e2[2] - sub_e1[2]*sub_e2[1];
            double cy = sub_e1[2]*sub_e2[0] - sub_e1[0]*sub_e2[2];
            double cz = sub_e1[0]*sub_e2[1] - sub_e1[1]*sub_e2[0];
            double sub_area = 0.5 * std::sqrt(cx*cx + cy*cy + cz*cz);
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
                    cdouble g_jac = (std::exp(cdouble(0.0, k * r)) / (4.0 * PI_D * std::max(r, 1e-12))) * (2.0 * sub_area * u);
                    int_G += wu * wv * g_jac;
                }
            }
        }
        out_G = int_G;
        out_Kp = cdouble(0.0, 0.0);
        return;
    }

    double dx_c = x[0] - pj.cen[0], dy_c = x[1] - pj.cen[1], dz_c = x[2] - pj.cen[2];
    double dist2 = dx_c * dx_c + dy_c * dy_c + dz_c * dz_c;
    if (dist2 < 16.0 * pj.area) {
        cdouble int_G(0.0, 0.0), int_Kp(0.0, 0.0);
        for (int q = 0; q < 7; ++q) {
            double y[3];
            for (int d = 0; d < 3; ++d) {
                y[d] = dun_b[q][0] * pj.v[0][d] + dun_b[q][1] * pj.v[1][d] + dun_b[q][2] * pj.v[2][d];
            }
            double rx = x[0] - y[0], ry = x[1] - y[1], rz = x[2] - y[2];
            double r = std::max(std::sqrt(rx*rx + ry*ry + rz*rz), 1e-12);
            cdouble g = std::exp(cdouble(0.0, k * r)) / (4.0 * PI_D * r);
            cdouble dG_dr_r = cdouble(-1.0 / r, k) * g / r;
            double r_dot_nx = rx * nx[0] + ry * nx[1] + rz * nx[2];
            int_G += (dun_w[q] * pj.area) * g;
            int_Kp += (dun_w[q] * pj.area) * r_dot_nx * dG_dr_r;
        }
        out_G = int_G;
        out_Kp = int_Kp;
    } else {
        double r = std::max(std::sqrt(dist2), 1e-12);
        cdouble g = std::exp(cdouble(0.0, k * r)) / (4.0 * PI_D * r);
        cdouble dG_dr = cdouble(-1.0 / r, k) * g;
        double r_dn_x = (dx_c * nx[0] + dy_c * nx[1] + dz_c * nx[2]) / r;
        out_G = pj.area * g;
        out_Kp = pj.area * dG_dr * r_dn_x;
    }
}

} // namespace

extern "C" double wr_bem_hrtf_3d(
    const float* verts, int32_t n_verts,
    const int32_t* tris, int32_t n_tris,
    const float* freqs, int32_t n_freqs,
    float c, float rho,
    int32_t n_rhs,
    const int32_t* src_tri_offsets,
    const int32_t* src_tri_idx,
    const float* src_q_ri,
    int32_t velocity_mode,
    const float* eval_pts, int32_t n_eval,
    float ref_x, float ref_y, float ref_z,
    int32_t normalize_hrtf,
    float tol, int32_t max_iter, int32_t use_gpu, int32_t threads,
    float* out_p_surf_ri,
    float* out_p_eval_ri,
    float* out_compression_ratio
) {
    if (n_verts <= 0 || n_tris <= 0 || n_freqs <= 0 || n_rhs <= 0) return -1.0;
    if (use_gpu) {
        if (out_compression_ratio) *out_compression_ratio = 1.0f;
        return wr_cuda_bem_hrtf_3d(
            verts, n_verts, tris, n_tris, freqs, n_freqs, c, rho,
            n_rhs, src_tri_offsets, src_tri_idx, src_q_ri, velocity_mode,
            eval_pts, n_eval, ref_x, ref_y, ref_z, normalize_hrtf,
            tol, max_iter, out_p_surf_ri, out_p_eval_ri
        );
    }
    if (threads < 1) threads = 1;

    std::vector<BemPanel> panels(n_tris);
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
        double nx = e1[1]*e2[2] - e1[2]*e2[1], ny = e1[2]*e2[0] - e1[0]*e2[2], nz = e1[0]*e2[1] - e1[1]*e2[0];
        double len = std::sqrt(nx*nx + ny*ny + nz*nz);
        panels[t].area = 0.5 * len;
        panels[t].nrm[0] = nx / std::max(len, 1e-18);
        panels[t].nrm[1] = ny / std::max(len, 1e-18);
        panels[t].nrm[2] = nz / std::max(len, 1e-18);
    }

    std::vector<int> perm(n_tris);
    std::iota(perm.begin(), perm.end(), 0);
    std::vector<ClusterNode> tree;
    tree.reserve(n_tris);
    build_cluster_tree(panels, perm, tree, 0, n_tris, 64);

    std::vector<int> inv_perm(n_tris);
    for (int i = 0; i < n_tris; ++i) inv_perm[perm[i]] = i;

    std::vector<NearBlock> near_blocks;
    std::vector<LowRankBlock> lr_blocks;
    build_block_tree(tree, 0, 0, 0.8, near_blocks, lr_blocks);

    std::vector<std::vector<cdouble>> x_prev(n_rhs, std::vector<cdouble>(n_tris, 0.0));
    auto t0 = std::chrono::steady_clock::now();
    double last_ratio = 1.0;

    for (int f_i = 0; f_i < n_freqs; ++f_i) {
        double k = 2.0 * PI_D * static_cast<double>(freqs[f_i]) / static_cast<double>(c);
        cdouble eta_bm(0.0, 1.0 / std::max(k, 1e-6));
        cdouble vel_scale = velocity_mode ? cdouble(0.0, k * static_cast<double>(rho) * static_cast<double>(c)) : cdouble(1.0, 0.0);

        std::vector<DiagBlockLU> diag_lus;
        for (size_t bi = 0; bi < near_blocks.size(); ++bi) {
            if (near_blocks[bi].r0 == near_blocks[bi].c0 && near_blocks[bi].r1 == near_blocks[bi].c1) {
                diag_lus.push_back({near_blocks[bi].r0, near_blocks[bi].r1 - near_blocks[bi].r0, {}, {}});
            }
        }

        #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int bi = 0; bi < static_cast<int>(near_blocks.size()); ++bi) {
            NearBlock& nb = near_blocks[bi];
            int m = nb.r1 - nb.r0, n = nb.c1 - nb.c0;
            nb.data.resize(static_cast<size_t>(m) * n);
            for (int ii = 0; ii < m; ++ii) {
                for (int jj = 0; jj < n; ++jj) {
                    nb.data[static_cast<size_t>(ii) * n + jj] = eval_bm_entry(panels[nb.r0 + ii], panels[nb.c0 + jj], nb.r0 + ii, nb.c0 + jj, k, eta_bm);
                }
            }
        }

        for (size_t bi = 0, di = 0; bi < near_blocks.size(); ++bi) {
            if (near_blocks[bi].r0 == near_blocks[bi].c0 && near_blocks[bi].r1 == near_blocks[bi].c1) {
                diag_lus[di].lu = near_blocks[bi].data;
                di++;
            }
        }
        #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int di = 0; di < static_cast<int>(diag_lus.size()); ++di) {
            factor_diag_lu(diag_lus[di]);
        }

        #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int bi = 0; bi < static_cast<int>(lr_blocks.size()); ++bi) {
            aca_compress(lr_blocks[bi], panels, k, eta_bm, 1e-4, 48);
        }

        size_t stored = 0;
        for (const auto& nb : near_blocks) stored += nb.data.size();
        for (const auto& lb : lr_blocks) stored += lb.U.size() + lb.V.size();
        last_ratio = static_cast<double>(stored) / (static_cast<double>(n_tris) * n_tris);

        auto apply_prec = [&](const std::vector<cdouble>& in, std::vector<cdouble>& out) {
            out.resize(n_tris);
            #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
            for (int di = 0; di < static_cast<int>(diag_lus.size()); ++di) {
                apply_diag_lu(diag_lus[di], in.data() + diag_lus[di].r0, out.data() + diag_lus[di].r0);
            }
        };

        auto h_matvec = [&](const std::vector<cdouble>& x, std::vector<cdouble>& y) {
            y.assign(n_tris, cdouble(0.0, 0.0));
            #pragma omp parallel num_threads(threads)
            {
                std::vector<cdouble> y_loc(n_tris, cdouble(0.0, 0.0));
                std::vector<cdouble> tmp;
                #pragma omp for schedule(dynamic, 1) nowait
                for (int bi = 0; bi < static_cast<int>(near_blocks.size()); ++bi) {
                    const NearBlock& nb = near_blocks[bi];
                    int m = nb.r1 - nb.r0, n = nb.c1 - nb.c0;
                    for (int ii = 0; ii < m; ++ii) {
                        cdouble s(0.0, 0.0);
                        const cdouble* row = nb.data.data() + static_cast<size_t>(ii) * n;
                        for (int jj = 0; jj < n; ++jj) s += row[jj] * x[nb.c0 + jj];
                        y_loc[nb.r0 + ii] += s;
                    }
                }
                #pragma omp for schedule(dynamic, 1) nowait
                for (int bi = 0; bi < static_cast<int>(lr_blocks.size()); ++bi) {
                    const LowRankBlock& lb = lr_blocks[bi];
                    int m = lb.r1 - lb.r0, n = lb.c1 - lb.c0, rk = lb.rank;
                    if (rk == 0) continue;
                    tmp.assign(rk, cdouble(0.0, 0.0));
                    for (int l = 0; l < rk; ++l) {
                        cdouble s(0.0, 0.0);
                        const cdouble* vr = lb.V.data() + static_cast<size_t>(l) * n;
                        for (int j = 0; j < n; ++j) s += vr[j] * x[lb.c0 + j];
                        tmp[l] = s;
                    }
                    for (int i = 0; i < m; ++i) {
                        cdouble s(0.0, 0.0);
                        const cdouble* ur = lb.U.data() + static_cast<size_t>(i) * rk;
                        for (int l = 0; l < rk; ++l) s += ur[l] * tmp[l];
                        y_loc[lb.r0 + i] += s;
                    }
                }
                #pragma omp critical
                {
                    for (int i = 0; i < n_tris; ++i) y[i] += y_loc[i];
                }
            }
        };

        for (int r_idx = 0; r_idx < n_rhs; ++r_idx) {
            int s_beg = src_tri_offsets[r_idx];
            int s_end = src_tri_offsets[r_idx + 1];
            std::vector<int> s_perm;
            std::vector<cdouble> s_q;
            cdouble Q_tot(0.0, 0.0);
            for (int si = s_beg; si < s_end; ++si) {
                int jp = inv_perm[src_tri_idx[si]];
                cdouble qv = cdouble(src_q_ri[2 * si], src_q_ri[2 * si + 1]) * vel_scale;
                s_perm.push_back(jp);
                s_q.push_back(qv);
                Q_tot += panels[jp].area * qv;
            }

            std::vector<cdouble> rhs(n_tris, 0.0);
            #pragma omp parallel for schedule(static) num_threads(threads)
            for (int i = 0; i < n_tris; ++i) {
                cdouble acc(0.0, 0.0);
                for (size_t s = 0; s < s_perm.size(); ++s) {
                    int jp = s_perm[s];
                    cdouble G_ij, Kp_ij;
                    eval_gk_entry(panels[i], panels[jp], i, jp, k, G_ij, Kp_ij);
                    cdouble jump = (i == jp) ? cdouble(0.5, 0.0) : cdouble(0.0, 0.0);
                    acc -= (G_ij + eta_bm * (jump + Kp_ij)) * s_q[s];
                }
                rhs[i] = acc;
            }

            std::vector<cdouble>& x = x_prev[r_idx];
            double b_norm = 0.0;
            for (int i = 0; i < n_tris; ++i) b_norm += std::norm(rhs[i]);
            b_norm = std::sqrt(b_norm);
            if (b_norm > 1e-30) {
                int m = std::min(50, n_tris);
                std::vector<cdouble> V(static_cast<size_t>(m + 1) * n_tris, 0.0);
                std::vector<cdouble> Z(static_cast<size_t>(m) * n_tris, 0.0);
                std::vector<cdouble> H(static_cast<size_t>(m + 1) * m, 0.0);
                std::vector<cdouble> cs(m, 0.0), sn(m, 0.0), g(m + 1, 0.0), r0(n_tris), ztmp(n_tris), w(n_tris);

                for (int outer = 0; outer < (max_iter + m - 1) / m; ++outer) {
                    h_matvec(x, w);
                    double beta = 0.0;
                    for (int i = 0; i < n_tris; ++i) {
                        r0[i] = rhs[i] - w[i];
                        beta += std::norm(r0[i]);
                    }
                    beta = std::sqrt(beta);
                    if (beta / b_norm < tol) break;
                    for (int i = 0; i < n_tris; ++i) V[i] = r0[i] / beta;
                    std::fill(g.begin(), g.end(), cdouble(0.0, 0.0));
                    g[0] = beta;

                    int j_end = 0;
                    for (int j = 0; j < m; ++j) {
                        std::vector<cdouble> vj(V.begin() + static_cast<size_t>(j) * n_tris, V.begin() + static_cast<size_t>(j + 1) * n_tris);
                        apply_prec(vj, ztmp);
                        std::copy(ztmp.begin(), ztmp.end(), Z.begin() + static_cast<size_t>(j) * n_tris);
                        h_matvec(ztmp, w);
                        for (int i = 0; i <= j; ++i) {
                            const cdouble* vi = V.data() + static_cast<size_t>(i) * n_tris;
                            cdouble hij(0.0, 0.0);
                            for (int q = 0; q < n_tris; ++q) hij += std::conj(vi[q]) * w[q];
                            H[i * m + j] = hij;
                            for (int q = 0; q < n_tris; ++q) w[q] -= hij * vi[q];
                        }
                        double h_next = 0.0;
                        for (int q = 0; q < n_tris; ++q) h_next += std::norm(w[q]);
                        h_next = std::sqrt(h_next);
                        H[(j + 1) * m + j] = h_next;
                        if (h_next > 1e-14) {
                            cdouble* vnp = V.data() + static_cast<size_t>(j + 1) * n_tris;
                            for (int q = 0; q < n_tris; ++q) vnp[q] = w[q] / h_next;
                        }
                        for (int i = 0; i < j; ++i) {
                            cdouble tmp_h = std::conj(cs[i]) * H[i * m + j] + std::conj(sn[i]) * H[(i + 1) * m + j];
                            H[(i + 1) * m + j] = -sn[i] * H[i * m + j] + cs[i] * H[(i + 1) * m + j];
                            H[i * m + j] = tmp_h;
                        }
                        cdouble hjj = H[j * m + j], hj1 = H[(j + 1) * m + j];
                        double denom = std::sqrt(std::norm(hjj) + std::norm(hj1));
                        if (denom > 1e-30) { cs[j] = hjj / denom; sn[j] = hj1 / denom; }
                        else { cs[j] = 1.0; sn[j] = 0.0; }
                        H[j * m + j] = std::conj(cs[j]) * hjj + std::conj(sn[j]) * hj1;
                        H[(j + 1) * m + j] = 0.0;
                        cdouble gj = g[j];
                        g[j] = std::conj(cs[j]) * gj;
                        g[j + 1] = -sn[j] * gj;
                        j_end = j + 1;
                        if (std::abs(g[j + 1]) / b_norm < tol) break;
                    }
                    std::vector<cdouble> y(j_end, 0.0);
                    for (int i = j_end - 1; i >= 0; --i) {
                        cdouble s = g[i];
                        for (int q = i + 1; q < j_end; ++q) s -= H[i * m + q] * y[q];
                        y[i] = s / H[i * m + i];
                    }
                    for (int j = 0; j < j_end; ++j) {
                        const cdouble* zj = Z.data() + static_cast<size_t>(j) * n_tris;
                        for (int i = 0; i < n_tris; ++i) x[i] += y[j] * zj[i];
                    }
                    if (std::abs(g[j_end]) / b_norm < tol) break;
                }
            }

            if (out_p_surf_ri) {
                float* dst_s = out_p_surf_ri + (static_cast<size_t>(f_i) * n_rhs + r_idx) * n_tris * 2;
                for (int i = 0; i < n_tris; ++i) {
                    int orig = perm[i];
                    dst_s[2 * orig] = static_cast<float>(x[i].real());
                    dst_s[2 * orig + 1] = static_cast<float>(x[i].imag());
                }
            }

            if (eval_pts && n_eval > 0 && out_p_eval_ri) {
                float* dst_e = out_p_eval_ri + (static_cast<size_t>(f_i) * n_rhs + r_idx) * n_eval * 2;
                #pragma omp parallel for schedule(static) num_threads(threads)
                for (int e_i = 0; e_i < n_eval; ++e_i) {
                    double ex = eval_pts[3 * e_i + 0], ey = eval_pts[3 * e_i + 1], ez = eval_pts[3 * e_i + 2];
                    cdouble p_rad(0.0, 0.0);
                    for (int j = 0; j < n_tris; ++j) {
                        const BemPanel& pj = panels[j];
                        double rx = ex - pj.cen[0], ry = ey - pj.cen[1], rz = ez - pj.cen[2];
                        double r = std::max(std::sqrt(rx*rx + ry*ry + rz*rz), 1e-9);
                        cdouble g = std::exp(cdouble(0.0, k * r)) / (4.0 * PI_D * r);
                        cdouble dG_dr = cdouble(-1.0 / r, k) * g;
                        double r_dn_y = (rx*pj.nrm[0] + ry*pj.nrm[1] + rz*pj.nrm[2]) / r;
                        p_rad += pj.area * (-r_dn_y * dG_dr) * x[j];
                    }
                    for (size_t s = 0; s < s_perm.size(); ++s) {
                        const BemPanel& pj = panels[s_perm[s]];
                        double rx = ex - pj.cen[0], ry = ey - pj.cen[1], rz = ez - pj.cen[2];
                        double r = std::max(std::sqrt(rx*rx + ry*ry + rz*rz), 1e-9);
                        cdouble g = std::exp(cdouble(0.0, k * r)) / (4.0 * PI_D * r);
                        p_rad -= pj.area * g * s_q[s];
                    }
                    if (normalize_hrtf) {
                        double rx = ex - ref_x, ry = ey - ref_y, rz = ez - ref_z;
                        double rr = std::max(std::sqrt(rx*rx + ry*ry + rz*rz), 1e-9);
                        cdouble p_ref = -Q_tot * (std::exp(cdouble(0.0, k * rr)) / (4.0 * PI_D * rr));
                        if (std::abs(p_ref) > 1e-30) p_rad /= p_ref;
                    }
                    dst_e[2 * e_i] = static_cast<float>(p_rad.real());
                    dst_e[2 * e_i + 1] = static_cast<float>(p_rad.imag());
                }
            }
        }
    }

    if (out_compression_ratio) *out_compression_ratio = static_cast<float>(last_ratio);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}
