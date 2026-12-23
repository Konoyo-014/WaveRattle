#include "wave_ultra_api.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint32_t WR_MAGIC = 0x55525756u; // "WRVU"

struct BinReader {
    const uint8_t* ptr;
    size_t len;
    size_t pos = 0;

    bool read_bytes(void* dst, size_t n) {
        if (pos + n > len) return false;
        std::memcpy(dst, ptr + pos, n);
        pos += n;
        return true;
    }

    template <typename T>
    bool read_val(T& v) {
        return read_bytes(&v, sizeof(T));
    }

    template <typename T>
    const T* view(size_t count) {
        size_t n = count * sizeof(T);
        if (pos + n > len) return nullptr;
        const T* out = reinterpret_cast<const T*>(ptr + pos);
        pos += n;
        return out;
    }
};

bool read_exact(uint8_t* dst, size_t n) {
    size_t got = 0;
    while (got < n) {
        size_t r = std::fread(dst + got, 1, n - got, stdin);
        if (r == 0) return false;
        got += r;
    }
    return true;
}

void write_response(
    uint32_t status,
    double compute_s,
    const std::vector<float>& out_f,
    const std::vector<int32_t>& aux_i
) {
    uint32_t nf = static_cast<uint32_t>(out_f.size());
    uint32_t ni = static_cast<uint32_t>(aux_i.size());
    std::fwrite(&status, sizeof(uint32_t), 1, stdout);
    std::fwrite(&compute_s, sizeof(double), 1, stdout);
    std::fwrite(&nf, sizeof(uint32_t), 1, stdout);
    if (nf > 0) std::fwrite(out_f.data(), sizeof(float), nf, stdout);
    std::fwrite(&ni, sizeof(uint32_t), 1, stdout);
    if (ni > 0) std::fwrite(aux_i.data(), sizeof(int32_t), ni, stdout);
    std::fflush(stdout);
}

} // namespace

extern "C" int32_t wr_serve_binary_ipc(void) {
    std::vector<uint8_t> payload;
    while (true) {
        uint32_t hdr[3];
        if (!read_exact(reinterpret_cast<uint8_t*>(hdr), sizeof(hdr))) {
            break; // EOF on stdin
        }
        if (hdr[0] != WR_MAGIC) {
            write_response(1, 0.0, {}, {});
            break;
        }
        uint32_t opcode = hdr[1];
        uint32_t plen = hdr[2];
        payload.resize(plen);
        if (plen > 0 && !read_exact(payload.data(), plen)) {
            break;
        }

        BinReader rd{payload.data(), payload.size(), 0};
        std::vector<float> out_f;
        std::vector<int32_t> aux_i;
        double compute_s = 0.0;
        uint32_t status = 0;

        if (opcode == 1) { // FDTD
            int32_t nx = 0, ny = 0, nz = 0, steps = 0, sx = 0, sy = 0, sz = 0, rx = 0, ry = 0, rz = 0;
            int32_t scheme = 0, boundary_mode = 0, pml_layers = 0, n_poles = 0, use_gpu = 0, threads = 1, has_solid = 0;
            float dx = 0.0f, dt = 0.0f, c = 0.0f, robin_alpha = 0.0f;
            bool ok = rd.read_val(nx) && rd.read_val(ny) && rd.read_val(nz) && rd.read_val(steps) &&
                      rd.read_val(dx) && rd.read_val(dt) && rd.read_val(c) &&
                      rd.read_val(sx) && rd.read_val(sy) && rd.read_val(sz) &&
                      rd.read_val(rx) && rd.read_val(ry) && rd.read_val(rz) &&
                      rd.read_val(scheme) && rd.read_val(boundary_mode) && rd.read_val(robin_alpha) &&
                      rd.read_val(pml_layers) && rd.read_val(n_poles) &&
                      rd.read_val(use_gpu) && rd.read_val(threads) && rd.read_val(has_solid);
            const float* ade_a = ok && n_poles > 0 ? rd.view<float>(n_poles) : nullptr;
            const float* ade_b = ok && n_poles > 0 ? rd.view<float>(n_poles) : nullptr;
            size_t ncells = static_cast<size_t>(nx) * ny * nz;
            const uint8_t* solid = ok && has_solid ? rd.view<uint8_t>(ncells) : nullptr;
            if (!ok || (n_poles > 0 && (!ade_a || !ade_b)) || (has_solid && !solid)) {
                status = 2;
            } else {
                out_f.resize(steps);
                if (use_gpu && wr_cuda_available()) {
                    float lambda2 = (c * dt / dx) * (c * dt / dx);
                    compute_s = wr_cuda_fdtd(nx, ny, nz, steps, lambda2, sx, sy, sz, rx, ry, rz, scheme, out_f.data());
                } else {
                    compute_s = wr_fdtd_avx512(
                        nx, ny, nz, steps, dx, dt, c, sx, sy, sz, rx, ry, rz,
                        scheme, boundary_mode, robin_alpha, pml_layers, n_poles, ade_a, ade_b, solid, threads, out_f.data()
                    );
                }
            }
        } else if (opcode == 2) { // SGEMM
            int32_t M, N, K, use_gpu, threads;
            float alpha, beta;
            bool ok = rd.read_val(M) && rd.read_val(N) && rd.read_val(K) &&
                      rd.read_val(alpha) && rd.read_val(beta) && rd.read_val(use_gpu) && rd.read_val(threads);
            const float* A = ok ? rd.view<float>(static_cast<size_t>(M) * K) : nullptr;
            const float* B = ok ? rd.view<float>(static_cast<size_t>(K) * N) : nullptr;
            if (!ok || !A || !B) {
                status = 2;
            } else {
                out_f.assign(static_cast<size_t>(M) * N, 0.0f);
                if (use_gpu && wr_cuda_available()) {
                    compute_s = wr_cuda_sgemm(M, N, K, A, B, out_f.data());
                } else {
                    auto t0 = std::chrono::steady_clock::now();
                    wr_sgemm_avx512(M, N, K, alpha, A, K, B, N, beta, out_f.data(), N, threads);
                    auto t1 = std::chrono::steady_clock::now();
                    compute_s = std::chrono::duration<double>(t1 - t0).count();
                }
            }
        } else if (opcode == 3) { // POD-DeepONet
            int32_t batch, in_dim, n_layers, rank, n_pts, use_gpu, threads;
            bool ok = rd.read_val(batch) && rd.read_val(in_dim) && rd.read_val(n_layers) &&
                      rd.read_val(rank) && rd.read_val(n_pts) && rd.read_val(use_gpu) && rd.read_val(threads);
            const int32_t* ldims = ok ? rd.view<int32_t>(static_cast<size_t>(n_layers) * 2) : nullptr;
            size_t w_cnt = 0, b_cnt = 0;
            if (ldims) {
                for (int l = 0; l < n_layers; ++l) {
                    w_cnt += static_cast<size_t>(ldims[2 * l]) * ldims[2 * l + 1];
                    b_cnt += static_cast<size_t>(ldims[2 * l]);
                }
            }
            const float* params = ok ? rd.view<float>(static_cast<size_t>(batch) * in_dim) : nullptr;
            const float* w_flat = ok ? rd.view<float>(w_cnt) : nullptr;
            const float* b_flat = ok ? rd.view<float>(b_cnt) : nullptr;
            const float* pod_re = ok ? rd.view<float>(static_cast<size_t>(rank) * n_pts) : nullptr;
            const float* pod_im = ok ? rd.view<float>(static_cast<size_t>(rank) * n_pts) : nullptr;
            const float* mean_re = ok ? rd.view<float>(n_pts) : nullptr;
            const float* mean_im = ok ? rd.view<float>(n_pts) : nullptr;
            if (!ok || !ldims || !params || !w_flat || !b_flat || !pod_re || !pod_im || !mean_re || !mean_im) {
                status = 2;
            } else {
                out_f.resize(static_cast<size_t>(batch) * n_pts * 2);
                if (use_gpu && wr_cuda_available()) {
                    compute_s = wr_cuda_pod_deeponet(params, batch, in_dim, n_layers, ldims, w_flat, b_flat, rank, n_pts, pod_re, pod_im, mean_re, mean_im, out_f.data());
                } else {
                    compute_s = wr_pod_deeponet_avx512(params, batch, in_dim, n_layers, ldims, w_flat, b_flat, rank, n_pts, pod_re, pod_im, mean_re, mean_im, threads, out_f.data());
                }
            }
        } else if (opcode == 4) { // HergNet
            int32_t batch, n_pts, in_dim, n_layers, n_waves, use_gpu, threads;
            bool ok = rd.read_val(batch) && rd.read_val(n_pts) && rd.read_val(in_dim) &&
                      rd.read_val(n_layers) && rd.read_val(n_waves) && rd.read_val(use_gpu) && rd.read_val(threads);
            const int32_t* ldims = ok ? rd.view<int32_t>(static_cast<size_t>(n_layers) * 2) : nullptr;
            size_t w_cnt = 0, b_cnt = 0;
            if (ldims) {
                for (int l = 0; l < n_layers; ++l) {
                    w_cnt += static_cast<size_t>(ldims[2 * l]) * ldims[2 * l + 1];
                    b_cnt += static_cast<size_t>(ldims[2 * l]);
                }
            }
            const float* params = ok ? rd.view<float>(static_cast<size_t>(batch) * in_dim) : nullptr;
            const float* ks = ok ? rd.view<float>(batch) : nullptr;
            const float* srcs = ok ? rd.view<float>(static_cast<size_t>(batch) * 3) : nullptr;
            const float* pts = ok ? rd.view<float>(static_cast<size_t>(n_pts) * 3) : nullptr;
            const float* w_flat = ok ? rd.view<float>(w_cnt) : nullptr;
            const float* b_flat = ok ? rd.view<float>(b_cnt) : nullptr;
            const float* dirs = ok ? rd.view<float>(static_cast<size_t>(n_waves) * 3) : nullptr;
            if (!ok || !ldims || !params || !ks || !srcs || !pts || !w_flat || !b_flat || !dirs) {
                status = 2;
            } else {
                out_f.resize(static_cast<size_t>(batch) * n_pts * 2);
                if (use_gpu && wr_cuda_available()) {
                    compute_s = wr_cuda_hergnet(params, ks, srcs, pts, batch, n_pts, in_dim, n_layers, ldims, w_flat, b_flat, n_waves, dirs, out_f.data());
                } else {
                    compute_s = wr_hergnet_avx512(params, ks, srcs, pts, batch, n_pts, in_dim, n_layers, ldims, w_flat, b_flat, n_waves, dirs, threads, out_f.data());
                }
            }
        } else if (opcode == 5) { // VOXELIZE
            int32_t n_verts, n_tris, nx, ny, nz, threads;
            float ox, oy, oz, dx;
            bool ok = rd.read_val(n_verts) && rd.read_val(n_tris) &&
                      rd.read_val(ox) && rd.read_val(oy) && rd.read_val(oz) && rd.read_val(dx) &&
                      rd.read_val(nx) && rd.read_val(ny) && rd.read_val(nz) && rd.read_val(threads);
            const float* verts = ok ? rd.view<float>(static_cast<size_t>(n_verts) * 3) : nullptr;
            const int32_t* tris = ok ? rd.view<int32_t>(static_cast<size_t>(n_tris) * 3) : nullptr;
            if (!ok || !verts || !tris) {
                status = 2;
            } else {
                size_t ncells = static_cast<size_t>(nx) * ny * nz;
                std::vector<uint8_t> solid(ncells, 0);
                int32_t rc = wr_voxelize_tris(verts, n_verts, tris, n_tris, ox, oy, oz, dx, nx, ny, nz, solid.data(), threads);
                aux_i.resize(ncells);
                for (size_t i = 0; i < ncells; ++i) aux_i[i] = static_cast<int32_t>(solid[i]);
                status = (rc == 0) ? 0 : 3;
            }
        } else if (opcode == 6) { // TET_MESH
            int32_t n_verts, n_tris, max_nodes, max_tets, max_bfaces, threads;
            float h_target;
            bool ok = rd.read_val(n_verts) && rd.read_val(n_tris) && rd.read_val(h_target) &&
                      rd.read_val(max_nodes) && rd.read_val(max_tets) && rd.read_val(max_bfaces) && rd.read_val(threads);
            const float* verts = ok ? rd.view<float>(static_cast<size_t>(n_verts) * 3) : nullptr;
            const int32_t* tris = ok ? rd.view<int32_t>(static_cast<size_t>(n_tris) * 3) : nullptr;
            if (!ok || !verts || !tris) {
                status = 2;
            } else {
                std::vector<float> nodes_buf(static_cast<size_t>(max_nodes) * 3);
                std::vector<int32_t> tets_buf(static_cast<size_t>(max_tets) * 4);
                std::vector<int32_t> bf_buf(static_cast<size_t>(max_bfaces) * 4);
                int32_t nn = 0, nt = 0, nb = 0;
                int32_t rc = wr_generate_tet_mesh_from_tris(
                    verts, n_verts, tris, n_tris, h_target,
                    nodes_buf.data(), max_nodes, &nn,
                    tets_buf.data(), max_tets, &nt,
                    bf_buf.data(), max_bfaces, &nb, threads
                );
                if (rc != 0) {
                    status = 3;
                } else {
                    out_f.assign(nodes_buf.begin(), nodes_buf.begin() + static_cast<size_t>(nn) * 3);
                    aux_i.reserve(3 + static_cast<size_t>(nt) * 4 + static_cast<size_t>(nb) * 4);
                    aux_i.push_back(nn);
                    aux_i.push_back(nt);
                    aux_i.push_back(nb);
                    aux_i.insert(aux_i.end(), tets_buf.begin(), tets_buf.begin() + static_cast<size_t>(nt) * 4);
                    aux_i.insert(aux_i.end(), bf_buf.begin(), bf_buf.begin() + static_cast<size_t>(nb) * 4);
                }
            }
        } else if (opcode == 7) { // FEM_3D
            int32_t n_nodes, n_tets, n_bfaces, order, n_freqs, n_patches, has_pml, max_iter, threads;
            float c, rho, x0, x1, y0, y1, z0, z1, pml_sig, sx, sy, sz, tol;
            bool ok = rd.read_val(n_nodes) && rd.read_val(n_tets) && rd.read_val(n_bfaces) &&
                      rd.read_val(order) && rd.read_val(n_freqs) && rd.read_val(c) && rd.read_val(rho) &&
                      rd.read_val(n_patches) && rd.read_val(has_pml) &&
                      rd.read_val(x0) && rd.read_val(x1) && rd.read_val(y0) && rd.read_val(y1) &&
                      rd.read_val(z0) && rd.read_val(z1) && rd.read_val(pml_sig) &&
                      rd.read_val(sx) && rd.read_val(sy) && rd.read_val(sz) &&
                      rd.read_val(tol) && rd.read_val(max_iter) && rd.read_val(threads);
            const float* nodes = ok ? rd.view<float>(static_cast<size_t>(n_nodes) * 3) : nullptr;
            const int32_t* tets = ok ? rd.view<int32_t>(static_cast<size_t>(n_tets) * 4) : nullptr;
            const int32_t* bf = ok ? rd.view<int32_t>(static_cast<size_t>(n_bfaces) * 4) : nullptr;
            const float* freqs = ok ? rd.view<float>(n_freqs) : nullptr;
            const float* pz_re = ok ? rd.view<float>(n_patches) : nullptr;
            const float* pz_im = ok ? rd.view<float>(n_patches) : nullptr;
            const int32_t* pml = ok && has_pml ? rd.view<int32_t>(n_tets) : nullptr;
            if (!ok || !nodes || !tets || !bf || !freqs || !pz_re || !pz_im || (has_pml && !pml)) {
                status = 2;
            } else {
                out_f.resize(static_cast<size_t>(n_freqs) * n_nodes * 2);
                int32_t tot_it = 0;
                compute_s = wr_fem_solve_3d(
                    nodes, n_nodes, tets, n_tets, bf, n_bfaces, order, freqs, n_freqs, c, rho,
                    pz_re, pz_im, n_patches, pml, x0, x1, y0, y1, z0, z1, pml_sig, sx, sy, sz,
                    tol, max_iter, threads, out_f.data(), &tot_it
                );
                aux_i.push_back(tot_it);
            }
        } else if (opcode == 8) { // FEM_EIGEN
            int32_t n_nodes, n_tets, order, n_modes, threads;
            float c;
            bool ok = rd.read_val(n_nodes) && rd.read_val(n_tets) && rd.read_val(c) &&
                      rd.read_val(order) && rd.read_val(n_modes) && rd.read_val(threads);
            const float* nodes = ok ? rd.view<float>(static_cast<size_t>(n_nodes) * 3) : nullptr;
            const int32_t* tets = ok ? rd.view<int32_t>(static_cast<size_t>(n_tets) * 4) : nullptr;
            if (!ok || !nodes || !tets) {
                status = 2;
            } else {
                out_f.resize(static_cast<size_t>(n_modes) + static_cast<size_t>(n_modes) * n_nodes);
                compute_s = wr_fem_eigenmodes_3d(
                    nodes, n_nodes, tets, n_tets, c, order, n_modes, threads,
                    out_f.data(), out_f.data() + n_modes
                );
            }
        } else if (opcode == 9) { // BEM_3D
            int32_t n_verts, n_tris, n_freqs, is_scat, n_eval, max_iter, use_gpu, threads;
            float c, rho, sx, sy, sz, tol;
            bool ok = rd.read_val(n_verts) && rd.read_val(n_tris) && rd.read_val(n_freqs) &&
                      rd.read_val(c) && rd.read_val(rho) && rd.read_val(is_scat) &&
                      rd.read_val(sx) && rd.read_val(sy) && rd.read_val(sz) &&
                      rd.read_val(n_eval) && rd.read_val(tol) && rd.read_val(max_iter) &&
                      rd.read_val(use_gpu) && rd.read_val(threads);
            const float* verts = ok ? rd.view<float>(static_cast<size_t>(n_verts) * 3) : nullptr;
            const int32_t* tris = ok ? rd.view<int32_t>(static_cast<size_t>(n_tris) * 3) : nullptr;
            const float* freqs = ok ? rd.view<float>(n_freqs) : nullptr;
            const float* eval_pts = ok && n_eval > 0 ? rd.view<float>(static_cast<size_t>(n_eval) * 3) : nullptr;
            if (!ok || !verts || !tris || !freqs || (n_eval > 0 && !eval_pts)) {
                status = 2;
            } else {
                size_t surf_n = static_cast<size_t>(n_freqs) * n_tris * 2;
                size_t eval_n = static_cast<size_t>(n_freqs) * n_eval * 2;
                out_f.resize(surf_n + eval_n);
                compute_s = wr_bem_burton_miller_3d(
                    verts, n_verts, tris, n_tris, freqs, n_freqs, c, rho, is_scat, sx, sy, sz,
                    eval_pts, n_eval, tol, max_iter, use_gpu, threads,
                    out_f.data(), n_eval > 0 ? out_f.data() + surf_n : nullptr
                );
            }
        } else if (opcode == 10) { // DGTD_3D
            int32_t n_nodes, n_tets, steps, threads;
            float c, rho, wall_refl, sx, sy, sz, rx, ry, rz, dt;
            bool ok = rd.read_val(n_nodes) && rd.read_val(n_tets) && rd.read_val(c) && rd.read_val(rho) &&
                      rd.read_val(wall_refl) && rd.read_val(sx) && rd.read_val(sy) && rd.read_val(sz) &&
                      rd.read_val(rx) && rd.read_val(ry) && rd.read_val(rz) &&
                      rd.read_val(dt) && rd.read_val(steps) && rd.read_val(threads);
            const float* nodes = ok ? rd.view<float>(static_cast<size_t>(n_nodes) * 3) : nullptr;
            const int32_t* tets = ok ? rd.view<int32_t>(static_cast<size_t>(n_tets) * 4) : nullptr;
            if (!ok || !nodes || !tets) {
                status = 2;
            } else {
                out_f.resize(steps);
                compute_s = wr_dgtd_3d(nodes, n_nodes, tets, n_tets, c, rho, wall_refl, sx, sy, sz, rx, ry, rz, dt, steps, threads, out_f.data());
            }
        } else if (opcode == 11) { // VIBRO_FSI
            int32_t n_nodes, n_tets, n_freqs, src_node, threads;
            float rho_f, c_f, E_y, nu_p, rho_s, eta_l, fx, fy, fz;
            bool ok = rd.read_val(n_nodes) && rd.read_val(n_tets) && rd.read_val(n_freqs) &&
                      rd.read_val(rho_f) && rd.read_val(c_f) && rd.read_val(E_y) && rd.read_val(nu_p) &&
                      rd.read_val(rho_s) && rd.read_val(eta_l) && rd.read_val(fx) && rd.read_val(fy) &&
                      rd.read_val(fz) && rd.read_val(src_node) && rd.read_val(threads);
            const float* nodes = ok ? rd.view<float>(static_cast<size_t>(n_nodes) * 3) : nullptr;
            const int32_t* tets = ok ? rd.view<int32_t>(static_cast<size_t>(n_tets) * 4) : nullptr;
            const int32_t* edom = ok ? rd.view<int32_t>(n_tets) : nullptr;
            const float* freqs = ok ? rd.view<float>(n_freqs) : nullptr;
            if (!ok || !nodes || !tets || !edom || !freqs) {
                status = 2;
            } else {
                size_t pf_n = static_cast<size_t>(n_freqs) * n_nodes * 2;
                size_t us_n = static_cast<size_t>(n_freqs) * n_nodes * 6;
                out_f.resize(pf_n + us_n);
                compute_s = wr_vibro_fsi_3d(
                    nodes, n_nodes, tets, n_tets, edom, freqs, n_freqs,
                    rho_f, c_f, E_y, nu_p, rho_s, eta_l, fx, fy, fz, src_node, threads,
                    out_f.data(), out_f.data() + pf_n
                );
            }
        } else if (opcode == 12) { // THERMOVISCOUS
            int32_t geom_kind, n_freqs;
            float geom_param, length_m, rho0, c0, mu, kappa_th, cp, gamma_gas;
            bool ok = rd.read_val(geom_kind) && rd.read_val(geom_param) && rd.read_val(length_m) &&
                      rd.read_val(n_freqs) && rd.read_val(rho0) && rd.read_val(c0) &&
                      rd.read_val(mu) && rd.read_val(kappa_th) && rd.read_val(cp) && rd.read_val(gamma_gas);
            const float* freqs = ok ? rd.view<float>(n_freqs) : nullptr;
            if (!ok || !freqs) {
                status = 2;
            } else {
                out_f.resize(static_cast<size_t>(n_freqs) * 4);
                compute_s = wr_thermoviscous_3d(
                    geom_kind, geom_param, length_m, freqs, n_freqs, rho0, c0, mu, kappa_th, cp, gamma_gas,
                    out_f.data(), out_f.data() + n_freqs, out_f.data() + 2 * n_freqs, out_f.data() + 3 * n_freqs
                );
            }
        } else if (opcode == 13) { // AERO_CONVECTED
            int32_t nx, ny, nz, steps, sx, sy, sz, rx, ry, rz, pml_layers, threads;
            float dx, dt, c0, u0x, u0y, u0z;
            bool ok = rd.read_val(nx) && rd.read_val(ny) && rd.read_val(nz) && rd.read_val(steps) &&
                      rd.read_val(dx) && rd.read_val(dt) && rd.read_val(c0) &&
                      rd.read_val(u0x) && rd.read_val(u0y) && rd.read_val(u0z) &&
                      rd.read_val(sx) && rd.read_val(sy) && rd.read_val(sz) &&
                      rd.read_val(rx) && rd.read_val(ry) && rd.read_val(rz) &&
                      rd.read_val(pml_layers) && rd.read_val(threads);
            if (!ok) {
                status = 2;
            } else {
                out_f.resize(steps);
                compute_s = wr_aero_convected_3d(
                    nx, ny, nz, steps, dx, dt, c0, u0x, u0y, u0z, sx, sy, sz, rx, ry, rz, pml_layers, threads, out_f.data()
                );
            }
        } else if (opcode == 14) { // WESTERVELT
            int32_t nx, ny, nz, steps, sx, sy, sz, rx, ry, rz, pml_layers, threads;
            float dx, dt, c0, rho0, beta_nl, delta_diff, freq_hz, amp_pa;
            bool ok = rd.read_val(nx) && rd.read_val(ny) && rd.read_val(nz) && rd.read_val(steps) &&
                      rd.read_val(dx) && rd.read_val(dt) && rd.read_val(c0) && rd.read_val(rho0) &&
                      rd.read_val(beta_nl) && rd.read_val(delta_diff) && rd.read_val(freq_hz) && rd.read_val(amp_pa) &&
                      rd.read_val(sx) && rd.read_val(sy) && rd.read_val(sz) &&
                      rd.read_val(rx) && rd.read_val(ry) && rd.read_val(rz) &&
                      rd.read_val(pml_layers) && rd.read_val(threads);
            if (!ok) {
                status = 2;
            } else {
                out_f.resize(steps);
                compute_s = wr_nonlinear_westervelt_3d(
                    nx, ny, nz, steps, dx, dt, c0, rho0, beta_nl, delta_diff, freq_hz, amp_pa,
                    sx, sy, sz, rx, ry, rz, pml_layers, threads, out_f.data()
                );
            }
        } else if (opcode == 15) { // BVH8_RT
            int32_t n_verts, n_tris, has_room, fs, n_rays, ism_order, ambi_order, en_diff, threads;
            float sx, sy, sz, rx, ry, rz, duration_s, scattering;
            bool ok = rd.read_val(n_verts) && rd.read_val(n_tris) && rd.read_val(has_room) &&
                      rd.read_val(sx) && rd.read_val(sy) && rd.read_val(sz) &&
                      rd.read_val(rx) && rd.read_val(ry) && rd.read_val(rz) &&
                      rd.read_val(fs) && rd.read_val(duration_s) && rd.read_val(scattering) &&
                      rd.read_val(n_rays) && rd.read_val(ism_order) && rd.read_val(ambi_order) &&
                      rd.read_val(en_diff) && rd.read_val(threads);
            const float* verts = ok ? rd.view<float>(static_cast<size_t>(n_verts) * 3) : nullptr;
            const int32_t* tris = ok ? rd.view<int32_t>(static_cast<size_t>(n_tris) * 3) : nullptr;
            const float* room_dim = ok && has_room ? rd.view<float>(3) : nullptr;
            const float* abs6 = ok ? rd.view<float>(6) : nullptr;
            int n_samples = static_cast<int>(fs * duration_s);
            if (!ok || !verts || !tris || (has_room && !room_dim) || !abs6 || n_samples <= 0) {
                status = 2;
            } else {
                int clamped_order = std::min(3, std::max(0, ambi_order));
                int n_ch = (clamped_order + 1) * (clamped_order + 1);
                out_f.resize(static_cast<size_t>(n_ch) * n_samples);
                compute_s = wr_bvh8_raytrace_and_diffraction(
                    verts, n_verts, tris, n_tris, room_dim,
                    sx, sy, sz, rx, ry, rz, fs, duration_s, abs6, scattering,
                    n_rays, ism_order, clamped_order, en_diff, threads, out_f.data()
                );
            }
        } else if (opcode == 16) { // BEM_HMATRIX
            int32_t n_verts, n_tris, n_freqs, is_scattering, n_eval, max_iter, threads;
            float c, rho, sx, sy, sz, tol;
            bool ok = rd.read_val(n_verts) && rd.read_val(n_tris) && rd.read_val(n_freqs) &&
                      rd.read_val(c) && rd.read_val(rho) && rd.read_val(is_scattering) &&
                      rd.read_val(sx) && rd.read_val(sy) && rd.read_val(sz) &&
                      rd.read_val(n_eval) && rd.read_val(tol) && rd.read_val(max_iter) && rd.read_val(threads);
            const float* verts = ok ? rd.view<float>(static_cast<size_t>(n_verts) * 3) : nullptr;
            const int32_t* tris = ok ? rd.view<int32_t>(static_cast<size_t>(n_tris) * 3) : nullptr;
            const float* freqs = ok ? rd.view<float>(n_freqs) : nullptr;
            const float* eval_pts = ok && n_eval > 0 ? rd.view<float>(static_cast<size_t>(n_eval) * 3) : nullptr;
            if (!ok || !verts || !tris || !freqs || (n_eval > 0 && !eval_pts)) {
                status = 2;
            } else {
                size_t surf_n = static_cast<size_t>(n_freqs) * n_tris * 2;
                size_t eval_n = static_cast<size_t>(n_freqs) * n_eval * 2;
                out_f.resize(surf_n + eval_n + 1);
                float comp_ratio = 1.0f;
                compute_s = wr_bem_hmatrix_3d(
                    verts, n_verts, tris, n_tris, freqs, n_freqs, c, rho,
                    is_scattering, sx, sy, sz, eval_pts, n_eval, tol, max_iter, threads,
                    out_f.data(), out_f.data() + surf_n, &comp_ratio
                );
                out_f.back() = comp_ratio;
            }
        } else if (opcode == 17) { // THERMOVISCOUS_FEM_3D
            int32_t n_nodes, n_tets, threads;
            float freq_hz, rho0, c0, mu, kappa_th, cp, gamma_gas;
            bool ok = rd.read_val(n_nodes) && rd.read_val(n_tets) &&
                      rd.read_val(freq_hz) && rd.read_val(rho0) && rd.read_val(c0) &&
                      rd.read_val(mu) && rd.read_val(kappa_th) && rd.read_val(cp) &&
                      rd.read_val(gamma_gas) && rd.read_val(threads);
            const float* nodes = ok ? rd.view<float>(static_cast<size_t>(n_nodes) * 3) : nullptr;
            const int32_t* tets = ok ? rd.view<int32_t>(static_cast<size_t>(n_tets) * 4) : nullptr;
            if (!ok || !nodes || !tets || n_nodes <= 0 || n_tets <= 0) {
                status = 2;
            } else {
                out_f.resize(static_cast<size_t>(n_nodes) * 2);
                compute_s = wr_thermoviscous_fem_3d(
                    nodes, n_nodes, tets, n_tets, freq_hz, rho0, c0, mu, kappa_th, cp, gamma_gas,
                    threads, out_f.data()
                );
            }
        } else if (opcode == 18) { // AERO_NONUNIFORM
            int32_t nx = 0, ny = 0, nz = 0, steps = 0, sx = 0, sy = 0, sz = 0, rx = 0, ry = 0, rz = 0, pml_layers = 0, threads = 1;
            float dx = 0.0f, dt = 0.0f, c0 = 0.0f;
            bool ok = rd.read_val(nx) && rd.read_val(ny) && rd.read_val(nz) && rd.read_val(steps) &&
                      rd.read_val(dx) && rd.read_val(dt) && rd.read_val(c0) &&
                      rd.read_val(sx) && rd.read_val(sy) && rd.read_val(sz) &&
                      rd.read_val(rx) && rd.read_val(ry) && rd.read_val(rz) &&
                      rd.read_val(pml_layers) && rd.read_val(threads);
            bool dims_ok = ok && nx > 2 && ny > 2 && nz > 2 && steps > 0;
            size_t n = dims_ok ? static_cast<size_t>(nx) * ny * nz : 0;
            const float* u0x = dims_ok ? rd.view<float>(n) : nullptr;
            const float* u0y = dims_ok ? rd.view<float>(n) : nullptr;
            const float* u0z = dims_ok ? rd.view<float>(n) : nullptr;
            if (!dims_ok || !u0x || !u0y || !u0z) {
                status = 2;
            } else {
                out_f.resize(steps);
                compute_s = wr_aero_convected_nonuniform_3d(
                    nx, ny, nz, steps, dx, dt, c0, u0x, u0y, u0z,
                    sx, sy, sz, rx, ry, rz, pml_layers, threads, out_f.data()
                );
            }
        } else if (opcode == 19) { // BEM_HRTF_3D
            int32_t n_verts = 0, n_tris = 0, n_freqs = 0, n_rhs = 0, velocity_mode = 1;
            int32_t n_eval = 0, normalize_hrtf = 1, max_iter = 200, use_gpu = 1, threads = 32, want_surf = 0;
            float c = 343.0f, rho = 1.21f, ref_x = 0.0f, ref_y = 0.0f, ref_z = 0.0f, tol = 1e-4f;
            bool ok = rd.read_val(n_verts) && rd.read_val(n_tris) && rd.read_val(n_freqs) &&
                      rd.read_val(c) && rd.read_val(rho) && rd.read_val(n_rhs) &&
                      rd.read_val(velocity_mode) && rd.read_val(n_eval) &&
                      rd.read_val(ref_x) && rd.read_val(ref_y) && rd.read_val(ref_z) &&
                      rd.read_val(normalize_hrtf) && rd.read_val(tol) && rd.read_val(max_iter) &&
                      rd.read_val(use_gpu) && rd.read_val(threads) && rd.read_val(want_surf);
            bool dims_ok = ok && n_verts > 0 && n_tris > 0 && n_freqs > 0 && n_rhs > 0;
            const float* verts = dims_ok ? rd.view<float>(static_cast<size_t>(n_verts) * 3) : nullptr;
            const int32_t* tris = dims_ok ? rd.view<int32_t>(static_cast<size_t>(n_tris) * 3) : nullptr;
            const float* freqs = dims_ok ? rd.view<float>(n_freqs) : nullptr;
            const int32_t* offsets = dims_ok ? rd.view<int32_t>(n_rhs + 1) : nullptr;
            int32_t total_src = (dims_ok && offsets) ? offsets[n_rhs] : -1;
            const int32_t* src_idx = (total_src >= 0) ? rd.view<int32_t>(total_src) : nullptr;
            const float* src_q = (total_src >= 0) ? rd.view<float>(static_cast<size_t>(total_src) * 2) : nullptr;
            const float* eval_pts = (dims_ok && n_eval > 0) ? rd.view<float>(static_cast<size_t>(n_eval) * 3) : nullptr;
            if (!dims_ok || !verts || !tris || !freqs || !offsets || total_src < 0 || !src_idx || !src_q || (n_eval > 0 && !eval_pts)) {
                status = 2;
            } else {
                size_t surf_n = want_surf ? static_cast<size_t>(n_freqs) * n_rhs * n_tris * 2 : 0;
                size_t eval_n = static_cast<size_t>(n_freqs) * n_rhs * n_eval * 2;
                out_f.resize(surf_n + eval_n + 1);
                float comp_ratio = 1.0f;
                compute_s = wr_bem_hrtf_3d(
                    verts, n_verts, tris, n_tris, freqs, n_freqs, c, rho,
                    n_rhs, offsets, src_idx, src_q, velocity_mode,
                    eval_pts, n_eval, ref_x, ref_y, ref_z, normalize_hrtf,
                    tol, max_iter, use_gpu, threads,
                    want_surf ? out_f.data() : nullptr,
                    n_eval > 0 ? out_f.data() + surf_n : nullptr,
                    &comp_ratio
                );
                if (compute_s < 0.0) {
                    status = 3;
                    out_f.clear();
                } else {
                    out_f.back() = comp_ratio;
                }
            }
        } else if (opcode == 20) { // ROOM_SCENE_CREATE
            int32_t n_verts = 0, n_tris = 0, n_mats = 0;
            float min_edge_len = 0.05f, max_dihedral_cos = 0.85f;
            bool ok = rd.read_val(n_verts) && rd.read_val(n_tris) && rd.read_val(n_mats) &&
                      rd.read_val(min_edge_len) && rd.read_val(max_dihedral_cos);
            bool dims_ok = ok && n_verts > 0 && n_tris > 0 && n_mats > 0;
            const float* verts = dims_ok ? rd.view<float>(static_cast<size_t>(n_verts) * 3) : nullptr;
            const int32_t* tris = dims_ok ? rd.view<int32_t>(static_cast<size_t>(n_tris) * 3) : nullptr;
            const int32_t* tri_mat = dims_ok ? rd.view<int32_t>(n_tris) : nullptr;
            const float* mat_abs = dims_ok ? rd.view<float>(static_cast<size_t>(n_mats) * 8) : nullptr;
            const float* mat_scat = dims_ok ? rd.view<float>(static_cast<size_t>(n_mats) * 8) : nullptr;
            if (!dims_ok || !verts || !tris || !tri_mat || !mat_abs || !mat_scat) {
                status = 2;
            } else {
                int32_t sid = wr_room_scene_create(
                    verts, n_verts, tris, n_tris, tri_mat, mat_abs, mat_scat, n_mats,
                    min_edge_len, max_dihedral_cos
                );
                if (sid < 0) {
                    status = 3;
                } else {
                    aux_i.push_back(sid);
                }
            }
        } else if (opcode == 21) { // ROOM_RAYTRACE_BATCH
            int32_t scene_id = -1, n_pairs = 0, fs = 48000, n_rays = 4096, max_bounces = 48;
            int32_t ambi_order = 0, en_diff = 0, output_mode = 1, use_gpu = 1, threads = 32;
            float duration_s = 1.0f, rec_radius = 0.5f;
            bool ok = rd.read_val(scene_id) && rd.read_val(n_pairs) && rd.read_val(fs) &&
                      rd.read_val(duration_s) && rd.read_val(n_rays) && rd.read_val(max_bounces) &&
                      rd.read_val(rec_radius) && rd.read_val(ambi_order) && rd.read_val(en_diff) &&
                      rd.read_val(output_mode) && rd.read_val(use_gpu) && rd.read_val(threads);
            bool dims_ok = ok && scene_id > 0 && n_pairs > 0 && fs > 0 && duration_s > 0.0f && n_rays > 0;
            const float* srcs = dims_ok ? rd.view<float>(static_cast<size_t>(n_pairs) * 3) : nullptr;
            const float* recs = dims_ok ? rd.view<float>(static_cast<size_t>(n_pairs) * 3) : nullptr;
            if (!dims_ok || !srcs || !recs) {
                status = 2;
            } else {
                int clamped_order = std::min(3, std::max(0, ambi_order));
                int n_ch = (clamped_order + 1) * (clamped_order + 1);
                if (output_mode == 1) {
                    int n_bins = std::max(1, static_cast<int>(std::ceil(duration_s * 1000.0f)));
                    out_f.resize(static_cast<size_t>(n_pairs) * n_ch * 8 * n_bins);
                } else {
                    int n_samp = std::max(1, static_cast<int>(duration_s * fs));
                    out_f.resize(static_cast<size_t>(n_pairs) * n_ch * n_samp);
                }
                compute_s = wr_room_raytrace_batch(
                    scene_id, srcs, recs, n_pairs, fs, duration_s, n_rays, max_bounces,
                    rec_radius, clamped_order, en_diff, output_mode, use_gpu, threads, out_f.data()
                );
                if (compute_s < 0.0) {
                    status = 3;
                    out_f.clear();
                }
            }
        } else if (opcode == 22) { // ROOM_SCENE_DESTROY
            int32_t scene_id = -1;
            if (!rd.read_val(scene_id) || wr_room_scene_destroy(scene_id) != 0) {
                status = 2;
            }
        } else if (opcode == 23) { // FDTD_BATCH_RECS
            int32_t nx = 0, ny = 0, nz = 0, steps = 0, sx = 0, sy = 0, sz = 0;
            int32_t n_recs = 0, has_solid = 0, ambi_order = 0, use_gpu = 1, threads = 32;
            float dx = 0.15f, dt = 2e-4f, c = 343.0f, robin_alpha = 0.2f;
            bool ok = rd.read_val(nx) && rd.read_val(ny) && rd.read_val(nz) && rd.read_val(steps) &&
                      rd.read_val(dx) && rd.read_val(dt) && rd.read_val(c) &&
                      rd.read_val(sx) && rd.read_val(sy) && rd.read_val(sz) &&
                      rd.read_val(n_recs) && rd.read_val(robin_alpha) && rd.read_val(has_solid) &&
                      rd.read_val(ambi_order) && rd.read_val(use_gpu) && rd.read_val(threads);
            const int32_t* rec_ijk = (ok && n_recs > 0) ? rd.view<int32_t>(static_cast<size_t>(n_recs) * 3) : nullptr;
            size_t ncells = static_cast<size_t>(nx) * ny * nz;
            const uint8_t* solid = (ok && has_solid) ? rd.view<uint8_t>(ncells) : nullptr;
            if (!ok || !rec_ijk || (has_solid && !solid) || nx < 3 || ny < 3 || nz < 3 || steps <= 0 || n_recs <= 0) {
                status = 2;
            } else {
                int n_ch = (ambi_order >= 1) ? 4 : 1;
                out_f.resize(static_cast<size_t>(n_recs) * n_ch * steps);
                compute_s = wr_fdtd_batch_recs(
                    nx, ny, nz, steps, dx, dt, c, sx, sy, sz,
                    n_recs, rec_ijk, robin_alpha, solid, ambi_order, use_gpu, threads, out_f.data()
                );
                if (compute_s < 0.0) {
                    status = 3;
                    out_f.clear();
                }
            }
        } else if (opcode == 24) { // VOXELIZE_ROOM_FAST
            int32_t n_verts = 0, n_tris = 0, nx = 0, ny = 0, nz = 0, n_seeds = 0;
            float ox = 0.0f, oy = 0.0f, oz = 0.0f, dx = 0.15f;
            bool ok = rd.read_val(n_verts) && rd.read_val(n_tris) &&
                      rd.read_val(ox) && rd.read_val(oy) && rd.read_val(oz) && rd.read_val(dx) &&
                      rd.read_val(nx) && rd.read_val(ny) && rd.read_val(nz) && rd.read_val(n_seeds);
            const float* verts = (ok && n_verts > 0) ? rd.view<float>(static_cast<size_t>(n_verts) * 3) : nullptr;
            const int32_t* tris = (ok && n_tris > 0) ? rd.view<int32_t>(static_cast<size_t>(n_tris) * 3) : nullptr;
            const float* seeds = (ok && n_seeds > 0) ? rd.view<float>(static_cast<size_t>(n_seeds) * 3) : nullptr;
            if (!ok || !verts || !tris || (n_seeds > 0 && !seeds) || nx < 3 || ny < 3 || nz < 3) {
                status = 2;
            } else {
                size_t ncells = static_cast<size_t>(nx) * ny * nz;
                std::vector<uint8_t> solid(ncells, 1);
                auto tv0 = std::chrono::steady_clock::now();
                int32_t rc = wr_voxelize_room_fast(verts, n_verts, tris, n_tris, ox, oy, oz, dx, nx, ny, nz, seeds, n_seeds, solid.data());
                auto tv1 = std::chrono::steady_clock::now();
                compute_s = std::chrono::duration<double>(tv1 - tv0).count();
                if (rc != 0) {
                    status = 3;
                } else {
                    aux_i.resize(ncells);
                    for (size_t i = 0; i < ncells; ++i) aux_i[i] = static_cast<int32_t>(solid[i]);
                }
            }
        } else if (opcode == 25) { // ROOM_HYBRID_BATCH (fused FVM FDTD + BVH-BTM + zero-phase crossover + optional shm)
            int32_t scene_id = -1, n_pairs = 0, fs = 22050, n_rays = 4096, max_bounces = 48;
            int32_t ambi_order = 0, en_diff = 1, nx = 0, ny = 0, nz = 0;
            int32_t n_sec_lp = 0, n_sec_hp = 0, use_gpu = 1, threads = 64, shm_name_len = 0;
            float duration_s = 1.0f, rec_radius = 0.45f;
            float ox = 0.0f, oy = 0.0f, oz = 0.0f, fdtd_dx = 0.15f, robin_alpha = 0.2f;
            bool ok = rd.read_val(scene_id) && rd.read_val(n_pairs) && rd.read_val(fs) &&
                      rd.read_val(duration_s) && rd.read_val(n_rays) && rd.read_val(max_bounces) &&
                      rd.read_val(rec_radius) && rd.read_val(ambi_order) && rd.read_val(en_diff) &&
                      rd.read_val(nx) && rd.read_val(ny) && rd.read_val(nz) &&
                      rd.read_val(ox) && rd.read_val(oy) && rd.read_val(oz) &&
                      rd.read_val(fdtd_dx) && rd.read_val(robin_alpha) &&
                      rd.read_val(n_sec_lp) && rd.read_val(n_sec_hp) &&
                      rd.read_val(use_gpu) && rd.read_val(threads) && rd.read_val(shm_name_len);
            bool dims_ok = ok && scene_id > 0 && n_pairs > 0 && fs > 0 && duration_s > 0.0f &&
                           n_rays > 0 && nx >= 3 && ny >= 3 && nz >= 3 &&
                           n_sec_lp > 0 && n_sec_lp <= 8 && n_sec_hp > 0 && n_sec_hp <= 8 &&
                           shm_name_len >= 0 && shm_name_len <= 255;
            size_t ncells = dims_ok ? static_cast<size_t>(nx) * ny * nz : 0;
            const float* srcs = dims_ok ? rd.view<float>(static_cast<size_t>(n_pairs) * 3) : nullptr;
            const float* recs = dims_ok ? rd.view<float>(static_cast<size_t>(n_pairs) * 3) : nullptr;
            const uint8_t* solid = dims_ok ? rd.view<uint8_t>(ncells) : nullptr;
            const uint8_t* sos_lp_raw = dims_ok ? rd.view<uint8_t>(static_cast<size_t>(n_sec_lp) * 6 * sizeof(double)) : nullptr;
            const uint8_t* sos_hp_raw = dims_ok ? rd.view<uint8_t>(static_cast<size_t>(n_sec_hp) * 6 * sizeof(double)) : nullptr;
            const char* shm_bytes = (dims_ok && shm_name_len > 0) ? rd.view<char>(shm_name_len) : nullptr;
            if (!dims_ok || !srcs || !recs || !solid || !sos_lp_raw || !sos_hp_raw || (shm_name_len > 0 && !shm_bytes)) {
                status = 2;
            } else {
                std::vector<double> sos_lp_vec(static_cast<size_t>(n_sec_lp) * 6);
                std::vector<double> sos_hp_vec(static_cast<size_t>(n_sec_hp) * 6);
                std::memcpy(sos_lp_vec.data(), sos_lp_raw, sos_lp_vec.size() * sizeof(double));
                std::memcpy(sos_hp_vec.data(), sos_hp_raw, sos_hp_vec.size() * sizeof(double));
                const double* sos_lp = sos_lp_vec.data();
                const double* sos_hp = sos_hp_vec.data();
                int clamped_order = std::min(3, std::max(0, ambi_order));
                int n_ch = (clamped_order + 1) * (clamped_order + 1);
                int n_samp = std::max(1, static_cast<int>(duration_s * fs));
                size_t total_rirs = static_cast<size_t>(n_pairs) * n_ch * n_samp;
                float timing_4f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                int32_t meta_2i[2] = {0, 0};

                if (shm_name_len > 0) {
                    std::string shm_name(shm_bytes, shm_name_len);
                    if (shm_name[0] != '/') shm_name.insert(shm_name.begin(), '/');
                    int fd = shm_open(shm_name.c_str(), O_RDWR, 0600);
                    if (fd < 0) {
                        status = 3;
                    } else {
                        size_t map_bytes = total_rirs * sizeof(float);
                        void* mapped = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                        close(fd);
                        if (mapped == MAP_FAILED) {
                            status = 3;
                        } else {
                            compute_s = wr_room_hybrid_batch(
                                scene_id, srcs, recs, n_pairs, fs, duration_s, n_rays, max_bounces,
                                rec_radius, clamped_order, en_diff,
                                nx, ny, nz, ox, oy, oz, fdtd_dx, robin_alpha, solid,
                                n_sec_lp, sos_lp, n_sec_hp, sos_hp,
                                use_gpu, threads,
                                static_cast<float*>(mapped), timing_4f, meta_2i
                            );
                            munmap(mapped, map_bytes);
                            if (compute_s < 0.0) {
                                status = 3;
                            } else {
                                out_f.assign(timing_4f, timing_4f + 4);
                                aux_i.assign(meta_2i, meta_2i + 2);
                            }
                        }
                    }
                } else {
                    out_f.resize(total_rirs + 4);
                    compute_s = wr_room_hybrid_batch(
                        scene_id, srcs, recs, n_pairs, fs, duration_s, n_rays, max_bounces,
                        rec_radius, clamped_order, en_diff,
                        nx, ny, nz, ox, oy, oz, fdtd_dx, robin_alpha, solid,
                        n_sec_lp, sos_lp, n_sec_hp, sos_hp,
                        use_gpu, threads,
                        out_f.data(), timing_4f, meta_2i
                    );
                    if (compute_s < 0.0) {
                        status = 3;
                        out_f.clear();
                    } else {
                        std::memcpy(out_f.data() + total_rirs, timing_4f, 4 * sizeof(float));
                        aux_i.assign(meta_2i, meta_2i + 2);
                    }
                }
            }
        } else if (opcode == 99) { // PING / INFO
            aux_i.push_back(wr_cuda_available());
            aux_i.push_back(wr_cuda_cudss_available());
            status = 0;
        } else {
            status = 404;
        }
        write_response(status, compute_s, out_f, aux_i);
    }
    return 0;
}
