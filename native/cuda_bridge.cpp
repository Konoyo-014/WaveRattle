#include "wave_ultra_api.h"

#include <cstdlib>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <unistd.h>
#include <vector>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

namespace {

using FnProbe = int32_t (*)();
using FnFdtd = double (*)(int32_t, int32_t, int32_t, int32_t, float, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float*);
using FnSgemm = double (*)(int32_t, int32_t, int32_t, const float*, const float*, float*);
using FnPod = double (*)(const float*, int32_t, int32_t, int32_t, const int32_t*, const float*, const float*, int32_t, int32_t, const float*, const float*, const float*, const float*, float*);
using FnHerg = double (*)(const float*, const float*, const float*, const float*, int32_t, int32_t, int32_t, int32_t, const int32_t*, const float*, const float*, int32_t, const float*, float*);
using FnCudssAvail = int32_t (*)();
using FnSparseSolve = double (*)(int32_t, int32_t, const int32_t*, const int32_t*, const double*, const double*, const double*, const double*, int32_t, int32_t, int32_t, double*, double*);
using FnBemHrtf = double (*)(
    const float*, int32_t, const int32_t*, int32_t, const float*, int32_t,
    float, float, int32_t, const int32_t*, const int32_t*, const float*, int32_t,
    const float*, int32_t, float, float, float, int32_t, float, int32_t, float*, float*
);
using FnRoomUpload = int32_t (*)(int32_t, int32_t, const float*, const int32_t*, int32_t, const float*, const int32_t*, int32_t, const float*, const float*);
using FnRoomFree = int32_t (*)(int32_t);
using FnFdtdBatch = double (*)(int32_t, int32_t, int32_t, int32_t, float, float, float, int32_t, int32_t, int32_t, int32_t, const int32_t*, float, const uint8_t*, int32_t, float*);
using FnRoomUploadEdges = int32_t (*)(int32_t, int32_t, const float*);
using FnRoomRaytrace = double (*)(int32_t, const float*, const float*, int32_t, int32_t, float, int32_t, int32_t, float, int32_t, int32_t, float*);
using FnRoomRaytraceV2 = double (*)(int32_t, const float*, const float*, int32_t, int32_t, float, int32_t, int32_t, float, int32_t, int32_t, int32_t, float*);
using FnRoomHybrid = double (*)(
    int32_t, const float*, const float*, int32_t, int32_t, float, int32_t, int32_t,
    float, int32_t, int32_t, int32_t, int32_t, int32_t, float, float, float,
    int32_t, int32_t, float, const uint8_t*, int32_t, const int32_t*, const int32_t*,
    const int32_t*, const int32_t*, int32_t, const double*, int32_t, const double*,
    float*, float*
);

struct CudaLib {
    void* handle = nullptr;
    FnProbe probe = nullptr;
    FnFdtd fdtd = nullptr;
    FnFdtdBatch fdtd_batch = nullptr;
    FnSgemm sgemm = nullptr;
    FnPod pod = nullptr;
    FnHerg herg = nullptr;
    FnCudssAvail cudss_avail = nullptr;
    FnSparseSolve sparse_solve = nullptr;
    FnBemHrtf bem_hrtf = nullptr;
    FnRoomUpload room_upload = nullptr;
    FnRoomUploadEdges room_upload_edges = nullptr;
    FnRoomFree room_free = nullptr;
    FnRoomRaytrace room_raytrace = nullptr;
    FnRoomRaytraceV2 room_raytrace_v2 = nullptr;
    FnRoomHybrid room_hybrid = nullptr;
    bool loaded = false;
};

CudaLib g_cuda;
std::once_flag g_cuda_once;

void init_cuda_lib() {
    std::vector<std::string> paths;
    if (const char* env_p = std::getenv("WAVERATTLE_CUDA_LIB")) {
        if (*env_p) paths.emplace_back(env_p);
    }
    char exe_buf[4096];
    ssize_t len = -1;
#ifdef __APPLE__
    uint32_t exe_sz = sizeof(exe_buf) - 1;
    if (_NSGetExecutablePath(exe_buf, &exe_sz) == 0) {
        len = static_cast<ssize_t>(std::char_traits<char>::length(exe_buf));
    }
#else
    len = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
#endif
    if (len > 0) {
        exe_buf[len] = '\0';
        std::string exe_dir(exe_buf);
        size_t pos = exe_dir.find_last_of('/');
        if (pos != std::string::npos) {
            exe_dir.resize(pos);
            paths.push_back(exe_dir + "/libwave_cuda.so");
            paths.push_back(exe_dir + "/native/libwave_cuda.so");
            paths.push_back(exe_dir + "/../native/libwave_cuda.so");
        }
    }
    paths.emplace_back("build/libwave_cuda.so");
    paths.emplace_back("native/libwave_cuda.so");
    paths.emplace_back("libwave_cuda.so");

    for (const std::string& p : paths) {
        g_cuda.handle = dlopen(p.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (g_cuda.handle) break;
    }
    if (!g_cuda.handle) return;
    g_cuda.probe = reinterpret_cast<FnProbe>(dlsym(g_cuda.handle, "cuda_probe_device"));
    g_cuda.fdtd = reinterpret_cast<FnFdtd>(dlsym(g_cuda.handle, "cuda_run_fdtd"));
    g_cuda.fdtd_batch = reinterpret_cast<FnFdtdBatch>(dlsym(g_cuda.handle, "cuda_run_fdtd_batch_recs"));
    g_cuda.sgemm = reinterpret_cast<FnSgemm>(dlsym(g_cuda.handle, "cuda_run_sgemm"));
    g_cuda.pod = reinterpret_cast<FnPod>(dlsym(g_cuda.handle, "cuda_run_pod_deeponet"));
    g_cuda.herg = reinterpret_cast<FnHerg>(dlsym(g_cuda.handle, "cuda_run_hergnet"));
    g_cuda.cudss_avail = reinterpret_cast<FnCudssAvail>(dlsym(g_cuda.handle, "cuda_cudss_available"));
    g_cuda.sparse_solve = reinterpret_cast<FnSparseSolve>(dlsym(g_cuda.handle, "cuda_sparse_solve_c64"));
    g_cuda.bem_hrtf = reinterpret_cast<FnBemHrtf>(dlsym(g_cuda.handle, "cuda_bem_hrtf_3d"));
    g_cuda.room_upload = reinterpret_cast<FnRoomUpload>(dlsym(g_cuda.handle, "cuda_room_scene_upload"));
    g_cuda.room_upload_edges = reinterpret_cast<FnRoomUploadEdges>(dlsym(g_cuda.handle, "cuda_room_scene_upload_edges"));
    g_cuda.room_free = reinterpret_cast<FnRoomFree>(dlsym(g_cuda.handle, "cuda_room_scene_free"));
    g_cuda.room_raytrace = reinterpret_cast<FnRoomRaytrace>(dlsym(g_cuda.handle, "cuda_room_raytrace_batch"));
    g_cuda.room_raytrace_v2 = reinterpret_cast<FnRoomRaytraceV2>(dlsym(g_cuda.handle, "cuda_room_raytrace_batch_v2"));
    g_cuda.room_hybrid = reinterpret_cast<FnRoomHybrid>(dlsym(g_cuda.handle, "cuda_room_hybrid_batch"));
    g_cuda.loaded = (g_cuda.probe && g_cuda.fdtd && g_cuda.sgemm && g_cuda.pod && g_cuda.herg && g_cuda.probe() >= 0);
}

} // namespace

extern "C" int32_t wr_cuda_available(void) {
    std::call_once(g_cuda_once, init_cuda_lib);
    return g_cuda.loaded ? 1 : 0;
}

extern "C" double wr_cuda_fdtd(
    int32_t nx, int32_t ny, int32_t nz,
    int32_t steps, float lambda2,
    int32_t sx, int32_t sy, int32_t sz,
    int32_t rx, int32_t ry, int32_t rz,
    int32_t scheme,
    float* out_rec
) {
    if (!wr_cuda_available()) return -1.0;
    return g_cuda.fdtd(nx, ny, nz, steps, lambda2, sx, sy, sz, rx, ry, rz, scheme, out_rec);
}

extern "C" double wr_cuda_sgemm(int32_t M, int32_t N, int32_t K, const float* A, const float* B, float* C) {
    if (!wr_cuda_available()) return -1.0;
    return g_cuda.sgemm(M, N, K, A, B, C);
}

extern "C" double wr_cuda_pod_deeponet(
    const float* params_batch, int32_t batch, int32_t in_dim,
    int32_t n_layers, const int32_t* layer_dims,
    const float* weights_flat, const float* biases_flat,
    int32_t rank, int32_t n_pts,
    const float* pod_real, const float* pod_imag,
    const float* mean_real, const float* mean_imag,
    float* out_ri
) {
    if (!wr_cuda_available()) return -1.0;
    return g_cuda.pod(params_batch, batch, in_dim, n_layers, layer_dims, weights_flat, biases_flat, rank, n_pts, pod_real, pod_imag, mean_real, mean_imag, out_ri);
}

extern "C" double wr_cuda_hergnet(
    const float* params_batch, const float* ks, const float* srcs, const float* pts,
    int32_t batch, int32_t n_pts, int32_t in_dim,
    int32_t n_layers, const int32_t* layer_dims,
    const float* weights_flat, const float* biases_flat,
    int32_t n_waves, const float* dirs,
    float* out_ri
) {
    if (!wr_cuda_available()) return -1.0;
    return g_cuda.herg(params_batch, ks, srcs, pts, batch, n_pts, in_dim, n_layers, layer_dims, weights_flat, biases_flat, n_waves, dirs, out_ri);
}

extern "C" int32_t wr_cuda_cudss_available(void) {
    if (!wr_cuda_available() || !g_cuda.cudss_avail) return 0;
    return g_cuda.cudss_avail();
}

extern "C" double wr_cuda_sparse_solve_c64(
    int32_t n_dof, int32_t nnz,
    const int32_t* row_ptr, const int32_t* col_idx,
    const double* val_re, const double* val_im,
    const double* rhs_re, const double* rhs_im,
    int32_t n_rhs, int32_t is_symmetric, int32_t use_hybrid_mem,
    double* out_re, double* out_im
) {
    if (!wr_cuda_cudss_available() || !g_cuda.sparse_solve) return -1.0;
    return g_cuda.sparse_solve(n_dof, nnz, row_ptr, col_idx, val_re, val_im, rhs_re, rhs_im, n_rhs, is_symmetric, use_hybrid_mem, out_re, out_im);
}

extern "C" double wr_cuda_bem_hrtf_3d(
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
    float tol, int32_t max_iter,
    float* out_p_surf_ri,
    float* out_p_eval_ri
) {
    if (!wr_cuda_available() || !g_cuda.bem_hrtf) return -1.0;
    return g_cuda.bem_hrtf(
        verts, n_verts, tris, n_tris, freqs, n_freqs, c, rho,
        n_rhs, src_tri_offsets, src_tri_idx, src_q_ri, velocity_mode,
        eval_pts, n_eval, ref_x, ref_y, ref_z, normalize_hrtf,
        tol, max_iter, out_p_surf_ri, out_p_eval_ri
    );
}

extern "C" int32_t wr_cuda_room_scene_upload(
    int32_t scene_id,
    int32_t n_nodes, const float* bvh_nodes_f32, const int32_t* bvh_nodes_i32,
    int32_t n_tris, const float* tri_v0_e1_e2_nrm, const int32_t* tri_mat_id,
    int32_t n_mats, const float* mat_abs_8band, const float* mat_scat_8band
) {
    if (!wr_cuda_available() || !g_cuda.room_upload) return -1;
    return g_cuda.room_upload(scene_id, n_nodes, bvh_nodes_f32, bvh_nodes_i32, n_tris, tri_v0_e1_e2_nrm, tri_mat_id, n_mats, mat_abs_8band, mat_scat_8band);
}

extern "C" int32_t wr_cuda_room_scene_free(int32_t scene_id) {
    if (!wr_cuda_available() || !g_cuda.room_free) return -1;
    return g_cuda.room_free(scene_id);
}

extern "C" double wr_cuda_room_raytrace_batch(
    int32_t scene_id,
    const float* srcs, const float* recs, int32_t n_pairs,
    int32_t fs, float duration_s,
    int32_t n_rays, int32_t max_bounces,
    float rec_radius, int32_t ambisonics_order,
    int32_t output_mode,
    float* out_buf
) {
    if (!wr_cuda_available() || !g_cuda.room_raytrace) return -1.0;
    return g_cuda.room_raytrace(scene_id, srcs, recs, n_pairs, fs, duration_s, n_rays, max_bounces, rec_radius, ambisonics_order, output_mode, out_buf);
}

extern "C" int32_t wr_cuda_room_scene_upload_edges(int32_t scene_id, int32_t n_edges, const float* edges_f32) {
    if (!wr_cuda_available() || !g_cuda.room_upload_edges) return -1;
    return g_cuda.room_upload_edges(scene_id, n_edges, edges_f32);
}

extern "C" double wr_cuda_room_raytrace_batch_v2(
    int32_t scene_id,
    const float* srcs, const float* recs, int32_t n_pairs,
    int32_t fs, float duration_s,
    int32_t n_rays, int32_t max_bounces,
    float rec_radius, int32_t ambisonics_order,
    int32_t enable_diffraction,
    int32_t output_mode,
    float* out_buf
) {
    if (!wr_cuda_available()) return -1.0;
    if (g_cuda.room_raytrace_v2) {
        return g_cuda.room_raytrace_v2(
            scene_id, srcs, recs, n_pairs, fs, duration_s,
            n_rays, max_bounces, rec_radius, ambisonics_order,
            enable_diffraction, output_mode, out_buf
        );
    }
    if (!g_cuda.room_raytrace) return -1.0;
    return g_cuda.room_raytrace(scene_id, srcs, recs, n_pairs, fs, duration_s, n_rays, max_bounces, rec_radius, ambisonics_order, output_mode, out_buf);
}

extern "C" double wr_cuda_room_hybrid_batch(
    int32_t scene_id,
    const float* srcs, const float* recs, int32_t n_pairs,
    int32_t fs, float duration_s,
    int32_t n_rays, int32_t max_bounces,
    float rec_radius, int32_t ambisonics_order,
    int32_t enable_diffraction,
    int32_t nx, int32_t ny, int32_t nz,
    float fdtd_dx, float fdtd_dt, float c_sound,
    int32_t fdtd_steps, int32_t fdtd_src_t0,
    float robin_alpha,
    const uint8_t* solid_mask,
    int32_t n_groups,
    const int32_t* group_src_ijk,
    const int32_t* group_offsets,
    const int32_t* group_pair_idx,
    const int32_t* group_rec_ijk,
    int32_t n_sec_lp, const double* sos_lp,
    int32_t n_sec_hp, const double* sos_hp,
    float* out_rirs,
    float* out_timing_4f
) {
    if (!wr_cuda_available() || !g_cuda.room_hybrid) return -1.0;
    return g_cuda.room_hybrid(
        scene_id, srcs, recs, n_pairs, fs, duration_s, n_rays, max_bounces,
        rec_radius, ambisonics_order, enable_diffraction,
        nx, ny, nz, fdtd_dx, fdtd_dt, c_sound, fdtd_steps, fdtd_src_t0,
        robin_alpha, solid_mask, n_groups, group_src_ijk, group_offsets,
        group_pair_idx, group_rec_ijk, n_sec_lp, sos_lp, n_sec_hp, sos_hp,
        out_rirs, out_timing_4f
    );
}

extern "C" double wr_cuda_fdtd_batch_recs(
    int32_t nx, int32_t ny, int32_t nz,
    int32_t steps,
    float dx, float dt, float c,
    int32_t sx, int32_t sy, int32_t sz,
    int32_t n_recs,
    const int32_t* rec_ijk,
    float robin_alpha,
    const uint8_t* solid_mask,
    int32_t ambisonics_order,
    float* out_recs
) {
    if (!wr_cuda_available() || !g_cuda.fdtd_batch) return -1.0;
    return g_cuda.fdtd_batch(nx, ny, nz, steps, dx, dt, c, sx, sy, sz, n_recs, rec_ijk, robin_alpha, solid_mask, ambisonics_order, out_recs);
}
