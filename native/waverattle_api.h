#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- FDTD (7-pt, 27-pt separable, temporal-blocked, CFS-CPML, ADE, Immersed Mesh) ----
// boundary_mode: 0 = dirichlet, 1 = rigid Neumann, 2 = Robin, 3 = CFS-CPML, 4 = ADE multi-pole, 5 = immersed voxel mask
double wr_fdtd_avx512(
    int32_t nx, int32_t ny, int32_t nz,
    int32_t steps,
    float dx, float dt, float c,
    int32_t sx, int32_t sy, int32_t sz,
    int32_t rx, int32_t ry, int32_t rz,
    int32_t scheme,         // 0 = std7, 1 = iwb27_separable
    int32_t boundary_mode,
    float robin_alpha,
    int32_t pml_layers,
    int32_t n_ade_poles,
    const float* ade_a,     // [n_ade_poles]
    const float* ade_b,     // [n_ade_poles]
    const uint8_t* solid_mask, // optional [nz*ny*nx], 1=solid, 0=fluid
    int32_t threads,
    float* out_rec          // [steps]
);

// ---- Dense SGEMM & Fused Neural Surrogates (AVX-512 zmm) ----
void wr_sgemm_avx512(
    int32_t M, int32_t N, int32_t K,
    float alpha,
    const float* A, int32_t lda,
    const float* B, int32_t ldb,
    float beta,
    float* C, int32_t ldc,
    int32_t threads
);

double wr_pod_deeponet_avx512(
    const float* params_batch, // [batch, in_dim]
    int32_t batch,
    int32_t in_dim,
    int32_t n_layers,
    const int32_t* layer_dims, // [n_layers * 2]: (out_dim, in_dim)
    const float* weights_flat,
    const float* biases_flat,
    int32_t rank,
    int32_t n_pts,
    const float* pod_real,     // [rank, n_pts]
    const float* pod_imag,     // [rank, n_pts]
    const float* mean_real,    // [n_pts]
    const float* mean_imag,    // [n_pts]
    int32_t threads,
    float* out_ri              // [batch, n_pts, 2]
);

double wr_hergnet_avx512(
    const float* params_batch, // [batch, in_dim]
    const float* ks,           // [batch]
    const float* srcs,         // [batch, 3]
    const float* pts,          // [n_pts, 3]
    int32_t batch,
    int32_t n_pts,
    int32_t in_dim,
    int32_t n_layers,
    const int32_t* layer_dims,
    const float* weights_flat,
    const float* biases_flat,
    int32_t n_waves,
    const float* dirs,         // [n_waves, 3]
    int32_t threads,
    float* out_ri              // [batch, n_pts, 2]
);

// ---- CUDA & cuDSS Bridge (dlopen libwave_cuda.so) ----
int32_t wr_cuda_available(void);
int32_t wr_cuda_cudss_available(void);
double wr_cuda_sparse_solve_c64(
    int32_t n_dof, int32_t nnz,
    const int32_t* row_ptr, const int32_t* col_idx,
    const double* val_re, const double* val_im,
    const double* rhs_re, const double* rhs_im,
    int32_t n_rhs, int32_t is_symmetric, int32_t use_hybrid_mem,
    double* out_re, double* out_im
);
double wr_cuda_fdtd(
    int32_t nx, int32_t ny, int32_t nz,
    int32_t steps, float lambda2,
    int32_t sx, int32_t sy, int32_t sz,
    int32_t rx, int32_t ry, int32_t rz,
    int32_t scheme, // 0=std7, 1=iwb27_separable
    float* out_rec
);
double wr_cuda_sgemm(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, float* C
);
double wr_cuda_pod_deeponet(
    const float* params_batch, int32_t batch, int32_t in_dim,
    int32_t n_layers, const int32_t* layer_dims,
    const float* weights_flat, const float* biases_flat,
    int32_t rank, int32_t n_pts,
    const float* pod_real, const float* pod_imag,
    const float* mean_real, const float* mean_imag,
    float* out_ri
);
double wr_cuda_hergnet(
    const float* params_batch, const float* ks, const float* srcs, const float* pts,
    int32_t batch, int32_t n_pts, int32_t in_dim,
    int32_t n_layers, const int32_t* layer_dims,
    const float* weights_flat, const float* biases_flat,
    int32_t n_waves, const float* dirs,
    float* out_ri
);

// ---- Arbitrary-Mesh 3D Geometry, Voxelizer & Tet Mesher ----
// Generates a conforming 3D tetrahedral mesh inside an arbitrary closed triangle mesh (verts [nv*3], tris [nt*3]).
// Returns 0 on success. Outputs are written into caller-provided buffers up to max_nodes/max_tets/max_bfaces.
int32_t wr_generate_tet_mesh_from_tris(
    const float* tri_verts, int32_t n_verts,
    const int32_t* tri_idx, int32_t n_tris,
    float h_target,
    float* out_nodes, int32_t max_nodes, int32_t* out_n_nodes,       // [n_nodes, 3]
    int32_t* out_tets, int32_t max_tets, int32_t* out_n_tets,       // [n_tets, 4]
    int32_t* out_bfaces, int32_t max_bfaces, int32_t* out_n_bfaces, // [n_bfaces, 4]: (n0, n1, n2, patch_id)
    int32_t threads
);

int32_t wr_voxelize_tris(
    const float* tri_verts, int32_t n_verts,
    const int32_t* tri_idx, int32_t n_tris,
    float ox, float oy, float oz, float dx,
    int32_t nx, int32_t ny, int32_t nz,
    uint8_t* out_solid, // [nz*ny*nx], 1=solid, 0=fluid
    int32_t threads
);

int32_t wr_voxelize_room_fast(
    const float* tri_verts, int32_t n_verts,
    const int32_t* tri_idx, int32_t n_tris,
    float ox, float oy, float oz, float dx,
    int32_t nx, int32_t ny, int32_t nz,
    const float* seed_xyz, int32_t n_seeds,
    uint8_t* out_solid
);

double wr_fdtd_batch_recs(
    int32_t nx, int32_t ny, int32_t nz,
    int32_t steps,
    float dx, float dt, float c,
    int32_t sx, int32_t sy, int32_t sz,
    int32_t n_recs,
    const int32_t* rec_ijk,    // [n_recs * 3]
    float robin_alpha,
    const uint8_t* solid_mask, // [nz*ny*nx], 1=solid, 0=fluid (may be NULL)
    int32_t ambisonics_order,  // 0 or 1
    int32_t use_gpu,
    int32_t threads,
    float* out_recs            // [n_recs * n_ch * steps]
);

double wr_cuda_fdtd_batch_recs(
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
);

// ---- Unstructured 3D FEM (P1/P2 + PML + Eigenmodes) & Burton-Miller BEM ----
double wr_fem_solve_3d(
    const float* nodes, int32_t n_nodes,         // [n_nodes, 3]
    const int32_t* tets, int32_t n_tets,          // [n_tets, 4]
    const int32_t* bfaces, int32_t n_bfaces,      // [n_bfaces, 4] (n0, n1, n2, patch_id)
    int32_t order,                                // 1 = P1, 2 = P2
    const float* freqs, int32_t n_freqs,
    float c, float rho,
    const float* patch_z_re, const float* patch_z_im, int32_t n_patches, // specific admittance beta = rho*c / Z
    const int32_t* pml_flag,                      // optional [n_tets] 0/1
    float pml_x0, float pml_x1, float pml_y0, float pml_y1, float pml_z0, float pml_z1, float pml_sigma,
    float src_x, float src_y, float src_z,
    float tol, int32_t max_iter, int32_t threads,
    float* out_p_ri,                              // [n_freqs, n_nodes, 2] (P1 vertex values)
    int32_t* out_total_iters
);

double wr_fem_eigenmodes_3d(
    const float* nodes, int32_t n_nodes,
    const int32_t* tets, int32_t n_tets,
    float c,
    int32_t order,
    int32_t n_modes,
    int32_t threads,
    float* out_freqs_hz,                          // [n_modes]
    float* out_modes                              // [n_modes, n_nodes]
);

double wr_bem_burton_miller_3d(
    const float* verts, int32_t n_verts,
    const int32_t* tris, int32_t n_tris,
    const float* freqs, int32_t n_freqs,
    float c, float rho,
    int32_t is_scattering,                        // 1 = plane wave inc along +x, 0 = point source at src
    float src_x, float src_y, float src_z,
    const float* eval_pts, int32_t n_eval,
    float tol, int32_t max_iter, int32_t use_gpu, int32_t threads,
    float* out_p_surf_ri,                         // [n_freqs, n_tris, 2]
    float* out_p_eval_ri                          // [n_freqs, n_eval, 2]
);

double wr_bem_hmatrix_3d(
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
);

double wr_bem_hrtf_3d(
    const float* verts, int32_t n_verts,
    const int32_t* tris, int32_t n_tris,
    const float* freqs, int32_t n_freqs,
    float c, float rho,
    int32_t n_rhs,
    const int32_t* src_tri_offsets,   // [n_rhs + 1]
    const int32_t* src_tri_idx,       // [total_src_tris]
    const float* src_q_ri,            // [total_src_tris * 2]
    int32_t velocity_mode,            // 1 => multiply src_q_ri by (i * k * rho * c) per freq
    const float* eval_pts, int32_t n_eval,
    float ref_x, float ref_y, float ref_z,
    int32_t normalize_hrtf,           // 1 => p_eval / p_ref(head_center)
    float tol, int32_t max_iter, int32_t use_gpu, int32_t threads,
    float* out_p_surf_ri,             // [n_freqs, n_rhs, n_tris, 2] (may be NULL)
    float* out_p_eval_ri,             // [n_freqs, n_rhs, n_eval, 2]
    float* out_compression_ratio
);

double wr_cuda_bem_hrtf_3d(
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
);

// ---- Unstructured DGTD, Vibro-Acoustics FSI, Thermo-Viscous, Aero-Convected, Nonlinear Westervelt ----
double wr_dgtd_3d(
    const float* nodes, int32_t n_nodes,
    const int32_t* tets, int32_t n_tets,
    float c, float rho,
    float wall_refl,
    float sx, float sy, float sz,
    float rx, float ry, float rz,
    float dt, int32_t steps,
    int32_t threads,
    float* out_rec
);

double wr_vibro_fsi_3d(
    const float* nodes, int32_t n_nodes,
    const int32_t* tets, int32_t n_tets,
    const int32_t* elem_domain, // [n_tets]: 0=fluid, 1=solid
    const float* freqs, int32_t n_freqs,
    float rho_f, float c_f,
    float E_young, float nu_poisson, float rho_s, float eta_loss,
    float force_x, float force_y, float force_z,
    int32_t src_node,
    int32_t threads,
    float* out_p_fluid_ri,      // [n_freqs, n_nodes, 2]
    float* out_u_solid_ri       // [n_freqs, n_nodes, 6]
);

double wr_thermoviscous_3d(
    int32_t geom_kind,          // 0=circular tube (param=radius), 1=slit (param=half_width)
    float geom_param,
    float length_m,
    const float* freqs, int32_t n_freqs,
    float rho0, float c0, float mu, float kappa_th, float cp, float gamma_gas,
    float* out_k_re, float* out_k_im,
    float* out_z_re, float* out_z_im
);

double wr_aero_convected_3d(
    int32_t nx, int32_t ny, int32_t nz,
    int32_t steps, float dx, float dt, float c0,
    float u0x, float u0y, float u0z,
    int32_t sx, int32_t sy, int32_t sz,
    int32_t rx, int32_t ry, int32_t rz,
    int32_t pml_layers, int32_t threads,
    float* out_rec
);

double wr_nonlinear_westervelt_3d(
    int32_t nx, int32_t ny, int32_t nz,
    int32_t steps, float dx, float dt,
    float c0, float rho0, float beta_nl, float delta_diff,
    float freq_hz, float amp_pa,
    int32_t sx, int32_t sy, int32_t sz,
    int32_t rx, int32_t ry, int32_t rz,
    int32_t pml_layers, int32_t threads,
    float* out_rec
);

// ---- BVH8 AVX-512 Ray Tracer + BTM Wedge Diffraction ----
double wr_bvh8_raytrace_and_diffraction(
    const float* tri_verts, int32_t n_verts,
    const int32_t* tri_idx, int32_t n_tris,
    const float* room_dim_opt, // NULL or [3] for ISM
    float sx, float sy, float sz,
    float rx, float ry, float rz,
    int32_t fs, float duration_s,
    const float* abs_6band,    // [6] octave absorption
    float scattering,
    int32_t n_rays, int32_t ism_order, int32_t ambisonics_order,
    int32_t enable_diffraction,
    int32_t threads,
    float* out_rir             // [(ambisonics_order+1)^2 * n_samples]
);

double wr_thermoviscous_fem_3d(
    const float* nodes, int32_t n_nodes,
    const int32_t* tets, int32_t n_tets,
    float freq_hz,
    float rho0, float c0, float mu, float kappa_th, float cp, float gamma_gas,
    int32_t threads,
    float* out_p_ri            // [2 * n_nodes]
);

double wr_aero_convected_nonuniform_3d(
    int32_t nx, int32_t ny, int32_t nz,
    int32_t steps, float dx, float dt,
    float c0,
    const float* u0x_field, const float* u0y_field, const float* u0z_field,
    int32_t sx, int32_t sy, int32_t sz,
    int32_t rx, int32_t ry, int32_t rz,
    int32_t pml_layers, int32_t threads,
    float* out_rec
);

// ---- Persistent Room Scene & Batched Spatial Audio ----
int32_t wr_room_scene_create(
    const float* verts, int32_t n_verts,
    const int32_t* tris, int32_t n_tris,
    const int32_t* tri_mat_id,        // [n_tris]
    const float* mat_abs_8band,       // [n_mats * 8]
    const float* mat_scat_8band,      // [n_mats * 8]
    int32_t n_mats,
    float min_edge_len,
    float max_dihedral_cos
);

int32_t wr_room_scene_destroy(int32_t scene_id);

double wr_room_raytrace_batch(
    int32_t scene_id,
    const float* srcs,                // [n_pairs * 3]
    const float* recs,                // [n_pairs * 3]
    int32_t n_pairs,
    int32_t fs, float duration_s,
    int32_t n_rays, int32_t max_bounces,
    float rec_radius,
    int32_t ambisonics_order,
    int32_t enable_diffraction,
    int32_t output_mode,              // 0 = full RIR [n_pairs, n_ch, n_samp], 1 = 8-band ETC [n_pairs, n_ch, 8, n_bins]
    int32_t use_gpu,
    int32_t threads,
    float* out_buf
);

int32_t wr_cuda_room_scene_upload(
    int32_t scene_id,
    int32_t n_nodes, const float* bvh_nodes_f32, const int32_t* bvh_nodes_i32,
    int32_t n_tris, const float* tri_v0_e1_e2_nrm, const int32_t* tri_mat_id,
    int32_t n_mats, const float* mat_abs_8band, const float* mat_scat_8band
);

int32_t wr_cuda_room_scene_upload_edges(
    int32_t scene_id,
    int32_t n_edges,
    const float* edges_f32 // 16 floats per edge: (A.xyz, ab_len), (e_hat.xyz, theta_w), (t_ref.xyz, nu), (b_ref.xyz, 0)
);

int32_t wr_cuda_room_scene_free(int32_t scene_id);

double wr_cuda_room_raytrace_batch(
    int32_t scene_id,
    const float* srcs, const float* recs, int32_t n_pairs,
    int32_t fs, float duration_s,
    int32_t n_rays, int32_t max_bounces,
    float rec_radius, int32_t ambisonics_order,
    int32_t output_mode,
    float* out_buf
);

double wr_cuda_room_raytrace_batch_v2(
    int32_t scene_id,
    const float* srcs, const float* recs, int32_t n_pairs,
    int32_t fs, float duration_s,
    int32_t n_rays, int32_t max_bounces,
    float rec_radius, int32_t ambisonics_order,
    int32_t enable_diffraction,
    int32_t output_mode,
    float* out_buf
);

double wr_room_hybrid_batch(
    int32_t scene_id,
    const float* srcs, const float* recs, int32_t n_pairs,
    int32_t fs, float duration_s,
    int32_t n_rays, int32_t max_bounces,
    float rec_radius, int32_t ambisonics_order,
    int32_t enable_diffraction,
    int32_t nx, int32_t ny, int32_t nz,
    float ox, float oy, float oz, float fdtd_dx,
    float robin_alpha,
    const uint8_t* solid_mask,
    int32_t n_sec_lp, const double* sos_lp,
    int32_t n_sec_hp, const double* sos_hp,
    int32_t use_gpu, int32_t threads,
    float* out_rirs,
    float* out_timing_4f,
    int32_t* out_meta_2i
);

double wr_cuda_room_hybrid_batch(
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
);

int32_t wr_serve_binary_ipc(void);

#ifdef __cplusplus
}
#endif
