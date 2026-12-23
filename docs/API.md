# API Reference and Physical Conventions

## Physical Conventions

- **Coordinate system**: Right-handed Cartesian `(x, y, z)` in meters (`m`).
- **Acoustic constants**: Defaults are `c = 343.0 m/s`, `rho = 1.21 kg/m^3`.
- **First-Order Ambisonics (FOA)**: `ACN` channel order (`0=W, 1=Y, 2=Z, 3=X`) with `SN3D` normalization.
- **Frequency-domain time convention (BEM / FEM)**: $e^{-i\omega t}$, outward surface normal $\mathbf{n}$, Green's function $G(\mathbf{r}) = e^{ikr}/(4\pi r)$, Burton-Miller coupling parameter $\eta = i/k$. When synthesizing time-domain HRIRs via `numpy.fft.irfft` ($e^{+i\omega t}$), take the complex conjugate of the frequency-domain HRTF first.

## `WaveRattle` Client (`from waverattle import WaveRattle`)

Instantiate as a context manager to automatically manage the background binary IPC worker:

```python
with WaveRattle(binary_path=None) as eng:
    caps = eng.ping()  # {"cuda_available": bool, "cudss_available": bool}
```

Binary discovery order: explicit `binary_path` → `WAVERATTLE_BIN` env var → `bazel-bin/crates/waverattle/waverattle` → `build/waverattle` → `PATH`.

| Method | Purpose | Primary Output |
| :--- | :--- | :--- |
| `ping()` | Query runtime capabilities | `dict[str, bool]` (`cuda_available`, `cudss_available`) |
| `fdtd(...)` | 3D FDTD (`std7`, `iwb27`, CFS-CPML, Robin, ADE, voxel mask) | `(rir, compute_s)` |
| `tet_mesh(verts, tris, h_target=...)` | Generate conforming tetrahedral volume mesh | `(nodes, tets, bfaces)` |
| `fem_solve(nodes, tets, bfaces, freqs, ...)` | P1/P2 Helmholtz 3D FEM (`cuDSS` or iterative fallback) | `(p_ri, total_iters, compute_s)` |
| `fem_eigenmodes(nodes, tets, c, order, n_modes)` | 3D cavity Helmholtz eigenfrequencies & mode shapes | `(freqs_hz, modes, compute_s)` |
| `bem_solve(verts, tris, freqs, ...)` | Burton-Miller 3D BEM scattering/radiation | `(p_surf, p_eval, compute_s)` |
| `bem_hmatrix(verts, tris, freqs, ...)` | $O(N \log N)$ $\mathcal{H}$-matrix ACA + GMRES BEM | `(p_surf, p_eval, comp_ratio, compute_s)` |
| `bem_hrtf(verts, tris, freqs, src_tri_groups, eval_pts, ...)` | Reciprocal FP64 Burton-Miller 3D HRTF BEM | `(p_eval, p_surf, comp_ratio, compute_s)` |
| `simulate_room_rirs(verts, tris, srcs, recs, ...)` | Fused 3D FDTD (`< crossover_hz`) + 8-band BVH + BTM hybrid RIR | `(rirs, timing)` |
| `create_room_scene(...)` / `raytrace_batch(...)` / `destroy_room_scene(sid)` | Persistent BVH room scene for batched ray tracing | `scene_id` / `(out_buf, compute_s)` |
| `dgtd(...)` | Unstructured P1 nodal tetrahedral DGTD (5-stage LS-RK4) | `(signal, compute_s)` |
| `vibro_fsi(...)` | Coupled fluid-structure vibro-acoustics | `(p_fluid, u_solid, compute_s)` |
| `thermoviscous(...)` / `thermoviscous_fem_3d(...)` | Stinson/Kirchhoff analytic & 3D Navier-Stokes FEM | `(k_c, z_c, dt)` / `(p_fem, dt)` |
| `aero_convected(...)` / `aero_convected_nonuniform(...)` | Uniform & shear-flow convected aero-acoustics | `(signal, compute_s)` |
| `westervelt(...)` | Nonlinear Westervelt acoustic propagation | `(signal, compute_s)` |
| `sgemm(...)` / `pod_deeponet(...)` / `hergnet(...)` | Dense SGEMM and `.wrnn` neural surrogate inference | `(result, compute_s)` |

## Mesh and Field I/O (`from waverattle import ...`)

- `load_obj(path)`, `save_obj(path, verts, tris)`
- `load_stl(path)` (ASCII and binary), `save_stl_binary(path, verts, tris)`
- `load_msh(path)` (Gmsh v2.2 and v4.1 triangles and tetrahedra)
- `load_mesh(path)` (dispatch by extension)
- `save_vtk_unstructured(path, nodes, tets=None, tris=None, point_data=None)`

## CLI

```bash
python -m waverattle --version   # Print package version
python -m waverattle info        # Print version, resolved binary, CUDA/cuDSS status
```
