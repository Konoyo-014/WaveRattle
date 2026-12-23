# WaveRattle v3.0

**English** | [简体中文](README_CN.md)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://github.com/Konoyo-014/WaveRattle/actions/workflows/ci.yml/badge.svg)](https://github.com/Konoyo-014/WaveRattle/actions/workflows/ci.yml)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C.svg)](CMakeLists.txt)
[![CUDA](https://img.shields.io/badge/CUDA-12.x%20%2B%20cuDSS-76B900.svg)](scripts/build_cuda.sh)
[![Rattle](https://img.shields.io/badge/Verified-Rattle%20%2F%20AnTT-6f42c1.svg)](docs/VERIFICATION.md)

**WaveRattle** is a unified multiphysics acoustic simulation engine pairing **Rattle / AnTT** formal specifications with **AVX-512 / AVX2 + OpenMP** CPU kernels and **CUDA + `cuDSS`** GPU acceleration. It delivers personalized **3D HRTF boundary-element modeling**, **50,000-RIR hybrid wave spatial audio simulation** on complex furnished meshes, **>100k-DOF 3D Helmholtz FEM**, **$O(N \log N)$ $\mathcal{H}$-matrix Burton-Miller BEM**, and coupled multiphysics solvers through a single Python API (`WaveRattle`).

```mermaid
flowchart LR
    Py["Python API<br/>(python/waverattle)"] --> IPC["Binary IPC / Shared Memory<br/>(waverattle serve)"]
    IPC --> RT["Rattle Verified Crates<br/>(wave_spec / wave_core / wave_fdtd /<br/>wave_helmholtz / wave_geo / wave_surrogate)"]
    IPC --> CPU["Native C++17 CPU Kernels<br/>(AVX-512 / AVX2 + OpenMP)"]
    IPC --> GPU["CUDA + cuDSS Dynamic Library<br/>(native/libwave_cuda.so)"]
    CPU --> Out["SOFA HRTF / FOA ACN-SN3D RIR /<br/>BRIR WAV / VTK Wavefields"]
    GPU --> Out
```

---

## Real-World Benchmark Highlights

### Project 1: Personalized HRTF from Real 3D Head & Ear Scans (HUTUBS)

WaveRattle runs full-wave **FP64 Burton-Miller 3D BEM** across 100 frequencies (160 Hz – 16 kHz) and 440 directions on 14,000-triangle human head scans (`pp1`, `pp3`, `pp12`, `pp16`), evaluated against TU Berlin HUTUBS anechoic measurements on an **Intel Xeon Platinum 8336C (64C) + NVIDIA A800 80GB PCIe** server.

![HUTUBS pp1 Head & Pinna Mesh and BEM Surface Wavefields](benchmarks/results/figures/fig1_hrtf_ear_mesh_and_wavefield.png)
![HUTUBS pp1 HRTF Accuracy Curves and Subject Spectral Distortion](benchmarks/results/figures/fig2_hrtf_accuracy_curves.png)

| Subject / Benchmark | Solver | Time (s) | Broadband SD (dB) | Horizontal ITD Error (μs) | Speedup vs Baseline |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Rigid sphere (5,120 tris, 8 freqs) | **WaveRattle (GPU)** | **0.643** | **0.141** | — | **8.9×** vs NumCalc, **97.5×** vs Bempp-cl |
| `pp1` (14,000 tris, 100 freqs) | **WaveRattle (GPU)** | **295.27** | 7.20 | 29.3 | **2.66×** vs NumCalc 64C, **17.8×** vs Bempp-cl |
| `pp1` (14,000 tris, 100 freqs) | **WaveRattle (CPU 64C)** | **379.43** | 7.20 | **26.1** | **2.07×** vs NumCalc 64C |
| `pp1` (14,000 tris, 100 freqs) | Mesh2HRTF / NumCalc (64C, `-adapt_fmmlength`) | 783.95 | 7.54 | 785.2 | 1.0× |
| `pp1` (14,000 tris, 100 freqs) | Bempp-cl (OpenCL A800, 10-freq extrapolated) | 5,243.1 | — | — | — |
| `pp16` (14,000 tris, 100 freqs) | **WaveRattle (GPU)** | **305.52** | **8.76** | **19.1** | Official HUTUBS sim: 9.01 dB / 22.6 μs |

### Project 2: Complex Furnished Rooms & 50,000-RIR Hybrid Wave Throughput

WaveRattle uses one unified physical configuration across all rooms and the 50,000-RIR batch: **3D FDTD (`dx = 0.15 m`, `< 350 Hz`) + 8-band BVH ray tracing (`4,096` rays, `48` bounces) + convex-wedge BTM diffraction + zero-phase crossover**, outputting full audio **FOA ACN/SN3D** waveforms.

![Apartments_idx_34 Geometry, Early Waveform, and Schroeder EDC](benchmarks/results/figures/fig4_room_mesh_and_rir_comparison.png)
![50,000-RIR Throughput and Triangle Scaling](benchmarks/results/figures/fig6_spatial50k_throughput_speedup.png)

| Room / Throughput Task | WaveRattle (GPU) | WaveRattle (CPU 64C) | Steam Audio (Embree 64C) | PyGSound (32C) | pyroomacoustics |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Apartments_idx_34` (129,500 tris) RT60 error | **11.06%** (`0.377 s`) | 11.16% (`1.246 s`) | 38.04% (`0.429 s`) | 38.42% (`1.145 s`) | 13.61% (`59.19 s`, 16 pts) |
| `Office_idx_2` (54,784 tris) RT60 error | **16.45%** (`0.269 s`) | 16.58% (`1.090 s`) | 43.99% (`0.338 s`) | 46.74% (`1.102 s`) | 16.70% (`22.73 s`, 16 pts) |
| `Office_idx_2` 50,000 RIRs (100×500, full audio) | **3,766.9 RIR/s** (`13.27 s`) | 463.4 RIR/s (`107.89 s` extrap.) | 695.5 RIR/s (`71.90 s` extrap.) | 50.7 RIR/s (`985.69 s` extrap.) | 0.72 RIR/s (`69,521.3 s` extrap.) |

- Full real-world benchmark report (including `TAU-SRIR_DB` `SC203`/`SA203`, triangle scaling, `gpuRIR` shoebox comparison, and unified BRIR synthesis): [docs/REAL_WORLD_BENCHMARK_REPORT.md](docs/REAL_WORLD_BENCHMARK_REPORT.md)
- Multiphysics & microkernel benchmark report (RTX 5090 + 64C Xeon Gold 6530): [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)

---

## Solver Capabilities

| Domain | Solvers & Features |
| :--- | :--- |
| Time-Domain Wave (FDTD) | 7-point & 27-point IWB stencils, heterogeneous media, staggered CFS-CPML (`>45 dB` suppression), Robin impedance, ADE multi-pole, immersed voxel masks, batched multi-receiver GPU FDTD |
| Frequency-Domain FEM | Arbitrary `.obj`/`.stl`/`.msh` tetrahedral meshing, P1/P2 Helmholtz FEM, anisotropic P2 PML, cavity eigenmodes, `>100k`-DOF direct sparse LU via GPU `cuDSS` |
| Boundary Element (BEM) | Full-wave FP64 Burton-Miller 3D BEM (Mie-accurate rigid sphere & real-ear HRTF), $O(N \log N)$ $\mathcal{H}$-matrix ACA + block-diagonal GMRES (verified at `20,480` panels, `ka = 10`) |
| Unstructured DGTD | P1 nodal tetrahedral Discontinuous Galerkin with 5-stage LS-RK4 time integration |
| Geometric & Hybrid Acoustics | BVH8 SIMD / CUDA ray tracing, image-source method (ISM), convex-wedge Svensson BTM diffraction, fused 350 Hz zero-phase FDTD+BVH hybrid RIR pipeline, ACN/SN3D Ambisonics |
| Multiphysics | Coupled fluid-structure vibro-acoustics (FSI), Stinson/Kirchhoff & 3D linearized Navier-Stokes thermoviscous FEM, uniform & non-uniform convected aero-acoustics, nonlinear Westervelt wave |
| Neural Surrogates | `.wrnn` runtime for `POD-DeepONet` and `HergNet` (AVX-512 & CUDA kernels) |
| Mesh & Field I/O | `.obj`, ASCII/binary `.stl`, Gmsh `.msh` v2.2 & v4.1, legacy ASCII `.vtk` unstructured & surface wavefields |

---

## Formal Verification Scope

WaveRattle uses **Rattle / AnTT** to machine-check algebraic wave-equation, CFL stability, passive Robin dissipation, geometric energy conservation, floating-point rounding bounds, and an AVX-512 masked assembly kernel (`crates/wave_avx512_asm`). The top-level binary `//crates/waverattle:waverattle` carries a **conditional** verdict parameterized by 3 external FFI axioms (`wr_cuda_available`, `wr_cuda_cudss_available`, `wr_serve_binary_ipc`). The native C++17 and CUDA/`cuDSS` numerical kernels lie outside the theorem boundary and are validated by the 21-test physics regression suite in `tests/`. See [docs/VERIFICATION.md](docs/VERIFICATION.md) for full details.

---

## Quick Start

### Option A: Portable CMake Build (CPU, optional CUDA)

Requires a C++17 compiler, CMake ≥ 3.18, and Python ≥ 3.10.

```bash
git clone https://github.com/Konoyo-014/WaveRattle.git
cd WaveRattle

cmake -B build -DCMAKE_BUILD_TYPE=Release -DWAVERATTLE_SIMD=AVX2
cmake --build build -j
pip install -e ".[dev]"
./build/waverattle info
```

For AVX-512 hosts, pass `-DWAVERATTLE_SIMD=AVX512`. To enable NVIDIA GPU and `cuDSS` acceleration:

```bash
bash scripts/build_cuda.sh
```

### Option B: Formally Verified Rattle + Bazel Build (x86-64 Linux)

Clone [anthropics/rattle](https://github.com/anthropics/rattle) into `third_party/rattle` (or configure `user.bazelrc` from `user.bazelrc.example`), then run:

```bash
bazel build --define=kernel=avx512 //crates/waverattle:waverattle
bazel build --define=kernel=avx2   //crates/waverattle:waverattle
bazel test  --define=kernel=avx512 //crates/...
./bazel-bin/crates/waverattle/waverattle info
```

---

## Python API Example

```python
import numpy as np
from waverattle import WaveRattle, load_obj

verts, tris = load_obj("room.obj")
srcs = np.array([[2.0, 3.0, 1.5]], dtype=np.float32)
recs = np.array([[4.5, 3.0, 1.5]], dtype=np.float32)
abs_8 = np.full((1, 8), 0.25, dtype=np.float32)
scat_8 = np.full((1, 8), 0.30, dtype=np.float32)

with WaveRattle() as eng:
    rirs, timing = eng.simulate_room_rirs(
        verts, tris, srcs, recs,
        mat_abs_8band=abs_8, mat_scat_8band=scat_8,
        fs=22050, duration_s=1.0,
        n_rays=4096, max_bounces=48,
        ambisonics_order=1,
        fdtd_dx=0.15, crossover_hz=350.0,
        use_gpu=eng.ping()["cuda_available"],
    )
print(rirs.shape, timing["total_s"], timing["fdtd_grid"])
```

Runnable self-contained examples (no external datasets required):

- [`examples/01_room_hybrid_rir.py`](examples/01_room_hybrid_rir.py) — baffled room hybrid FDTD + BVH + BTM RIR & FOA DOA
- [`examples/02_sphere_hrtf_bem.py`](examples/02_sphere_hrtf_bem.py) — rigid-sphere reciprocal HRTF BEM vs analytical Mie series
- [`examples/03_multiphysics_fem_eigenmodes.py`](examples/03_multiphysics_fem_eigenmodes.py) — 3D tetrahedral meshing, Helmholtz eigenmodes, and P1 FEM reciprocity

---

## Known Limitations

- **Simple empty rectangular rooms**: On box-like rooms such as `TAU-SRIR_DB` `SC203`, pure image-source methods (`pyroomacoustics` `ISM3+RT`: `12.53%` RT60 error) and `Steam Audio` (`0.45°` DOA error) can achieve slightly lower error than unified hybrid ray tracing; WaveRattle shows its clearest accuracy and throughput advantages on complex furnished multi-room meshes and large batched datasets.
- **Pinna mesh resolution**: Project 1 decimated scans uniformly to 14,000 triangles (`2.87 – 4.05 mm` pinna edge length), coarser than HUTUBS's official graded pinna mesh (`~1.5 mm`). Adaptive local refinement around the pinna can further reduce broadband spectral distortion.
- **Scope**: Focused on acoustic and vibro-acoustic physics (single-GPU / single-node multi-core execution); does not include general-purpose electromagnetics, large-deformation plasticity, MPI clusters, or a GUI.

---

## Citation

```bibtex
@software{you2026waverattle,
  title  = {WaveRattle: A Formally Verified, AVX-512 and CUDA/cuDSS-Accelerated Multiphysics Acoustic Engine},
  author = {You, Yuhuan},
  year   = {2026},
  url    = {https://github.com/Konoyo-014/WaveRattle}
}
```

## License and Acknowledgements

WaveRattle is released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party attributions.

We gratefully acknowledge [Anthropic's Rattle / AnTT](https://github.com/anthropics/rattle) (Apache-2.0) for the dependent-type verification toolchain and the verified AVX-512 assembly kernel pattern adapted in `crates/wave_avx512_asm/`. Benchmark datasets referenced by scripts in `benchmarks/` (HUTUBS, TAU-SRIR_DB, Treble demo scenes) are not redistributed in this repository.
