# Changelog

All notable changes to **WaveRattle** are documented in this file. This project adheres to [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-23

Initial public open-source release of WaveRattle.

### Added
- **Unified C++17 + CUDA / `cuDSS` Acoustic Engine (`native/`)**:
  - Time-domain 3D FDTD (`std7`, `iwb27`, heterogeneous media, staggered CFS-CPML, Robin impedance, ADE multi-pole, immersed voxel masks, batched multi-receiver GPU FDTD).
  - Unstructured 3D tetrahedral mesher, P1/P2 Helmholtz FEM, anisotropic P2 PML, cavity eigenmodes, and `cuDSS` direct sparse LU (`>100k` DOF).
  - Full-wave FP64 Burton-Miller 3D BEM for personalized HRTF and $O(N \log N)$ $\mathcal{H}$-matrix ACA + GMRES (`20,480` panels, `ka = 10`).
  - P1 nodal DGTD, coupled vibro-acoustic FSI, Stinson/Kirchhoff & 3D linearized Navier-Stokes thermoviscous FEM, uniform/non-uniform convected aero-acoustics, and nonlinear Westervelt wave.
  - Persistent 8-wide BVH ray tracer with convex-wedge Svensson BTM diffraction, fused 350 Hz zero-phase FDTD+BVH hybrid RIR pipeline, and POSIX shared-memory zero-copy output.
- **Rattle / AnTT Formal Specification Crates (`crates/`)**:
  - Machine-checked theorems for FDTD CFL energy stability, passive Robin impedance dissipation, geometric reflection energy bounds, plane-wave Helmholtz algebra, floating-point rounding error bounds, and a verified AVX-512 masked assembly kernel (`crates/wave_avx512_asm`).
- **Python Package & CLI (`python/waverattle/`)**:
  - High-level `WaveRattle` IPC client, `.obj`/`.stl`/`.msh`/`.vtk` mesh I/O (`mesh_io.py`), `.wrnn` neural surrogate runtime (`POD-DeepONet`, `HergNet`), and `python -m waverattle info` CLI.
- **Dual Build System & Cross-Platform CI**:
  - Portable `CMakeLists.txt` (`AVX512`, `AVX2`, `PORTABLE`) + `scripts/build_cuda.sh` + Rattle/Bazel build (`MODULE.bazel`).
  - GitHub Actions CI for `ubuntu-latest` (`x86_64`) and `macos-latest` (`arm64`), plus GitHub Pages interactive binaural audio demo (`site/`).
- **Self-Contained Examples, Tests & Benchmark Artifacts**:
  - 3 standalone examples (`examples/`), 21-test physics regression suite (`tests/`), and reproducible benchmark scripts (`benchmarks/`) with verified HUTUBS, TAU-SRIR_DB, and furnished-room results.
