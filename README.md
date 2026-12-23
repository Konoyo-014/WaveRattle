<div align="center">

<img src="assets/banner.png" alt="WaveRattle — Formally Verified Multiphysics Acoustic Engine" width="100%" />

<h3>Unified High-Performance Multiphysics Acoustic Engine &nbsp;·&nbsp; Full-Wave FDTD, 3D FEM &amp; BEM, Hybrid Ray/Diffraction &amp; Rattle Verification</h3>

<p>
  <a href="https://github.com/Konoyo-014/WaveRattle/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/release-v0.1.0-0ea5e9.svg" alt="Release v0.1.0" /></a>
  <a href="https://github.com/Konoyo-014/WaveRattle/actions/workflows/ci.yml"><img src="https://github.com/Konoyo-014/WaveRattle/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://konoyo-014.github.io/WaveRattle/"><img src="https://img.shields.io/badge/live_demo-binaural_audio-f59e0b.svg" alt="Live Demo" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache_2.0-blue.svg" alt="Apache 2.0" /></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab.svg" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/C%2B%2B-17-00599C.svg" alt="C++17" />
  <img src="https://img.shields.io/badge/CUDA-12.x%20%2B%20cuDSS-76B900.svg" alt="CUDA + cuDSS" />
  <a href="docs/VERIFICATION.md"><img src="https://img.shields.io/badge/verified-Rattle%20%2F%20AnTT-6f42c1.svg" alt="Rattle / AnTT" /></a>
</p>

<p>
  <a href="#highlights">Highlights</a> ·
  <a href="#how-waverattle-compares">Comparison</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="https://konoyo-014.github.io/WaveRattle/">Live Audio Demo</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#formal-verification">Verification</a> ·
  <a href="README_CN.md">简体中文</a>
</p>

</div>

---

**WaveRattle** is a unified, open-source acoustic and multiphysics simulation engine that pairs **Rattle / AnTT** formal specifications with **AVX-512 / AVX2 + OpenMP** CPU kernels and **CUDA + `cuDSS`** GPU acceleration. One Python class (`WaveRattle`) drives personalized 3D HRTF boundary-element modeling, 50,000-RIR hybrid-wave spatial audio generation on complex furnished meshes, `>100k`-DOF 3D Helmholtz FEM, and coupled multiphysics solvers.

## Highlights

- **50,000 full-audio hybrid-wave RIRs in `13.27 s` (`3,766.9 RIR/s`)** on a 54,784-triangle furnished office (`Office_idx_2`): low-frequency 3D FDTD (`< 350 Hz`) + 8-band BVH ray tracing (`4,096` rays, `48` bounces) + convex-wedge BTM diffraction + zero-phase crossover — **5.4×** faster than Steam Audio Embree 64C, **74.3×** faster than PyGSound 32C, and **5,238×** faster than `pyroomacoustics`.
- **Top RT60 accuracy on real furnished multi-room meshes**: **`11.06%`** RT60 error (`0.377 s` wall time) on the 129,500-triangle `Apartments_idx_34` scene and **`16.45%`** (`0.269 s`) on `Office_idx_2`, ahead of Steam Audio (`38.04%` / `43.99%`), PyGSound (`38.42%` / `46.74%`), and `pyroomacoustics` (`13.61%` / `16.70%`).
- **Personalized 3D human-ear HRTF in `295 s` (under 5 min)**: Full-wave FP64 Burton-Miller 3D BEM across 100 frequencies (160 Hz – 16 kHz) and 440 directions on 14,000-triangle HUTUBS head scans — **`0.141 dB`** spectral distortion against exact Mie rigid-sphere theory, **2.66×** faster than Mesh2HRTF / NumCalc 64C (`784 s`), and **17.8×** faster than Bempp-cl OpenCL A800 (`5,243 s` extrapolated).
- **Unified multiphysics + machine-checked core**: `103,823`-DOF 3D Helmholtz FEM via `cuDSS` (`1.865 s`), `20,480`-panel $\mathcal{H}$-matrix ACA BEM (`ka = 10`, `<1%` vs Mie), DGTD, vibro-acoustic FSI, 3D linearized Navier-Stokes thermoviscous FEM, convected aero-acoustics, nonlinear Westervelt wave, and `.wrnn` neural surrogates — backed by **AnTT** stability/energy theorems and a **21-test** physics regression suite.

## How WaveRattle Compares

| Engine | Arbitrary 3D Mesh | Low-Freq Wave FDTD | Edge Diffraction (BTM) | 3D BEM HRTF | 3D FEM & Multiphysics | GPU Acceleration | Formal Proofs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **WaveRattle** | Yes | Yes | Yes | Yes | Yes | CUDA + `cuDSS` | Rattle / AnTT |
| `pyroomacoustics` | Limited (slow) | No | No | No | No | No | No |
| Steam Audio (Embree) | Yes | No | No | No | No | OpenCL* | No |
| PyGSound | Yes | No | No | No | No | No | No |
| `gpuRIR` | Shoebox only | No | No | No | No | CUDA | No |
| Mesh2HRTF / NumCalc | Yes | No | No | Yes | No | No | No |
| Bempp-cl | Yes | No | No | Yes | Partial | OpenCL | No |

<small>*On the tested NVIDIA A800 OpenCL driver, Steam Audio's RadeonRays backend could not initialize devices, so Embree v4.04 (64C AVX-512) was benchmarked as its best working backend.</small>

---

## Live Interactive Audio Showcase

Hear a **real binaural room impulse response** synthesized by coupling WaveRattle's 54,784-triangle hybrid-wave office simulation (`ACN/SN3D` FOA) with a WaveRattle personalized HUTUBS `pp1` HRTF (`.sofa`) — put on headphones and A/B the dry signal vs. the 3D spatialized render:

**[Open Interactive Audio Demo (GitHub Pages) →](https://konoyo-014.github.io/WaveRattle/)**

---

## Benchmarks

### Personalized 3D HRTF from Real Human Head Scans (HUTUBS)

Measured on an **Intel Xeon Platinum 8336C (64C) + NVIDIA A800 80GB PCIe** server against TU Berlin HUTUBS anechoic recordings (14,000-triangle meshes, 100 frequencies 160 Hz – 16 kHz, 440 directions).

![Personalized 3D HRTF: Human Head & Pinna Mesh and BEM Surface Wavefields](benchmarks/results/figures/fig1_hrtf_ear_mesh_and_wavefield.png)
![Personalized 3D HRTF: Frequency Response & Spectral Distortion](benchmarks/results/figures/fig2_hrtf_accuracy_curves.png)

| Benchmark | Solver | Time (s) | Broadband SD (dB) | Horizontal ITD Error (μs) | Speedup vs Baseline |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Rigid sphere (5,120 tris, 8 freqs) | **WaveRattle (GPU)** | **0.643** | **0.141** | — | **8.9×** vs NumCalc, **97.5×** vs Bempp-cl |
| `pp1` (14,000 tris, 100 freqs) | **WaveRattle (GPU)** | **295.27** | 7.20 | 29.3 | **2.66×** vs NumCalc 64C, **17.8×** vs Bempp-cl |
| `pp1` (14,000 tris, 100 freqs) | **WaveRattle (CPU 64C)** | **379.43** | 7.20 | **26.1** | **2.07×** vs NumCalc 64C |
| `pp1` (14,000 tris, 100 freqs) | Mesh2HRTF / NumCalc (64C adapt) | 783.95 | 7.54 | 785.2 | 1.0× |
| `pp1` (14,000 tris, 100 freqs) | Bempp-cl (OpenCL A800, 10-freq proj.) | 5,243.1 | — | — | — |
| `pp16` (14,000 tris, 100 freqs) | **WaveRattle (GPU)** | **305.52** | **8.76** | **19.1** | HUTUBS ref: 9.01 dB / 22.6 μs |

### Furnished Multi-Room Acoustics & 50,000-RIR Throughput

One unified hybrid-wave configuration across every room and the 50,000-RIR batch: **3D FDTD (`dx = 0.15 m`, `< 350 Hz`) + 8-band BVH ray tracing (`4,096` rays, `48` bounces) + convex-wedge BTM diffraction + zero-phase crossover**, outputting full audio **FOA ACN/SN3D** waveforms.

![Furnished Multi-Room Acoustics: Apartments_idx_34 Geometry, Early RIR & Schroeder EDC](benchmarks/results/figures/fig4_room_mesh_and_rir_comparison.png)
![50,000 Full-Audio Hybrid-Wave RIR Throughput & Mesh-Complexity Scaling](benchmarks/results/figures/fig6_spatial50k_throughput_speedup.png)

| Task | WaveRattle (GPU) | WaveRattle (CPU 64C) | Steam Audio (Embree 64C) | PyGSound (32C) | `pyroomacoustics` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Apartments_idx_34` (129,500 tris) RT60 | **11.06%** (`0.377 s`) | 11.16% (`1.246 s`) | 38.04% (`0.429 s`) | 38.42% (`1.145 s`) | 13.61% (`59.19 s`, 16 pts) |
| `Office_idx_2` (54,784 tris) RT60 | **16.45%** (`0.269 s`) | 16.58% (`1.090 s`) | 43.99% (`0.338 s`) | 46.74% (`1.102 s`) | 16.70% (`22.73 s`, 16 pts) |
| `Office_idx_2` 50,000 RIRs (100×500) | **3,766.9 RIR/s** (`13.27 s`) | 463.4 RIR/s (`107.89 s` extrap.) | 695.5 RIR/s (`71.90 s` extrap.) | 50.7 RIR/s (`985.69 s` extrap.) | 0.72 RIR/s (`69,521.3 s` extrap.) |

See [docs/BENCHMARKS_CN.md](docs/BENCHMARKS_CN.md) (full real-world benchmark report with `TAU-SRIR_DB` `SC203`/`SA203` & triangle scaling), [docs/SOLVER_BENCHMARKS.md](docs/SOLVER_BENCHMARKS.md) (RTX 5090 multiphysics & microkernels), and [benchmarks/README.md](benchmarks/README.md) (reproduction guide).

---

## Quick Start

Requires a C++17 compiler, CMake ≥ 3.18, and Python ≥ 3.10.

```bash
git clone https://github.com/Konoyo-014/WaveRattle.git
cd WaveRattle

cmake -B build -DCMAKE_BUILD_TYPE=Release -DWAVERATTLE_SIMD=AVX2
cmake --build build -j
pip install -e ".[dev]"
python -m waverattle info
```

On AVX-512 CPUs, pass `-DWAVERATTLE_SIMD=AVX512`. On Apple Silicon / portable targets, pass `-DWAVERATTLE_SIMD=PORTABLE`. To build the optional NVIDIA GPU & `cuDSS` library (`native/libwave_cuda.so`):

```bash
bash scripts/build_cuda.sh
```

<details>
<summary><b>Formally Verified Rattle + Bazel Build (x86-64 Linux)</b></summary>

Clone [anthropics/rattle](https://github.com/anthropics/rattle) into `third_party/rattle` (or copy `user.bazelrc.example` to `user.bazelrc` and set `--override_module=rattle=/path/to/rattle/rattle`), then run:

```bash
bazel build --define=kernel=avx512 //crates/waverattle:waverattle
bazel build --define=kernel=avx2   //crates/waverattle:waverattle
bazel test  --define=kernel=avx512 //crates/...
./bazel-bin/crates/waverattle/waverattle info
```

</details>

### 1. Hybrid-Wave Room RIR & FOA Ambisonics

```python
import numpy as np
from waverattle import WaveRattle, load_obj

verts, tris = load_obj("room.obj")
with WaveRattle() as eng:
    rirs, timing = eng.simulate_room_rirs(
        verts, tris,
        srcs=np.array([[2.0, 3.0, 1.5]], dtype=np.float32),
        recs=np.array([[4.5, 3.0, 1.5]], dtype=np.float32),
        mat_abs_8band=np.full((1, 8), 0.25, dtype=np.float32),
        mat_scat_8band=np.full((1, 8), 0.30, dtype=np.float32),
        fs=22050, duration_s=1.0, ambisonics_order=1,
        fdtd_dx=0.15, crossover_hz=350.0, use_gpu=eng.ping()["cuda_available"],
    )
print(rirs.shape, f"{timing['total_s']:.3f}s", timing["fdtd_grid"])
```

### 2. Reciprocal 3D HRTF BEM

```python
import numpy as np
from waverattle import WaveRattle, load_obj

verts, tris = load_obj("head.obj")
freqs = np.arange(500.0, 8001.0, 500.0, dtype=np.float32)
eval_pts = np.array([[1.47, 0.0, 0.0], [0.0, 1.47, 0.0]], dtype=np.float32)
with WaveRattle() as eng:
    hrtf, _, _, elapsed = eng.bem_hrtf(
        verts, tris, freqs, src_tri_groups=[[left_ear_tri], [right_ear_tri]],
        eval_pts=eval_pts, velocity_mode=True, normalize_hrtf=True,
        use_gpu=eng.ping()["cuda_available"],
    )
print(hrtf.shape, f"{elapsed:.3f}s")
```

Self-contained runnable examples (zero external datasets required):
[`examples/01_room_hybrid_rir.py`](examples/01_room_hybrid_rir.py) ·
[`examples/02_sphere_hrtf_bem.py`](examples/02_sphere_hrtf_bem.py) ·
[`examples/03_multiphysics_fem_eigenmodes.py`](examples/03_multiphysics_fem_eigenmodes.py)

---

## Architecture

```mermaid
flowchart LR
    Py["Python API<br/>(python/waverattle)"] --> IPC["Binary IPC / Shared Memory<br/>(waverattle serve)"]
    IPC --> RT["Rattle Verified Crates<br/>(wave_spec / wave_core / wave_fdtd /<br/>wave_helmholtz / wave_geo / wave_surrogate)"]
    IPC --> CPU["Native C++17 CPU Kernels<br/>(AVX-512 / AVX2 + OpenMP)"]
    IPC --> GPU["CUDA + cuDSS Dynamic Library<br/>(native/libwave_cuda.so)"]
    CPU --> Out["SOFA HRTF · FOA ACN/SN3D RIR ·<br/>BRIR WAV · VTK Wavefields"]
    GPU --> Out
```

## Formal Verification

WaveRattle uses **Rattle / AnTT** to machine-check wave-equation operators, CFL energy stability, passive Robin dissipation, geometric energy conservation, floating-point rounding bounds, and an AVX-512 masked assembly kernel (`crates/wave_avx512_asm`). The top-level Rattle binary carries a **conditional** verdict parameterized by 3 external FFI axioms (`wr_cuda_available`, `wr_cuda_cudss_available`, `wr_serve_binary_ipc`). The native C++17 and CUDA/`cuDSS` numerical kernels lie outside the theorem boundary and are validated empirically by the 21-test physics suite in `tests/`. See [docs/VERIFICATION.md](docs/VERIFICATION.md).

## Documentation

- [docs/API.md](docs/API.md) — Python API & physical coordinate/sign conventions
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — IPC protocol, shared memory, and hybrid-wave pipeline
- [docs/VERIFICATION.md](docs/VERIFICATION.md) — Rattle / AnTT theorems, axioms, and trust boundary
- [docs/BENCHMARKS_CN.md](docs/BENCHMARKS_CN.md) — Real-world HRTF & 50k spatial audio report (Chinese)
- [docs/SOLVER_BENCHMARKS.md](docs/SOLVER_BENCHMARKS.md) — Multiphysics & microkernel report (Chinese)
- [benchmarks/README.md](benchmarks/README.md) — Reproducing benchmarks from source datasets
- [CHANGELOG.md](CHANGELOG.md) — Release history

## Roadmap (`v0.1.0` → `v0.2.0`)

- [ ] Adaptive local pinna mesh refinement helper for lower high-frequency HRTF spectral distortion
- [ ] Per-material acoustic absorption/scattering import (`.mtl` / JSON scene manifests)
- [ ] Direct `SOFA` export helper built into `waverattle`
- [ ] Prebuilt Python wheels (`pip install waverattle`) via GitHub Actions release pipeline

## Known Limitations

- On simple 12-triangle rectangular rooms (such as `TAU-SRIR_DB` `SC203`), pure image-source methods (`pyroomacoustics`: `12.53%` RT60 error) and Steam Audio (`0.45°` DOA error) can outperform unified hybrid ray tracing; WaveRattle shines on complex furnished multi-room meshes and large batched workloads.
- Uniform 14,000-triangle HUTUBS head decimation (`2.87 – 4.05 mm` pinna edges) is coarser than HUTUBS's official graded pinna mesh (`~1.5 mm`).
- Focused on single-node multi-core CPU and single-GPU acoustic / vibro-acoustic simulation; does not include electromagnetics, large-deformation plasticity, MPI clusters, or a GUI.

## Citation

```bibtex
@software{you2026waverattle,
  title   = {WaveRattle: A Formally Verified, AVX-512 and CUDA/cuDSS-Accelerated Multiphysics Acoustic Engine},
  author  = {You, Yuhuan},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/Konoyo-014/WaveRattle}
}
```

## License & Acknowledgements

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party attributions. We gratefully acknowledge [Anthropic's Rattle / AnTT](https://github.com/anthropics/rattle) (Apache-2.0) for the dependent-type verification toolchain and the verified AVX-512 assembly pattern adapted in `crates/wave_avx512_asm/`. External benchmark datasets (HUTUBS, TAU-SRIR_DB, Treble demo scenes) are not redistributed in this repository.
