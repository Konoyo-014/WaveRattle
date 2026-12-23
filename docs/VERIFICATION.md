# Formal Verification Scope and Trust Boundary

WaveRattle combines a **Rattle / AnTT** formally checked crate graph with high-throughput **C++17 (AVX-512 / AVX2 + OpenMP)** and **CUDA / `cuDSS`** numerical kernels. This document states precisely what is machine-checked, which assumptions are declared as axioms, and how to reproduce verification.

## Crate Overview

| Crate | Language / Spec | Role |
| :--- | :--- | :--- |
| `crates/wave_spec` | AnTT (`.antt`) | Mathematical specifications and proofs over Dedekind reals `ℝ` |
| `crates/wave_core` | Rattle (`.rt`) | Grid indexing (`GridDims`), complex arithmetic, physical constants, Ambisonics ACN/SN3D helpers (`wave_core_test`) |
| `crates/wave_fdtd` | Rattle (`.rt`) | 7-point, 27-point IWB, and heterogeneous FDTD kernels |
| `crates/wave_helmholtz` | Rattle (`.rt`) | Matrix-free Helmholtz sweep and Method of Fundamental Solutions (MFS) |
| `crates/wave_geo` | Rattle (`.rt`) | BVH traversal, image-source method (ISM), ray tracing, and hybrid crossover |
| `crates/wave_surrogate` | Rattle (`.rt`) | `.wrnn` parser, `POD-DeepONet`, and `HergNet` inference kernels |
| `crates/wave_avx512_asm` | Rattle + x86-64 asm | Verified masked AVX-512 assembly kernel (`add_small`), derived from `anthropics/rattle` |
| `crates/waverattle_kernels` | Rattle FFI (`.rt`) | Declares the 3 external C ABI axioms bridging to `//native:waverattle_cc` |
| `crates/waverattle` | Rattle (`.rt`) | Unified CLI and binary IPC entry point (`serve`, `info`, `verify-self`, subcommands) |

## Machine-Checked AnTT Theorems (`crates/wave_spec/specs/`)

- **`CflStability.antt`**:
  - `cfl_energy_nonneg`: for `0 ≤ d_lam2 ≤ 1`, proves `0 ≤ (1 - d_lam2) * (u * u)`.
  - `robin_passive_numerator` & `robin_passive_nonneg`: for normalized real impedance `z ≥ 0`, proves `(z + 1)^2 - (z - 1)^2 = 4z ≥ 0`, ensuring passive Robin reflection coefficient `|R| ≤ 1`.
- **`EnergyAbsorption.antt`**:
  - `reflected_energy_bounds`: for absorption `0 ≤ alpha ≤ 1` and incoming energy `e ≥ 0`, proves `0 ≤ (1 - alpha) * e ≤ e`.
- **`PlaneWave.antt`**:
  - `plane_wave_helmholtz_algebra`: for any unit direction `dx^2 + dy^2 + dz^2 = 1` and wavenumber `k`, proves `- (d_xx + d_yy + d_zz) p = k^2 p`.
- **`FloatError.antt`**:
  - `add_error_bound`: triangle-inequality error accumulation bound `(z - (x + y)) ≤± (e1 + e2 + e_rnd)`.
- **`WaveEq.antt`**:
  - Exact algebraic definitions of `laplacian7`, `laplacian27_iwb` (Kowalczyk & van Walstijn 2011), and explicit `fdtd_step`.
- **`crates/wave_avx512_asm/proofs/`**:
  - Machine-checked functional correctness proof for `add_small` down to x86-64 AVX-512 instruction semantics.

## Conditional Verdict & Declared Axioms

Building `//crates/waverattle:waverattle` emits a **conditional** Rattle verdict (`waverattle.verdict.axioms`). The program's MIR satisfies `main`'s contract conditioned on these 3 external axioms in `crates/waverattle_kernels/src/lib.rt`:

```rust
axiom waverattle_kernels::wr_cuda_available, of the symbol `wr_cuda_available`
    #[total]
    pub safe fn wr_cuda_available() -> i32;

axiom waverattle_kernels::wr_cuda_cudss_available, of the symbol `wr_cuda_cudss_available`
    #[total]
    pub safe fn wr_cuda_cudss_available() -> i32;

axiom waverattle_kernels::wr_serve_binary_ipc, of the symbol `wr_serve_binary_ipc`
    #[total]
    pub safe fn wr_serve_binary_ipc() -> i32;
```

**Trust boundary**: No theorem covers the final native executable as a whole. The C++17 kernels (`native/*.cpp`), dynamically loaded CUDA / `cuDSS` library (`native/cuda_kernels.cu`), Rattle compiler backend, linker, and `libc` are validated empirically through the 21-test physics regression suite in `tests/` (analytical Mie series, cavity eigenmodes, Green reciprocity, Fresnel reflection, CFS-CPML attenuation, Stinson/Kirchhoff thermoviscous solutions, Doppler convection, Westervelt second harmonic, rigid-sphere HRTF, and Sabine/Eyring/LOS room acoustics).

Note that the standalone CMake build (`CMakeLists.txt`) compiles only the C++17 IPC server and native kernels without invoking Rattle/AnTT; use Bazel when you want Rattle verification and the full subcommand CLI.

## Reproducing Verification

Clone [anthropics/rattle](https://github.com/anthropics/rattle) into `third_party/rattle` (or set `common --override_module=rattle=/path/to/rattle/rattle` in `user.bazelrc`), then run on x86-64 Linux:

```bash
bazel build --define=kernel=avx512 //crates/waverattle:waverattle
bazel build --define=kernel=avx2   //crates/waverattle:waverattle
bazel test  --define=kernel=avx512 //crates/...
```

Inspect the emitted axioms and confirm runtime capabilities:

```bash
cat bazel-bin/crates/waverattle/waverattle.verdict.axioms
./bazel-bin/crates/waverattle/waverattle info
```
