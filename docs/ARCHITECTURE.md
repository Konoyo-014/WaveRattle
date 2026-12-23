# Architecture Overview

WaveRattle is structured as a thin, zero-overhead Python front end talking to a compiled binary server over a framed binary IPC protocol, with optional POSIX shared memory for large multi-RIR outputs.

## Layers

1. **Python Client (`python/waverattle/`)**:
   - `WaveRattle` manages a persistent subprocess running `waverattle serve`.
   - `mesh_io.py` handles `.obj`, ASCII/binary `.stl`, Gmsh `.msh` v2.2/v4.1, and legacy ASCII `.vtk`.
   - `train_surrogate.py` trains and exports `.wrnn` weights for `POD-DeepONet` and `HergNet`.
2. **Binary IPC & Shared Memory (`native/ipc_server.cpp`)**:
   - Requests use a 12-byte little-endian header: `(magic=0x55525756, opcode, payload_len)`.
   - Responses return `(status, compute_s, n_floats, float_data[], n_ints, int_data[])`.
   - Opcode `25` (`ROOM_HYBRID_BATCH`) supports direct writes into a caller-allocated POSIX `shm_open` segment so 50,000-RIR batches bypass pipe serialization copies.
3. **Native C++17 CPU Kernels (`native/*.cpp`)**:
   - Compile cleanly under both **Bazel** (linked into the Rattle binary via `waverattle_kernels`) and **CMake** (`native/standalone_main.cpp`).
   - SIMD paths are guarded by `__AVX512F__`, `__AVX2__`, and `__x86_64__`, with portable scalar fallbacks and `native/omp_compat.h` stubs when OpenMP is absent.
4. **Optional CUDA + `cuDSS` Dynamic Library (`native/cuda_kernels.cu` + `native/cuda_bridge.cpp`)**:
   - Loaded lazily at runtime via `dlopen` (`WAVERATTLE_CUDA_LIB`, executable-relative paths, or `native/libwave_cuda.so`).
   - Automatically degrades to CPU kernels when no GPU or `cuDSS` library is present.
5. **Rattle Verified Crates (`crates/`)**:
   - Pure Rattle libraries (`wave_core`, `wave_fdtd`, `wave_helmholtz`, `wave_geo`, `wave_surrogate`), AnTT proofs (`wave_spec`), verified AVX-512 masked assembly (`wave_avx512_asm`), and the top-level CLI (`crates/waverattle`).

## Fused Hybrid-Wave Room Pipeline (`simulate_room_rirs`)

1. Build persistent 8-wide BVH and extract convex diffraction wedges (Svensson BTM).
2. Voxelize the 3D mesh from air-space seed points (`wr_voxelize_room_fast`).
3. Group pairs by unique source position (automatically invoking Helmholtz reciprocity when fewer receivers than sources exist) and run GPU/CPU 3D FDTD with symmetric finite-volume Robin boundaries (`< crossover_hz`).
4. Execute batched 8-band BVH ray tracing + BTM edge diffraction across all `(source, receiver)` pairs.
5. Apply double-precision zero-phase SOS crossover filtering (default `350 Hz`) on GPU or CPU OpenMP threads, sum low- and high-frequency bands, and copy directly into the output buffer or shared memory segment.
