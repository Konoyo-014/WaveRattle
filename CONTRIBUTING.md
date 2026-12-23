# Contributing to WaveRattle

Thank you for your interest in contributing to WaveRattle.

## Development Setup

### Option A: Portable CMake Build (CPU, optional CUDA)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DWAVERATTLE_SIMD=AVX2
cmake --build build -j
pip install -e ".[dev]"
./build/waverattle info
```

For NVIDIA GPU and `cuDSS` support, compile `native/libwave_cuda.so`:

```bash
bash scripts/build_cuda.sh
```

### Option B: Formally Verified Rattle + Bazel Build (x86-64 Linux)

Clone [anthropics/rattle](https://github.com/anthropics/rattle) into `third_party/rattle` (or set `common --override_module=rattle=/path/to/rattle/rattle` in `user.bazelrc`), then run:

```bash
bazel build --define=kernel=avx512 //crates/waverattle:waverattle
bazel build --define=kernel=avx2   //crates/waverattle:waverattle
bazel test  --define=kernel=avx512 //crates/...
```

## Running Tests

- Full suite (requires the Rattle-built binary and CUDA/cuDSS):
  ```bash
  pytest -v tests/
  ```
- Fast CPU-only suite (matches GitHub Actions CI):
  ```bash
  WAVERATTLE_BIN=$PWD/build/waverattle \
    pytest -v -m "not gpu and not slow and not rattle_cli" tests/test_multiphysics_ultra.py
  ```

## Pull Request Guidelines

- Keep physics verification tolerances strict; do not skip or weaken assertions to make failing tests pass.
- Ensure new C++ code compiles cleanly with `-Wall` and avoids non-portable compiler assumptions when OpenMP or x86 SIMD is unavailable.
- Run the relevant unit tests and example scripts before opening a pull request.
