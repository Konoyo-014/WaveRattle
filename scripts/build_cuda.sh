#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NATIVE_DIR="${REPO_ROOT}/native"
OUT_LIB="${OUT_LIB:-${NATIVE_DIR}/libwave_cuda.so}"

if ! command -v nvcc >/dev/null 2>&1; then
    echo "error: nvcc not found in PATH" >&2
    exit 1
fi

if [[ -z "${CUDA_ARCH:-}" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d ' .')"
        CUDA_ARCH="sm_${CAP}"
    else
        echo "error: could not detect GPU compute capability; set CUDA_ARCH=sm_XX" >&2
        exit 1
    fi
fi

EXTRA_INCLUDES=()
if [[ -n "${CUDSS_INCLUDE_DIR:-}" && -f "${CUDSS_INCLUDE_DIR}/cudss.h" ]]; then
    EXTRA_INCLUDES+=("-I${CUDSS_INCLUDE_DIR}")
elif [[ -f "/usr/include/cudss.h" ]]; then
    EXTRA_INCLUDES+=("-I/usr/include")
else
    PY_BIN="${PYTHON:-python3}"
    CUDSS_INC="$("${PY_BIN}" -c '
import glob, site
cands = []
for p in site.getsitepackages() + [site.getusersitepackages()]:
    cands.extend(glob.glob(p + "/nvidia/cu12/include/cudss.h"))
    cands.extend(glob.glob(p + "/nvidia/cudss/include/cudss.h"))
if cands:
    import os
    print(os.path.dirname(cands[0]))
' 2>/dev/null || true)"
    if [[ -n "${CUDSS_INC}" ]]; then
        EXTRA_INCLUDES+=("-I${CUDSS_INC}")
    else
        echo "warning: cudss.h not found; compiling without cuDSS headers" >&2
    fi
fi

echo "Building ${OUT_LIB} for ${CUDA_ARCH} ${EXTRA_INCLUDES[*]:-}"
nvcc -O3 -arch="${CUDA_ARCH}" -shared -Xcompiler -fPIC \
    "${EXTRA_INCLUDES[@]}" \
    "${NATIVE_DIR}/cuda_kernels.cu" \
    -o "${OUT_LIB}" \
    -lcublas -lcudart -ldl
ls -lh "${OUT_LIB}"
