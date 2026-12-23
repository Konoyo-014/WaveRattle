import json
import os
import subprocess
import sys
import time
import numpy as np
import torch
import numba


def run_fdtd7_numpy(
    nx: int,
    ny: int,
    nz: int,
    steps: int,
    lambda2: float,
    src: tuple[int, int, int],
    rec: tuple[int, int, int],
) -> tuple[float, np.ndarray]:
    p_prev = np.zeros((nz, ny, nx), dtype=np.float32)
    p_curr = np.zeros((nz, ny, nx), dtype=np.float32)
    p_next = np.zeros((nz, ny, nx), dtype=np.float32)
    c0 = np.float32(2.0 - 6.0 * lambda2)
    l2 = np.float32(lambda2)
    out = np.zeros(steps, dtype=np.float32)
    sx, sy, sz = src
    rx, ry, rz = rec

    t0 = time.perf_counter()
    for t in range(steps):
        dt_p = float(t - 30)
        p_curr[sz, sy, sx] += np.float32(np.exp(-0.02 * dt_p * dt_p))
        p_next[1:-1, 1:-1, 1:-1] = (
            c0 * p_curr[1:-1, 1:-1, 1:-1]
            + l2
            * (
                p_curr[1:-1, 1:-1, :-2]
                + p_curr[1:-1, 1:-1, 2:]
                + p_curr[1:-1, :-2, 1:-1]
                + p_curr[1:-1, 2:, 1:-1]
                + p_curr[:-2, 1:-1, 1:-1]
                + p_curr[2:, 1:-1, 1:-1]
            )
            - p_prev[1:-1, 1:-1, 1:-1]
        )
        out[t] = p_next[rz, ry, rx]
        p_prev, p_curr, p_next = p_curr, p_next, p_prev
    elapsed = time.perf_counter() - t0
    return elapsed, out


@numba.njit(parallel=True, fastmath=False)
def _numba_step7(
    p_prev: np.ndarray,
    p_curr: np.ndarray,
    p_next: np.ndarray,
    c0: float,
    l2: float,
) -> None:
    nz, ny, nx = p_curr.shape
    for z in numba.prange(1, nz - 1):
        for y in range(1, ny - 1):
            for x in range(1, nx - 1):
                s = (
                    p_curr[z, y, x - 1]
                    + p_curr[z, y, x + 1]
                    + p_curr[z, y - 1, x]
                    + p_curr[z, y + 1, x]
                    + p_curr[z - 1, y, x]
                    + p_curr[z + 1, y, x]
                )
                p_next[z, y, x] = c0 * p_curr[z, y, x] + l2 * s - p_prev[z, y, x]


def run_fdtd7_numba(
    nx: int,
    ny: int,
    nz: int,
    steps: int,
    lambda2: float,
    src: tuple[int, int, int],
    rec: tuple[int, int, int],
    threads: int = 1,
) -> tuple[float, np.ndarray]:
    numba.set_num_threads(threads)
    p_prev = np.zeros((nz, ny, nx), dtype=np.float32)
    p_curr = np.zeros((nz, ny, nx), dtype=np.float32)
    p_next = np.zeros((nz, ny, nx), dtype=np.float32)
    c0 = np.float32(2.0 - 6.0 * lambda2)
    l2 = np.float32(lambda2)
    out = np.zeros(steps, dtype=np.float32)
    sx, sy, sz = src
    rx, ry, rz = rec

    _numba_step7(p_prev, p_curr, p_next, c0, l2)
    p_prev.fill(0.0)
    p_curr.fill(0.0)
    p_next.fill(0.0)

    t0 = time.perf_counter()
    for t in range(steps):
        dt_p = float(t - 30)
        p_curr[sz, sy, sx] += np.float32(np.exp(-0.02 * dt_p * dt_p))
        _numba_step7(p_prev, p_curr, p_next, c0, l2)
        out[t] = p_next[rz, ry, rx]
        p_prev, p_curr, p_next = p_curr, p_next, p_prev
    elapsed = time.perf_counter() - t0
    return elapsed, out


def run_fdtd7_torch(
    nx: int,
    ny: int,
    nz: int,
    steps: int,
    lambda2: float,
    src: tuple[int, int, int],
    rec: tuple[int, int, int],
    device: str = "cuda",
) -> tuple[float, np.ndarray]:
    dev = torch.device(device)
    p_prev = torch.zeros((1, 1, nz, ny, nx), dtype=torch.float32, device=dev)
    p_curr = torch.zeros((1, 1, nz, ny, nx), dtype=torch.float32, device=dev)
    p_next = torch.zeros((1, 1, nz, ny, nx), dtype=torch.float32, device=dev)

    kernel = torch.zeros((1, 1, 3, 3, 3), dtype=torch.float32, device=dev)
    kernel[0, 0, 1, 1, 1] = 2.0 - 6.0 * lambda2
    kernel[0, 0, 0, 1, 1] = lambda2
    kernel[0, 0, 2, 1, 1] = lambda2
    kernel[0, 0, 1, 0, 1] = lambda2
    kernel[0, 0, 1, 2, 1] = lambda2
    kernel[0, 0, 1, 1, 0] = lambda2
    kernel[0, 0, 1, 1, 2] = lambda2

    out = torch.zeros(steps, dtype=torch.float32, device=dev)
    sx, sy, sz = src
    rx, ry, rz = rec

    with torch.inference_mode():
        _ = torch.nn.functional.conv3d(p_curr, kernel)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for t in range(steps):
            dt_p = float(t - 30)
            p_curr[0, 0, sz, sy, sx] += float(np.exp(-0.02 * dt_p * dt_p))
            p_next[:, :, 1:-1, 1:-1, 1:-1] = (
                torch.nn.functional.conv3d(p_curr, kernel) - p_prev[:, :, 1:-1, 1:-1, 1:-1]
            )
            out[t] = p_next[0, 0, rz, ry, rx]
            p_prev, p_curr, p_next = p_curr, p_next, p_prev
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    return elapsed, out.cpu().numpy()


def run_fdtd7_numba_subprocess(
    nx: int,
    ny: int,
    nz: int,
    steps: int,
    lambda2: float,
    src: tuple[int, int, int],
    rec: tuple[int, int, int],
    threads: int = 64,
    runs: int = 5,
) -> float:
    env = os.environ.copy()
    env["NUMBA_NUM_THREADS"] = str(threads)
    env["OMP_NUM_THREADS"] = str(threads)
    env["NUMBA_THREADING_LAYER"] = "omp"
    code = (
        "import json, time, numpy as np; "
        "from baselines.fdtd_baselines import run_fdtd7_numba; "
        f"args = ({nx}, {ny}, {nz}, {steps}, {lambda2}, {src}, {rec}, {threads}); "
        "_ = run_fdtd7_numba(*args); "
        "ts = [run_fdtd7_numba(*args)[0] for _ in range(" + str(runs) + ")]; "
        "print(json.dumps(float(np.median(ts))))"
    )
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
    return float(out.strip().splitlines()[-1])
