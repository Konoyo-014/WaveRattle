import ctypes
import json
import math
import os
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyroomacoustics as pra
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import torch.nn.functional as F
from numba import njit, prange

from baselines.surrogate_baselines import HergNetPlaneWave, PodDeepONet, benchmark_torch_surrogate
from waverattle import WaveRattle

ROOT = Path(__file__).resolve().parents[1]


def make_icosphere(radius=1.0, subdiv=2):
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ]
    verts = [np.array(v, dtype=np.float64) / np.linalg.norm(v) for v in verts]
    tris = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ]
    for _ in range(subdiv):
        mid_cache = {}
        new_tris = []

        def midpoint(i0, i1):
            key = (min(i0, i1), max(i0, i1))
            if key in mid_cache:
                return mid_cache[key]
            m = 0.5 * (verts[i0] + verts[i1])
            m /= np.linalg.norm(m)
            idx = len(verts)
            verts.append(m)
            mid_cache[key] = idx
            return idx

        for a, b, c in tris:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_tris.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        tris = new_tris
    return (np.array(verts, dtype=np.float32) * radius).copy(), np.array(tris, dtype=np.int32).copy()
RESULTS_DIR = ROOT / "benchmarks" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def pick_best_cuda_device():
    best_idx = 0
    best_free = -1
    for idx in range(torch.cuda.device_count()):
        free_b, _ = torch.cuda.mem_get_info(idx)
        if free_b > best_free:
            best_free = free_b
            best_idx = idx
    return f"cuda:{best_idx}"


def bench_median(fn, warmup=1, repeats=5):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


@njit(parallel=True, fastmath=True)
def numba_fdtd7_step(p_prev, p_curr, p_next, c0, l2, nx, ny, nz):
    for z in prange(1, nz - 1):
        for y in range(1, ny - 1):
            for x in range(1, nx - 1):
                s6 = (
                    p_curr[z, y, x - 1]
                    + p_curr[z, y, x + 1]
                    + p_curr[z, y - 1, x]
                    + p_curr[z, y + 1, x]
                    + p_curr[z - 1, y, x]
                    + p_curr[z + 1, y, x]
                )
                p_next[z, y, x] = c0 * p_curr[z, y, x] + l2 * s6 - p_prev[z, y, x]


def run_numba_fdtd7(nx, ny, nz, steps):
    p0 = np.zeros((nz, ny, nx), dtype=np.float32)
    p1 = np.zeros((nz, ny, nx), dtype=np.float32)
    p2 = np.zeros((nz, ny, nx), dtype=np.float32)
    l2 = np.float32(0.25)
    c0 = np.float32(2.0 - 6.0 * 0.25)
    sz, sy, sx = nz // 2, ny // 2, nx // 2
    numba_fdtd7_step(p0, p1, p2, c0, l2, nx, ny, nz)
    t0 = time.perf_counter()
    for t in range(steps):
        p1[sz, sy, sx] += math.exp(-0.02 * (t - 30) ** 2)
        numba_fdtd7_step(p0, p1, p2, c0, l2, nx, ny, nz)
        p0, p1, p2 = p1, p2, p0
    return time.perf_counter() - t0


def run_torch_cuda_fdtd(nx, ny, nz, steps, scheme, device):
    p0 = torch.zeros((1, 1, nz, ny, nx), dtype=torch.float32, device=device)
    p1 = torch.zeros((1, 1, nz, ny, nx), dtype=torch.float32, device=device)
    l2 = 0.25
    if scheme == "std7":
        k = torch.zeros((1, 1, 3, 3, 3), dtype=torch.float32, device=device)
        k[0, 0, 1, 1, 0] = l2
        k[0, 0, 1, 1, 2] = l2
        k[0, 0, 1, 0, 1] = l2
        k[0, 0, 1, 2, 1] = l2
        k[0, 0, 0, 1, 1] = l2
        k[0, 0, 2, 1, 1] = l2
        k[0, 0, 1, 1, 1] = 2.0 - 6.0 * l2
    else:
        w = l2 / 16.0
        k = torch.empty((1, 1, 3, 3, 3), dtype=torch.float32, device=device)
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx_k in (-1, 0, 1):
                    zeros = (dz == 0) + (dy == 0) + (dx_k == 0)
                    k[0, 0, dz + 1, dy + 1, dx_k + 1] = w * (2.0 ** zeros)
        k[0, 0, 1, 1, 1] += 2.0 - 4.0 * l2
    sz, sy, sx = nz // 2, ny // 2, nx // 2
    _ = F.conv3d(p1, k, padding=1)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for t in range(steps):
        p1[0, 0, sz, sy, sx] += math.exp(-0.02 * (t - 30) ** 2)
        pn = F.conv3d(p1, k, padding=1) - p0
        p0, p1 = p1, pn
    torch.cuda.synchronize(device)
    return time.perf_counter() - t0


def compile_cpp_fdtd_baseline():
    so_path = ROOT / "benchmarks" / "results" / "libfdtd_cpp.so"
    src_path = ROOT / "baselines" / "fdtd_cpp.cpp"
    subprocess.run(
        ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(src_path), "-o", str(so_path)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    sig = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p,
    ]
    lib.run_fdtd7_cpp.argtypes = sig
    lib.run_fdtd7_cpp.restype = ctypes.c_double
    lib.run_fdtd27_cpp.argtypes = sig
    lib.run_fdtd27_cpp.restype = ctypes.c_double
    return lib


def run_cpp_fdtd(cpp_lib, nx, ny, nz, steps, scheme, threads=64):
    out = np.zeros(steps, dtype=np.float32)
    fn = cpp_lib.run_fdtd7_cpp if scheme == "std7" else cpp_lib.run_fdtd27_cpp
    return float(fn(nx, ny, nz, steps, 0.25, nx // 2, ny // 2, nz // 2, nx // 2 + 10, ny // 2, nz // 2, threads, out.ctypes.data))


def extract_mlp_params(seq_module):
    ldims = []
    weights = []
    biases = []
    for m in seq_module:
        if isinstance(m, torch.nn.Linear):
            ldims.extend([m.out_features, m.in_features])
            weights.append(m.weight.detach().cpu().numpy().astype(np.float32).ravel())
            biases.append(m.bias.detach().cpu().numpy().astype(np.float32).ravel())
    return np.array(ldims, dtype=np.int32), np.concatenate(weights), np.concatenate(biases)


def make_box_mesh(lx, ly, lz):
    v = np.array(
        [
            [0, 0, 0], [lx, 0, 0], [lx, ly, 0], [0, ly, 0],
            [0, 0, lz], [lx, 0, lz], [lx, ly, lz], [0, ly, lz],
        ],
        dtype=np.float32,
    )
    t = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return v, t


def make_icosphere(radius=1.0, subdiv=2):
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ]
    tris = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ]
    verts = [np.array(x, dtype=np.float64) / np.linalg.norm(x) for x in verts]
    for _ in range(subdiv):
        mc, nt = {}, []
        def mp(a, b):
            k = (min(a, b), max(a, b))
            if k in mc:
                return mc[k]
            m = 0.5 * (verts[a] + verts[b])
            m /= np.linalg.norm(m)
            mc[k] = len(verts)
            verts.append(m)
            return mc[k]
        for a, b, c in tris:
            ab, bc, ca = mp(a, b), mp(b, c), mp(c, a)
            nt.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        tris = nt
    return (np.array(verts, dtype=np.float32) * radius).copy(), np.array(tris, dtype=np.int32).copy()


def scipy_p1_fem_benchmark(nodes, tets, freq_hz=250.0, c=343.0):
    t0 = time.perf_counter()
    n_nodes = len(nodes)
    rows, cols, vals = [], [], []
    k2 = (2.0 * math.pi * freq_hz / c) ** 2
    for tet in tets:
        pts = nodes[tet]
        mat = np.column_stack([np.ones(4), pts])
        vol = abs(np.linalg.det(mat)) / 6.0
        inv = np.linalg.inv(mat)
        grad = inv[1:4, :]
        ke = vol * (grad.T @ grad)
        me = (vol / 20.0) * (np.ones((4, 4)) + np.eye(4))
        ae = ke - k2 * me
        for a in range(4):
            for b in range(4):
                rows.append(tet[a])
                cols.append(tet[b])
                vals.append(ae[a, b])
    A = sp.coo_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes)).tocsc()
    b = np.zeros(n_nodes, dtype=np.complex128)
    b[0] = 1.0
    _ = spla.spsolve(A, b)
    return time.perf_counter() - t0


def main():
    np.random.seed(42)
    cuda_dev = pick_best_cuda_device()
    summary = {"cuda_device": cuda_dev, "fdtd": [], "sgemm": [], "surrogates": [], "multiphysics": {}}

    fdtd_cases = [
        ("100x100x100", 100, 100, 100, 500),
        ("160x128x96", 160, 128, 96, 500),
        ("256x256x128", 256, 256, 128, 200),
    ]
    sgemm_inputs = {
        N: (np.random.randn(N, N).astype(np.float32), np.random.randn(N, N).astype(np.float32))
        for N in (1024, 2048)
    }
    in_dim, hidden, rank, n_pts, n_waves = 8, 128, 32, 4096, 64
    dirs = np.random.randn(n_waves, 3).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    pts = np.random.randn(n_pts, 3).astype(np.float32)

    surr_cases = {}
    for batch in (1, 64):
        pod = PodDeepONet(in_dim, hidden, rank, n_pts)
        ld_p, w_p, b_p = extract_mlp_params(pod.branch)
        herg = HergNetPlaneWave(in_dim, hidden, n_waves, torch.from_numpy(dirs))
        ld_h, w_h, b_h = extract_mlp_params(herg.net)
        params = np.random.randn(batch, in_dim).astype(np.float32)
        ks = np.full(batch, 10.0, dtype=np.float32)
        srcs = np.zeros((batch, 3), dtype=np.float32)
        surr_cases[batch] = {
            "pod": (pod, ld_p, w_p, b_p, pod.pod_real.numpy(), pod.pod_imag.numpy(), pod.mean_real.numpy(), pod.mean_imag.numpy()),
            "herg": (herg, ld_h, w_h, b_h, ks, srcs),
            "params": params,
        }

    vb, tb = make_box_mesh(4.0, 3.0, 2.5)
    vs, ts = make_icosphere(1.0, subdiv=2)
    vh, th = make_box_mesh(16.0, 12.0, 8.0)
    abs6 = np.full(6, 0.2, dtype=np.float32)
    bem_freqs = np.array([54.59, 109.18, 171.5], dtype=np.float32)

    # ---- Phase A: Run ALL WaveRattle benchmarks FIRST in clean OpenMP isolation ----
    wr_fdtd = {}
    wr_sgemm = {}
    wr_surr = {}
    with WaveRattle() as sess:
        ping_info = sess.ping()
        summary["cuda_available"] = ping_info["cuda_available"]
        summary["cudss_available"] = ping_info["cudss_available"]

        for label, nx, ny, nz, steps in fdtd_cases:
            for scheme in ("std7", "iwb27"):
                dx = 0.02
                dt = dx * 0.5 / 343.0  # lambda^2 = 0.25 matching C++ OpenMP and PyTorch CUDA baselines
                src = (nx // 2, ny // 2, nz // 2)
                rec = (nx // 2 + 10, ny // 2, nz // 2)
                sess.fdtd(nx, ny, nz, steps, dx, dt, src=src, rec=rec, scheme=scheme, boundary_mode=0, pml_layers=0, use_gpu=False, threads=64)
                c_times, c_ipc = [], []
                for _ in range(5):
                    t0 = time.perf_counter()
                    _, comp_s = sess.fdtd(nx, ny, nz, steps, dx, dt, src=src, rec=rec, scheme=scheme, boundary_mode=0, pml_layers=0, use_gpu=False, threads=64)
                    c_ipc.append(time.perf_counter() - t0)
                    c_times.append(comp_s)

                sess.fdtd(nx, ny, nz, steps, dx, dt, src=src, rec=rec, scheme=scheme, boundary_mode=0, pml_layers=0, use_gpu=True)
                g_times, g_ipc = [], []
                for _ in range(5):
                    t0 = time.perf_counter()
                    _, comp_s = sess.fdtd(nx, ny, nz, steps, dx, dt, src=src, rec=rec, scheme=scheme, boundary_mode=0, pml_layers=0, use_gpu=True)
                    g_ipc.append(time.perf_counter() - t0)
                    g_times.append(comp_s)

                wr_fdtd[(label, scheme)] = (
                    float(np.median(c_times)),
                    float(np.median(c_ipc)),
                    float(np.median(g_times)),
                    float(np.median(g_ipc)),
                )

        for N in (1024, 2048):
            A, B = sgemm_inputs[N]
            sess.sgemm(A, B, use_gpu=False, threads=64)
            t_wr_cpu = float(np.median([sess.sgemm(A, B, use_gpu=False, threads=64)[1] for _ in range(5)]))
            sess.sgemm(A, B, use_gpu=True)
            t_wr_gpu = float(np.median([sess.sgemm(A, B, use_gpu=True)[1] for _ in range(5)]))
            wr_sgemm[N] = (t_wr_cpu, t_wr_gpu)

        for batch in (1, 64):
            sc = surr_cases[batch]
            params = sc["params"]
            _, ld_p, w_p, b_p, pr, pi, mr, mi = sc["pod"]
            sess.pod_deeponet(params, ld_p, w_p, b_p, pr, pi, mr, mi, use_gpu=False, threads=1)
            t_pod_cpu_1t = float(np.median([sess.pod_deeponet(params, ld_p, w_p, b_p, pr, pi, mr, mi, use_gpu=False, threads=1)[1] for _ in range(10)]))
            sess.pod_deeponet(params, ld_p, w_p, b_p, pr, pi, mr, mi, use_gpu=True)
            t_pod_gpu = float(np.median([sess.pod_deeponet(params, ld_p, w_p, b_p, pr, pi, mr, mi, use_gpu=True)[1] for _ in range(10)]))

            _, ld_h, w_h, b_h, ks, srcs = sc["herg"]
            sess.hergnet(params, ks, srcs, pts, ld_h, w_h, b_h, dirs, use_gpu=False, threads=1)
            t_herg_cpu_1t = float(np.median([sess.hergnet(params, ks, srcs, pts, ld_h, w_h, b_h, dirs, use_gpu=False, threads=1)[1] for _ in range(10)]))
            sess.hergnet(params, ks, srcs, pts, ld_h, w_h, b_h, dirs, use_gpu=True)
            t_herg_gpu = float(np.median([sess.hergnet(params, ks, srcs, pts, ld_h, w_h, b_h, dirs, use_gpu=True)[1] for _ in range(10)]))
            wr_surr[batch] = (t_pod_cpu_1t, t_pod_gpu, t_herg_cpu_1t, t_herg_gpu)

        nodes, tets, bfaces = sess.tet_mesh(vb, tb, h_target=0.35)
        freqs_fem = np.array([250.0], dtype=np.float32)
        _, _, t_wr_fem = sess.fem_solve(nodes, tets, bfaces, freqs_fem, order=1, threads=16)
        _, _, t_wr_eig = sess.fem_eigenmodes(nodes, tets, c=343.0, order=1, n_modes=6, threads=16)
        _, _, t_wr_bem = sess.bem_solve(vs, ts, bem_freqs, c=343.0, rho=1.21, is_scattering=True, eval_pts=np.zeros((13, 3), dtype=np.float32), threads=16)
        _, t_wr_rt = sess.bvh8_raytrace(
            vh, th, src=(4.0, 4.0, 2.0), rec=(12.0, 8.0, 1.8),
            room_dim=(16.0, 12.0, 8.0), fs=16000, duration_s=0.5,
            abs_6band=abs6, n_rays=20000, ism_order=3, ambisonics_order=1, enable_diffraction=True, threads=16,
        )

        # Huge-DOF 3D FEM (> 100k DOFs via cuDSS) & Huge-DOF H-Matrix BEM (1,280 & 20,480 panels)
        v1 = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=np.float32)
        nodes_huge, tets_huge, bfaces_huge = sess.tet_mesh(
            v1, tb, h_target=0.022, max_nodes=120000, max_tets=700000, max_bfaces=100000, threads=32
        )
        _, _, t_wr_fem_huge = sess.fem_solve(
            nodes_huge, tets_huge, bfaces_huge, np.array([1200.0], dtype=np.float32), order=1, threads=32
        )
        v_b3, t_b3 = make_icosphere(radius=1.0, subdiv=3)
        eval_b = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [-2.0, 0.0, 0.0]], dtype=np.float32)
        _, _, comp_b3, t_wr_bem_1k = sess.bem_hmatrix(
            v_b3, t_b3, np.array([343.0 / (2.0 * math.pi)], dtype=np.float32), eval_pts=eval_b, threads=32
        )
        v_b5, t_b5 = make_icosphere(radius=1.0, subdiv=5)
        _, _, comp_b5, t_wr_bem_20k = sess.bem_hmatrix(
            v_b5, t_b5, np.array([10.0 * 343.0 / (2.0 * math.pi)], dtype=np.float32), eval_pts=eval_b, threads=32
        )

    # ---- Phase B: Baselines (WaveRattleSession is closed; zero cross-process OMP contention) ----
    cpp_lib = compile_cpp_fdtd_baseline()
    print("=== 1. 3D FDTD Benchmarks ===")
    for label, nx, ny, nz, steps in fdtd_cases:
        for scheme in ("std7", "iwb27"):
            wr_cpu_s, wr_cpu_ipc_s, wr_gpu_s, wr_gpu_ipc_s = wr_fdtd[(label, scheme)]
            t_cpp = float(np.median([run_cpp_fdtd(cpp_lib, nx, ny, nz, steps, scheme, 64) for _ in range(5)]))
            t_torch_gpu = bench_median(lambda: run_torch_cuda_fdtd(nx, ny, nz, steps, scheme, cuda_dev), warmup=1, repeats=5)
            t_numba = bench_median(lambda: run_numba_fdtd7(nx, ny, nz, steps), warmup=1, repeats=5) if (label == "100x100x100" and scheme == "std7") else None
            row = {
                "grid": label,
                "scheme": scheme,
                "steps": steps,
                "wr_cpu_s": wr_cpu_s,
                "wr_cpu_ipc_s": wr_cpu_ipc_s,
                "wr_gpu_s": wr_gpu_s,
                "wr_gpu_ipc_s": wr_gpu_ipc_s,
                "cpp_omp_s": t_cpp,
                "torch_gpu_s": t_torch_gpu,
                "numba_cpu_s": t_numba,
            }
            summary["fdtd"].append(row)
            print(f"  {label} {scheme}: WR-CPU={wr_cpu_s*1000:.2f}ms vs C++-OMP={t_cpp*1000:.2f}ms | WR-GPU={wr_gpu_s*1000:.2f}ms vs Torch-GPU={t_torch_gpu*1000:.2f}ms")

    print("\n=== 2. Dense FP32 SGEMM Benchmarks ===")
    for N in (1024, 2048):
        A, B = sgemm_inputs[N]
        t_wr_cpu, t_wr_gpu = wr_sgemm[N]
        A_t = torch.from_numpy(A).to(cuda_dev)
        B_t = torch.from_numpy(B).to(cuda_dev)
        t_np = bench_median(lambda: A @ B, warmup=1, repeats=5)
        _ = A_t @ B_t
        torch.cuda.synchronize(cuda_dev)
        def torch_mm():
            _ = A_t @ B_t
            torch.cuda.synchronize(cuda_dev)
        t_torch_gpu = bench_median(torch_mm, warmup=1, repeats=5)
        row = {"N": N, "wr_cpu_s": t_wr_cpu, "numpy_s": t_np, "wr_gpu_s": t_wr_gpu, "torch_gpu_s": t_torch_gpu}
        summary["sgemm"].append(row)
        print(f"  {N}^3: WR-CPU={t_wr_cpu*1000:.2f}ms vs NumPy={t_np*1000:.2f}ms | WR-GPU={t_wr_gpu*1000:.2f}ms vs Torch-GPU={t_torch_gpu*1000:.2f}ms")

    print("\n=== 3. Neural Surrogate Benchmarks (POD-DeepONet & HergNet) ===")
    torch.set_num_threads(1)
    for batch in (1, 64):
        sc = surr_cases[batch]
        params = sc["params"]
        p_t = torch.from_numpy(params)
        pod = sc["pod"][0]
        herg = sc["herg"][0]
        ks, srcs = sc["herg"][4], sc["herg"][5]
        k_t, pts_t = torch.from_numpy(ks), torch.from_numpy(pts)

        t_pt_1t = benchmark_torch_surrogate(pod, (p_t,), iters=100, device="cpu")
        t_pt_gpu = benchmark_torch_surrogate(pod, (p_t,), iters=100, device=cuda_dev)
        t_pt_1t_h = benchmark_torch_surrogate(herg, (p_t, k_t, pts_t), iters=50, device="cpu")
        t_pt_gpu_h = benchmark_torch_surrogate(herg, (p_t, k_t, pts_t), iters=50, device=cuda_dev)
        t_pod_cpu_1t, t_pod_gpu, t_herg_cpu_1t, t_herg_gpu = wr_surr[batch]

        row_pod = {"model": "POD-DeepONet", "batch": batch, "wr_cpu_s": t_pod_cpu_1t, "torch_cpu_1t_s": t_pt_1t, "wr_gpu_s": t_pod_gpu, "torch_gpu_s": t_pt_gpu}
        row_herg = {"model": "HergNet", "batch": batch, "wr_cpu_s": t_herg_cpu_1t, "torch_cpu_1t_s": t_pt_1t_h, "wr_gpu_s": t_herg_gpu, "torch_gpu_s": t_pt_gpu_h}
        summary["surrogates"].extend([row_pod, row_herg])
        print(f"  POD batch={batch}: WR-CPU-1T={t_pod_cpu_1t*1e6:.1f}us vs Torch-1T={t_pt_1t*1e6:.1f}us | WR-GPU={t_pod_gpu*1e6:.1f}us vs Torch-GPU={t_pt_gpu*1e6:.1f}us")
        print(f"  HergNet batch={batch}: WR-CPU-1T={t_herg_cpu_1t*1e6:.1f}us vs Torch-1T={t_pt_1t_h*1e6:.1f}us | WR-GPU={t_herg_gpu*1e6:.1f}us vs Torch-GPU={t_pt_gpu_h*1e6:.1f}us")

    print("\n=== 4. Multiphysics FEM / BEM / BVH8 vs SciPy / pyroomacoustics ===")
    t_scipy_fem = scipy_p1_fem_benchmark(nodes, tets, freq_hz=250.0)
    t0 = time.perf_counter()
    room = pra.ShoeBox([16.0, 12.0, 8.0], fs=16000, materials=pra.Material(0.2), max_order=3, ray_tracing=True, air_absorption=False)
    room.set_ray_tracing(n_rays=20000, receiver_radius=0.5)
    room.add_source([4.0, 4.0, 2.0])
    room.add_microphone([12.0, 8.0, 1.8])
    room.compute_rir()
    t_pra = time.perf_counter() - t0

    summary["multiphysics"] = {
        "fem_nodes": len(nodes),
        "fem_tets": len(tets),
        "wr_fem_p1_s": t_wr_fem,
        "scipy_fem_p1_s": t_scipy_fem,
        "wr_fem_eigen6_s": t_wr_eig,
        "wr_bem_320_3freq_s": t_wr_bem,
        "wr_bvh8_btm_s": t_wr_rt,
        "pyroomacoustics_s": t_pra,
        "fem_huge_nodes": len(nodes_huge),
        "fem_huge_tets": len(tets_huge),
        "wr_fem_huge_cudss_s": t_wr_fem_huge,
        "wr_bem_hmat_1280_s": t_wr_bem_1k,
        "wr_bem_hmat_1280_comp": comp_b3,
        "wr_bem_hmat_20480_ka10_s": t_wr_bem_20k,
        "wr_bem_hmat_20480_comp": comp_b5,
    }
    print(f"  FEM P1 ({len(tets)} tets): WR={t_wr_fem*1000:.2f}ms vs SciPy={t_scipy_fem*1000:.2f}ms")
    print(f"  FEM Huge ({len(nodes_huge)} DOFs, {len(tets_huge)} tets, cuDSS): WR={t_wr_fem_huge:.3f}s")
    print(f"  BEM 320-tri 3-freq: WR={t_wr_bem*1000:.2f}ms")
    print(f"  BEM H-Matrix 1,280-tri: WR={t_wr_bem_1k*1000:.1f}ms (comp={comp_b3:.3f}); 20,480-tri ka=10: WR={t_wr_bem_20k:.3f}s (comp={comp_b5:.3f})")
    print(f"  BVH8+BTM Hall (20k rays): WR={t_wr_rt*1000:.2f}ms vs pyroomacoustics={t_pra*1000:.2f}ms")

    with open(RESULTS_DIR / "summary_ultra.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [f"{r['grid']}\n{r['scheme']}" for r in summary["fdtd"]]
    x = np.arange(len(labels))
    w = 0.2
    ax.bar(x - 1.5 * w, [r["cpp_omp_s"] * 1000 for r in summary["fdtd"]], w, label="C++ OpenMP 64T")
    ax.bar(x - 0.5 * w, [r["wr_cpu_s"] * 1000 for r in summary["fdtd"]], w, label="WaveRattle AVX-512")
    ax.bar(x + 0.5 * w, [r["torch_gpu_s"] * 1000 for r in summary["fdtd"]], w, label="PyTorch RTX 5090")
    ax.bar(x + 1.5 * w, [r["wr_gpu_s"] * 1000 for r in summary["fdtd"]], w, label="WaveRattle RTX 5090")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Compute Time (ms, log scale)")
    ax.set_title("3D FDTD (7-pt & 27-pt IWB): WaveRattle vs C++ OpenMP & PyTorch CUDA")
    ax.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "bench_ultra_fdtd.png", dpi=150)
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    sg_lbl = [f"{r['N']}^3" for r in summary["sgemm"]]
    xs = np.arange(len(sg_lbl))
    ax1.bar(xs - 0.2, [r["numpy_s"] * 1000 for r in summary["sgemm"]], 0.2, label="NumPy OpenBLAS")
    ax1.bar(xs, [r["wr_cpu_s"] * 1000 for r in summary["sgemm"]], 0.2, label="WaveRattle AVX-512")
    ax1.bar(xs + 0.2, [r["wr_gpu_s"] * 1000 for r in summary["sgemm"]], 0.2, label="WaveRattle RTX 5090")
    ax1.set_yscale("log")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(sg_lbl)
    ax1.set_ylabel("Time (ms, log)")
    ax1.set_title("Dense FP32 SGEMM")
    ax1.legend()

    su_lbl = [f"{r['model']}\nb={r['batch']}" for r in summary["surrogates"]]
    xu = np.arange(len(su_lbl))
    ax2.bar(xu - 0.2, [r["torch_cpu_1t_s"] * 1e6 for r in summary["surrogates"]], 0.2, label="PyTorch CPU 1T")
    ax2.bar(xu, [r["wr_cpu_s"] * 1e6 for r in summary["surrogates"]], 0.2, label="WaveRattle AVX-512 1T")
    ax2.bar(xu + 0.2, [r["wr_gpu_s"] * 1e6 for r in summary["surrogates"]], 0.2, label="WaveRattle RTX 5090")
    ax2.set_yscale("log")
    ax2.set_xticks(xu)
    ax2.set_xticklabels(su_lbl)
    ax2.set_ylabel("Latency (us, log)")
    ax2.set_title("Neural Surrogates (POD-DeepONet & HergNet)")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "bench_ultra_gemm_surrogate.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    mp = summary["multiphysics"]
    m_lbl = ["3D FEM P1\n(vs SciPy)", "BVH8+BTM 20k Rays\n(vs pyroomacoustics)"]
    xm = np.arange(2)
    ax.bar(xm - 0.15, [mp["scipy_fem_p1_s"] * 1000, mp["pyroomacoustics_s"] * 1000], 0.3, label="SciPy / pyroomacoustics")
    ax.bar(xm + 0.15, [mp["wr_fem_p1_s"] * 1000, mp["wr_bvh8_btm_s"] * 1000], 0.3, label="WaveRattle")
    ax.set_yscale("log")
    ax.set_xticks(xm)
    ax.set_xticklabels(m_lbl)
    ax.set_ylabel("Time (ms, log)")
    ax.set_title("Unstructured 3D FEM & BVH8 + BTM Raytracing")
    ax.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "bench_ultra_multiphysics.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
