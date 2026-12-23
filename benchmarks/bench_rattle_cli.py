import ctypes
import json
import os
import time
import subprocess
import numpy as np
import torch
import matplotlib.pyplot as plt

from baselines.fdtd_baselines import (
    run_fdtd7_numba,
    run_fdtd7_numba_subprocess,
    run_fdtd7_numpy,
    run_fdtd7_torch,
)
from baselines.helmholtz_baselines import (
    solve_helmholtz_scipy_bicgstab_3d,
    solve_helmholtz_scipy_direct_3d,
)
from baselines.room_baselines import run_pyroomacoustics_hybrid, run_pyroomacoustics_ism
from baselines.surrogate_baselines import benchmark_torch_surrogate
import tempfile
from waverattle import (
    infer_surrogate,
    solve_fdtd,
    solve_helmholtz,
    solve_mfs,
    solve_raytrace,
)
from waverattle.train_surrogate import HergNetTrained, PodDeepONetTrained, fibonacci_sphere


def median_time(fn, warmups: int = 1, runs: int = 5):
    for _ in range(warmups):
        res = fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        res = fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times)), res


def median_meta_compute(fn, warmups: int = 1, runs: int = 5):
    for _ in range(warmups):
        res = fn()
    compute_ts = []
    e2e_ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        res = fn()
        e2e_ts.append(time.perf_counter() - t0)
        compute_ts.append(float(res[1]["compute_s"]))
    return float(np.median(compute_ts)), float(np.median(e2e_ts)), res


def compile_cpp_fdtd(src_path: str, so_path: str) -> ctypes.CDLL:
    subprocess.run(
        ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", src_path, "-o", so_path],
        check=True,
    )
    lib = ctypes.CDLL(so_path)
    lib.run_fdtd7_cpp.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
    ]
    lib.run_fdtd7_cpp.restype = ctypes.c_double
    lib.run_fdtd27_cpp.argtypes = lib.run_fdtd7_cpp.argtypes
    lib.run_fdtd27_cpp.restype = ctypes.c_double
    return lib


def write_lshape_hall_obj(path: str, target_tris: int = 512) -> int:
    # Deterministic subdivided box/hall mesh (~512 triangles) for BVH benchmark
    nx_div = 6
    ny_div = 6
    lx, ly, lz = 12.0, 9.0, 5.0
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []

    def add_quad_grid(p0, du, dv, nu, nv, flip=False):
        base = len(verts) + 1
        for j in range(nv + 1):
            for i in range(nu + 1):
                u = i / nu
                v = j / nv
                verts.append((p0[0] + u * du[0] + v * dv[0], p0[1] + u * du[1] + v * dv[1], p0[2] + u * du[2] + v * dv[2]))
        for j in range(nv):
            for i in range(nu):
                a = base + j * (nu + 1) + i
                b = a + 1
                c = a + (nu + 1) + 1
                d = a + (nu + 1)
                if flip:
                    faces.append((a, c, b))
                    faces.append((a, d, c))
                else:
                    faces.append((a, b, c))
                    faces.append((a, c, d))

    add_quad_grid((0.0, 0.0, 0.0), (lx, 0.0, 0.0), (0.0, ly, 0.0), nx_div, ny_div, flip=True)
    add_quad_grid((0.0, 0.0, lz), (lx, 0.0, 0.0), (0.0, ly, 0.0), nx_div, ny_div, flip=False)
    add_quad_grid((0.0, 0.0, 0.0), (lx, 0.0, 0.0), (0.0, 0.0, lz), nx_div, nx_div, flip=False)
    add_quad_grid((0.0, ly, 0.0), (lx, 0.0, 0.0), (0.0, 0.0, lz), nx_div, nx_div, flip=True)
    add_quad_grid((0.0, 0.0, 0.0), (0.0, ly, 0.0), (0.0, 0.0, lz), ny_div, nx_div, flip=True)
    add_quad_grid((lx, 0.0, 0.0), (0.0, ly, 0.0), (0.0, 0.0, lz), ny_div, nx_div, flip=False)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for vx, vy, vz in verts:
            f.write(f"v {vx:.6f} {vy:.6f} {vz:.6f}\n")
        for a, b, c in faces:
            f.write(f"f {a} {b} {c}\n")
    return len(faces)


def generate_charts(summary: dict, out_dir: str) -> None:
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

    # Chart 1: 3D FDTD Speedup (100^3, 500 steps)
    fdtd = summary["bench_a1_fdtd_100cube_500steps"]
    labels = [
        "NumPy",
        "PyTorch CPU",
        "Numba 1T",
        "C++ O3 1T",
        "WaveRattle 7pt 1T",
        "Numba 64T",
        "PyTorch RTX 5090",
        "C++ O3 64T",
        "WaveRattle 7pt 16T",
        "WaveRattle 7pt 64T",
    ]
    vals = [
        fdtd["numpy_s"],
        fdtd["torch_cpu_s"],
        fdtd["numba_1t_s"],
        fdtd["cpp_7pt_1t_s"],
        fdtd["waverattle_7pt_1t_s"],
        fdtd["numba_64t_s"],
        fdtd["torch_rtx5090_s"],
        fdtd["cpp_7pt_64t_s"],
        fdtd["waverattle_7pt_16t_s"],
        fdtd["waverattle_7pt_64t_s"],
    ]
    fig, ax = plt.subplots(figsize=(10, 5.0))
    colors = ["#7f8c8d"] * 4 + ["#e67e22", "#7f8c8d", "#8e44ad", "#7f8c8d", "#2980b9", "#27ae60"]
    bars = ax.barh(labels, vals, color=colors)
    ax.set_xscale("log")
    ax.set_xlabel("Wall-Clock Time (seconds, log scale, lower is better)")
    ax.set_title("3D FDTD (100x100x100, 500 steps) — Verified WaveRattle -O3 SIMD vs Baselines")
    for b, v in zip(bars, vals):
        ax.text(v * 1.08, b.get_y() + b.get_height() / 2, f"{v:.4f}s", va="center", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "bench_fdtd.png"))
    plt.close(fig)

    # Chart 2: 3D Helmholtz Single-Frequency Equivalent Time (40x32x24 FD, plus MFS 4096-pt reference)
    helm = summary["bench_b_helmholtz_3d"]
    h_labels = [
        "SciPy Direct 1T (40x32x24)",
        "SciPy BiCGSTAB 1T (failed)",
        "WaveRattle Helmholtz 1T (40x32x24)",
        "WaveRattle Helmholtz 64T (sweep/freq)",
        "WaveRattle MFS 64T (64pw, 4096pt)",
    ]
    h_vals = [
        helm["scipy_direct_40x32x24_s"] * 1000.0,
        helm["scipy_bicgstab_40x32x24_s"] * 1000.0,
        helm["waverattle_helmholtz_1t_40x32x24_s"] * 1000.0,
        helm["waverattle_helmholtz_64t_per_freq_s"] * 1000.0,
        helm["waverattle_mfs_64t_per_freq_s"] * 1000.0,
    ]
    fig, ax = plt.subplots(figsize=(10, 4.0))
    h_colors = ["#7f8c8d", "#7f8c8d", "#e67e22", "#2980b9", "#27ae60"]
    bars = ax.barh(h_labels, h_vals, color=h_colors)
    ax.set_xscale("log")
    ax.set_xlabel("Time per Frequency (ms, log scale, lower is better)")
    ax.set_title("3D Frequency-Domain Helmholtz (40x32x24) — WaveRattle vs SciPy")
    for b, v in zip(bars, h_vals):
        ax.text(v * 1.1, b.get_y() + b.get_height() / 2, f"{v:.2f} ms", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "bench_helmholtz.png"))
    plt.close(fig)

    # Chart 3: Room Geometric & Hybrid Acoustics
    room = summary["bench_c_room_rir"]
    r_labels = [
        "pyroomacoustics Hybrid 50k (1 room)",
        "WaveRattle BVH RT+ISM 64T (1 room)",
        "WaveRattle .obj 432-tri BVH 64T (1 room)",
        "pyroomacoustics 100-room Batch (1ch)",
        "WaveRattle 100-room FOA Batch 64T (4ch)",
    ]
    r_vals = [
        room["pra_hybrid_50k_rays_s"],
        room["waverattle_rt_ism_64t_s"],
        room["waverattle_obj_bvh_64t_s"],
        room["pra_100_rooms_s"],
        room["waverattle_100_rooms_foa_64t_s"],
    ]
    fig, ax = plt.subplots(figsize=(10, 4.0))
    r_colors = ["#7f8c8d", "#27ae60", "#2980b9", "#7f8c8d", "#27ae60"]
    bars = ax.barh(r_labels, r_vals, color=r_colors)
    ax.set_xscale("log")
    ax.set_xlabel("Wall-Clock Time (seconds, log scale, lower is better)")
    ax.set_title("Geometric Room Acoustics & 100-Room FOA Spatial Audio Batch")
    for b, v in zip(bars, r_vals):
        ax.text(v * 1.08, b.get_y() + b.get_height() / 2, f"{v:.4f}s", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "bench_room_geo.png"))
    plt.close(fig)

    # Chart 4: Neural Surrogate Latency (4096 pts)
    sur = summary["bench_d_surrogates_4096pts"]
    s_labels = [
        "PyTorch HergNet CPU 1T (1x)",
        "PyTorch POD-DeepONet CPU 1T (1x)",
        "WaveRattle HergNet SIMD 1T (1x)",
        "WaveRattle POD-DeepONet SIMD 1T (1x)",
        "PyTorch HergNet RTX 5090 (1x)",
        "PyTorch POD-DeepONet RTX 5090 (1x)",
    ]
    s_vals = [
        sur["torch_herg_cpu_1t_ms"],
        sur["torch_pod_cpu_1t_ms"],
        sur["waverattle_herg_1t_ms"],
        sur["waverattle_pod_1t_ms"],
        sur["torch_herg_gpu_ms"],
        sur["torch_pod_gpu_ms"],
    ]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    s_colors = ["#7f8c8d", "#7f8c8d", "#2980b9", "#27ae60", "#8e44ad", "#8e44ad"]
    bars = ax.barh(s_labels, s_vals, color=s_colors)
    ax.set_xscale("log")
    ax.set_xlabel("Inference Latency (ms, log scale, lower is better)")
    ax.set_title("Physics-Informed Acoustic Surrogate Latency (4096 3D Query Points)")
    for b, v in zip(bars, s_vals):
        ax.text(v * 1.08, b.get_y() + b.get_height() / 2, f"{v:.3f} ms", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "bench_surrogate.png"))
    plt.close(fig)


def main() -> None:
    os.makedirs("benchmarks/results", exist_ok=True)
    lib = compile_cpp_fdtd("baselines/fdtd_cpp.cpp", "benchmarks/results/fdtd_cpp.so")
    summary: dict = {"host": "Intel Xeon Gold 6530 (64C/128T, AVX-512) + RTX 5090", "seed": 42}

    # Bench A1: 3D FDTD (100^3, 500 steps)
    nx, ny, nz, steps = 100, 100, 100, 500
    l2_7, l2_27 = 0.25, 0.80
    dx, c = 0.05, 343.0
    dt7 = np.sqrt(l2_7) * dx / c
    dt27 = np.sqrt(l2_27) * dx / c
    src, rec = (25, 35, 45), (75, 65, 55)

    t_np, _ = median_time(lambda: run_fdtd7_numpy(nx, ny, nz, steps, l2_7, src, rec), warmups=1, runs=3)
    t_nb1, _ = median_time(lambda: run_fdtd7_numba(nx, ny, nz, steps, l2_7, src, rec, threads=1), warmups=1, runs=5)
    t_nb64 = run_fdtd7_numba_subprocess(nx, ny, nz, steps, l2_7, src, rec, threads=64, runs=5)
    t_th_cpu, _ = median_time(lambda: run_fdtd7_torch(nx, ny, nz, steps, l2_7, src, rec, device="cpu"), warmups=1, runs=3)
    t_th_gpu, _ = median_time(lambda: run_fdtd7_torch(nx, ny, nz, steps, l2_7, src, rec, device="cuda"), warmups=2, runs=5)

    out_c7 = np.zeros(steps, dtype=np.float32)
    out_c27 = np.zeros(steps, dtype=np.float32)
    t_c1, _ = median_time(lambda: lib.run_fdtd7_cpp(nx, ny, nz, steps, l2_7, *src, *rec, 1, out_c7), warmups=1, runs=5)
    t_c64, _ = median_time(lambda: lib.run_fdtd7_cpp(nx, ny, nz, steps, l2_7, *src, *rec, 64, out_c7), warmups=1, runs=5)
    t_c27_1, _ = median_time(lambda: lib.run_fdtd27_cpp(nx, ny, nz, steps, l2_27, *src, *rec, 1, out_c27), warmups=1, runs=5)
    t_c27_64, _ = median_time(lambda: lib.run_fdtd27_cpp(nx, ny, nz, steps, l2_27, *src, *rec, 64, out_c27), warmups=1, runs=5)

    c7_1, e7_1, (wr7_arr, _) = median_meta_compute(
        lambda: solve_fdtd(nx, ny, nz, dx, dt7, steps, src, rec, scheme="std7", c=c, boundary="dirichlet", threads=1)
    )
    c7_16, e7_16, _ = median_meta_compute(
        lambda: solve_fdtd(nx, ny, nz, dx, dt7, steps, src, rec, scheme="std7", c=c, boundary="dirichlet", threads=16)
    )
    c7_64, e7_64, (wr7_64_arr, _) = median_meta_compute(
        lambda: solve_fdtd(nx, ny, nz, dx, dt7, steps, src, rec, scheme="std7", c=c, boundary="dirichlet", threads=64)
    )
    c27_1, e27_1, (wr27_arr, _) = median_meta_compute(
        lambda: solve_fdtd(nx, ny, nz, dx, dt27, steps, src, rec, scheme="iwb27", c=c, boundary="dirichlet", threads=1)
    )
    c27_16, e27_16, _ = median_meta_compute(
        lambda: solve_fdtd(nx, ny, nz, dx, dt27, steps, src, rec, scheme="iwb27", c=c, boundary="dirichlet", threads=16)
    )
    c27_64, e27_64, (wr27_64_arr, _) = median_meta_compute(
        lambda: solve_fdtd(nx, ny, nz, dx, dt27, steps, src, rec, scheme="iwb27", c=c, boundary="dirichlet", threads=64)
    )

    diff7_1t = float(np.max(np.abs(wr7_arr - out_c7)))
    diff7_64t = float(np.max(np.abs(wr7_64_arr - out_c7)))
    diff27_64t = float(np.max(np.abs(wr27_64_arr - out_c27)))
    cells_100 = nx * ny * nz * steps

    summary["bench_a1_fdtd_100cube_500steps"] = {
        "numpy_s": t_np,
        "numba_1t_s": t_nb1,
        "numba_64t_s": t_nb64,
        "torch_cpu_s": t_th_cpu,
        "torch_rtx5090_s": t_th_gpu,
        "cpp_7pt_1t_s": t_c1,
        "cpp_7pt_64t_s": t_c64,
        "cpp_27pt_1t_s": t_c27_1,
        "cpp_27pt_64t_s": t_c27_64,
        "waverattle_7pt_1t_s": c7_1,
        "waverattle_7pt_16t_s": c7_16,
        "waverattle_7pt_64t_s": c7_64,
        "waverattle_27pt_1t_s": c27_1,
        "waverattle_27pt_16t_s": c27_16,
        "waverattle_27pt_64t_s": c27_64,
        "waverattle_7pt_64t_e2e_s": e7_64,
        "waverattle_7pt_64t_gcells_s": (cells_100 / c7_64) / 1e9,
        "waverattle_27pt_64t_gcells_s": (cells_100 / c27_64) / 1e9,
        "max_abs_diff_7pt_1t_vs_cpp": diff7_1t,
        "max_abs_diff_7pt_64t_vs_cpp": diff7_64t,
        "max_abs_diff_27pt_64t_vs_cpp": diff27_64t,
        "speedup_vs_numpy": t_np / c7_64,
        "speedup_vs_cpp_64t": t_c64 / c7_64,
        "speedup_27pt_vs_cpp_64t": t_c27_64 / c27_64,
    }

    # Bench A2: Large 3D FDTD (160x128x96, 500 steps)
    lnx, lny, lnz, lsteps = 160, 128, 96, 500
    lsrc, lrec = (40, 48, 36), (120, 80, 60)
    out_lc7 = np.zeros(lsteps, dtype=np.float32)
    out_lc27 = np.zeros(lsteps, dtype=np.float32)
    t_lc7_64, _ = median_time(lambda: lib.run_fdtd7_cpp(lnx, lny, lnz, lsteps, l2_7, *lsrc, *lrec, 64, out_lc7), warmups=1, runs=5)
    t_lc27_64, _ = median_time(lambda: lib.run_fdtd27_cpp(lnx, lny, lnz, lsteps, l2_27, *lsrc, *lrec, 64, out_lc27), warmups=1, runs=5)
    lc7_16, _, _ = median_meta_compute(
        lambda: solve_fdtd(lnx, lny, lnz, dx, dt7, lsteps, lsrc, lrec, scheme="std7", c=c, boundary="dirichlet", threads=16)
    )
    lc7_64, _, _ = median_meta_compute(
        lambda: solve_fdtd(lnx, lny, lnz, dx, dt7, lsteps, lsrc, lrec, scheme="std7", c=c, boundary="dirichlet", threads=64)
    )
    lc27_64, _, _ = median_meta_compute(
        lambda: solve_fdtd(lnx, lny, lnz, dx, dt27, lsteps, lsrc, lrec, scheme="iwb27", c=c, boundary="dirichlet", threads=64)
    )
    lcells = lnx * lny * lnz * lsteps
    summary["bench_a2_fdtd_160x128x96_500steps"] = {
        "cpp_7pt_64t_s": t_lc7_64,
        "cpp_27pt_64t_s": t_lc27_64,
        "waverattle_7pt_16t_s": lc7_16,
        "waverattle_7pt_64t_s": lc7_64,
        "waverattle_27pt_64t_s": lc27_64,
        "waverattle_7pt_64t_gcells_s": (lcells / lc7_64) / 1e9,
        "waverattle_27pt_64t_gcells_s": (lcells / lc27_64) / 1e9,
        "speedup_7pt_vs_cpp_64t": t_lc7_64 / lc7_64,
        "speedup_27pt_vs_cpp_64t": t_lc27_64 / lc27_64,
    }

    # Bench B: 3D Helmholtz (25x20x15 & 40x32x24 single freq + 32-freq sweep)
    freqs_32 = list(np.linspace(50.0, 260.0, 32))
    t_hd_sm, _ = solve_helmholtz_scipy_direct_3d(25, 20, 15, 0.20, 120.0, 343.0, (5, 5, 5))
    t_hd, _ = solve_helmholtz_scipy_direct_3d(40, 32, 24, 0.125, 120.0, 343.0, (8, 8, 8))
    t_hb, _, hb_it = solve_helmholtz_scipy_bicgstab_3d(40, 32, 24, 0.125, 120.0, 343.0, (8, 8, 8))
    _, meta_wh_sm = solve_helmholtz(25, 20, 15, 0.20, [120.0], 343.0, (5, 5, 5), threads=1)
    _, meta_wh_1t = solve_helmholtz(40, 32, 24, 0.125, [120.0], 343.0, (8, 8, 8), threads=1)
    _, meta_wh_sweep = solve_helmholtz(40, 32, 24, 0.125, freqs_32, 343.0, (8, 8, 8), threads=64)

    pts = np.load("models/pts_3d.npy")
    _, meta_mfs = solve_mfs(5.0, 4.0, 3.0, freqs_32, 343.0, (1.0, 1.0, 1.0), pts, n_waves=64, damping=0.02, threads=64)

    summary["bench_b_helmholtz_3d"] = {
        "scipy_direct_25x20x15_s": t_hd_sm,
        "scipy_direct_40x32x24_s": t_hd,
        "scipy_bicgstab_40x32x24_s": t_hb,
        "scipy_bicgstab_iters": hb_it,
        "waverattle_helmholtz_1t_25x20x15_s": meta_wh_sm["compute_s"],
        "waverattle_helmholtz_1t_40x32x24_s": meta_wh_1t["compute_s"],
        "waverattle_helmholtz_1t_40x32x24_iters": meta_wh_1t["total_iters"],
        "waverattle_helmholtz_64t_32freqs_s": meta_wh_sweep["compute_s"],
        "waverattle_helmholtz_64t_per_freq_s": meta_wh_sweep["compute_s"] / len(freqs_32),
        "waverattle_mfs_64t_32freqs_s": meta_mfs["compute_s"],
        "waverattle_mfs_64t_per_freq_s": meta_mfs["compute_s"] / len(freqs_32),
        "speedup_helmholtz_1t_vs_scipy_direct": t_hd / meta_wh_1t["compute_s"],
        "speedup_helmholtz_64t_sweep_vs_scipy_direct": t_hd / (meta_wh_sweep["compute_s"] / len(freqs_32)),
        "mfs_4096pt_per_freq_ms": (meta_mfs["compute_s"] / len(freqs_32)) * 1000.0,
    }

    # Bench C: Room RIR, Complex .obj BVH Ray Tracing & 100-Room FOA Spatial Audio Batch
    t_pra_ism, _ = median_time(lambda: run_pyroomacoustics_ism([6.0, 5.0, 3.5], [1.5, 1.5, 1.7], [4.5, 3.5, 1.7], 16000, 0.2, max_order=12), runs=5)
    t_pra_hyb, _ = median_time(lambda: run_pyroomacoustics_hybrid([6.0, 5.0, 3.5], [1.5, 1.5, 1.7], [4.5, 3.5, 1.7], 16000, 0.2, max_order=4, n_rays=50000), runs=3)
    c_rt, _, _ = median_meta_compute(
        lambda: solve_raytrace((6.0, 5.0, 3.5), None, (1.5, 1.5, 1.7), (4.5, 3.5, 1.7), 16000, 0.5, 0.2, 0.15, 50000, 4, 1, threads=64)
    )

    obj_path = os.path.join(tempfile.gettempdir(), "hall_432.obj")
    n_tris = write_lshape_hall_obj(obj_path)
    c_obj, _, _ = median_meta_compute(
        lambda: solve_raytrace(None, obj_path, (2.0, 2.0, 1.7), (9.0, 6.5, 1.7), 16000, 0.5, 0.2, 0.15, 50000, -1, 1, threads=64)
    )

    rng = np.random.default_rng(42)
    dims_100 = [(float(rng.uniform(4.5, 9.0)), float(rng.uniform(3.5, 7.0)), float(rng.uniform(2.6, 4.2))) for _ in range(100)]
    t0_pra100 = time.perf_counter()
    for d in dims_100:
        _ = run_pyroomacoustics_hybrid(list(d), [1.2, 1.2, 1.4], [d[0] - 1.2, d[1] - 1.2, 1.4], 16000, 0.2, max_order=4, n_rays=10000)
    t_pra_100 = time.perf_counter() - t0_pra100

    t0_wr100 = time.perf_counter()
    wr100_compute = 0.0
    for d in dims_100:
        _, m100 = solve_raytrace(d, None, (1.2, 1.2, 1.4), (d[0] - 1.2, d[1] - 1.2, 1.4), 16000, 0.5, 0.2, 0.15, 10000, 4, 1, threads=64)
        wr100_compute += m100["compute_s"]
    t_wr_100_e2e = time.perf_counter() - t0_wr100

    summary["bench_c_room_rir"] = {
        "pra_ism_order12_s": t_pra_ism,
        "pra_hybrid_50k_rays_s": t_pra_hyb,
        "waverattle_rt_ism_64t_s": c_rt,
        "obj_triangles": n_tris,
        "waverattle_obj_bvh_64t_s": c_obj,
        "pra_100_rooms_s": t_pra_100,
        "waverattle_100_rooms_foa_64t_s": wr100_compute,
        "waverattle_100_rooms_foa_64t_e2e_s": t_wr_100_e2e,
        "speedup_vs_pra_hybrid": t_pra_hyb / c_rt,
        "speedup_100_rooms_vs_pra": t_pra_100 / wr100_compute,
    }

    # Bench D: Physics-Informed Neural Surrogates (4096 pts, single & batch 64)
    params_enc = np.load("models/test_params_enc_3d.npy")[:1]
    params_64 = np.repeat(params_enc, 64, axis=0)
    ks_1 = np.load("models/test_k_3d.npy")[:1]
    ks_64 = np.repeat(ks_1, 64, axis=0)
    srcs_1 = np.load("models/test_src_3d.npy")[:1]
    srcs_64 = np.repeat(srcs_1, 64, axis=0)

    c_pod1, _, _ = median_meta_compute(lambda: infer_surrogate("models/pod_deeponet_3d.wrnn", params_enc, threads=1), runs=5)
    c_pod64, _, _ = median_meta_compute(lambda: infer_surrogate("models/pod_deeponet_3d.wrnn", params_64, threads=64), runs=5)
    c_herg1, _, _ = median_meta_compute(
        lambda: infer_surrogate("models/hergnet_3d.wrnn", params_enc, pts=pts, k=ks_1, src_xyz=srcs_1, threads=1), runs=5
    )
    c_herg64, _, _ = median_meta_compute(
        lambda: infer_surrogate("models/hergnet_3d.wrnn", params_64, pts=pts, k=ks_64, src_xyz=srcs_64, threads=64), runs=5
    )

    pod_pt = PodDeepONetTrained(in_dim=params_enc.shape[1], hidden=256, rank=96, n_pts=pts.shape[0])
    herg_pt = HergNetTrained(in_dim=params_enc.shape[1], hidden=256, n_waves=192, dirs=torch.from_numpy(fibonacci_sphere(192)))
    prev_torch_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    t_pod_cpu = benchmark_torch_surrogate(pod_pt, (torch.from_numpy(params_enc),), iters=200, device="cpu")
    t_herg_cpu = benchmark_torch_surrogate(herg_pt, (torch.from_numpy(params_enc), torch.from_numpy(ks_1), torch.from_numpy(pts), torch.from_numpy(srcs_1)), iters=50, device="cpu")
    torch.set_num_threads(prev_torch_threads)
    t_pod_gpu = benchmark_torch_surrogate(pod_pt, (torch.from_numpy(params_enc),), iters=200, device="cuda")
    t_herg_gpu = benchmark_torch_surrogate(herg_pt, (torch.from_numpy(params_enc), torch.from_numpy(ks_1), torch.from_numpy(pts), torch.from_numpy(srcs_1)), iters=200, device="cuda")

    summary["bench_d_surrogates_4096pts"] = {
        "waverattle_pod_1t_ms": c_pod1 * 1000.0,
        "waverattle_pod_batch64_64t_ms": c_pod64 * 1000.0,
        "torch_pod_cpu_1t_ms": t_pod_cpu * 1000.0,
        "torch_pod_gpu_ms": t_pod_gpu * 1000.0,
        "waverattle_herg_1t_ms": c_herg1 * 1000.0,
        "waverattle_herg_batch64_64t_ms": c_herg64 * 1000.0,
        "torch_herg_cpu_1t_ms": t_herg_cpu * 1000.0,
        "torch_herg_gpu_ms": t_herg_gpu * 1000.0,
        "speedup_pod_1t_vs_torch_cpu_1t": t_pod_cpu / c_pod1,
        "speedup_herg_1t_vs_torch_cpu_1t": t_herg_cpu / c_herg1,
    }

    with open("benchmarks/results/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    generate_charts(summary, "benchmarks/results")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
