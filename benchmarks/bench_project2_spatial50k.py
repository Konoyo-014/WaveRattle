import json
import os
import platform
import shutil
import socket
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import gpuRIR
import h5py
import numpy as np
import pyfqmr
import pygsound
import pyroomacoustics as pra
import scipy.io as sio
import sofar
import soundfile as sf
import trimesh

from waverattle.engine import WaveRattle


REPO_ROOT = Path(__file__).resolve().parents[1]
TAU_ROOT = os.environ.get("TAU_ROOT", str(REPO_ROOT / "data" / "tau_srir"))
TREBLE_ROOT = os.environ.get("TREBLE_ROOT", str(REPO_ROOT / "data" / "treble_demo"))
P1_OUT_ROOT = os.environ.get("P1_OUT_ROOT", str(REPO_ROOT / "benchmarks" / "results" / "project1_hrtf"))
OUT_ROOT = os.environ.get("P2_OUT_ROOT", str(REPO_ROOT / "benchmarks" / "results" / "project2_spatial50k"))
TMP_ROOT = tempfile.gettempdir()
STEAMAUDIO_BIN = os.environ.get("STEAMAUDIO_BIN", shutil.which("steamaudio_bench") or "steamaudio_bench")
STEAMAUDIO_LIB = os.environ.get("STEAMAUDIO_LIB", "")

UNIFIED_N_RAYS = 4096
UNIFIED_MAX_BOUNCES = 48
UNIFIED_REC_RADIUS = 0.45


def make_shoebox_mesh(xmin: float, xmax: float, ymin: float, ymax: float, zmin: float, zmax: float) -> trimesh.Trimesh:
    verts = np.array(
        [
            [xmin, ymin, zmin], [xmax, ymin, zmin], [xmax, ymax, zmin], [xmin, ymax, zmin],
            [xmin, ymin, zmax], [xmax, ymin, zmax], [xmax, ymax, zmax], [xmin, ymax, zmax],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def make_sa203_sloped_mesh() -> trimesh.Trimesh:
    verts = np.array(
        [
            [-7.5, -4.35, 0.0], [7.5, -4.35, 0.0], [7.5, 4.35, 0.0], [-7.5, 4.35, 0.0],
            [-7.5, -4.35, 4.25], [7.5, -4.35, 7.55], [7.5, 4.35, 7.55], [-7.5, 4.35, 4.25],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def compute_edc_db(rir: np.ndarray) -> np.ndarray:
    e = np.cumsum((rir[::-1].astype(np.float64)) ** 2)[::-1]
    e = np.maximum(e, 1e-18)
    return 10.0 * np.log10(e / np.max(e))


def compute_iso3382(rir: np.ndarray, fs: int, align_onset: bool = True) -> dict:
    x = np.asarray(rir, dtype=np.float64).ravel()
    pk = int(np.argmax(np.abs(x)))
    if align_onset:
        onset = max(0, pk - int(0.002 * fs))
        x = x[onset:]
        pk = int(np.argmax(np.abs(x)))
    if len(x) < int(0.12 * fs):
        x = np.pad(x, (0, int(0.12 * fs) - len(x)))

    edc = compute_edc_db(x)
    t = np.arange(len(edc), dtype=np.float64) / fs

    i5 = int(np.argmax(edc <= -5.0))
    i35 = int(np.argmax(edc <= -35.0))
    if i35 > i5 + 5:
        slope, _ = np.polyfit(t[i5:i35], edc[i5:i35], 1)
        rt60 = float(-60.0 / min(slope, -1e-3))
    else:
        i25 = int(np.argmax(edc <= -25.0))
        if i25 > i5 + 5:
            slope, _ = np.polyfit(t[i5:i25], edc[i5:i25], 1)
            rt60 = float(-60.0 / min(slope, -1e-3))
        else:
            rt60 = 0.5

    i10 = int(np.argmax(edc <= -10.0))
    if i10 > 3:
        slope_e, _ = np.polyfit(t[:i10], edc[:i10], 1)
        edt = float(-60.0 / min(slope_e, -1e-3))
    else:
        edt = rt60

    n50 = min(len(x), int(0.050 * fs))
    n80 = min(len(x), int(0.080 * fs))
    n5 = min(len(x), max(1, pk + int(0.004 * fs)))
    e_tot = float(np.sum(x ** 2)) + 1e-18
    e50 = float(np.sum(x[:n50] ** 2))
    e80 = float(np.sum(x[:n80] ** 2))
    e5 = float(np.sum(x[:n5] ** 2))

    c50 = float(10.0 * np.log10(max(e50, 1e-18) / max(e_tot - e50, 1e-18)))
    c80 = float(10.0 * np.log10(max(e80, 1e-18) / max(e_tot - e80, 1e-18)))
    drr = float(10.0 * np.log10(max(e5, 1e-18) / max(e_tot - e5, 1e-18)))

    spec = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    mask = (freqs >= 80.0) & (freqs <= min(8000.0, 0.45 * fs))
    spec_db = 20.0 * np.log10(spec[mask] / (np.median(spec[mask]) + 1e-12) + 1e-6)
    return {
        "rt60": min(rt60, 5.0),
        "edt": min(edt, 5.0),
        "c50": c50,
        "c80": c80,
        "drr": drr,
        "edc_db": edc,
        "spec_db": spec_db,
        "spec_freqs": freqs[mask],
        "pk_idx": pk,
    }


def compare_rir_pair(pred: np.ndarray, ref: np.ndarray, fs: int, align_onset: bool = True) -> dict:
    m_p = compute_iso3382(pred, fs, align_onset=align_onset)
    m_r = compute_iso3382(ref, fs, align_onset=align_onset)
    n_edc = min(len(m_p["edc_db"]), len(m_r["edc_db"]), int(min(m_r["rt60"], 0.8 * len(ref) / fs) * fs))
    edc_mae = float(np.mean(np.abs(m_p["edc_db"][:n_edc] - m_r["edc_db"][:n_edc])))
    sp_p = np.interp(m_r["spec_freqs"], m_p["spec_freqs"], m_p["spec_db"])
    lsd = float(np.sqrt(np.mean((sp_p - m_r["spec_db"]) ** 2)))
    toa_err_ms = float(abs(np.argmax(np.abs(pred)) - np.argmax(np.abs(ref))) / fs * 1000.0)
    return {
        "rt60_err_s": abs(m_p["rt60"] - m_r["rt60"]),
        "rt60_err_pct": abs(m_p["rt60"] - m_r["rt60"]) / max(m_r["rt60"], 0.05) * 100.0,
        "edt_err_s": abs(m_p["edt"] - m_r["edt"]),
        "c50_err_db": abs(m_p["c50"] - m_r["c50"]),
        "c80_err_db": abs(m_p["c80"] - m_r["c80"]),
        "drr_err_db": abs(m_p["drr"] - m_r["drr"]),
        "edc_mae_db": edc_mae,
        "lsd_db": lsd,
        "toa_err_ms": toa_err_ms,
    }


def compute_doa_err_deg(foa_rir: np.ndarray, ref_doa: np.ndarray, src_pos: np.ndarray, rec_pos: np.ndarray, fs: int) -> float:
    # Active intensity around physical direct-sound arrival (fallback to global peak if muted)
    d_est = float(np.linalg.norm(src_pos - rec_pos))
    pk_exp = int(round((d_est / 343.0) * fs))
    n_samp = foa_rir.shape[1]
    pk = pk_exp if 0 <= pk_exp < n_samp else int(np.argmax(np.abs(foa_rir[0])))
    # Check local peak within +/- 5 ms around direct propagation delay
    lo = max(0, pk - int(0.005 * fs))
    hi = min(n_samp, pk + int(0.005 * fs))
    if hi > lo:
        pk = lo + int(np.argmax(np.abs(foa_rir[0, lo:hi])))
    sl = slice(max(0, pk - 4), min(n_samp, pk + 8))
    w = foa_rir[0, sl]
    iv = np.array([
        float(np.sum(w * foa_rir[3, sl])),
        float(np.sum(w * foa_rir[1, sl])),
        float(np.sum(w * foa_rir[2, sl])),
    ])
    iv /= np.linalg.norm(iv) + 1e-12
    return float(np.rad2deg(np.arccos(np.clip(np.dot(iv, ref_doa), -1.0, 1.0))))


def write_obj_plain(path_obj: str, mesh: trimesh.Trimesh) -> None:
    with open(path_obj, "w") as fo:
        for v in mesh.vertices:
            fo.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for f in mesh.faces:
            fo.write(f"f {int(f[0])+1} {int(f[1])+1} {int(f[2])+1}\n")


def run_steamaudio_embree(
    obj_path: str,
    srcs: np.ndarray,
    recs: np.ndarray,
    fs: int,
    dur_s: float,
    n_rays: int,
    bounces: int,
    threads: int,
    abs_3band: tuple[float, float, float],
    scat: float,
    ambi_order: int = 0,
) -> tuple[np.ndarray, float, float]:
    pairs_bin = os.path.join(TMP_ROOT, f"sa_p_{os.getpid()}.bin")
    out_bin = os.path.join(TMP_ROOT, f"sa_o_{os.getpid()}.bin")
    n_pairs = len(srcs)
    n_ch = (ambi_order + 1) ** 2
    with open(pairs_bin, "wb") as f:
        f.write(struct.pack("<i", n_pairs))
        f.write(np.ascontiguousarray(srcs, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(recs, dtype=np.float32).tobytes())
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = STEAMAUDIO_LIB + ":" + env.get("LD_LIBRARY_PATH", "")
    cmd = [
        STEAMAUDIO_BIN,
        obj_path,
        pairs_bin,
        out_bin,
        str(int(fs)),
        f"{dur_s:.4f}",
        str(int(n_rays)),
        str(int(bounces)),
        str(int(threads)),
        f"{abs_3band[0]:.4f},{abs_3band[1]:.4f},{abs_3band[2]:.4f}",
        f"{scat:.4f}",
        str(int(ambi_order)),
        "embree",
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    meta = json.loads(res.stdout.strip().splitlines()[-1])
    n_samp = int(round(dur_s * fs))
    arr = np.fromfile(out_bin, dtype=np.float32).reshape(n_pairs, n_ch, n_samp)
    os.remove(pairs_bin)
    os.remove(out_bin)
    return arr, float(meta["build_s"]), float(meta["sim_s"])


def run_pygsound_pairs(
    obj_path: str,
    srcs: np.ndarray,
    recs: np.ndarray,
    fs: int,
    n_rays: int,
    bounces: int,
    force_abs: float,
    force_scat: float,
    threads: int = 32,
) -> tuple[list[np.ndarray], float]:
    ctx = pygsound.Context()
    ctx.diffuse_count = int(n_rays)
    ctx.specular_count = max(256, int(n_rays // 8))
    ctx.diffuse_depth = int(bounces)
    ctx.specular_depth = min(8, int(bounces))
    ctx.sample_rate = int(fs)
    ctx.threads_count = int(threads)
    ctx.channel_type = pygsound.mono
    scene = pygsound.Scene()
    mesh = pygsound.loadobj(obj_path, float(force_abs), float(force_scat))
    scene.setMesh(mesh)

    # Group by unique receiver to leverage PyGSound native batched computeIR(sources, [listener])
    groups = {}
    for i, r in enumerate(recs):
        rk = tuple(np.round(r, 3))
        groups.setdefault(rk, []).append(i)

    rirs = [None] * len(srcs)
    t0 = time.perf_counter()
    for _, idxs in groups.items():
        s_list = [srcs[i].tolist() for i in idxs]
        r_list = [recs[idxs[0]].tolist()]
        res = scene.computeIR(s_list, r_list, ctx)
        for li, gi in enumerate(idxs):
            rirs[gi] = np.asarray(res["samples"][li][0][0], dtype=np.float64)
    return rirs, time.perf_counter() - t0


def run_pygsound_grid_throughput(
    obj_path: str,
    srcs_u: np.ndarray,
    recs_u: np.ndarray,
    fs: int,
    n_rays: int,
    bounces: int,
    force_abs: float,
    force_scat: float,
    threads: int = 32,
) -> tuple[int, float]:
    ctx = pygsound.Context()
    ctx.diffuse_count = int(n_rays)
    ctx.specular_count = max(256, int(n_rays // 8))
    ctx.diffuse_depth = int(bounces)
    ctx.specular_depth = min(8, int(bounces))
    ctx.sample_rate = int(fs)
    ctx.threads_count = int(threads)
    ctx.channel_type = pygsound.mono
    scene = pygsound.Scene()
    mesh = pygsound.loadobj(obj_path, float(force_abs), float(force_scat))
    scene.setMesh(mesh)
    t0 = time.perf_counter()
    _ = scene.computeIR(srcs_u.tolist(), recs_u.tolist(), ctx)
    dt = time.perf_counter() - t0
    return len(srcs_u) * len(recs_u), dt


def run_gpurir_shoebox(
    room_dim: np.ndarray,
    origin_offset: np.ndarray,
    srcs: np.ndarray,
    recs: np.ndarray,
    fs: int,
    dur_s: float,
    abs_scalar: float,
) -> tuple[np.ndarray, float]:
    beta = [float(np.sqrt(max(1e-4, 1.0 - abs_scalar)))] * 6
    t_diff = min(0.15, float(dur_s))
    nb_img = gpuRIR.t2n(t_diff, room_dim.tolist())
    t0 = time.perf_counter()
    rirs = np.zeros((len(srcs), int(round(dur_s * fs))), dtype=np.float32)
    for i, (s, r) in enumerate(zip(srcs, recs)):
        s_pos = np.clip((s - origin_offset).reshape(1, 3), 0.05, room_dim - 0.05).astype(np.float32)
        r_pos = np.clip((r - origin_offset).reshape(1, 3), 0.05, room_dim - 0.05).astype(np.float32)
        out = gpuRIR.simulateRIR(
            room_dim.tolist(), beta, s_pos, r_pos, nb_img, float(dur_s), float(fs), Tdiff=t_diff, c=343.0
        )
        n_c = min(rirs.shape[1], out.shape[-1])
        rirs[i, :n_c] = out[0, 0, :n_c]
    return rirs, time.perf_counter() - t0


def run_pra_mesh(
    mesh: trimesh.Trimesh,
    srcs: np.ndarray,
    recs: np.ndarray,
    fs: int,
    abs_scalar: float,
    scat: float,
    n_rays: int,
    max_order: int = 3,
) -> tuple[list[np.ndarray], float]:
    v = np.asarray(mesh.vertices, dtype=np.float32)
    f = np.asarray(mesh.faces, dtype=np.int32)
    a_arr = np.array([float(abs_scalar)], dtype=np.float32)
    s_arr = np.array([float(scat)], dtype=np.float32)
    walls = [pra.wall_factory(v[tri].T, a_arr, s_arr, name=f"w{i}") for i, tri in enumerate(f)]
    t0 = time.perf_counter()
    rirs = []
    for s, r in zip(srcs, recs):
        rm = pra.Room(walls, fs=int(fs), max_order=int(max_order), ray_tracing=True, air_absorption=True)
        rm.set_ray_tracing(receiver_radius=UNIFIED_REC_RADIUS, n_rays=int(n_rays), energy_thres=1e-6)
        rm.add_source(s.tolist())
        rm.add_microphone(r.tolist())
        rm.compute_rir()
        rirs.append(np.asarray(rm.rir[0][0], dtype=np.float64))
    return rirs, time.perf_counter() - t0


def estimate_absorption(ref_rirs: list[np.ndarray], fs: int, volume: float, area: float) -> tuple[np.ndarray, np.ndarray]:
    t30s = [compute_iso3382(r, fs, align_onset=True)["rt60"] for r in ref_rirs]
    t30_med = float(np.median(t30s))
    alpha_sab = float(np.clip(0.161 * volume / max(area * t30_med, 1e-3), 0.04, 0.75))
    tilt = np.array([0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.18, 1.25], dtype=np.float64)
    abs_8 = np.clip(alpha_sab * tilt, 0.03, 0.85)
    scat_8 = np.array([0.08, 0.10, 0.15, 0.22, 0.30, 0.38, 0.45, 0.50], dtype=np.float64)
    return abs_8, scat_8


def agg_metrics(rows: list[dict]) -> dict:
    keys = [k for k in rows[0].keys()]
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def bench_tau_srir(eng: WaveRattle) -> dict:
    print("\n[Project 2A] Benchmarking TAU-SRIR_DB real microphone-measured rooms (SC203 & SA203)...")
    mi = sio.loadmat(os.path.join(TAU_ROOT, "measinfo.mat"), squeeze_me=True, struct_as_record=False)["measinfo"]
    rd = sio.loadmat(os.path.join(TAU_ROOT, "rirdata.mat"), squeeze_me=True, struct_as_record=False)["rirdata"]
    fs = int(rd.fs)
    out = {}

    for room_name, mat_file in [("sc203", "rirs_06_sc203.mat"), ("sa203", "rirs_05_sa203.mat")]:
        m_i = [x for x in mi if x.room == room_name][0]
        r_i = [x for x in rd.room if x.name == room_name][0]
        mic_pos = np.asarray(m_i.micPosition, dtype=np.float64)
        if room_name == "sc203":
            mesh = make_shoebox_mesh(-7.4, 7.4, -2.9, 2.9, 0.0, 3.0)
            room_dim = np.array([14.8, 5.8, 3.0])
            origin_off = np.array([-7.4, -2.9, 0.0])
        else:
            mesh = make_sa203_sloped_mesh()
            room_dim = np.array([15.0, 8.7, 5.9])
            origin_off = np.array([-7.5, -4.35, 0.0])

        pairs_src, pairs_rec, ref_foa, ref_doa = [], [], [], []
        with h5py.File(os.path.join(TAU_ROOT, mat_file), "r") as hf:
            foa_ds = hf["rirs"]["foa"]
            nh, nt = foa_ds.shape
            for hi in range(nh):
                for ti in range(nt):
                    arr = hf[foa_ds[hi, ti]][()]
                    doas = np.asarray(r_i.rirs[ti, hi].doa_xyz, dtype=np.float64)
                    for pi in [0, len(arr) // 2]:
                        d_est = 3.2 if room_name == "sc203" else 3.6
                        s_pos = mic_pos + doas[pi] * d_est
                        s_pos[0] = np.clip(s_pos[0], origin_off[0] + 0.5, origin_off[0] + room_dim[0] - 0.5)
                        s_pos[1] = np.clip(s_pos[1], origin_off[1] + 0.5, origin_off[1] + room_dim[1] - 0.5)
                        s_pos[2] = np.clip(s_pos[2], 0.4, 2.5)
                        pairs_src.append(s_pos)
                        pairs_rec.append(mic_pos)
                        ref_foa.append(arr[pi])
                        ref_doa.append(doas[pi])

        srcs = np.asarray(pairs_src, dtype=np.float64)
        recs = np.asarray(pairs_rec, dtype=np.float64)
        cal_idx = list(range(0, len(srcs), 5))
        test_idx = [i for i in range(len(srcs)) if i not in cal_idx][:24]

        cal_rirs = [ref_foa[i][0] for i in cal_idx]
        abs_8, scat_8 = estimate_absorption(cal_rirs, fs, float(mesh.volume), float(mesh.area))
        abs_s = float(np.mean(abs_8))
        scat_s = float(np.mean(scat_8))
        dur_s = ref_foa[0].shape[1] / fs

        obj_path = os.path.join(TMP_ROOT, f"tau_{room_name}.obj")
        write_obj_plain(obj_path, mesh)

        t_srcs, t_recs = srcs[test_idx], recs[test_idx]
        r_omni = [ref_foa[i][0] for i in test_idx]
        r_doas = [ref_doa[i] for i in test_idx]
        v_m = np.asarray(mesh.vertices)
        f_m = np.asarray(mesh.faces)

        solvers = {}
        # 1) WaveRattle (GPU): Unified Hybrid 3D Wave FDTD + BVH-BTM Diffraction (FOA, all 24 pts)
        wr_cu, tm_cu = eng.simulate_room_rirs(
            v_m, f_m, t_srcs, t_recs, fs=fs, duration_s=dur_s,
            mat_abs_8band=abs_8[None, :], mat_scat_8band=scat_8[None, :],
            n_rays=UNIFIED_N_RAYS, max_bounces=UNIFIED_MAX_BOUNCES, rec_radius=UNIFIED_REC_RADIUS,
            ambisonics_order=1, use_gpu=True, threads=64,
        )
        rows_cu = []
        for k in range(len(test_idx)):
            m = compare_rir_pair(wr_cu[k, 0], r_omni[k], fs, align_onset=True)
            m["doa_err_deg"] = compute_doa_err_deg(wr_cu[k], r_doas[k], t_srcs[k], t_recs[k], fs)
            rows_cu.append(m)
        solvers["waverattle_gpu"] = {**agg_metrics(rows_cu), "wall_s": tm_cu["total_s"], "timing": tm_cu}

        # 2) WaveRattle (CPU 64C): Unified Hybrid 3D Wave FDTD + BVH8-BTM Diffraction (FOA, all 24 pts)
        wr_cp, tm_cp = eng.simulate_room_rirs(
            v_m, f_m, t_srcs, t_recs, fs=fs, duration_s=dur_s,
            mat_abs_8band=abs_8[None, :], mat_scat_8band=scat_8[None, :],
            n_rays=UNIFIED_N_RAYS, max_bounces=UNIFIED_MAX_BOUNCES, rec_radius=UNIFIED_REC_RADIUS,
            ambisonics_order=1, use_gpu=False, threads=64,
        )
        rows_cp = []
        for k in range(len(test_idx)):
            m = compare_rir_pair(wr_cp[k, 0], r_omni[k], fs, align_onset=True)
            m["doa_err_deg"] = compute_doa_err_deg(wr_cp[k], r_doas[k], t_srcs[k], t_recs[k], fs)
            rows_cp.append(m)
        solvers["waverattle_cpu_64c"] = {**agg_metrics(rows_cp), "wall_s": tm_cp["total_s"], "timing": tm_cp}

        # 3) Steam Audio v4.8.1 (Embree v4.04 64C, Direct+Reflections, FOA, all 24 pts)
        sa_rirs, sa_b, sa_s = run_steamaudio_embree(
            obj_path, t_srcs, t_recs, fs, dur_s, UNIFIED_N_RAYS, UNIFIED_MAX_BOUNCES, 64,
            (float(np.mean(abs_8[:3])), float(np.mean(abs_8[3:5])), float(np.mean(abs_8[5:]))),
            scat_s, ambi_order=1,
        )
        rows_sa = []
        for k in range(len(test_idx)):
            m = compare_rir_pair(sa_rirs[k, 0], r_omni[k], fs, align_onset=True)
            m["doa_err_deg"] = compute_doa_err_deg(sa_rirs[k], r_doas[k], t_srcs[k], t_recs[k], fs)
            rows_sa.append(m)
        solvers["steam_audio_embree_64c"] = {**agg_metrics(rows_sa), "wall_s": sa_b + sa_s}

        # 4) PyGSound 0.3 (_forceabsorp/_forcescatter, 32C batched, all 24 pts)
        pg_rirs, pg_dt = run_pygsound_pairs(obj_path, t_srcs, t_recs, fs, UNIFIED_N_RAYS, UNIFIED_MAX_BOUNCES, abs_s, scat_s, threads=32)
        solvers["pygsound_32c"] = {
            **agg_metrics([compare_rir_pair(pg_rirs[k], r_omni[k], fs, align_onset=True) for k in range(len(test_idx))]),
            "wall_s": pg_dt,
        }

        # 5) pyroomacoustics 0.11.1 (ISM3 + RT, all 24 pts)
        pra_rirs, pra_dt = run_pra_mesh(mesh, t_srcs, t_recs, fs, abs_s, scat_s, UNIFIED_N_RAYS, max_order=3)
        solvers["pyroomacoustics"] = {
            **agg_metrics([compare_rir_pair(pra_rirs[k], r_omni[k], fs, align_onset=True) for k in range(len(test_idx))]),
            "wall_s": pra_dt,
        }

        # 6) gpuRIR (shoebox, official Tdiff=0.15s, all 24 pts)
        gr_rirs, gr_dt = run_gpurir_shoebox(room_dim, origin_off, t_srcs, t_recs, fs, dur_s, abs_s)
        solvers["gpurir_shoebox"] = {
            **agg_metrics([compare_rir_pair(gr_rirs[k], r_omni[k], fs, align_onset=True) for k in range(len(test_idx))]),
            "wall_s": gr_dt,
        }

        out[room_name] = {
            "n_test_rirs": len(test_idx),
            "abs_8band": abs_8.tolist(),
            "scat_8band": scat_8.tolist(),
            "solvers": solvers,
        }
        print(
            f"  {room_name}: WR_GPU RT60={solvers['waverattle_gpu']['rt60_err_pct']:.1f}% DOA={solvers['waverattle_gpu']['doa_err_deg']:.2f}deg | "
            f"WR_CPU RT60={solvers['waverattle_cpu_64c']['rt60_err_pct']:.1f}% DOA={solvers['waverattle_cpu_64c']['doa_err_deg']:.2f}deg | "
            f"SA RT60={solvers['steam_audio_embree_64c']['rt60_err_pct']:.1f}% DOA={solvers['steam_audio_embree_64c']['doa_err_deg']:.2f}deg | "
            f"PyGSound RT60={solvers['pygsound_32c']['rt60_err_pct']:.1f}% | PRA RT60={solvers['pyroomacoustics']['rt60_err_pct']:.1f}%"
        )
    return out


def bench_50k_rooms_and_throughput(eng: WaveRattle) -> dict:
    print("\n[Project 2B & 2C] Benchmarking Complex Furnished Rooms & 50,000-RIR Throughput...")
    manifest = json.load(open(os.path.join(TREBLE_ROOT, "manifest.json")))
    out_2b = {}
    mesh_office = None
    obj_office = os.path.join(TMP_ROOT, "Office_54k.obj")

    for r_entry in manifest["rooms"]:
        r_key = r_entry["room_key"]
        if "Office" not in r_key and "Apartments" not in r_key:
            continue
        raw_obj = os.path.join(TREBLE_ROOT, r_entry["mesh_obj"])
        mesh = trimesh.load(raw_obj, force="mesh")
        if "Apartments" in r_key:
            simp = pyfqmr.Simplify()
            simp.setMesh(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32))
            simp.simplify_mesh(target_count=50000, aggressiveness=7, preserve_border=False, verbose=False)
            v, f, _ = simp.getMesh()
            mesh = trimesh.Trimesh(vertices=v, faces=f, process=True)
        if "Office" in r_key:
            mesh_office = mesh

        samples = list(r_entry["samples"].values())
        cal_s = samples[:8]
        test_s = samples[8:56]
        cal_rirs = [sf.read(os.path.join(TREBLE_ROOT, s["wav_rel"]))[0] for s in cal_s]
        fs = int(sf.read(os.path.join(TREBLE_ROOT, cal_s[0]["wav_rel"]))[1])
        dur_s = len(cal_rirs[0]) / fs
        vol_est = float(mesh.volume) if mesh.volume > 0 else float(np.prod(mesh.bounds[1] - mesh.bounds[0]) * 0.6)
        abs_8, scat_8 = estimate_absorption(cal_rirs, fs, vol_est, float(mesh.area))
        abs_s = float(np.mean(abs_8))
        scat_s = float(np.mean(scat_8))

        obj_tmp = obj_office if "Office" in r_key else os.path.join(TMP_ROOT, "Apartments_129k.obj")
        write_obj_plain(obj_tmp, mesh)

        t_srcs = np.array([s["source_xyz"] for s in test_s], dtype=np.float64)
        t_recs = np.array([s["receiver_xyz"] for s in test_s], dtype=np.float64)
        r_wavs = [sf.read(os.path.join(TREBLE_ROOT, s["wav_rel"]))[0] for s in test_s]

        tris_v = np.asarray(mesh.vertices, dtype=np.float64)[np.asarray(mesh.faces, dtype=np.int32)]
        tv0, te1, te2 = tris_v[:, 0, :], tris_v[:, 1, :] - tris_v[:, 0, :], tris_v[:, 2, :] - tris_v[:, 0, :]
        is_los = []
        for s_p, r_p in zip(t_srcs, t_recs):
            d_vec = r_p - s_p
            dist = float(np.linalg.norm(d_vec))
            d_u = d_vec / max(dist, 1e-12)
            pvec = np.cross(d_u[None, :], te2)
            det = np.einsum("ij,ij->i", te1, pvec)
            valid = np.abs(det) > 1e-9
            inv_det = np.zeros_like(det)
            inv_det[valid] = 1.0 / det[valid]
            tvec = s_p[None, :] - tv0
            u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
            qvec = np.cross(tvec, te1)
            v_c = np.einsum("ij,j->i", qvec, d_u) * inv_det
            t_hit = np.einsum("ij,ij->i", te2, qvec) * inv_det
            blocked = bool(np.any(valid & (u >= 0.0) & (v_c >= 0.0) & (u + v_c <= 1.0) & (t_hit > 0.05) & (t_hit < dist - 0.05)))
            is_los.append(not blocked)
        is_los = np.array(is_los, dtype=bool)

        v_m = np.asarray(mesh.vertices)
        f_m = np.asarray(mesh.faces)
        bmin, bmax = mesh.bounds
        r_dim = bmax - bmin
        solvers = {}

        # 1) WaveRattle (GPU) — Unified Hybrid Wave + BVH-BTM
        wr_cu, tm_cu = eng.simulate_room_rirs(
            v_m, f_m, t_srcs, t_recs, fs=fs, duration_s=dur_s,
            mat_abs_8band=abs_8[None, :], mat_scat_8band=scat_8[None, :],
            n_rays=UNIFIED_N_RAYS, max_bounces=UNIFIED_MAX_BOUNCES, rec_radius=UNIFIED_REC_RADIUS,
            ambisonics_order=0, use_gpu=True, threads=64,
        )
        rows = [compare_rir_pair(wr_cu[k, 0], r_wavs[k], fs, align_onset=False) for k in range(len(test_s))]
        solvers["waverattle_gpu"] = {
            **agg_metrics(rows),
            "wall_s": tm_cu["total_s"],
            "nlos_drr_err_db": float(np.mean([rows[i]["drr_err_db"] for i in range(len(rows)) if not is_los[i]])) if np.any(~is_los) else None,
        }

        # 2) WaveRattle (CPU 64C) — Unified Hybrid Wave + BVH8-BTM
        wr_cp, tm_cp = eng.simulate_room_rirs(
            v_m, f_m, t_srcs, t_recs, fs=fs, duration_s=dur_s,
            mat_abs_8band=abs_8[None, :], mat_scat_8band=scat_8[None, :],
            n_rays=UNIFIED_N_RAYS, max_bounces=UNIFIED_MAX_BOUNCES, rec_radius=UNIFIED_REC_RADIUS,
            ambisonics_order=0, use_gpu=False, threads=64,
        )
        rows = [compare_rir_pair(wr_cp[k, 0], r_wavs[k], fs, align_onset=False) for k in range(len(test_s))]
        solvers["waverattle_cpu_64c"] = {
            **agg_metrics(rows),
            "wall_s": tm_cp["total_s"],
            "nlos_drr_err_db": float(np.mean([rows[i]["drr_err_db"] for i in range(len(rows)) if not is_los[i]])) if np.any(~is_los) else None,
        }

        # 3) Steam Audio v4.8.1 (Embree v4.04 64C, Direct+Reflections)
        sa_rirs, sa_b, sa_s = run_steamaudio_embree(
            obj_tmp, t_srcs, t_recs, fs, dur_s, UNIFIED_N_RAYS, UNIFIED_MAX_BOUNCES, 64,
            (float(np.mean(abs_8[:3])), float(np.mean(abs_8[3:5])), float(np.mean(abs_8[5:]))),
            scat_s, ambi_order=0,
        )
        rows = [compare_rir_pair(sa_rirs[k, 0], r_wavs[k], fs, align_onset=False) for k in range(len(test_s))]
        solvers["steam_audio_embree_64c"] = {
            **agg_metrics(rows),
            "wall_s": sa_b + sa_s,
            "nlos_drr_err_db": float(np.mean([rows[i]["drr_err_db"] for i in range(len(rows)) if not is_los[i]])) if np.any(~is_los) else None,
        }

        # 4) PyGSound 0.3 (_forceabsorp/_forcescatter, 32C batched)
        pg_rirs, pg_dt = run_pygsound_pairs(obj_tmp, t_srcs, t_recs, fs, UNIFIED_N_RAYS, UNIFIED_MAX_BOUNCES, abs_s, scat_s, threads=32)
        rows = [compare_rir_pair(pg_rirs[k], r_wavs[k], fs, align_onset=False) for k in range(len(test_s))]
        solvers["pygsound_32c"] = {
            **agg_metrics(rows),
            "wall_s": pg_dt,
            "nlos_drr_err_db": float(np.mean([rows[i]["drr_err_db"] for i in range(len(rows)) if not is_los[i]])) if np.any(~is_los) else None,
        }

        # 5) pyroomacoustics 0.11.1 (max_order=0, RT on first 16 test points to avoid long CPU run)
        n_pra = 16
        pra_rirs, pra_dt = run_pra_mesh(mesh, t_srcs[:n_pra], t_recs[:n_pra], fs, abs_s, scat_s, UNIFIED_N_RAYS, max_order=0)
        rows_p = [compare_rir_pair(pra_rirs[k], r_wavs[k], fs, align_onset=False) for k in range(n_pra)]
        solvers["pyroomacoustics_rt"] = {
            **agg_metrics(rows_p),
            "wall_s": pra_dt,
            "n_eval": n_pra,
        }

        # 6) gpuRIR (6-wall shoebox only)
        gr_rirs, gr_dt = run_gpurir_shoebox(r_dim, bmin, t_srcs, t_recs, fs, dur_s, abs_s)
        rows = [compare_rir_pair(gr_rirs[k], r_wavs[k], fs, align_onset=False) for k in range(len(test_s))]
        solvers["gpurir_shoebox"] = {
            **agg_metrics(rows),
            "wall_s": gr_dt,
            "nlos_drr_err_db": float(np.mean([rows[i]["drr_err_db"] for i in range(len(rows)) if not is_los[i]])) if np.any(~is_los) else None,
        }

        if "Apartments" in r_key:
            np.savez_compressed(
                os.path.join(OUT_ROOT, "apartments_sample_rirs.npz"),
                fs=fs,
                ref_rir=r_wavs[0],
                wr_cuda_rir=wr_cu[0, 0],
                sa_rir=sa_rirs[0, 0],
                gr_rir=gr_rirs[0],
                verts=v_m,
                faces=f_m,
            )

        out_2b[r_key] = {
            "faces": int(len(mesh.faces)),
            "n_los": int(np.sum(is_los)),
            "n_nlos": int(np.sum(~is_los)),
            "solvers": solvers,
        }
        print(
            f"  {r_key} ({len(mesh.faces)} tris): WR_GPU RT60={solvers['waverattle_gpu']['rt60_err_pct']:.1f}% TOA={solvers['waverattle_gpu']['toa_err_ms']:.2f}ms | "
            f"SA RT60={solvers['steam_audio_embree_64c']['rt60_err_pct']:.1f}% TOA={solvers['steam_audio_embree_64c']['toa_err_ms']:.2f}ms | "
            f"PyGSound RT60={solvers['pygsound_32c']['rt60_err_pct']:.1f}% | PRA RT60={solvers['pyroomacoustics_rt']['rt60_err_pct']:.1f}%"
        )

    # 2C: 50,000-RIR Throughput on Native 54,784-tri Office_idx_2 (100 unique sources x 500 unique receivers)
    print("\n[Project 2C] Running 50,000-RIR throughput benchmark (full audio waveforms, unified n_rays=4096)...")
    bmin, bmax = mesh_office.bounds
    rng = np.random.default_rng(42)
    margin = np.array([0.4, 0.4, 0.3])
    # Use interior coordinates bounded inside Office_idx_2 volume
    u_srcs_100 = rng.uniform(bmin + margin, bmax - margin, size=(100, 3))
    u_recs_500 = rng.uniform(bmin + margin, bmax - margin, size=(500, 3))
    # Build (50,000, 3) grid arrays: 100 sources x 500 receivers
    s_grid = np.repeat(u_srcs_100, 500, axis=0)
    r_grid = np.tile(u_recs_500, (100, 1))
    v_off = np.asarray(mesh_office.vertices)
    f_off = np.asarray(mesh_office.faces)
    ma_def = np.full((1, 8), 0.20, dtype=np.float32)
    ms_def = np.full((1, 8), 0.20, dtype=np.float32)

    # 1) WaveRattle (GPU) — FULL 50,000 end-to-end Hybrid 3D Wave FDTD + BVH-BTM audio RIRs
    _, tm_cu_50k = eng.simulate_room_rirs(
        v_off, f_off, s_grid, r_grid, fs=22050, duration_s=1.0,
        mat_abs_8band=ma_def, mat_scat_8band=ms_def,
        n_rays=UNIFIED_N_RAYS, max_bounces=UNIFIED_MAX_BOUNCES, rec_radius=UNIFIED_REC_RADIUS,
        ambisonics_order=0, use_gpu=True, threads=64,
    )
    dt_cu_50k = tm_cu_50k["total_s"]
    print(f"  WR_GPU (50,000 FULL Hybrid RIRs): {dt_cu_50k:.2f}s ({50000.0/dt_cu_50k:.1f} RIR/s) | breakdown={tm_cu_50k}")

    # 2) WaveRattle (CPU 64C) — timed 1,000 (10 src x 100 rec) Hybrid Wave + BVH8-BTM audio RIRs
    s_1k = np.repeat(u_srcs_100[:10], 100, axis=0)
    r_1k = np.tile(u_recs_500[:100], (10, 1))
    _, tm_cp_1k = eng.simulate_room_rirs(
        v_off, f_off, s_1k, r_1k, fs=22050, duration_s=1.0,
        mat_abs_8band=ma_def, mat_scat_8band=ms_def,
        n_rays=UNIFIED_N_RAYS, max_bounces=UNIFIED_MAX_BOUNCES, rec_radius=UNIFIED_REC_RADIUS,
        ambisonics_order=0, use_gpu=False, threads=64,
    )
    dt_cp_1k = tm_cp_1k["total_s"]
    print(f"  WR_CPU_64C (1,000 Hybrid RIRs): {dt_cp_1k:.2f}s ({1000.0/dt_cp_1k:.1f} RIR/s)")

    # 3) Steam Audio v4.8.1 (Embree 64C, Direct+Reflections, batched) — timed 500 (50 src x 10 rec)
    s_500 = np.repeat(u_srcs_100[:50], 10, axis=0)
    r_500 = np.tile(u_recs_500[:10], (50, 1))
    _, sa_b, sa_s_500 = run_steamaudio_embree(
        obj_office, s_500, r_500, 22050, 1.0, UNIFIED_N_RAYS, UNIFIED_MAX_BOUNCES, 64, (0.2, 0.2, 0.2), 0.2, ambi_order=0
    )
    print(f"  Steam Audio Embree 64C (500 RIRs): sim={sa_s_500:.2f}s ({500.0/sa_s_500:.1f} RIR/s), build={sa_b:.3f}s")

    # 4) PyGSound 0.3 (_forceabsorp/_forcescatter, 32C batched) — timed 250 (10 src x 25 rec)
    n_pg, dt_pg = run_pygsound_grid_throughput(obj_office, u_srcs_100[:10], u_recs_500[:25], 22050, UNIFIED_N_RAYS, UNIFIED_MAX_BOUNCES, 0.2, 0.2, threads=32)
    print(f"  PyGSound 32C batched ({n_pg} RIRs): {dt_pg:.2f}s ({n_pg/dt_pg:.1f} RIR/s)")

    # 5) pyroomacoustics 0.11.1 (max_order=0, RT) — timed 10 valid interior pairs
    manifest_off = [r for r in manifest["rooms"] if "Office" in r["room_key"]][0]
    s_off = list(manifest_off["samples"].values())
    pra_s = np.array([x["source_xyz"] for x in s_off[:10]], dtype=np.float64)
    pra_r = np.array([x["receiver_xyz"] for x in s_off[:10]], dtype=np.float64)
    _, dt_pra_10 = run_pra_mesh(mesh_office, pra_s, pra_r, 22050, 0.2, 0.2, UNIFIED_N_RAYS, max_order=0)
    print(f"  pyroomacoustics RT (10 RIRs): {dt_pra_10:.2f}s ({10.0/dt_pra_10:.2f} RIR/s)")

    # 6) gpuRIR (6-wall shoebox only, 50 batches x 10 src x 100 rec = 50,000 RIRs)
    beta_gr = [float(np.sqrt(max(1e-4, 1.0 - 0.2)))] * 6
    nb_img_gr = gpuRIR.t2n(0.15, (bmax - bmin).tolist())
    t0 = time.perf_counter()
    for b_i in range(50):
        sb = np.clip((u_srcs_100[b_i * 2 : b_i * 2 + 10] - bmin), 0.05, (bmax - bmin) - 0.05).astype(np.float32)
        if len(sb) < 10:
            sb = np.clip((u_srcs_100[-10:] - bmin), 0.05, (bmax - bmin) - 0.05).astype(np.float32)
        rb = np.clip((u_recs_500[b_i * 10 : b_i * 10 + 100] - bmin), 0.05, (bmax - bmin) - 0.05).astype(np.float32)
        if len(rb) < 100:
            rb = np.clip((u_recs_500[-100:] - bmin), 0.05, (bmax - bmin) - 0.05).astype(np.float32)
        _ = gpuRIR.simulateRIR((bmax - bmin).tolist(), beta_gr, sb, rb, nb_img_gr, 1.0, 22050.0, Tdiff=0.15, c=343.0)
    gr_dt_50k = time.perf_counter() - t0
    print(f"  gpuRIR shoebox-only (50,000 RIRs): {gr_dt_50k:.2f}s ({50000.0/gr_dt_50k:.1f} RIR/s)")

    throughput = {
        "n_tris": int(len(mesh_office.faces)),
        "bvh_build_s": tm_cu_50k["build_s"],
        "n_rays": UNIFIED_N_RAYS,
        "max_bounces": UNIFIED_MAX_BOUNCES,
        "waverattle_gpu_50k_s": dt_cu_50k,
        "waverattle_gpu_rirs_per_s": 50000.0 / dt_cu_50k,
        "waverattle_gpu_timing": tm_cu_50k,
        "waverattle_cpu_64c_1k_s": dt_cp_1k,
        "waverattle_cpu_64c_rirs_per_s": 1000.0 / dt_cp_1k,
        "waverattle_cpu_64c_proj_50k_s": dt_cp_1k * 50.0,
        "steam_audio_embree_64c_500_s": sa_s_500,
        "steam_audio_embree_64c_build_s": sa_b,
        "steam_audio_embree_64c_rirs_per_s": 500.0 / sa_s_500,
        "steam_audio_embree_64c_proj_50k_s": sa_s_500 * 100.0,
        "pygsound_32c_250_s": dt_pg,
        "pygsound_32c_rirs_per_s": n_pg / dt_pg,
        "pygsound_32c_proj_50k_s": (dt_pg / n_pg) * 50000.0,
        "pyroomacoustics_rt_10_s": dt_pra_10,
        "pyroomacoustics_rt_rirs_per_s": 10.0 / dt_pra_10,
        "pyroomacoustics_rt_proj_50k_s": (dt_pra_10 / 10.0) * 50000.0,
        "gpurir_shoebox_50k_s": gr_dt_50k,
        "gpurir_shoebox_rirs_per_s": 50000.0 / gr_dt_50k,
    }

    # Triangle-count scaling sweep (12, 500, 2000, 10000, 54784 tris) with preserve_border=False
    print("\n[Project 2C] Running triangle-count scaling sweep (12..54.8k tris)...")
    tri_scaling = []
    s_sc = np.repeat(u_srcs_100[:10], 20, axis=0)
    r_sc = np.tile(u_recs_500[:20], (10, 1))
    for n_tri in [12, 500, 2000, 10000, 54784]:
        if n_tri == 12:
            m_sc = make_shoebox_mesh(bmin[0], bmax[0], bmin[1], bmax[1], bmin[2], bmax[2])
        elif n_tri == 54784:
            m_sc = mesh_office
        else:
            simp = pyfqmr.Simplify()
            simp.setMesh(np.asarray(mesh_office.vertices, dtype=np.float64), np.asarray(mesh_office.faces, dtype=np.int32))
            simp.simplify_mesh(target_count=n_tri, aggressiveness=7, preserve_border=False, verbose=False)
            v_s, f_s, _ = simp.getMesh()
            m_sc = trimesh.Trimesh(vertices=v_s, faces=f_s, process=True)

        obj_sc = os.path.join(TMP_ROOT, f"sc_{n_tri}.obj")
        write_obj_plain(obj_sc, m_sc)
        v_t, f_t = np.asarray(m_sc.vertices), np.asarray(m_sc.faces)
        _, tm_c = eng.simulate_room_rirs(
            v_t, f_t, s_sc, r_sc, fs=22050, duration_s=1.0,
            mat_abs_8band=ma_def, mat_scat_8band=ms_def,
            n_rays=UNIFIED_N_RAYS, max_bounces=UNIFIED_MAX_BOUNCES, rec_radius=UNIFIED_REC_RADIUS,
            ambisonics_order=0, use_gpu=True, threads=64,
        )
        _, tm_p = eng.simulate_room_rirs(
            v_t, f_t, s_sc, r_sc, fs=22050, duration_s=1.0,
            mat_abs_8band=ma_def, mat_scat_8band=ms_def,
            n_rays=UNIFIED_N_RAYS, max_bounces=UNIFIED_MAX_BOUNCES, rec_radius=UNIFIED_REC_RADIUS,
            ambisonics_order=0, use_gpu=False, threads=64,
        )
        _, _, dt_sa = run_steamaudio_embree(obj_sc, s_sc, r_sc, 22050, 1.0, UNIFIED_N_RAYS, UNIFIED_MAX_BOUNCES, 64, (0.2, 0.2, 0.2), 0.2, ambi_order=0)
        n_pg_s, dt_pg_s = run_pygsound_grid_throughput(obj_sc, u_srcs_100[:5], u_recs_500[:10], 22050, UNIFIED_N_RAYS, UNIFIED_MAX_BOUNCES, 0.2, 0.2, threads=32)
        try:
            _, dt_pr_s = run_pra_mesh(m_sc, pra_s[:5], pra_r[:5], 22050, 0.2, 0.2, UNIFIED_N_RAYS, max_order=0)
            pra_rate = 5.0 / dt_pr_s
        except Exception as e:
            print(f"    PRA scaling skipped at n_tri={n_tri}: {e}")
            pra_rate = None
        row = {
            "target_tris": n_tri,
            "actual_tris": int(len(m_sc.faces)),
            "waverattle_gpu_rirs_per_s": 200.0 / tm_c["total_s"],
            "waverattle_cpu_64c_rirs_per_s": 200.0 / tm_p["total_s"],
            "steam_audio_embree_64c_rirs_per_s": 200.0 / dt_sa,
            "pygsound_32c_rirs_per_s": n_pg_s / dt_pg_s,
            "pyroomacoustics_rt_rirs_per_s": pra_rate,
        }
        tri_scaling.append(row)
        print(" ", row)

    return {"2b_50k_rooms": out_2b, "2c_throughput_50k": throughput, "2c_tri_scaling": tri_scaling}


def bench_unified_brir(eng: WaveRattle) -> dict:
    print("\n[Project 2D] Synthesizing Unified Ear + Room Personalized Binaural BRIR...")
    sofa_path = os.path.join(P1_OUT_ROOT, "pp1_waverattle_cuda.sofa")
    if not os.path.exists(sofa_path):
        return {"status": "skipped_missing_pp1_sofa"}
    hrtf = sofar.read_sofa(sofa_path)
    fs = int(hrtf.Data_SamplingRate)
    pos = np.asarray(hrtf.SourcePosition, dtype=np.float64)
    az = np.deg2rad(pos[:, 0])
    el = np.deg2rad(pos[:, 1])
    y_mat = np.stack([
        np.ones_like(az),
        np.cos(el) * np.sin(az),
        np.sin(el),
        np.cos(el) * np.cos(az),
    ], axis=1)
    dec = np.linalg.pinv(y_mat)

    manifest = json.load(open(os.path.join(TREBLE_ROOT, "manifest.json")))
    off_entry = [r for r in manifest["rooms"] if "Office" in r["room_key"]][0]
    s0 = list(off_entry["samples"].values())[0]
    off_obj = os.path.join(TREBLE_ROOT, off_entry["mesh_obj"])
    mesh = trimesh.load(off_obj, force="mesh")
    src = np.array([s0["source_xyz"]], dtype=np.float64)
    rec = np.array([s0["receiver_xyz"]], dtype=np.float64)
    foa, _ = eng.simulate_room_rirs(
        np.asarray(mesh.vertices), np.asarray(mesh.faces), src, rec,
        fs=fs, duration_s=0.9, n_rays=UNIFIED_N_RAYS, max_bounces=UNIFIED_MAX_BOUNCES,
        ambisonics_order=1, use_gpu=True, threads=64,
    )
    foa_rir = foa[0]
    spk_sigs = dec.T @ foa_rir
    hrir_l = np.asarray(hrtf.Data_IR[:, 0, :], dtype=np.float64)
    hrir_r = np.asarray(hrtf.Data_IR[:, 1, :], dtype=np.float64)
    n_fft = 1 << int(np.ceil(np.log2(spk_sigs.shape[1] + hrir_l.shape[1])))
    brir_l = np.fft.irfft(np.sum(np.fft.rfft(spk_sigs, n=n_fft, axis=1) * np.fft.rfft(hrir_l, n=n_fft, axis=1), axis=0), n=n_fft)
    brir_r = np.fft.irfft(np.sum(np.fft.rfft(spk_sigs, n=n_fft, axis=1) * np.fft.rfft(hrir_r, n=n_fft, axis=1), axis=0), n=n_fft)
    peak = max(float(np.max(np.abs(brir_l))), float(np.max(np.abs(brir_r))), 1e-12)
    brir = np.stack([brir_l / peak * 0.9, brir_r / peak * 0.9], axis=1).astype(np.float32)
    wav_path = os.path.join(OUT_ROOT, "waverattle_personalized_brir.wav")
    sf.write(wav_path, brir, fs)
    ml = compute_iso3382(brir[:, 0], fs, align_onset=True)
    mr = compute_iso3382(brir[:, 1], fs, align_onset=True)
    ild = float(20.0 * np.log10((np.sqrt(np.mean(brir[:, 0] ** 2)) + 1e-12) / (np.sqrt(np.mean(brir[:, 1] ** 2)) + 1e-12)))
    return {"wav_path": wav_path, "fs": fs, "rt60_l_s": ml["rt60"], "rt60_r_s": mr["rt60"], "ild_db": ild}


def main() -> None:
    os.makedirs(OUT_ROOT, exist_ok=True)
    os.makedirs(TMP_ROOT, exist_ok=True)
    with WaveRattle() as eng:
        res_2a = bench_tau_srir(eng)
        res_2bc = bench_50k_rooms_and_throughput(eng)
        res_2d = bench_unified_brir(eng)
    summary = {
        "hardware": {
            "host": socket.gethostname(),
            "gpu": f"GPU {os.environ.get('WAVERATTLE_GPU_ID', '0')}",
            "cpu": platform.processor() or platform.machine(),
        },
        "unified_setting": {
            "waverattle": f"Hybrid 3D Wave FDTD (<350Hz) + 8-band BVH Raytracing ({UNIFIED_N_RAYS} rays, {UNIFIED_MAX_BOUNCES} bounces) + Convex-Wedge BTM Diffraction + Full Audio RIR",
            "steam_audio": f"v4.8.1 Embree v4.04 64C, Direct+Reflections, batched ({UNIFIED_N_RAYS} rays, {UNIFIED_MAX_BOUNCES} bounces)",
            "pygsound": f"0.3 _forceabsorp/_forcescatter, 32C batched ({UNIFIED_N_RAYS} rays, {UNIFIED_MAX_BOUNCES} bounces)",
            "pyroomacoustics": f"0.11.1 ISM3+RT on 12-tri rooms, RT-only (max_order=0) on complex meshes ({UNIFIED_N_RAYS} rays)",
        },
        "2a_tau_srir": res_2a,
        **res_2bc,
        "2d_unified_brir": res_2d,
    }
    out_json = os.path.join(OUT_ROOT, "project2_summary.json")
    with open(out_json, "w") as jf:
        json.dump(summary, jf, indent=2)
    print("\n[Project 2] DONE! Summary written to", out_json)


if __name__ == "__main__":
    main()
