import csv
import json
import os
import platform
import re
import resource
import shutil
import socket
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import bempp_cl.api
import bempp_cl.core.singular_assembler as _bempp_sa
from bempp_cl.core import dispatcher as _bempp_disp
import numpy as np
import pyfqmr
import sofar
import trimesh
from scipy.signal import butter, sosfiltfilt
from scipy.special import eval_legendre, spherical_jn, spherical_yn

from waverattle.engine import WaveRattle


def mie_point_source_hrtf_exact(ka: float, kr: float, cos_theta: np.ndarray, n_terms: int = 32) -> np.ndarray:
    p_tot = np.zeros_like(cos_theta, dtype=np.complex128)
    for n in range(n_terms):
        dhn_a = spherical_jn(n, ka, derivative=True) + 1j * spherical_yn(n, ka, derivative=True)
        hn_r = spherical_jn(n, kr) + 1j * spherical_yn(n, kr)
        p_tot += (2 * n + 1) * (hn_r / dhn_a) * eval_legendre(n, cos_theta)
    return -(kr * np.exp(-1j * kr) / (ka ** 2)) * p_tot


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = os.environ.get("HUTUBS_ROOT", str(REPO_ROOT / "data" / "hutubs"))
OUT_ROOT = os.environ.get(
    "P1_OUT_ROOT",
    str(REPO_ROOT / "benchmarks" / "results" / "project1_hrtf"),
)
TMP_ROOT = tempfile.gettempdir()
NUMCALC_BIN = os.environ.get("NUMCALC_BIN", shutil.which("NumCalc") or "NumCalc")

SUBJECTS = ["pp1", "pp3", "pp12", "pp16"]
FREQS_100 = np.arange(160.0, 16001.0, 160.0, dtype=np.float64)
SUBSET_10_IDX = np.array([0, 4, 9, 19, 31, 43, 55, 68, 81, 99], dtype=np.int64)
C_SOUND = 343.0
RHO_AIR = 1.21
FS_HRTF = 44100.0
N_IR = 256
R_EVAL = 1.47


def sph_to_cart_hutubs(az_deg: np.ndarray, el_deg: np.ndarray, r: np.ndarray) -> np.ndarray:
    az = np.deg2rad(az_deg)
    el = np.deg2rad(el_deg)
    x = r * np.cos(el) * np.cos(az)
    y = r * np.cos(el) * np.sin(az)
    z = r * np.sin(el)
    return np.stack([x, y, z], axis=-1).astype(np.float64)


def fix_outward_normals(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    if mesh.volume < 0:
        mesh.invert()
    trimesh.repair.fix_normals(mesh)
    return mesh


def prepare_hutubs_mesh(subject: str, target_faces: int = 14000) -> dict:
    raw_path = os.path.join(DATA_ROOT, "3D head meshes", f"{subject}_3DheadMesh.ply")
    raw = trimesh.load(raw_path, force="mesh")
    raw = fix_outward_normals(raw)

    simp = pyfqmr.Simplify()
    simp.setMesh(np.asarray(raw.vertices, dtype=np.float64), np.asarray(raw.faces, dtype=np.int32))
    simp.simplify_mesh(target_count=int(target_faces), aggressiveness=5, preserve_border=True, verbose=False)
    v, f, _ = simp.getMesh()
    dec = trimesh.Trimesh(vertices=v, faces=f, process=True)
    dec = fix_outward_normals(dec)
    if not dec.is_watertight:
        trimesh.repair.fill_holes(dec)
        dec = fix_outward_normals(dec)

    cens = dec.triangles_center
    norms = dec.face_normals
    areas = dec.area_faces
    anthro_csv = os.path.join(DATA_ROOT, "Antrhopometric measures", "AntrhopometricMeasures.csv")
    with open(anthro_csv, "r") as af:
        hw_map = {f"pp{r[0]}": float(r[1]) / 200.0 for r in list(csv.reader(af))[1:] if r}
    hw = hw_map.get(subject, 0.075)
    ear_faces = {}
    for side, sgn in [("L", 1.0), ("R", -1.0)]:
        mask = (
            (sgn * norms[:, 1] > 0.65)
            & (np.abs(cens[:, 0]) < 0.025)
            & (np.abs(cens[:, 2]) < 0.025)
            & (sgn * cens[:, 1] > 0.050)
            & (areas >= 1e-6)
        )
        cands = np.where(mask)[0]
        if len(cands) == 0:
            mask = (
                (sgn * norms[:, 1] > 0.55)
                & (np.abs(cens[:, 0]) < 0.030)
                & (np.abs(cens[:, 2]) < 0.030)
                & (sgn * cens[:, 1] > 0.045)
                & (areas >= 3e-7)
            )
            cands = np.where(mask)[0]
        target = np.array([0.0, sgn * hw, 0.0])
        idx = int(cands[np.argmin(np.linalg.norm(cens[cands] - target[None, :], axis=1))])
        ear_faces[side] = idx

    edges = dec.edges_unique_length
    pinna_mask = (np.abs(cens[:, 1]) > 0.060) & (np.abs(cens[:, 0]) < 0.045) & (np.abs(cens[:, 2]) < 0.045)
    pinna_verts = np.unique(dec.faces[pinna_mask])
    v_pinna = np.isin(dec.edges_unique[:, 0], pinna_verts) & np.isin(dec.edges_unique[:, 1], pinna_verts)
    pinna_edge_mm = float(np.mean(edges[v_pinna]) * 1000.0) if np.any(v_pinna) else float(np.mean(edges) * 1000.0)
    cran_edge_mm = float(np.mean(edges[~v_pinna]) * 1000.0) if np.any(~v_pinna) else float(np.mean(edges) * 1000.0)

    return {
        "raw_faces": int(len(raw.faces)),
        "raw_watertight": bool(raw.is_watertight),
        "mesh": dec,
        "faces": int(len(dec.faces)),
        "verts": int(len(dec.vertices)),
        "watertight": bool(dec.is_watertight),
        "volume_m3": float(dec.volume),
        "pinna_edge_mm": pinna_edge_mm,
        "cranium_edge_mm": cran_edge_mm,
        "left_face": ear_faces["L"],
        "right_face": ear_faces["R"],
        "left_xyz": cens[ear_faces["L"]].tolist(),
        "right_xyz": cens[ear_faces["R"]].tolist(),
    }


def write_numcalc_job(
    work_dir: str,
    verts: np.ndarray,
    faces: np.ndarray,
    eval_pts: np.ndarray,
    src_face: int,
    freqs: np.ndarray,
) -> None:
    obj_dir = os.path.join(work_dir, "ObjectMeshes", "Head")
    grid_dir = os.path.join(work_dir, "EvaluationGrids", "Eval")
    src_dir = os.path.join(work_dir, "source_1")
    os.makedirs(obj_dir, exist_ok=True)
    os.makedirs(grid_dir, exist_ok=True)
    os.makedirs(src_dir, exist_ok=True)

    with open(os.path.join(obj_dir, "Nodes.txt"), "w") as f:
        f.write(f"{len(verts)}\n")
        for i, v in enumerate(verts):
            f.write(f"{i} {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

    with open(os.path.join(obj_dir, "Elements.txt"), "w") as f:
        f.write(f"{len(faces)}\n")
        for i, tri in enumerate(faces):
            f.write(f"{i} {int(tri[0])} {int(tri[1])} {int(tri[2])} 0 0 0\n")

    n_ev = len(eval_pts)
    with open(os.path.join(grid_dir, "Nodes.txt"), "w") as f:
        f.write(f"{n_ev}\n")
        for i, p in enumerate(eval_pts):
            f.write(f"{300000 + i} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")

    n_ev_tris = max(1, (n_ev + 2) // 3)
    with open(os.path.join(grid_dir, "Elements.txt"), "w") as f:
        f.write(f"{n_ev_tris}\n")
        for i in range(n_ev_tris):
            a = 300000 + min(3 * i, n_ev - 1)
            b = 300000 + min(3 * i + 1, n_ev - 1)
            c = 300000 + min(3 * i + 2, n_ev - 1)
            f.write(f"{300000 + i} {a} {b} {c} 2 0 1\n")

    nf = len(freqs)
    with open(os.path.join(src_dir, "NC.inp"), "w") as f:
        f.write("##-------------------------------------------\n")
        f.write("Mesh2HRTF 1.0.0\n##\nWaveRattle Benchmark\n##\n")
        f.write("## Controlparameter I\n0 0 0 0 7 0\n##\n")
        f.write(f"## Controlparameter II\n1 {nf} 0.000001 0.00e+00 1 0 0\n##\n")
        f.write(f"## Load Frequency Curve\n0 {nf + 1}\n")
        f.write("0.000000 0.000000e+00 0.0\n")
        for idx, fr in enumerate(freqs, start=1):
            f.write(f"{idx * 1e-6:.6f} {fr:.6e} 0.0\n")
        f.write("##\n## 1. Main Parameters I\n")
        f.write(f"2 {len(faces) + n_ev_tris} {len(verts) + n_ev} 0 0 2 1 4 0\n")
        f.write("##\n## 2. Main Parameters II\n0 0 0 0.0000e+00 0 0 0\n")
        f.write("##\n## 3. Main Parameters III\n0 0 0 0\n")
        f.write("##\n## 4. Main Parameters IV\n")
        f.write(f"{C_SOUND:.1f} {RHO_AIR:.4e} 1.0 0.0e+00 0.0e+00 0.0e+00 0.0e+00\n")
        f.write("##\nNODES\n../ObjectMeshes/Head/Nodes.txt\n../EvaluationGrids/Eval/Nodes.txt\n")
        f.write("##\nELEMENTS\n../ObjectMeshes/Head/Elements.txt\n../EvaluationGrids/Eval/Elements.txt\n")
        f.write("##\nBOUNDARY\n")
        f.write(f"ELEM {src_face} TO {src_face} VELO 1.0 -1 0.0 -1\n")
        f.write("RETU\n##\nPOST PROCESS\n##\nEND\n")


def _run_numcalc_worker(args: tuple[str, int, int]) -> None:
    src_dir, istart, iend = args
    subprocess.run(
        [NUMCALC_BIN, "-istart", str(istart), "-iend", str(iend), "-nitermax", "500", "-adapt_fmmlength"],
        cwd=src_dir,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )


def run_numcalc_solve(
    verts: np.ndarray,
    faces: np.ndarray,
    eval_pts: np.ndarray,
    src_face: int,
    freqs: np.ndarray,
    n_workers: int = 1,
) -> tuple[np.ndarray, float]:
    job_dir = os.path.join(TMP_ROOT, f"nc_{int(time.time()*1e6)}_{os.getpid()}")
    os.makedirs(job_dir, exist_ok=True)
    try:
        write_numcalc_job(job_dir, verts, faces, eval_pts, src_face, freqs)
        src_dir = os.path.join(job_dir, "source_1")
        nf = len(freqs)
        t0 = time.perf_counter()
        if n_workers <= 1 or nf == 1:
            _run_numcalc_worker((src_dir, 1, nf))
        else:
            w = min(n_workers, nf)
            chunks = np.array_split(np.arange(1, nf + 1), w)
            tasks = [(src_dir, int(ch[0]), int(ch[-1])) for ch in chunks if len(ch) > 0]
            with ProcessPoolExecutor(max_workers=w) as ex:
                list(ex.map(_run_numcalc_worker, tasks))
        elapsed = time.perf_counter() - t0

        areas = trimesh.Trimesh(vertices=verts, faces=faces, process=False).area_faces
        area_s = float(areas[src_face])
        src_center = np.mean(verts[faces[src_face]], axis=0)
        p_out = np.zeros((nf, len(eval_pts)), dtype=np.complex128)
        for i in range(nf):
            p_path = os.path.join(src_dir, "be.out", f"be.{i+1}", "pEvalGrid")
            with open(p_path, "r") as pf:
                lines = pf.readlines()[3:]
            vals = np.array([[float(x) for x in ln.split()[1:3]] for ln in lines[:len(eval_pts)]], dtype=np.float64)
            p_raw = vals[:, 0] + 1j * vals[:, 1]
            k = 2.0 * np.pi * freqs[i] / C_SOUND
            r_ref = np.linalg.norm(eval_pts, axis=1)
            # NumCalc uses exp(+iwt) -> conjugate to match exp(-iwt) and normalize by origin monopole p_ref
            p_conj = np.conj(p_raw)
            p_ref = -(1j * k * RHO_AIR * C_SOUND * area_s) * np.exp(1j * k * r_ref) / (4.0 * np.pi * r_ref)
            p_out[i] = p_conj / p_ref
        return p_out, elapsed
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)


_BEMPP_OCL_INIT = False


def _init_bempp_opencl_gpu() -> None:
    global _BEMPP_OCL_INIT
    if _BEMPP_OCL_INIT:
        return
    orig_sing = _bempp_disp.singular_assembler_dispatcher

    def _sing_numba(dev_iface, *args):
        return orig_sing("numba", *args)

    _bempp_disp.singular_assembler_dispatcher = _sing_numba
    _bempp_sa.singular_assembler_dispatcher = _sing_numba
    bempp_cl.api.DEFAULT_DEVICE_INTERFACE = "opencl"
    bempp_cl.api.BOUNDARY_OPERATOR_DEVICE_TYPE = "gpu"
    bempp_cl.api.POTENTIAL_OPERATOR_DEVICE_TYPE = "gpu"
    bempp_cl.api.GLOBAL_PARAMETERS.quadrature.regular = 3
    _BEMPP_OCL_INIT = True


def run_bempp_solve(
    verts: np.ndarray,
    faces: np.ndarray,
    eval_pts: np.ndarray,
    src_face: int,
    freqs: np.ndarray,
) -> tuple[np.ndarray, float]:
    _init_bempp_opencl_gpu()
    # Warm up OpenCL/Numba kernels on tiny 80-tri sphere before timed solve
    warm = trimesh.creation.icosphere(subdivisions=1, radius=0.08)
    wg = bempp_cl.api.Grid(np.asarray(warm.vertices, dtype=np.float64).T, np.asarray(warm.faces, dtype=np.int32).T)
    ws1 = bempp_cl.api.function_space(wg, "P", 1)
    ws0 = bempp_cl.api.function_space(wg, "DP", 0)
    _ = bempp_cl.api.operators.boundary.helmholtz.double_layer(ws1, ws1, ws1, 10.0).weak_form()
    _ = bempp_cl.api.operators.boundary.helmholtz.hypersingular(ws1, ws1, ws1, 10.0).weak_form()
    _ = bempp_cl.api.operators.boundary.helmholtz.single_layer(ws0, ws1, ws1, 10.0).weak_form()

    grid = bempp_cl.api.Grid(verts.T, faces.T)
    sp1 = bempp_cl.api.function_space(grid, "P", 1)
    sp0 = bempp_cl.api.function_space(grid, "DP", 0)
    nf = len(freqs)
    n_ev = len(eval_pts)
    p_out = np.zeros((nf, n_ev), dtype=np.complex128)
    areas = trimesh.Trimesh(vertices=verts, faces=faces, process=False).area_faces
    area_s = float(areas[src_face])

    t0 = time.perf_counter()
    for fi, freq in enumerate(freqs):
        k = 2.0 * np.pi * float(freq) / C_SOUND
        eta = 1j / k
        ident = bempp_cl.api.operators.boundary.sparse.identity(sp1, sp1, sp1)
        dlp = bempp_cl.api.operators.boundary.helmholtz.double_layer(sp1, sp1, sp1, k)
        hyp = bempp_cl.api.operators.boundary.helmholtz.hypersingular(sp1, sp1, sp1, k)
        slp = bempp_cl.api.operators.boundary.helmholtz.single_layer(sp0, sp1, sp1, k)
        adlp = bempp_cl.api.operators.boundary.helmholtz.adjoint_double_layer(sp0, sp1, sp1, k)
        id_01 = bempp_cl.api.operators.boundary.sparse.identity(sp0, sp1, sp1)

        lhs = 0.5 * ident - dlp + eta * hyp
        rhs_op = -(slp + eta * (0.5 * id_01 + adlp))

        q_c = np.zeros(sp0.global_dof_count, dtype=np.complex128)
        q_c[src_face] = 1j * k * RHO_AIR * C_SOUND
        q_grid = bempp_cl.api.GridFunction(sp0, coefficients=q_c)

        rhs_gf = rhs_op * q_grid
        p_surf, _ = bempp_cl.api.linalg.gmres(lhs, rhs_gf, tol=1e-4, restart=80, maxiter=400)

        slp_pot = bempp_cl.api.operators.potential.helmholtz.single_layer(sp0, eval_pts.T, k)
        dlp_pot = bempp_cl.api.operators.potential.helmholtz.double_layer(sp1, eval_pts.T, k)
        p_ev = (dlp_pot * p_surf - slp_pot * q_grid).ravel()
        r_ref = np.linalg.norm(eval_pts, axis=1)
        p_ref = -(1j * k * RHO_AIR * C_SOUND * area_s) * np.exp(1j * k * r_ref) / (4.0 * np.pi * r_ref)
        p_out[fi] = p_ev / p_ref
    elapsed = time.perf_counter() - t0
    return p_out, elapsed


def hrtf_to_hrir(hrtf: np.ndarray, freqs: np.ndarray, n_ir: int = N_IR, fs: float = FS_HRTF) -> np.ndarray:
    # Physics exp(-iwt) -> conjugate to match numpy.fft.irfft exp(+iwt) convention
    hrtf_dsp = np.conj(hrtf)
    n_dirs = hrtf_dsp.shape[0]
    n_fft = n_ir
    freqs_fft = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    spec = np.zeros((n_dirs, len(freqs_fft)), dtype=np.complex128)
    for d in range(n_dirs):
        re_i = np.interp(freqs_fft, freqs, np.real(hrtf_dsp[d]), left=1.0, right=np.real(hrtf_dsp[d, -1]))
        im_i = np.interp(freqs_fft, freqs, np.imag(hrtf_dsp[d]), left=0.0, right=0.0)
        # Apply gentle Tukey roll-off above 16 kHz up to Nyquist
        roll = np.ones_like(freqs_fft)
        hi = freqs_fft > 16000.0
        roll[hi] = 0.5 * (1.0 + np.cos(np.pi * (freqs_fft[hi] - 16000.0) / (0.5 * fs - 16000.0)))
        spec[d] = (re_i + 1j * im_i) * roll
        spec[d, 0] = 1.0 + 0j
        spec[d, -1] = np.real(spec[d, -1]) + 0j
    ir = np.fft.irfft(spec, n=n_fft, axis=1)
    # Circular shift so causal impulse sits around sample 40 (matching HUTUBS causal window)
    ir = np.roll(ir, 40, axis=1)
    return ir


def compute_itd_us(ir_l: np.ndarray, ir_r: np.ndarray, fs: float = FS_HRTF) -> np.ndarray:
    sos = butter(4, 3000.0, btype="low", fs=fs, output="sos")
    l_lp = sosfiltfilt(sos, ir_l, axis=1)
    r_lp = sosfiltfilt(sos, ir_r, axis=1)
    up = 10
    n_up = l_lp.shape[1] * up
    itds = np.zeros(l_lp.shape[0], dtype=np.float64)
    for i in range(l_lp.shape[0]):
        lf = np.fft.rfft(l_lp[i])
        rf = np.fft.rfft(r_lp[i])
        cc = np.fft.irfft(lf * np.conj(rf), n=n_up)
        pk = int(np.argmax(cc))
        if pk > n_up // 2:
            pk -= n_up
        itds[i] = (pk / (fs * up)) * 1e6
    return itds


def compute_metrics(
    h_pred_l: np.ndarray,
    h_pred_r: np.ndarray,
    ir_ref_l: np.ndarray,
    ir_ref_r: np.ndarray,
    dirs_sph: np.ndarray,
    freqs: np.ndarray,
    ref_label: str,
) -> dict:
    # Reference spectrum from measured/simulated IR (256 samples @ 44.1 kHz)
    n_fft = ir_ref_l.shape[1]
    freqs_fft = np.fft.rfftfreq(n_fft, d=1.0 / FS_HRTF)
    ref_spec_l = np.fft.rfft(ir_ref_l, axis=1)
    ref_spec_r = np.fft.rfft(ir_ref_r, axis=1)

    # Interpolate reference spectrum onto exact BEM frequency grid (160..16000 Hz)
    ref_l_on_f = np.zeros_like(h_pred_l)
    ref_r_on_f = np.zeros_like(h_pred_r)
    for d in range(len(dirs_sph)):
        ref_l_on_f[d] = np.interp(freqs, freqs_fft, np.abs(ref_spec_l[d]))
        ref_r_on_f[d] = np.interp(freqs, freqs_fft, np.abs(ref_spec_r[d]))

    # Remove global scalar microphone/transducer gain offset (mean across all dirs & 500Hz-4kHz)
    band_cal = (freqs >= 500.0) & (freqs <= 4000.0)
    pred_mag_l = np.abs(h_pred_l)
    pred_mag_r = np.abs(h_pred_r)
    ref_mag_l = np.abs(ref_l_on_f)
    ref_mag_r = np.abs(ref_r_on_f)

    gain_l = np.median(ref_mag_l[:, band_cal]) / max(np.median(pred_mag_l[:, band_cal]), 1e-12)
    gain_r = np.median(ref_mag_r[:, band_cal]) / max(np.median(pred_mag_r[:, band_cal]), 1e-12)

    db_pred_l = 20.0 * np.log10(np.maximum(pred_mag_l * gain_l, 1e-6))
    db_pred_r = 20.0 * np.log10(np.maximum(pred_mag_r * gain_r, 1e-6))
    db_ref_l = 20.0 * np.log10(np.maximum(ref_mag_l, 1e-6))
    db_ref_r = 20.0 * np.log10(np.maximum(ref_mag_r, 1e-6))

    bb_mask = (freqs >= 200.0) & (freqs <= 16000.0)
    pinna_mask = (freqs >= 4000.0) & (freqs <= 14000.0)

    sd_bb = 0.5 * (
        np.sqrt(np.mean((db_pred_l[:, bb_mask] - db_ref_l[:, bb_mask]) ** 2, axis=1))
        + np.sqrt(np.mean((db_pred_r[:, bb_mask] - db_ref_r[:, bb_mask]) ** 2, axis=1))
    )
    sd_pinna = 0.5 * (
        np.sqrt(np.mean((db_pred_l[:, pinna_mask] - db_ref_l[:, pinna_mask]) ** 2, axis=1))
        + np.sqrt(np.mean((db_pred_r[:, pinna_mask] - db_ref_r[:, pinna_mask]) ** 2, axis=1))
    )

    ild_pred = db_pred_l - db_pred_r
    ild_ref = db_ref_l - db_ref_r
    ild_bb_mae = float(np.mean(np.abs(ild_pred[:, bb_mask] - ild_ref[:, bb_mask])))
    ild_hf_mae = float(np.mean(np.abs(ild_pred[:, pinna_mask] - ild_ref[:, pinna_mask])))

    ir_pred_l = hrtf_to_hrir(h_pred_l, freqs)
    ir_pred_r = hrtf_to_hrir(h_pred_r, freqs)
    itd_pred = compute_itd_us(ir_pred_l, ir_pred_r)
    itd_ref = compute_itd_us(ir_ref_l, ir_ref_r)
    itd_err = np.abs(itd_pred - itd_ref)
    horiz_mask = np.abs(dirs_sph[:, 1]) < 5.0

    # Median plane (az ~ 0 or 180) N1 notch (5-10 kHz) and N2 notch (9-15 kHz)
    med_idx = int(np.argmin(np.abs(dirs_sph[:, 0]) + np.abs(dirs_sph[:, 1])))
    n1_band = (freqs >= 5000.0) & (freqs <= 10000.0)
    n2_band = (freqs >= 9500.0) & (freqs <= 15500.0)
    f_n1_pred = float(freqs[n1_band][np.argmin(db_pred_l[med_idx, n1_band])]) / 1000.0
    f_n1_ref = float(freqs[n1_band][np.argmin(db_ref_l[med_idx, n1_band])]) / 1000.0
    f_n2_pred = float(freqs[n2_band][np.argmin(db_pred_l[med_idx, n2_band])]) / 1000.0
    f_n2_ref = float(freqs[n2_band][np.argmin(db_ref_l[med_idx, n2_band])]) / 1000.0

    return {
        "ref_label": ref_label,
        "sd_broadband_db": float(np.mean(sd_bb)),
        "sd_pinna_4_14k_db": float(np.mean(sd_pinna)),
        "itd_full_mae_us": float(np.mean(itd_err)),
        "itd_horiz_mae_us": float(np.mean(itd_err[horiz_mask])) if np.any(horiz_mask) else float(np.mean(itd_err)),
        "ild_broadband_mae_db": ild_bb_mae,
        "ild_hf_4_14k_mae_db": ild_hf_mae,
        "n1_notch_pred_khz": f_n1_pred,
        "n1_notch_ref_khz": f_n1_ref,
        "n2_notch_pred_khz": f_n2_pred,
        "n2_notch_ref_khz": f_n2_ref,
    }


def export_vtk_surface(path: str, verts: np.ndarray, faces: np.ndarray, scalars: dict[str, np.ndarray]) -> None:
    with open(path, "w") as f:
        f.write("# vtk DataFile Version 3.0\nWaveRattle Pinna Surface Pressure\nASCII\nDATASET POLYDATA\n")
        f.write(f"POINTS {len(verts)} float\n")
        for v in verts:
            f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        f.write(f"POLYGONS {len(faces)} {len(faces) * 4}\n")
        for tri in faces:
            f.write(f"3 {int(tri[0])} {int(tri[1])} {int(tri[2])}\n")
        f.write(f"CELL_DATA {len(faces)}\n")
        for name, arr in scalars.items():
            f.write(f"SCALARS {name} float 1\nLOOKUP_TABLE default\n")
            for val in arr:
                f.write(f"{float(val):.6e}\n")


def run_analytical_sphere(eng: WaveRattle) -> dict:
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.0875)
    verts = np.asarray(sphere.vertices, dtype=np.float64)
    faces = np.asarray(sphere.faces, dtype=np.int32)
    cens = sphere.triangles_center
    l_face = int(np.argmin(np.linalg.norm(cens - np.array([0.005, 0.0875, 0.005]), axis=1)))
    r_face = int(np.argmin(np.linalg.norm(cens - np.array([0.005, -0.0875, 0.005]), axis=1)))

    az = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    eval_pts = np.stack([1.47 * np.cos(az), 1.47 * np.sin(az), np.zeros_like(az)], axis=1)
    freqs = np.array([500.0, 1000.0, 2000.0, 4000.0, 6000.0, 8000.0, 10000.0, 12000.0])

    ear_l = cens[l_face] / np.linalg.norm(cens[l_face])
    cos_th_l = (eval_pts / 1.47) @ ear_l
    mie_l = np.zeros((len(freqs), len(eval_pts)), dtype=np.complex128)
    for fi, fr in enumerate(freqs):
        k = 2.0 * np.pi * fr / C_SOUND
        mie_l[fi] = mie_point_source_hrtf_exact(k * 0.0875, k * 1.47, cos_th_l)

    res = {}
    t0 = time.perf_counter()
    p_cu, _, _, _ = eng.bem_hrtf(
        verts, faces, freqs, src_tri_groups=[[l_face], [r_face]], eval_pts=eval_pts,
        c=C_SOUND, rho=RHO_AIR, velocity_mode=True, ref_center=(0.0, 0.0, 0.0),
        normalize_hrtf=True, tol=1e-4, max_iter=200, use_gpu=True, threads=64,
    )
    res["waverattle_cuda"] = {
        "wall_s": time.perf_counter() - t0,
        "sd_vs_mie_db": float(np.sqrt(np.mean((20.0 * np.log10(np.maximum(np.abs(p_cu[:, 0]), 1e-6)) - 20.0 * np.log10(np.maximum(np.abs(mie_l), 1e-6))) ** 2))),
    }
    t0 = time.perf_counter()
    p_cpu, _, _, _ = eng.bem_hrtf(
        verts, faces, freqs, src_tri_groups=[[l_face], [r_face]], eval_pts=eval_pts,
        c=C_SOUND, rho=RHO_AIR, velocity_mode=True, ref_center=(0.0, 0.0, 0.0),
        normalize_hrtf=True, tol=1e-4, max_iter=200, use_gpu=False, threads=64,
    )
    res["waverattle_cpu"] = {
        "wall_s": time.perf_counter() - t0,
        "sd_vs_mie_db": float(np.sqrt(np.mean((20.0 * np.log10(np.maximum(np.abs(p_cpu[:, 0]), 1e-6)) - 20.0 * np.log10(np.maximum(np.abs(mie_l), 1e-6))) ** 2))),
    }
    p_nc, dt_nc = run_numcalc_solve(verts, faces, eval_pts, l_face, freqs, n_workers=8)
    res["numcalc_64core"] = {
        "wall_s": dt_nc,
        "sd_vs_mie_db": float(np.sqrt(np.mean((20.0 * np.log10(np.abs(p_nc) + 1e-12) - 20.0 * np.log10(np.abs(mie_l) + 1e-12)) ** 2))),
    }
    # Bempp-cl OpenCL A800 GPU (singular integrals via Numba)
    p_bm, dt_bm = run_bempp_solve(verts, faces, eval_pts, l_face, freqs)
    res["bempp_cl_opencl_gpu"] = {
        "wall_s": dt_bm,
        "s_per_freq": dt_bm / len(freqs),
        "sd_vs_mie_db": float(np.sqrt(np.mean((20.0 * np.log10(np.abs(p_bm) + 1e-12) - 20.0 * np.log10(np.abs(mie_l) + 1e-12)) ** 2))),
    }
    return res


def main() -> None:
    import sys

    os.makedirs(OUT_ROOT, exist_ok=True)
    os.makedirs(TMP_ROOT, exist_ok=True)
    with WaveRattle() as eng:
        if "--sphere-only" in sys.argv:
            res = run_analytical_sphere(eng)
            print("SPHERE_ONLY_RESULT:", json.dumps(res, indent=2))
            return
        _run_all(eng)


def _run_all(eng: WaveRattle) -> None:

    summary = {
        "hardware": {
            "host": socket.gethostname(),
            "gpu": f"GPU {os.environ.get('WAVERATTLE_GPU_ID', '0')}",
            "cpu": platform.processor() or platform.machine(),
        },
        "freqs_hz": FREQS_100.tolist(),
        "subset_10_freqs_hz": FREQS_100[SUBSET_10_IDX].tolist(),
        "subjects": {},
        "mesh_scaling": [],
    }

    print("[Project 1] Running Analytical Rigid Sphere (5,120 tris) cross-check...")
    summary["analytical_sphere"] = run_analytical_sphere(eng)
    print("  Sphere results:", summary["analytical_sphere"])

    for s_idx, sub in enumerate(SUBJECTS):
        print(f"\n[Project 1] Processing HUTUBS {sub} ({s_idx+1}/{len(SUBJECTS)})...")
        m_info = prepare_hutubs_mesh(sub, target_faces=14000)
        mesh = m_info["mesh"]
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        l_face = m_info["left_face"]
        r_face = m_info["right_face"]

        sm = sofar.read_sofa(os.path.join(DATA_ROOT, "HRIRs", f"{sub}_HRIRs_measured.sofa"))
        ss = sofar.read_sofa(os.path.join(DATA_ROOT, "HRIRs", f"{sub}_HRIRs_simulated.sofa"))
        dirs_sph = np.asarray(sm.SourcePosition, dtype=np.float64)
        eval_pts = sph_to_cart_hutubs(dirs_sph[:, 0], dirs_sph[:, 1], dirs_sph[:, 2])

        # Nearest-neighbor map from 440 measured dirs to 1730 simulated dirs
        sim_pts = sph_to_cart_hutubs(ss.SourcePosition[:, 0], ss.SourcePosition[:, 1], ss.SourcePosition[:, 2])
        u_meas = eval_pts / np.linalg.norm(eval_pts, axis=1, keepdims=True)
        u_sim = sim_pts / np.linalg.norm(sim_pts, axis=1, keepdims=True)
        dots = np.clip(u_meas @ u_sim.T, -1.0, 1.0)
        nn_idx = np.argmax(dots, axis=1)
        nn_ang_deg = np.rad2deg(np.arccos(dots[np.arange(len(dirs_sph)), nn_idx]))

        ir_meas_l = np.asarray(sm.Data_IR[:, 0, :], dtype=np.float64)
        ir_meas_r = np.asarray(sm.Data_IR[:, 1, :], dtype=np.float64)
        ir_sim_l = np.asarray(ss.Data_IR[nn_idx, 0, :], dtype=np.float64)
        ir_sim_r = np.asarray(ss.Data_IR[nn_idx, 1, :], dtype=np.float64)

        f_fft = np.fft.rfftfreq(ir_sim_l.shape[1], d=1.0 / FS_HRTF)
        spec_sim_l = np.fft.rfft(ir_sim_l, axis=1)
        spec_sim_r = np.fft.rfft(ir_sim_r, axis=1)
        sim_hl = np.array([
            np.interp(FREQS_100, f_fft, np.real(spec_sim_l[d])) + 1j * np.interp(FREQS_100, f_fft, np.imag(spec_sim_l[d]))
            for d in range(len(dirs_sph))
        ])
        sim_hr = np.array([
            np.interp(FREQS_100, f_fft, np.real(spec_sim_r[d])) + 1j * np.interp(FREQS_100, f_fft, np.imag(spec_sim_r[d]))
            for d in range(len(dirs_sph))
        ])
        sub_rec = {
            "mesh_info": {k: v for k, v in m_info.items() if k != "mesh"},
            "sim_nn_mean_deg": float(np.mean(nn_ang_deg)),
            "sim_nn_max_deg": float(np.max(nn_ang_deg)),
            "hutubs_sim_vs_meas": compute_metrics(
                sim_hl, sim_hr, ir_meas_l, ir_meas_r, dirs_sph, FREQS_100, "HUTUBS_Official_Sim_vs_Meas"
            ),
            "solvers": {},
        }
        # Replace zero-padded FFT ITD with direct time-domain ITD from ir_sim_l/ir_sim_r
        itd_sim = compute_itd_us(ir_sim_l, ir_sim_r)
        itd_meas = compute_itd_us(ir_meas_l, ir_meas_r)
        horiz_m = np.abs(dirs_sph[:, 1]) < 5.0
        sub_rec["hutubs_sim_vs_meas"]["itd_full_mae_us"] = float(np.mean(np.abs(itd_sim - itd_meas)))
        sub_rec["hutubs_sim_vs_meas"]["itd_horiz_mae_us"] = float(np.mean(np.abs(itd_sim[horiz_m] - itd_meas[horiz_m])))

        # 1) WaveRattle CUDA BEM (full 100 freqs, all 4 subjects)
        t0 = time.perf_counter()
        p_ev_cu, p_sf_cu, _, _ = eng.bem_hrtf(
            verts, faces, FREQS_100, src_tri_groups=[[l_face], [r_face]], eval_pts=eval_pts,
            c=C_SOUND, rho=RHO_AIR, velocity_mode=True, ref_center=(0.0, 0.0, 0.0),
            normalize_hrtf=True, tol=1e-4, max_iter=400, use_gpu=True, threads=64,
        )
        dt_cu = time.perf_counter() - t0
        hl_cu = p_ev_cu[:, 0, :].T
        hr_cu = p_ev_cu[:, 1, :].T
        sub_rec["solvers"]["waverattle_cuda"] = {
            "wall_s": dt_cu,
            "s_per_freq_dual_ear": dt_cu / len(FREQS_100),
            "n_freqs_timed": len(FREQS_100),
            "vs_measured": compute_metrics(hl_cu, hr_cu, ir_meas_l, ir_meas_r, dirs_sph, FREQS_100, "Measured"),
            "vs_hutubs_sim": compute_metrics(hl_cu, hr_cu, ir_sim_l, ir_sim_r, dirs_sph, FREQS_100, "HUTUBS_Sim"),
        }
        print(f"  WaveRattle CUDA (100 freqs, dual-ear): {dt_cu:.2f}s | SD_meas={sub_rec['solvers']['waverattle_cuda']['vs_measured']['sd_broadband_db']:.2f} dB | ITD_horiz={sub_rec['solvers']['waverattle_cuda']['vs_measured']['itd_horiz_mae_us']:.1f} us")

        # Export WaveRattle SOFA for pp1 + wavefields
        if sub == "pp1":
            ir_cu_l = hrtf_to_hrir(hl_cu, FREQS_100)
            ir_cu_r = hrtf_to_hrir(hr_cu, FREQS_100)
            sofa_out = sofar.Sofa("SimpleFreeFieldHRIR")
            sofa_out.Data_IR = np.stack([ir_cu_l, ir_cu_r], axis=1)
            sofa_out.Data_SamplingRate = FS_HRTF
            sofa_out.SourcePosition = dirs_sph
            sofar.write_sofa(os.path.join(OUT_ROOT, "pp1_waverattle_cuda.sofa"), sofa_out)
            # Fast 3-frequency surface pressure wavefield solve (4, 8, 12 kHz)
            _, p_sf_3, _, _ = eng.bem_hrtf(
                verts, faces, np.array([4000.0, 8000.0, 12000.0], dtype=np.float64),
                src_tri_groups=[[l_face], [r_face]], eval_pts=eval_pts[:4],
                c=C_SOUND, rho=RHO_AIR, velocity_mode=True, ref_center=(0.0, 0.0, 0.0),
                normalize_hrtf=True, tol=1e-4, max_iter=400, use_gpu=True, threads=64,
                return_surface=True,
            )
            wf_4k = 20.0 * np.log10(np.maximum(np.abs(p_sf_3[0, 0]), 1e-8))
            wf_8k = 20.0 * np.log10(np.maximum(np.abs(p_sf_3[1, 0]), 1e-8))
            wf_12k = 20.0 * np.log10(np.maximum(np.abs(p_sf_3[2, 0]), 1e-8))
            export_vtk_surface(
                os.path.join(OUT_ROOT, "pp1_pinna_wavefield.vtk"),
                verts,
                faces,
                {"p_db_4khz": wf_4k, "p_db_8khz": wf_8k, "p_db_12khz": wf_12k},
            )
            np.savez_compressed(
                os.path.join(OUT_ROOT, "pp1_hrtf_data.npz"),
                freqs=FREQS_100,
                dirs_sph=dirs_sph,
                hl_cuda=hl_cu,
                hr_cuda=hr_cu,
                ir_meas_l=ir_meas_l,
                ir_meas_r=ir_meas_r,
                ir_sim_l=ir_sim_l,
                ir_sim_r=ir_sim_r,
                verts=verts,
                faces=faces,
                wf_db_4k=wf_4k,
                wf_db_8k=wf_8k,
                wf_db_12k=wf_12k,
                left_xyz=np.array(m_info["left_xyz"]),
                right_xyz=np.array(m_info["right_xyz"]),
            )

        # 2) WaveRattle CPU H-Matrix BEM (full 100 freqs on pp1; 10-freq timed subset on pp3/pp12/pp16)
        if sub == "pp1":
            t0 = time.perf_counter()
            p_ev_cpu, _, _, _ = eng.bem_hrtf(
                verts, faces, FREQS_100, src_tri_groups=[[l_face], [r_face]], eval_pts=eval_pts,
                c=C_SOUND, rho=RHO_AIR, velocity_mode=True, ref_center=(0.0, 0.0, 0.0),
                normalize_hrtf=True, tol=1e-4, max_iter=400, use_gpu=False, threads=64,
            )
            dt_cpu = time.perf_counter() - t0
            hl_cpu = p_ev_cpu[:, 0, :].T
            hr_cpu = p_ev_cpu[:, 1, :].T
            sub_rec["solvers"]["waverattle_cpu_64c"] = {
                "wall_s": dt_cpu,
                "s_per_freq_dual_ear": dt_cpu / len(FREQS_100),
                "n_freqs_timed": len(FREQS_100),
                "projected_100freq_s": dt_cpu,
                "vs_measured": compute_metrics(hl_cpu, hr_cpu, ir_meas_l, ir_meas_r, dirs_sph, FREQS_100, "Measured"),
                "vs_hutubs_sim": compute_metrics(hl_cpu, hr_cpu, ir_sim_l, ir_sim_r, dirs_sph, FREQS_100, "HUTUBS_Sim"),
            }
            print(f"  WaveRattle CPU 64C (100 freqs): {dt_cpu:.2f}s")
        else:
            f10 = FREQS_100[SUBSET_10_IDX]
            t0 = time.perf_counter()
            eng.bem_hrtf(
                verts, faces, f10, src_tri_groups=[[l_face], [r_face]], eval_pts=eval_pts,
                c=C_SOUND, rho=RHO_AIR, velocity_mode=True, ref_center=(0.0, 0.0, 0.0),
                normalize_hrtf=True, tol=1e-4, max_iter=400, use_gpu=False, threads=64,
            )
            dt_cpu10 = time.perf_counter() - t0
            sub_rec["solvers"]["waverattle_cpu_64c"] = {
                "wall_s_10freq": dt_cpu10,
                "s_per_freq_dual_ear": dt_cpu10 / 10.0,
                "n_freqs_timed": 10,
                "projected_100freq_s": dt_cpu10 * 10.0,
            }
            print(f"  WaveRattle CPU 64C (10 freqs): {dt_cpu10:.2f}s (proj 100f={dt_cpu10*10:.1f}s)")

        # 3) Mesh2HRTF / NumCalc (64C, -adapt_fmmlength) & Bempp-cl (OpenCL GPU) on pp1
        if sub == "pp1":
            f10 = FREQS_100[SUBSET_10_IDX]
            print("  Running NumCalc 64-core (-adapt_fmmlength -nitermax 500, 100 freqs, L+R ears)...")
            p_nc_l, dt_nc_l = run_numcalc_solve(verts, faces, eval_pts, l_face, FREQS_100, n_workers=64)
            p_nc_r, dt_nc_r = run_numcalc_solve(verts, faces, eval_pts, r_face, FREQS_100, n_workers=64)
            hl_nc = p_nc_l.T
            hr_nc = p_nc_r.T
            hf_m = FREQS_100 >= 10000.0
            sd_cu_vs_nc_hf = float(
                np.sqrt(np.mean((20.0 * np.log10(np.abs(hl_cu[:, hf_m]) + 1e-12) - 20.0 * np.log10(np.abs(hl_nc[:, hf_m]) + 1e-12)) ** 2))
            )
            sub_rec["solvers"]["numcalc_64core"] = {
                "wall_s_100freq_dual_ear": dt_nc_l + dt_nc_r,
                "s_per_freq_dual_ear": (dt_nc_l + dt_nc_r) / 100.0,
                "flags": "-adapt_fmmlength -nitermax 500",
                "sd_vs_waverattle_cuda_10_16khz_db": sd_cu_vs_nc_hf,
                "vs_measured": compute_metrics(hl_nc, hr_nc, ir_meas_l, ir_meas_r, dirs_sph, FREQS_100, "Measured"),
                "vs_hutubs_sim": compute_metrics(hl_nc, hr_nc, ir_sim_l, ir_sim_r, dirs_sph, FREQS_100, "HUTUBS_Sim"),
            }
            print(f"    NumCalc 64-core (100f L+R): {dt_nc_l+dt_nc_r:.2f}s | SD vs CUDA (10-16kHz)={sd_cu_vs_nc_hf:.3f} dB")

            print("  Running Bempp-cl OpenCL A800 GPU (10-freq subset, L+R ears)...")
            p_bm_l, dt_bm_l = run_bempp_solve(verts, faces, eval_pts, l_face, f10)
            p_bm_r, dt_bm_r = run_bempp_solve(verts, faces, eval_pts, r_face, f10)
            sd_cu_vs_bm_10 = float(
                np.sqrt(np.mean((20.0 * np.log10(np.abs(hl_cu[:, SUBSET_10_IDX]) + 1e-12) - 20.0 * np.log10(np.abs(p_bm_l.T) + 1e-12)) ** 2))
            )
            sub_rec["solvers"]["bempp_cl_opencl_gpu"] = {
                "wall_s_10freq_dual_ear": dt_bm_l + dt_bm_r,
                "s_per_freq_dual_ear": (dt_bm_l + dt_bm_r) / 10.0,
                "projected_100freq_dual_ear_s": (dt_bm_l + dt_bm_r) * 10.0,
                "sd_vs_waverattle_cuda_10freq_db": sd_cu_vs_bm_10,
            }
            print(f"    Bempp-cl OpenCL GPU (10f L+R): {dt_bm_l+dt_bm_r:.2f}s (proj 100f={(dt_bm_l+dt_bm_r)*10:.1f}s) | SD vs CUDA={sd_cu_vs_bm_10:.3f} dB")

            np.savez_compressed(
                os.path.join(OUT_ROOT, "pp1_solvers_compare.npz"),
                freqs=FREQS_100,
                dirs_sph=dirs_sph,
                hl_cuda=hl_cu,
                hr_cuda=hr_cu,
                hl_cpu=hl_cpu,
                hr_cpu=hr_cpu,
                hl_nc=hl_nc,
                hr_nc=hr_nc,
                ir_meas_l=ir_meas_l,
                ir_meas_r=ir_meas_r,
                ir_sim_l=ir_sim_l,
                ir_sim_r=ir_sim_r,
            )

        summary["subjects"][sub] = sub_rec

    # Mesh-size scaling sweep on pp1 (2k, 5k, 10k, 15k, 20k)
    print("\n[Project 1] Running mesh-size scaling sweep on pp1 (2k..20k tris)...")
    sm1 = sofar.read_sofa(os.path.join(DATA_ROOT, "HRIRs", "pp1_HRIRs_measured.sofa"))
    pts_sc = sph_to_cart_hutubs(sm1.SourcePosition[:, 0], sm1.SourcePosition[:, 1], sm1.SourcePosition[:, 2])
    f_sc = np.array([1000.0, 4000.0, 8000.0], dtype=np.float64)
    for n_tgt in [2000, 5000, 10000, 15000, 20000]:
        mi = prepare_hutubs_mesh("pp1", target_faces=n_tgt)
        v_s = np.asarray(mi["mesh"].vertices, dtype=np.float64)
        f_s = np.asarray(mi["mesh"].faces, dtype=np.int32)
        t0 = time.perf_counter()
        eng.bem_hrtf(
            v_s, f_s, f_sc, src_tri_groups=[[mi["left_face"]], [mi["right_face"]]], eval_pts=pts_sc,
            c=C_SOUND, rho=RHO_AIR, velocity_mode=True, ref_center=(0.0, 0.0, 0.0),
            normalize_hrtf=True, tol=1e-4, max_iter=200, use_gpu=True, threads=64,
        )
        dt_c = (time.perf_counter() - t0) / len(f_sc)

        t0 = time.perf_counter()
        eng.bem_hrtf(
            v_s, f_s, f_sc, src_tri_groups=[[mi["left_face"]], [mi["right_face"]]], eval_pts=pts_sc,
            c=C_SOUND, rho=RHO_AIR, velocity_mode=True, ref_center=(0.0, 0.0, 0.0),
            normalize_hrtf=True, tol=1e-4, max_iter=200, use_gpu=False, threads=64,
        )
        dt_h = (time.perf_counter() - t0) / len(f_sc)

        try:
            _, dt_n = run_numcalc_solve(v_s, f_s, pts_sc, mi["left_face"], f_sc, n_workers=3)
            nc_dual = (dt_n / len(f_sc)) * 2.0
        except subprocess.CalledProcessError as e:
            print(f"    NumCalc failed at target_faces={n_tgt}: rc={e.returncode}")
            nc_dual = None
        if n_tgt <= 15000:
            _, dt_bm = run_bempp_solve(v_s, f_s, pts_sc, mi["left_face"], np.array([4000.0]))
            bm_dual = dt_bm * 2.0
        else:
            bm_dual = None
        row = {
            "target_faces": n_tgt,
            "actual_faces": mi["faces"],
            "waverattle_cuda_s_per_freq_dual": dt_c,
            "waverattle_cpu_64c_s_per_freq_dual": dt_h,
            "numcalc_64c_s_per_freq_dual": nc_dual,
            "bempp_cl_opencl_gpu_s_per_freq_dual": bm_dual,
        }
        summary["mesh_scaling"].append(row)
        print(" ", row)

    with open(os.path.join(OUT_ROOT, "project1_summary.json"), "w") as jf:
        json.dump(summary, jf, indent=2)
    print("\n[Project 1] DONE! Summary written to", os.path.join(OUT_ROOT, "project1_summary.json"))


if __name__ == "__main__":
    main()
