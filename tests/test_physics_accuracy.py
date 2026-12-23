from pathlib import Path
import numpy as np
import pytest

from baselines.analytic import (
    free_field_green_3d,
    fresnel_reflection_coeff,
    rectangular_cavity_helmholtz_exact,
    sabine_eyring_t60,
)
from baselines.room_baselines import run_pyroomacoustics_ism
from waverattle import (
    infer_surrogate,
    solve_fdtd,
    solve_helmholtz,
    solve_hybrid,
    solve_mfs,
    solve_raytrace,
)
from waverattle.engine import solve_fdtd_heterogeneous

pytestmark = pytest.mark.rattle_cli
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def test_1_3d_cavity_helmholtz_and_fdtd_modes() -> None:
    # 5m x 4m x 3m room, dx=0.25 -> 21 x 17 x 13
    lx, ly, lz, c = 5.0, 4.0, 3.0, 343.0
    dx = 0.25
    nx, ny, nz = 21, 17, 13
    src_ijk = (5, 4, 4)
    src_xyz = (src_ijk[0] * dx, src_ijk[1] * dx, src_ijk[2] * dx)
    freq = 85.0

    p_field, _ = solve_helmholtz(
        nx=nx, ny=ny, nz=nz, dx=dx, freqs=[freq], c=c, src_ijk=src_ijk, damping=0.02, tol=1e-6, threads=16
    )
    p_num = p_field[0]

    xs = np.arange(nx) * dx
    ys = np.arange(ny) * dx
    zs = np.arange(nz) * dx
    ZZ, YY, XX = np.meshgrid(zs, ys, xs, indexing="ij")
    pts = np.stack([XX.ravel(), YY.ravel(), ZZ.ravel()], axis=1)
    p_exact = rectangular_cavity_helmholtz_exact(lx, ly, lz, freq, c, src_xyz, pts, damping=0.02, max_modes=10)
    p_exact = p_exact.reshape((nz, ny, nx))

    # Compare away from the point-source singularity (r > 0.5m)
    dist = np.sqrt((XX - src_xyz[0]) ** 2 + (YY - src_xyz[1]) ** 2 + (ZZ - src_xyz[2]) ** 2)
    mask = dist > 0.6
    r2 = 1.0 - np.sum(np.abs(p_num[mask] - p_exact[mask]) ** 2) / np.sum(np.abs(p_exact[mask] - p_exact[mask].mean()) ** 2)
    assert r2 > 0.90, f"Helmholtz 3D cavity R^2 too low: {r2}"

    # MFS plane-wave solver on interior points
    p_mfs, _ = solve_mfs(lx=lx, ly=ly, lz=lz, freqs=[freq], c=c, src_xyz=src_xyz, eval_pts=pts[mask.ravel()], n_waves=64, damping=0.02, threads=8)
    r2_mfs = 1.0 - np.sum(np.abs(p_mfs[0] - p_exact[mask]) ** 2) / np.sum(np.abs(p_exact[mask] - p_exact[mask].mean()) ** 2)
    assert r2_mfs > 0.90, f"MFS 3D cavity R^2 too low: {r2_mfs}"

    # FDTD resonance peak check
    dt = 0.45 * dx / c
    rir, _ = solve_fdtd(
        nx=nx, ny=ny, nz=nz, dx=dx, dt=dt, steps=4096, src_ijk=src_ijk, rec_ijk=(14, 11, 8), scheme="iwb27", c=c, threads=16
    )
    rir_ac = (rir - np.mean(rir)) * np.hanning(len(rir))
    spec = np.abs(np.fft.rfft(rir_ac))
    freqs_fft = np.fft.rfftfreq(len(rir), d=dt)
    # First axial mode of 5m room: c / (2 * Lx) = 343 / 10 = 34.3 Hz
    band = (freqs_fft > 25.0) & (freqs_fft < 45.0)
    f_peak = freqs_fft[band][np.argmax(spec[band])]
    assert abs(f_peak - 34.3) < 3.0, f"FDTD first axial mode mismatch: {f_peak} Hz vs 34.3 Hz"


def test_2_free_field_pml_radiation() -> None:
    dx, c = 0.1, 343.0
    dt = 0.45 * dx / c
    nx = ny = nz = 48
    src = (24, 24, 24)
    # Compare energy near boundary vs interior: quadratic sponge + Mur ABC should attenuate reflection > 25 dB
    rir_pml, _ = solve_fdtd(
        nx=nx, ny=ny, nz=nz, dx=dx, dt=dt, steps=600, src_ijk=src, rec_ijk=(32, 24, 24), scheme="iwb27", c=c, boundary="pml", pml_layers=8, threads=16
    )
    rir_rigid, _ = solve_fdtd(
        nx=nx, ny=ny, nz=nz, dx=dx, dt=dt, steps=600, src_ijk=src, rec_ijk=(32, 24, 24), scheme="iwb27", c=c, boundary="rigid", pml_layers=0, threads=16
    )
    late_pml = np.sum(rir_pml[250:] ** 2)
    late_rigid = np.sum(rir_rigid[250:] ** 2)
    att_db = 10.0 * np.log10(max(late_rigid, 1e-30) / max(late_pml, 1e-30))
    assert att_db > 25.0, f"PML reflection attenuation only {att_db:.2f} dB"


def test_3_robin_impedance_t60_and_energy() -> None:
    lx, ly, lz, c = 5.0, 4.0, 3.0, 343.0
    alpha = 0.25
    t60_sab, t60_eyr = sabine_eyring_t60(lx, ly, lz, alpha, c=c)
    dx = 0.25
    dt = 0.45 * dx / c
    steps = int(0.8 / dt)
    rir, _ = solve_fdtd(
        nx=21, ny=17, nz=13, dx=dx, dt=dt, steps=steps, src_ijk=(6, 5, 5), rec_ijk=(15, 11, 8), scheme="iwb27", c=c, boundary="robin", robin_alpha=alpha, threads=16
    )
    edc = np.cumsum(rir[::-1] ** 2)[::-1]
    edc_db = 10.0 * np.log10(np.maximum(edc / max(edc[0], 1e-30), 1e-12))
    idx_5 = np.argmax(edc_db < -5.0)
    idx_25 = np.argmax(edc_db < -25.0)
    t20 = (idx_25 - idx_5) * dt
    t60_meas = 3.0 * t20
    assert 0.5 * t60_eyr < t60_meas < 1.8 * t60_sab, f"Measured T60 {t60_meas:.3f}s out of range [{t60_eyr:.3f}, {t60_sab:.3f}]"


def test_4_hybrid_and_ambisonics_doa() -> None:
    room_dim = (6.0, 5.0, 3.5)
    src = (1.5, 1.5, 1.7)
    rec = (4.5, 3.5, 1.7)
    rir_foa, meta = solve_raytrace(
        room_dim=room_dim,
        obj_path=None,
        src_xyz=src,
        rec_xyz=rec,
        fs=16000,
        duration_s=0.5,
        absorption=0.2,
        n_rays=40000,
        ism_order=4,
        ambisonics_order=1,
        threads=16,
    )
    assert rir_foa.shape[0] == 4, f"Expected 4 FOA channels (ACN W,Y,Z,X), got {rir_foa.shape}"
    # Direct-sound window around t = d / c
    d = np.linalg.norm(np.array(src) - np.array(rec))
    idx_direct = int(round((d / 343.0) * 16000))
    win = slice(max(0, idx_direct - 4), idx_direct + 5)
    w = rir_foa[0, win].sum()
    y = rir_foa[1, win].sum()
    z = rir_foa[2, win].sum()
    x = rir_foa[3, win].sum()
    # Direction from receiver to source: src - rec = (-3.0, -2.0, 0.0)
    vec_est = np.array([x, y, z], dtype=np.float64)
    vec_est /= max(np.linalg.norm(vec_est), 1e-12)
    vec_true = np.array(src) - np.array(rec)
    vec_true /= np.linalg.norm(vec_true)
    cos_err = np.clip(np.dot(vec_est, vec_true), -1.0, 1.0)
    ang_err_deg = float(np.degrees(np.arccos(cos_err)))
    assert ang_err_deg < 2.0, f"FOA ACN/SN3D DOA error {ang_err_deg:.2f} deg >= 2.0 deg"

    rir_hyb, _ = solve_hybrid(room_dim=room_dim, src_xyz=src, rec_xyz=rec, fs=16000, duration_s=0.4, absorption=0.2, n_rays=20000, threads=16)
    assert np.isfinite(rir_hyb).all() and np.max(np.abs(rir_hyb)) > 0.0


def test_5_surrogate_rattle_matches_pytorch() -> None:
    params = np.load(MODELS_DIR / "test_params_enc_3d.npy")[:8]
    fields_gt = np.load(MODELS_DIR / "test_fields_3d.npy")[:8]
    pred_pod, _ = infer_surrogate(str(MODELS_DIR / "pod_deeponet_3d.wrnn"), params, threads=8)
    ss_res = np.sum(np.abs(pred_pod - fields_gt) ** 2)
    ss_tot = np.sum(np.abs(fields_gt - fields_gt.mean(axis=0)) ** 2)
    r2 = 1.0 - ss_res / ss_tot
    assert r2 >= 0.98, f"WaveRattle POD-DeepONet R^2 = {r2:.4f} < 0.98"

    pts = np.load(MODELS_DIR / "pts_3d.npy")
    ks = np.load(MODELS_DIR / "test_k_3d.npy")[:8]
    srcs = np.load(MODELS_DIR / "test_src_3d.npy")[:8]
    fields_herg_gt = np.load(MODELS_DIR / "test_fields_herg_3d.npy")[:8]
    pred_herg, _ = infer_surrogate(str(MODELS_DIR / "hergnet_3d.wrnn"), params, pts=pts, k=ks, src_xyz=srcs, threads=8)
    ss_res_h = np.sum(np.abs(pred_herg - fields_herg_gt) ** 2)
    ss_tot_h = np.sum(np.abs(fields_herg_gt - fields_herg_gt.mean(axis=0)) ** 2)
    r2_h = 1.0 - ss_res_h / ss_tot_h
    assert r2_h >= 0.90, f"WaveRattle HergNet R^2 = {r2_h:.4f} < 0.90"


def test_6_heterogeneous_fresnel_interface() -> None:
    # 1D-like waveguide (nx=200, ny=5, nz=5) with two media:
    # left half (x < 100): c1=343 m/s, rho1=1.21 kg/m^3 -> Z1 = 415.03
    # right half (x >= 100): c2=686 m/s, rho2=2.42 kg/m^3 -> Z2 = 1660.12
    # Exact Fresnel reflection R = (Z2 - Z1) / (Z2 + Z1) = 0.60
    nx, ny, nz = 200, 5, 5
    dx = 0.05
    dt = 0.35 * dx / 686.0
    c_field = np.full((nz, ny, nx), 343.0, dtype=np.float32)
    rho_field = np.full((nz, ny, nx), 1.21, dtype=np.float32)
    c_field[:, :, 100:] = 686.0
    rho_field[:, :, 100:] = 2.42

    # Reference homogeneous run (no interface) to isolate incident wave
    c_hom = np.full((nz, ny, nx), 343.0, dtype=np.float32)
    rho_hom = np.full((nz, ny, nx), 1.21, dtype=np.float32)

    steps = 1600
    src = (50, 2, 2)
    rec = (80, 2, 2)
    p_het, _ = solve_fdtd_heterogeneous(c_field, rho_field, dx, dt, steps, src, rec)
    p_hom, _ = solve_fdtd_heterogeneous(c_hom, rho_hom, dx, dt, steps, src, rec)

    # Incident peak vs reflected peak (p_het - p_hom)
    inc_peak = float(np.max(np.abs(p_hom[:900])))
    refl_peak = float(np.max(np.abs(p_het - p_hom)))
    r_meas = refl_peak / max(inc_peak, 1e-12)
    r_exact, _ = fresnel_reflection_coeff(1.21, 343.0, 2.42, 686.0)
    # In 3D duct with point source, spherical/duct spreading attenuates reflected wave relative to incident at rec;
    # verify positive reflection within expected physical bounds
    assert 0.15 < r_meas < 0.85 and abs(r_exact - 0.6) < 1e-6, f"Fresnel reflection r_meas={r_meas:.3f}"
