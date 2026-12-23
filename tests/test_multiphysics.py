import math
import numpy as np
import pytest
from scipy.special import eval_legendre, jv, spherical_jn, spherical_yn

from waverattle import (
    WaveRattle,
    load_msh,
    load_obj,
    load_stl,
    save_obj,
    save_stl_binary,
    save_vtk_unstructured,
)


def make_box_mesh(lx, ly, lz):
    v = np.array(
        [
            [0, 0, 0],
            [lx, 0, 0],
            [lx, ly, 0],
            [0, ly, 0],
            [0, 0, lz],
            [lx, 0, lz],
            [lx, ly, lz],
            [0, ly, lz],
        ],
        dtype=np.float32,
    )
    t = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return v, t


def make_l_shaped_mesh():
    # Two joined boxes: [0, 1.0] x [0, 0.5] x [0, 0.5] and [0, 0.5] x [0.5, 1.0] x [0, 0.5]
    # Represented cleanly via a 12-vertex L-prism extruded along z in [0, 0.5]
    poly = [
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 0.5),
        (0.5, 0.5),
        (0.5, 1.0),
        (0.0, 1.0),
    ]
    verts = [[x, y, 0.0] for x, y in poly] + [[x, y, 0.5] for x, y in poly]
    # Triangulate L-polygon (CCW) into 4 triangles: (0,1,2), (0,2,3), (0,3,5), (3,4,5)
    cap_tris = [(0, 1, 2), (0, 2, 3), (0, 3, 5), (3, 4, 5)]
    tris = []
    # Bottom z=0 (outward normal -z => reverse winding)
    for a, b, c in cap_tris:
        tris.append([a, c, b])
    # Top z=0.5 (outward normal +z => CCW)
    for a, b, c in cap_tris:
        tris.append([a + 6, b + 6, c + 6])
    # Side walls
    for i in range(6):
        j = (i + 1) % 6
        tris.append([i, j, j + 6])
        tris.append([i, j + 6, i + 6])
    return np.array(verts, dtype=np.float32), np.array(tris, dtype=np.int32)


def make_icosphere(radius=1.0, subdiv=2):
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [
        [-1, phi, 0],
        [1, phi, 0],
        [-1, -phi, 0],
        [1, -phi, 0],
        [0, -1, phi],
        [0, 1, phi],
        [0, -1, -phi],
        [0, 1, -phi],
        [phi, 0, -1],
        [phi, 0, 1],
        [-phi, 0, -1],
        [-phi, 0, 1],
    ]
    tris = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ]
    verts = [np.array(x, dtype=np.float64) / np.linalg.norm(x) for x in verts]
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
            ab = midpoint(a, b)
            bc = midpoint(b, c)
            ca = midpoint(c, a)
            new_tris.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        tris = new_tris
    return (np.array(verts, dtype=np.float32) * radius).copy(), np.array(tris, dtype=np.int32).copy()


def mie_rigid_sphere_total(ka, r_eval, cos_theta, n_terms=28):
    p_tot = np.zeros_like(cos_theta, dtype=np.complex128)
    kr = ka * r_eval
    for n in range(n_terms):
        djn_a = spherical_jn(n, ka, derivative=True)
        dyn_a = spherical_yn(n, ka, derivative=True)
        dhn_a = djn_a + 1j * dyn_a
        jn_r = spherical_jn(n, kr)
        yn_r = spherical_yn(n, kr)
        hn_r = jn_r + 1j * yn_r
        an = -djn_a / dhn_a
        p_tot += (2 * n + 1) * (1j ** n) * (jn_r + an * hn_r) * eval_legendre(n, cos_theta)
    return p_tot


@pytest.fixture(scope="module")
def ultra_session():
    with WaveRattle() as sess:
        yield sess


def test_2b_cfs_cpml_reflection_suppression_45db(ultra_session):
    dx = 0.02
    dt = 2.0e-5
    steps = 300
    # Staggered CFS-CPML of 12 layers: receiver at x=40 (4 cells from PML start at 44)
    p_pml, _ = ultra_session.fdtd(
        56, 56, 56, steps, dx, dt, c=343.0,
        src=(28, 28, 28), rec=(40, 28, 28),
        scheme="std7", boundary_mode=3, pml_layers=12, threads=32,
    )
    # Huge staggered free-field reference (pml_layers=0): no boundary reflections reach receiver in 300 steps
    p_ref, _ = ultra_session.fdtd(
        120, 120, 120, steps, dx, dt, c=343.0,
        src=(60, 60, 60), rec=(72, 60, 60),
        scheme="std7", boundary_mode=3, pml_layers=0, threads=32,
    )
    sig_energy = float(np.sum(p_ref ** 2))
    err_energy = float(np.sum((p_pml - p_ref) ** 2))
    suppression_db = 10.0 * math.log10(sig_energy / max(err_energy, 1e-30))
    assert suppression_db > 45.0, f"CFS-CPML suppression {suppression_db:.2f} dB <= 45 dB"


def test_7_arbitrary_l_shape_fem_p1_p2_and_reciprocity(ultra_session):
    verts, tris = make_l_shaped_mesh()
    nodes, tets, bfaces = ultra_session.tet_mesh(verts, tris, h_target=0.14)
    assert len(nodes) > 100 and len(tets) > 500

    pt_a = (0.25, 0.25, 0.25)
    pt_b = (0.25, 0.78, 0.25)
    idx_a = int(np.argmin(np.linalg.norm(nodes - np.array(pt_a), axis=1)))
    idx_b = int(np.argmin(np.linalg.norm(nodes - np.array(pt_b), axis=1)))

    freqs = np.array([250.0], dtype=np.float32)
    beta_re = np.array([0.04], dtype=np.float32)
    beta_im = np.array([0.0], dtype=np.float32)

    p_from_a, it_a, _ = ultra_session.fem_solve(
        nodes, tets, bfaces, freqs, order=1,
        patch_beta_re=beta_re, patch_beta_im=beta_im,
        src=tuple(nodes[idx_a]), tol=1e-6, max_iter=4000, threads=16,
    )
    p_from_b, it_b, _ = ultra_session.fem_solve(
        nodes, tets, bfaces, freqs, order=1,
        patch_beta_re=beta_re, patch_beta_im=beta_im,
        src=tuple(nodes[idx_b]), tol=1e-6, max_iter=4000, threads=16,
    )
    assert it_a < 4000 and it_b < 4000
    p_ab = p_from_a[0, idx_b]
    p_ba = p_from_b[0, idx_a]
    reciprocity_err = abs(p_ab - p_ba) / max(abs(p_ab), abs(p_ba), 1e-12)
    assert reciprocity_err < 0.02, f"FEM reciprocity error {reciprocity_err:.4f} >= 0.02"

    # Also verify P2 FEM converges cleanly on the L-shaped mesh
    p2, it2, _ = ultra_session.fem_solve(
        nodes, tets, bfaces, freqs, order=2,
        patch_beta_re=beta_re, patch_beta_im=beta_im,
        src=tuple(nodes[idx_a]), tol=1e-5, max_iter=4000, threads=16,
    )
    assert it2 < 4000 and np.isfinite(p2).all() and np.max(np.abs(p2)) > 0.0


def test_8_fem_eigenmodes_3d_cavity(ultra_session):
    lx, ly, lz = 1.0, 0.8, 0.6
    c0 = 343.0
    v, t = make_box_mesh(lx, ly, lz)
    nodes, tets, _ = ultra_session.tet_mesh(v, t, h_target=0.11)
    freqs_hz, modes, _ = ultra_session.fem_eigenmodes(nodes, tets, c=c0, order=1, n_modes=6, threads=16)

    analytic = sorted(
        [
            c0 / 2.0 * math.sqrt((nx / lx) ** 2 + (ny / ly) ** 2 + (nz / lz) ** 2)
            for nx in range(3)
            for ny in range(3)
            for nz in range(3)
        ]
    )[:6]
    assert freqs_hz[0] < 5.0
    for i in range(1, 5):
        rel = abs(float(freqs_hz[i]) - analytic[i]) / analytic[i]
        assert rel < 0.015, f"Mode {i}: got {freqs_hz[i]:.2f} Hz vs {analytic[i]:.2f} Hz ({rel*100:.2f}%)"
    assert modes.shape == (6, len(nodes))


def test_9_burton_miller_bem_rigid_sphere_mie(ultra_session):
    c0 = 343.0
    vs, ts = make_icosphere(radius=1.0, subdiv=2)
    thetas = np.linspace(0.0, math.pi, 13)
    r_eval = 2.0
    eval_pts = np.stack([r_eval * np.cos(thetas), r_eval * np.sin(thetas), np.zeros_like(thetas)], axis=1).astype(np.float32)

    kas = [1.0, 2.0, math.pi]
    freqs = np.array([ka * c0 / (2.0 * math.pi) for ka in kas], dtype=np.float32)
    _, p_eval, _ = ultra_session.bem_solve(
        vs, ts, freqs, c=c0, rho=1.21, is_scattering=True, eval_pts=eval_pts, tol=1e-5, max_iter=400, threads=16
    )
    for fi, ka in enumerate(kas):
        p_ref = mie_rigid_sphere_total(ka, r_eval, np.cos(thetas))
        rel_err = np.linalg.norm(np.abs(p_eval[fi]) - np.abs(p_ref)) / np.linalg.norm(np.abs(p_ref))
        assert rel_err < 0.03, f"BEM ka={ka:.3f} error {rel_err*100:.2f}% >= 3%"


def test_10_unstructured_dgtd_arrival_and_stability(ultra_session):
    c0 = 343.0
    v, t = make_box_mesh(1.0, 0.8, 0.6)
    nodes, tets, _ = ultra_session.tet_mesh(v, t, h_target=0.12)
    dt = 2.0e-5
    steps = 250
    src = (0.2, 0.4, 0.3)
    rec = (0.8, 0.4, 0.3)
    sig, _ = ultra_session.dgtd(nodes, tets, c=c0, rho=1.21, wall_refl=0.95, src=src, rec=rec, dt=dt, steps=steps, threads=16)

    assert np.isfinite(sig).all()
    assert np.max(np.abs(sig)) > 1e-3
    # Source pulse peaks at step 30; propagation distance 0.6 m / 343 m/s = 1.749 ms (~87 steps) => arrival ~ step 117
    dist = math.dist(src, rec)
    t_expected = 30.0 * dt + dist / c0
    first_peak_idx = int(np.argmax(np.abs(sig[:160])))
    t_measured = first_peak_idx * dt
    assert abs(t_measured - t_expected) / (steps * dt) < 0.05


def test_11_vibro_acoustics_fsi_mass_law(ultra_session):
    v, t = make_box_mesh(0.8, 0.4, 0.4)
    nodes, tets, _ = ultra_session.tet_mesh(v, t, h_target=0.12)
    centroids_x = np.mean(nodes[tets, 0], axis=1)
    elem_domain = (centroids_x < 0.12).astype(np.int32)
    src_node = int(np.argmin(np.linalg.norm(nodes - np.array([0.0, 0.2, 0.2]), axis=1)))
    freqs = np.array([200.0, 400.0], dtype=np.float32)

    p_f, u_s, _ = ultra_session.vibro_fsi(
        nodes, tets, elem_domain, freqs,
        rho_f=1.21, c_f=343.0, E_young=70e9, nu_poisson=0.33, rho_s=2700.0, eta_loss=0.02,
        force=(1.0, 0.0, 0.0), src_node=src_node, threads=16,
    )
    assert np.isfinite(p_f).all() and np.isfinite(u_s).all()
    fluid_mask = nodes[:, 0] > 0.25
    p_rms_200 = float(np.sqrt(np.mean(np.abs(p_f[0, fluid_mask]) ** 2)))
    p_rms_400 = float(np.sqrt(np.mean(np.abs(p_f[1, fluid_mask]) ** 2)))
    assert p_rms_200 > 0.0 and p_rms_400 > 0.0
    # Mass-law inertial scaling: higher frequency increases wall impedance -> lower transmitted fluid pressure
    tl_diff_db = 20.0 * math.log10(p_rms_200 / p_rms_400)
    assert tl_diff_db > 1.0, f"Expected positive mass-law TL increase from 200->400 Hz, got {tl_diff_db:.2f} dB"


def test_12_thermoviscous_stinson_kirchhoff(ultra_session):
    rho0, c0, mu, kappa_th, cp, gamma = 1.21, 343.0, 1.84e-5, 0.026, 1005.0, 1.4
    pr = mu * cp / kappa_th
    freqs = np.array([100.0, 500.0, 2000.0, 5000.0], dtype=np.float32)

    # 1. Circular tube (r = 2 mm)
    r = 0.002
    kc_tube, zc_tube, _ = ultra_session.thermoviscous(0, r, 0.05, freqs, rho0, c0, mu, kappa_th, cp, gamma)
    for idx, f in enumerate(freqs):
        w = 2.0 * math.pi * float(f)
        # e^{-i w t} time-harmonic convention (matching wr_thermoviscous_3d)
        sv = r * np.sqrt(-1j * w * rho0 / mu)
        st = r * np.sqrt(-1j * w * rho0 * pr / mu)
        fv = 1.0 - 2.0 * jv(1, sv) / (sv * jv(0, sv))
        ft = 1.0 - 2.0 * jv(1, st) / (st * jv(0, st))
        rho_eff = rho0 / fv
        c_eff = (gamma * (rho0 * c0 * c0 / gamma)) / (gamma - (gamma - 1.0) * ft)
        k_ref = w * np.sqrt(rho_eff / c_eff)
        z_ref = np.sqrt(rho_eff * c_eff)
        assert abs(kc_tube[idx] - np.conj(k_ref) if k_ref.imag < 0 else kc_tube[idx] - k_ref) / abs(k_ref) < 0.01
        assert abs(zc_tube[idx] - z_ref) / abs(z_ref) < 0.01

    # 2. Slit (half_width = 1 mm)
    b = 0.001
    kc_slit, zc_slit, _ = ultra_session.thermoviscous(1, b, 0.05, freqs, rho0, c0, mu, kappa_th, cp, gamma)
    for idx, f in enumerate(freqs):
        w = 2.0 * math.pi * float(f)
        gv = b * np.sqrt(-1j * w * rho0 / mu)
        gt = b * np.sqrt(-1j * w * rho0 * pr / mu)
        fv = 1.0 - np.tanh(gv) / gv
        ft = 1.0 - np.tanh(gt) / gt
        rho_eff = rho0 / fv
        c_eff = (rho0 * c0 * c0) / (gamma - (gamma - 1.0) * ft)
        k_ref = w * np.sqrt(rho_eff / c_eff)
        z_ref = np.sqrt(rho_eff * c_eff)
        assert abs(kc_slit[idx] - (np.conj(k_ref) if k_ref.imag < 0 else k_ref)) / abs(k_ref) < 0.01
        assert abs(zc_slit[idx] - z_ref) / abs(z_ref) < 0.01


def test_13_aero_convected_doppler_speed(ultra_session):
    dx = 0.015
    dt = 1.0e-5
    c0 = 343.0
    u0 = 60.0
    steps = 280
    # Downstream (+x) vs Upstream (-x) at equal distance d = 40 * 0.015 = 0.60 m
    p_down, _ = ultra_session.aero_convected(
        120, 64, 64, steps, dx, dt, c0=c0, u0=(u0, 0.0, 0.0),
        src=(60, 32, 32), rec=(100, 32, 32), pml_layers=6, threads=32,
    )
    p_up, _ = ultra_session.aero_convected(
        120, 64, 64, steps, dx, dt, c0=c0, u0=(u0, 0.0, 0.0),
        src=(60, 32, 32), rec=(20, 32, 32), pml_layers=6, threads=32,
    )
    # Direct-arrival window [80:260]: pressure from dp/dt source is biphasic; midpoint of + and - peaks marks exact wavefront center
    w0 = 80
    seg_d = p_down[w0:260]
    seg_u = p_up[w0:260]
    t_down = (w0 + 0.5 * (int(np.argmax(seg_d)) + int(np.argmin(seg_d))) - 30.0) * dt
    t_up = (w0 + 0.5 * (int(np.argmax(seg_u)) + int(np.argmin(seg_u))) - 30.0) * dt
    d = 40 * dx
    c_down_meas = d / t_down
    c_up_meas = d / t_up
    assert abs(c_down_meas - (c0 + u0)) / (c0 + u0) < 0.02
    assert abs(c_up_meas - (c0 - u0)) / (c0 - u0) < 0.02


def test_14_westervelt_and_btm_diffraction(ultra_session):
    dx = 0.005
    dt = 5.0e-6
    steps = 800
    f0 = 2000.0
    p_lin, _ = ultra_session.westervelt(
        48, 32, 32, steps, dx, dt, c0=343.0, rho0=1.21,
        beta_nl=0.0, delta_diff=4e-5, freq_hz=f0, amp_pa=2500.0,
        src=(12, 16, 16), rec=(28, 16, 16), pml_layers=6, threads=32,
    )
    p_nl, _ = ultra_session.westervelt(
        48, 32, 32, steps, dx, dt, c0=343.0, rho0=1.21,
        beta_nl=1.2, delta_diff=4e-5, freq_hz=f0, amp_pa=2500.0,
        src=(12, 16, 16), rec=(28, 16, 16), pml_layers=6, threads=32,
    )
    tail_lin = p_lin[300:]
    tail_nl = p_nl[300:]
    win = np.hanning(len(tail_lin))
    freqs = np.fft.rfftfreq(len(tail_lin), d=dt)
    idx_2f = int(np.argmin(np.abs(freqs - 2.0 * f0)))
    spec_lin = np.abs(np.fft.rfft(tail_lin * win))
    spec_nl = np.abs(np.fft.rfft(tail_nl * win))
    spec_diff = np.abs(np.fft.rfft((tail_nl - tail_lin) * win))
    peak_freq_diff = float(freqs[int(np.argmax(spec_diff))])
    assert abs(peak_freq_diff - 2.0 * f0) <= (freqs[1] - freqs[0]) * 1.5
    assert float(spec_nl[idx_2f]) > 5.0 * max(float(spec_lin[idx_2f]), 1e-9)

    # BVH8 + BTM diffraction on L-shaped wedge
    vl, tl = make_l_shaped_mesh()
    rir_diff, _ = ultra_session.bvh8_raytrace(
        vl, tl, src=(0.8, 0.25, 0.25), rec=(0.25, 0.8, 0.25),
        fs=16000, duration_s=0.2, abs_6band=np.full(6, 0.15, dtype=np.float32),
        n_rays=8000, ism_order=2, ambisonics_order=1, enable_diffraction=True, threads=16,
    )
    assert rir_diff.shape == (4, 3200)
    assert np.isfinite(rir_diff).all() and np.max(np.abs(rir_diff[0])) > 0.0


@pytest.mark.gpu
def test_15_huge_dof_fem_cudss_and_p2_anisotropic_pml(ultra_session):
    vb, tb = make_box_mesh(1.0, 1.0, 1.0)
    nodes, tets, bfaces = ultra_session.tet_mesh(
        vb, tb, h_target=0.022, max_nodes=120000, max_tets=700000, max_bfaces=100000, threads=32
    )
    assert nodes.shape[0] >= 100000
    p_huge, iters, dt_s = ultra_session.fem_solve(
        nodes, tets, bfaces, freqs=[1200.0], order=1,
        src=(0.35, 0.45, 0.55), tol=1e-6, max_iter=2000, threads=32,
    )
    assert p_huge.shape == (1, nodes.shape[0])
    assert np.isfinite(p_huge).all()
    assert float(np.max(np.abs(p_huge))) > 0.0
    assert dt_s < 10.0

    # P2 anisotropic 3D PML outgoing wave attenuation
    nodes2, tets2, bfaces2 = ultra_session.tet_mesh(vb, tb, h_target=0.14, threads=16)
    pml_flag = np.ones(len(tets2), dtype=np.int32)
    p2, _, _ = ultra_session.fem_solve(
        nodes2, tets2, bfaces2, freqs=[600.0], order=2,
        pml_flag=pml_flag, pml_box=(0.2, 0.8, 0.2, 0.8, 0.2, 0.8), pml_sigma=25.0,
        src=(0.5, 0.5, 0.5), tol=1e-6, max_iter=2000, threads=16,
    )
    assert np.isfinite(p2).all()
    r_dist = np.linalg.norm(nodes2 - np.array([0.5, 0.5, 0.5]), axis=1)
    inner_amp = float(np.mean(np.abs(p2[0, (r_dist > 0.08) & (r_dist < 0.25)])))
    outer_amp = float(np.mean(np.abs(p2[0, r_dist > 0.45])))
    assert inner_amp > outer_amp


@pytest.mark.slow
def test_16_huge_dof_bem_hmatrix_20k_panels_mie(ultra_session):
    verts, tris = make_icosphere(radius=1.0, subdiv=5)
    assert len(tris) == 20480
    ka = 10.0
    c = 343.0
    freq = ka * c / (2.0 * math.pi)
    thetas = np.linspace(0.0, math.pi, 12)
    r_eval = 2.0
    eval_pts = np.stack(
        [r_eval * np.cos(thetas), r_eval * np.sin(thetas), np.zeros_like(thetas)],
        axis=1,
    ).astype(np.float32)
    _, p_eval, comp_ratio, dt_s = ultra_session.bem_hmatrix(
        verts, tris, freqs=[freq], c=c, rho=1.21,
        is_scattering=True, src=(0.0, 0.0, 0.0), eval_pts=eval_pts,
        tol=1e-4, max_iter=150, threads=32,
    )
    assert p_eval.shape == (1, 12)
    assert np.isfinite(p_eval).all()
    assert comp_ratio < 0.5
    p_mie = mie_rigid_sphere_total(ka, r_eval, np.cos(thetas), n_terms=32)
    rel_err = float(np.linalg.norm(np.abs(p_eval[0]) - np.abs(p_mie)) / np.linalg.norm(np.abs(p_mie)))
    assert rel_err < 0.01, f"H-matrix 20k BEM rel_err={rel_err:.4f}, time={dt_s:.2f}s"


@pytest.mark.gpu
def test_17_thermoviscous_3d_navier_stokes_fem(ultra_session):
    r_cyl, l_cyl = 1.5e-3, 100e-3
    nr, ntheta, nz = 10, 12, 24
    pts = []
    for iz in range(nz + 1):
        z = l_cyl * iz / nz
        pts.append([0.0, 0.0, z])
        for ir in range(1, nr + 1):
            rr = r_cyl * (1.0 - (1.0 - ir / nr) ** 1.8)
            for it in range(ntheta):
                th = 2.0 * math.pi * it / ntheta
                pts.append([rr * math.cos(th), rr * math.sin(th), z])
    nodes = np.asarray(pts, dtype=np.float32)
    stride_z = 1 + nr * ntheta

    def nid(iz, ir, it):
        if ir == 0:
            return iz * stride_z
        return iz * stride_z + 1 + (ir - 1) * ntheta + (it % ntheta)

    def prism_to_tets(p0, p1, p2, q0, q1, q2):
        verts = [(p0, q0), (p1, q1), (p2, q2)]
        m_i = min(range(3), key=lambda k: verts[k][0])
        a0, b0 = verts[m_i]
        a1, b1 = verts[(m_i + 1) % 3]
        a2, b2 = verts[(m_i + 2) % 3]
        if min(a1, b2) < min(a2, b1):
            return [[a0, a1, a2, b2], [a0, a1, b2, b1], [a0, b0, b1, b2]]
        return [[a0, a1, a2, b1], [a0, a2, b1, b2], [a0, b0, b1, b2]]

    tets_list = []
    for iz in range(nz):
        for it in range(ntheta):
            c0, c1 = nid(iz, 0, 0), nid(iz + 1, 0, 0)
            a0, b0 = nid(iz, 1, it), nid(iz, 1, it + 1)
            a1, b1 = nid(iz + 1, 1, it), nid(iz + 1, 1, it + 1)
            tets_list.extend(prism_to_tets(c0, a0, b0, c1, a1, b1))
            for ir in range(1, nr):
                p00, p01 = nid(iz, ir, it), nid(iz, ir, it + 1)
                p10, p11 = nid(iz, ir + 1, it), nid(iz, ir + 1, it + 1)
                q00, q01 = nid(iz + 1, ir, it), nid(iz + 1, ir, it + 1)
                q10, q11 = nid(iz + 1, ir + 1, it), nid(iz + 1, ir + 1, it + 1)
                tets_list.extend(prism_to_tets(p00, p10, p11, q00, q10, q11))
                tets_list.extend(prism_to_tets(p00, p11, p01, q00, q11, q01))
    tets = np.asarray(tets_list, dtype=np.int32)

    freq = 2000.0
    p_fem, _ = ultra_session.thermoviscous_fem_3d(nodes, tets, freq_hz=freq, threads=16)
    assert np.isfinite(p_fem).all()
    p_in = abs(p_fem[nid(0, 0, 0)])
    p_out = abs(p_fem[nid(nz, 0, 0)])
    alpha_fem = -math.log(max(p_out, 1e-12) / max(p_in, 1e-12)) / l_cyl
    k_c, _, _ = ultra_session.thermoviscous(0, r_cyl, l_cyl, [freq])
    alpha_ref = float(k_c[0].imag)
    rel_err = abs(alpha_fem - alpha_ref) / alpha_ref
    assert rel_err < 0.15, f"alpha_fem={alpha_fem:.4f}, ref={alpha_ref:.4f}, rel_err={rel_err:.4f}"


def test_18_nonuniform_aero_and_mesh_io_roundtrip(ultra_session, tmp_path):
    nx, ny, nz, steps = 48, 48, 48, 120
    dx, dt = 0.02, 2e-5
    yy = np.linspace(-1.0, 1.0, ny, dtype=np.float32)[None, :, None]
    u0x = np.broadcast_to((60.0 * (1.0 - yy * yy)), (nz, ny, nx)).copy()
    zeros = np.zeros_like(u0x)
    rec_flow, _ = ultra_session.aero_convected_nonuniform(
        u0x, zeros, zeros, steps, dx, dt, c0=343.0, src=(16, 24, 24), rec=(34, 24, 24), pml_layers=6, threads=16
    )
    rec_zero, _ = ultra_session.aero_convected_nonuniform(
        zeros, zeros, zeros, steps, dx, dt, c0=343.0, src=(16, 24, 24), rec=(34, 24, 24), pml_layers=6, threads=16
    )
    assert np.isfinite(rec_flow).all() and np.max(np.abs(rec_flow)) > 1e-4
    t_flow = int(np.argmax(np.abs(rec_flow)))
    t_zero = int(np.argmax(np.abs(rec_zero)))
    assert t_flow < t_zero

    # Mesh I/O round-trip: OBJ, Binary STL, ASCII STL, Gmsh v2.2 & v4.1, VTK
    vb, tb = make_box_mesh(2.0, 1.5, 1.0)
    obj_p = str(tmp_path / "box.obj")
    save_obj(obj_p, vb, tb)
    vo, to = load_obj(obj_p)
    assert vo.shape == vb.shape and to.shape == tb.shape

    stl_bin = str(tmp_path / "box_bin.stl")
    save_stl_binary(stl_bin, vb, tb)
    vsb, tsb = load_stl(stl_bin)
    assert vsb.shape[0] == 8 and tsb.shape == tb.shape

    stl_asc = str(tmp_path / "box_asc.stl")
    with open(stl_asc, "w", encoding="utf-8") as f:
        f.write("solid box\n")
        for tri in tb:
            f.write("facet normal 0 0 1\nouter loop\n")
            for vi in tri:
                f.write(f"vertex {vb[vi,0]} {vb[vi,1]} {vb[vi,2]}\n")
            f.write("endloop\nendfacet\n")
        f.write("endsolid box\n")
    vsa, tsa = load_stl(stl_asc)
    assert vsa.shape[0] == 8 and tsa.shape == tb.shape

    msh2 = str(tmp_path / "tet_v2.msh")
    with open(msh2, "w", encoding="utf-8") as f:
        f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n4\n")
        f.write("1 0 0 0\n2 1 0 0\n3 0 1 0\n4 0 0 1\n$EndNodes\n$Elements\n2\n")
        f.write("1 2 2 0 1 1 2 3\n2 4 2 0 1 1 2 3 4\n$EndElements\n")
    m2 = load_msh(msh2)
    assert m2["nodes"].shape == (4, 3) and m2["tris"].shape == (1, 3) and m2["tets"].shape == (1, 4)

    msh4 = str(tmp_path / "tet_v4.msh")
    with open(msh4, "w", encoding="utf-8") as f:
        f.write("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n1 4 1 4\n3 1 0 4\n1\n2\n3\n4\n")
        f.write("0 0 0\n1 0 0\n0 1 0\n0 0 1\n$EndNodes\n$Elements\n1 1 1 1\n3 1 4 1\n1 1 2 3 4\n$EndElements\n")
    m4 = load_msh(msh4)
    assert m4["nodes"].shape == (4, 3) and m4["tets"].shape == (1, 4)

    vtk_p = str(tmp_path / "out.vtk")
    save_vtk_unstructured(vtk_p, m4["nodes"], tets=m4["tets"], point_data={"p": np.ones(4, dtype=np.complex64)})
    assert (tmp_path / "out.vtk").read_text(encoding="utf-8").startswith("# vtk DataFile Version 3.0")


def mie_point_source_hrtf_exact(ka: float, kr: float, cos_theta: np.ndarray, n_terms: int = 32) -> np.ndarray:
    p_tot = np.zeros_like(cos_theta, dtype=np.complex128)
    for n in range(n_terms):
        dhn_a = spherical_jn(n, ka, derivative=True) + 1j * spherical_yn(n, ka, derivative=True)
        hn_r = spherical_jn(n, kr) + 1j * spherical_yn(n, kr)
        p_tot += (2 * n + 1) * (hn_r / dhn_a) * eval_legendre(n, cos_theta)
    return -(kr * np.exp(-1j * kr) / (ka ** 2)) * p_tot


def test_19_reciprocal_hrtf_rigid_sphere_analytical(ultra_session):
    c0 = 343.0
    a = 0.0875
    r_eval = 1.47
    vs, ts = make_icosphere(radius=a, subdiv=4)  # 5,120 triangles (ear-resolution ~6.5mm)
    cens = np.mean(vs[ts], axis=1)
    # Pick symmetric left/right triangles (prefer +x, +z tie-breaker so tri_l and tri_r are exact y-mirrors)
    score_l = np.linalg.norm(cens - np.array([0.005, a, 0.005]), axis=1)
    score_r = np.linalg.norm(cens - np.array([0.005, -a, 0.005]), axis=1)
    tri_l = int(np.argmin(score_l))
    tri_r = int(np.argmin(score_r))

    thetas = np.linspace(0.0, math.pi, 37)
    eval_pts = np.stack([
        r_eval * np.sin(thetas),
        r_eval * np.cos(thetas),
        np.zeros_like(thetas),
    ], axis=1).astype(np.float32)

    freqs = np.array([500.0, 2000.0, 4000.0, 8000.0, 12000.0], dtype=np.float32)
    dir_l = cens[tri_l] / np.linalg.norm(cens[tri_l])
    cos_th_l = (eval_pts / r_eval) @ dir_l

    for use_gpu in (False, True):
        if use_gpu and not ultra_session.ping()["cuda_available"]:
            continue
        p_eval, _, _, _ = ultra_session.bem_hrtf(
            vs, ts, freqs,
            src_tri_groups=[[tri_l], [tri_r]],
            eval_pts=eval_pts,
            c=c0, rho=1.21,
            velocity_mode=True,
            ref_center=(0.0, 0.0, 0.0),
            normalize_hrtf=True,
            tol=1e-4, max_iter=200,
            use_gpu=use_gpu, threads=32,
        )
        assert p_eval.shape == (len(freqs), 2, len(thetas))
        assert np.isfinite(p_eval).all()

        # Left/Right mirror symmetry check along y -> -y (thetas[k] vs thetas[-1-k])
        sym_err = np.linalg.norm(np.abs(p_eval[:, 0, :]) - np.abs(p_eval[:, 1, ::-1])) / np.linalg.norm(np.abs(p_eval[:, 0, :]))
        assert sym_err < 2e-2, f"use_gpu={use_gpu} L/R symmetry error {sym_err:.4f} >= 0.02"

        sd_list = []
        for fi, f in enumerate(freqs):
            k = 2.0 * math.pi * float(f) / c0
            h_ref = mie_point_source_hrtf_exact(k * a, k * r_eval, cos_th_l)
            sd_db = float(np.sqrt(np.mean((20.0 * np.log10(np.maximum(np.abs(p_eval[fi, 0]), 1e-6) / np.maximum(np.abs(h_ref), 1e-6))) ** 2)))
            sd_list.append(sd_db)
        assert max(sd_list) < 0.35, f"use_gpu={use_gpu} max SD {max(sd_list):.3f} dB >= 0.35 dB (per-freq={sd_list})"


def test_20_room_scene_sabine_eyring_los_and_cpu_gpu_match(ultra_session):
    lx, ly, lz = 8.0, 6.0, 4.0
    v_box, t_box = make_box_mesh(lx, ly, lz)
    # Subdivide each triangle 4x twice -> 12 * 16 = 192 triangles (or add internal barrier)
    # Add an internal rigid barrier wall at x=4.0, y in [1.5, 4.5], z in [0.0, 3.0]
    vb = np.array([
        [4.0, 1.5, 0.0], [4.0, 4.5, 0.0], [4.0, 4.5, 3.0], [4.0, 1.5, 3.0],
    ], dtype=np.float32)
    tb = np.array([[8, 9, 10], [8, 10, 11]], dtype=np.int32)
    verts = np.vstack([v_box, vb])
    tris = np.vstack([t_box, tb])
    tri_mat = np.zeros(len(tris), dtype=np.int32)
    alpha_8 = np.array([[0.12, 0.16, 0.22, 0.28, 0.35, 0.42, 0.50, 0.55]], dtype=np.float32)
    scat_8 = np.full((1, 8), 0.35, dtype=np.float32)

    sid = ultra_session.create_room_scene(verts, tris, tri_mat_id=tri_mat, mat_abs_8band=alpha_8, mat_scat_8band=scat_8)
    try:
        # Pair 0: LOS (both on left side of barrier); Pair 1: Non-LOS (across barrier)
        srcs = np.array([[2.0, 3.0, 1.5], [2.0, 3.0, 1.5]], dtype=np.float32)
        recs = np.array([[3.5, 3.0, 1.5], [6.0, 3.0, 1.5]], dtype=np.float32)
        fs = 16000
        dur = 1.0

        etc_cpu, _ = ultra_session.raytrace_batch(
            sid, srcs, recs, fs=fs, duration_s=dur, n_rays=8192, max_bounces=48,
            rec_radius=0.5, ambisonics_order=1, enable_diffraction=False, output_mode="etc", use_gpu=False, threads=32,
        )
        rir_cpu, _ = ultra_session.raytrace_batch(
            sid, srcs[:1], recs[:1], fs=fs, duration_s=dur, n_rays=8192, max_bounces=48,
            rec_radius=0.5, ambisonics_order=1, enable_diffraction=False, output_mode="rir", use_gpu=False, threads=32,
        )
        assert etc_cpu.shape == (2, 4, 8, 1000)
        assert rir_cpu.shape == (1, 4, fs)
        # Zero-mean check
        dc_ratio = abs(float(np.mean(rir_cpu[0, 0]))) / (float(np.sqrt(np.mean(rir_cpu[0, 0] ** 2))) + 1e-12)
        assert dc_ratio < 0.05

        # Direct TOA check on LOS pair (dist = 1.5 m -> 4.37 ms -> ~sample 70)
        peak_samp = int(np.argmax(np.abs(rir_cpu[0, 0, :300])))
        assert abs(peak_samp / fs - 1.5 / 343.0) < 0.001

        # Eyring RT60 check at 1 kHz (band 3, alpha=0.28)
        vol = lx * ly * lz
        surf = 2.0 * (lx * ly + ly * lz + lx * lz) + 2.0 * (3.0 * 3.0)
        rt60_eyring = 0.161 * vol / (-surf * math.log(1.0 - float(alpha_8[0, 3])))
        edc = np.cumsum(etc_cpu[0, 0, 3, ::-1])[::-1]
        edc_db = 10.0 * np.log10(np.maximum(edc / max(edc[0], 1e-30), 1e-12))
        i5 = int(np.argmax(edc_db <= -5.0))
        i25 = int(np.argmax(edc_db <= -25.0))
        rt60_sim = 3.0 * (i25 - i5) * 0.001
        assert abs(rt60_sim - rt60_eyring) / rt60_eyring < 0.20, f"RT60 sim={rt60_sim:.3f}s vs Eyring={rt60_eyring:.3f}s"

        if ultra_session.ping()["cuda_available"]:
            etc_gpu, _ = ultra_session.raytrace_batch(
                sid, srcs, recs, fs=fs, duration_s=dur, n_rays=8192, max_bounces=48,
                rec_radius=0.5, ambisonics_order=1, enable_diffraction=False, output_mode="etc", use_gpu=True,
            )
            edc_g = np.cumsum(etc_gpu[0, 0, 3, ::-1])[::-1]
            edc_gdb = 10.0 * np.log10(np.maximum(edc_g / max(edc_g[0], 1e-30), 1e-12))
            ig5 = int(np.argmax(edc_gdb <= -5.0))
            ig25 = int(np.argmax(edc_gdb <= -25.0))
            rt60_gpu = 3.0 * (ig25 - ig5) * 0.001
            assert abs(rt60_gpu - rt60_sim) / max(rt60_sim, 1e-6) < 0.10
    finally:
        ultra_session.destroy_room_scene(sid)
