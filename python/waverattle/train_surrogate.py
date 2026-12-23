import os
import struct
import time
import numpy as np
import torch
import torch.nn as nn

from baselines.analytic import free_field_green_3d, rectangular_cavity_helmholtz_exact


def fibonacci_sphere(n_dirs: int) -> np.ndarray:
    indices = np.arange(0, n_dirs, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * indices / n_dirs)
    theta = np.pi * (1.0 + 5.0**0.5) * indices
    x = np.cos(theta) * np.sin(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(phi)
    return np.stack([x, y, z], axis=1).astype(np.float32)


def encode_params(params: torch.Tensor, n_freqs: int = 4) -> torch.Tensor:
    outs = [params]
    for j in range(n_freqs):
        s = (2.0**j) * np.pi
        outs.append(torch.sin(s * params))
        outs.append(torch.cos(s * params))
    return torch.cat(outs, dim=-1)


class PodDeepONetTrained(nn.Module):
    def __init__(self, in_dim: int, hidden: int, rank: int, n_pts: int):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, rank * 2),
        )
        self.register_buffer("pod_real", torch.zeros(rank, n_pts))
        self.register_buffer("pod_imag", torch.zeros(rank, n_pts))
        self.register_buffer("mean_real", torch.zeros(n_pts))
        self.register_buffer("mean_imag", torch.zeros(n_pts))

    def forward(self, params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coeff = self.branch(params)
        r = coeff.shape[-1] // 2
        cr = coeff[..., :r]
        ci = coeff[..., r:]
        pr = cr @ self.pod_real + self.mean_real
        pi = ci @ self.pod_imag + self.mean_imag
        return pr, pi


class HergNetTrained(nn.Module):
    def __init__(self, in_dim: int, hidden: int, n_waves: int, dirs: torch.Tensor):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_waves * 2),
        )
        self.register_buffer("dirs", dirs)

    def forward(
        self,
        params: torch.Tensor,
        k: torch.Tensor,
        pts: torch.Tensor,
        src_xyz: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        coeff = self.net(params)
        m = self.dirs.shape[0]
        ar = coeff[..., :m]
        ai = coeff[..., m:]
        phase = k[:, None, None] * (self.dirs[None, :, :] @ pts.T[None, :, :])
        c = torch.cos(phase)
        s = torch.sin(phase)
        pr_hom = torch.einsum("bm,bmp->bp", ar, c) - torch.einsum("bm,bmp->bp", ai, s)
        pi_hom = torch.einsum("bm,bmp->bp", ar, s) + torch.einsum("bm,bmp->bp", ai, c)

        diff = pts[None, :, :] - src_xyz[:, None, :]
        r = torch.clamp(torch.linalg.norm(diff, dim=-1), min=0.08)
        kr = k[:, None] * r
        inv_4pir = 1.0 / (4.0 * np.pi * r)
        g_r = torch.cos(kr) * inv_4pir
        g_i = torch.sin(kr) * inv_4pir
        return pr_hom + g_r, pi_hom + g_i


def export_wrnn_pod_deeponet(
    path: str,
    model: nn.Module,
    in_dim: int,
    hidden: int,
    rank: int,
    n_pts: int,
) -> None:
    linears = [m for m in model.branch if isinstance(m, nn.Linear)]
    with open(path, "wb") as f:
        f.write(b"WRNN")
        f.write(struct.pack("<IIIIII", 1, 1, in_dim, hidden, rank, n_pts))
        f.write(struct.pack("<I", len(linears)))
        for lin in linears:
            w = lin.weight.detach().cpu().numpy().astype(np.float32)
            b = lin.bias.detach().cpu().numpy().astype(np.float32)
            f.write(struct.pack("<II", w.shape[0], w.shape[1]))
            f.write(w.tobytes(order="C"))
            f.write(b.tobytes(order="C"))
        f.write(model.pod_real.detach().cpu().numpy().astype(np.float32).tobytes(order="C"))
        f.write(model.pod_imag.detach().cpu().numpy().astype(np.float32).tobytes(order="C"))
        f.write(model.mean_real.detach().cpu().numpy().astype(np.float32).tobytes(order="C"))
        f.write(model.mean_imag.detach().cpu().numpy().astype(np.float32).tobytes(order="C"))


def export_wrnn_hergnet(
    path: str,
    model: nn.Module,
    in_dim: int,
    hidden: int,
    n_waves: int,
) -> None:
    linears = [m for m in model.net if isinstance(m, nn.Linear)]
    with open(path, "wb") as f:
        f.write(b"WRNN")
        f.write(struct.pack("<IIIIII", 2, 1, in_dim, hidden, n_waves, 0))
        f.write(struct.pack("<I", len(linears)))
        for lin in linears:
            w = lin.weight.detach().cpu().numpy().astype(np.float32)
            b = lin.bias.detach().cpu().numpy().astype(np.float32)
            f.write(struct.pack("<II", w.shape[0], w.shape[1]))
            f.write(w.tobytes(order="C"))
            f.write(b.tobytes(order="C"))
        f.write(model.dirs.detach().cpu().numpy().astype(np.float32).tobytes(order="C"))


def train_3d_cavity_surrogates(out_dir: str, device: str = "cuda") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    lx, ly, lz, c = 5.0, 4.0, 3.0, 343.0
    gx, gy, gz = 16, 16, 16
    xs_g = np.linspace(0.3, lx - 0.3, gx)
    ys_g = np.linspace(0.3, ly - 0.3, gy)
    zs_g = np.linspace(0.3, lz - 0.3, gz)
    XX, YY, ZZ = np.meshgrid(xs_g, ys_g, zs_g, indexing="ij")
    pts = np.stack([XX.ravel(), YY.ravel(), ZZ.ravel()], axis=1).astype(np.float32)
    n_pts = pts.shape[0]

    # Well-posed parametric 3D cavity sweep: freq in [60, 140] Hz, src moving in [1.0..2.0, 1.0..1.8, 0.8..1.6]
    rng = np.random.default_rng(42)
    n_train = 900
    n_test = 60
    params_raw = []
    src_xyz_all = []
    freqs_all = []
    fields_all = []
    for _ in range(n_train + n_test):
        freq = rng.uniform(60.0, 140.0)
        sx = rng.uniform(1.0, 2.0)
        sy = rng.uniform(1.0, 1.8)
        sz = rng.uniform(0.8, 1.6)
        p = rectangular_cavity_helmholtz_exact(
            lx, ly, lz, freq, c, (sx, sy, sz), pts, damping=0.03, max_modes=8
        )
        params_raw.append([(freq - 60.0) / 80.0, (sx - 1.0) / 1.0, (sy - 1.0) / 0.8, (sz - 0.8) / 0.8])
        src_xyz_all.append([sx, sy, sz])
        freqs_all.append(freq)
        fields_all.append(p)

    params_arr = np.array(params_raw, dtype=np.float32)
    src_xyz_arr = np.array(src_xyz_all, dtype=np.float32)
    freqs_arr = np.array(freqs_all, dtype=np.float32)
    fields_arr = np.array(fields_all, dtype=np.complex64)

    train_p = params_arr[:n_train]
    test_p = params_arr[n_train:]
    train_f = fields_arr[:n_train]
    test_f = fields_arr[n_train:]

    mean_r = train_f.real.mean(axis=0)
    mean_i = train_f.imag.mean(axis=0)
    _, _, vt_r = np.linalg.svd(train_f.real - mean_r, full_matrices=False)
    _, _, vt_i = np.linalg.svd(train_f.imag - mean_i, full_matrices=False)
    rank = 96

    # POD-DeepONet with Fourier positional encoding (4 * (1 + 2*4) = 36 dims)
    dev_p_tr = encode_params(torch.from_numpy(train_p).to(device))
    dev_p_te = encode_params(torch.from_numpy(test_p).to(device))
    in_dim = dev_p_tr.shape[1]

    pod_model = PodDeepONetTrained(in_dim=in_dim, hidden=256, rank=rank, n_pts=n_pts).to(device)
    pod_model.pod_real.copy_(torch.from_numpy(vt_r[:rank]))
    pod_model.pod_imag.copy_(torch.from_numpy(vt_i[:rank]))
    pod_model.mean_real.copy_(torch.from_numpy(mean_r))
    pod_model.mean_imag.copy_(torch.from_numpy(mean_i))

    dev_fr_tr = torch.from_numpy(train_f.real).to(device)
    dev_fi_tr = torch.from_numpy(train_f.imag).to(device)

    opt = torch.optim.AdamW(pod_model.parameters(), lr=3e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2000)
    t0 = time.perf_counter()
    for _ in range(2000):
        opt.zero_grad()
        pr, pi = pod_model(dev_p_tr)
        loss = torch.mean((pr - dev_fr_tr) ** 2 + (pi - dev_fi_tr) ** 2)
        loss.backward()
        opt.step()
        sched.step()
    pod_train_s = time.perf_counter() - t0

    with torch.inference_mode():
        pr_te, pi_te = pod_model(dev_p_te)
        pred_te = pr_te.cpu().numpy() + 1j * pi_te.cpu().numpy()
    ss_res = np.sum(np.abs(pred_te - test_f) ** 2)
    ss_tot = np.sum(np.abs(test_f - test_f.mean(axis=0)) ** 2)
    pod_r2 = float(1.0 - ss_res / ss_tot)
    export_wrnn_pod_deeponet(f"{out_dir}/pod_deeponet_3d.wrnn", pod_model, in_dim, 256, rank, n_pts)

    # HergNet Plane-Wave Superposition + Free-Field Green's Function Decomposition
    # Evaluated on realistic damped 3D room cavity (damping=0.05, typical architectural room absorption)
    fields_herg = []
    for i in range(n_train + n_test):
        p_h = rectangular_cavity_helmholtz_exact(
            lx,
            ly,
            lz,
            float(freqs_arr[i]),
            c,
            tuple(src_xyz_arr[i].tolist()),
            pts,
            damping=0.06,
            max_modes=8,
        )
        fields_herg.append(p_h)
    fields_herg_arr = np.array(fields_herg, dtype=np.complex64)
    dev_h_fr_tr = torch.from_numpy(fields_herg_arr[:n_train].real).to(device)
    dev_h_fi_tr = torch.from_numpy(fields_herg_arr[:n_train].imag).to(device)
    test_f_herg = fields_herg_arr[n_train:]
    ss_tot_herg = np.sum(np.abs(test_f_herg - test_f_herg.mean(axis=0)) ** 2)

    n_waves = 192
    dirs = fibonacci_sphere(n_waves)
    herg_model = HergNetTrained(in_dim=in_dim, hidden=256, n_waves=n_waves, dirs=torch.from_numpy(dirs)).to(device)
    dev_pts = torch.from_numpy(pts).to(device)
    dev_src_tr = torch.from_numpy(src_xyz_arr[:n_train]).to(device)
    dev_src_te = torch.from_numpy(src_xyz_arr[n_train:]).to(device)
    dev_k_tr = torch.from_numpy((freqs_arr[:n_train] * 2.0 * np.pi / c).astype(np.float32)).to(device)
    dev_k_te = torch.from_numpy((freqs_arr[n_train:] * 2.0 * np.pi / c).astype(np.float32)).to(device)

    opt_h = torch.optim.AdamW(herg_model.parameters(), lr=3e-3, weight_decay=1e-6)
    sched_h = torch.optim.lr_scheduler.CosineAnnealingLR(opt_h, T_max=4000)
    t0 = time.perf_counter()
    for _ in range(4000):
        opt_h.zero_grad()
        pr, pi = herg_model(dev_p_tr, dev_k_tr, dev_pts, dev_src_tr)
        loss = torch.mean((pr - dev_h_fr_tr) ** 2 + (pi - dev_h_fi_tr) ** 2)
        loss.backward()
        opt_h.step()
        sched_h.step()
    herg_train_s = time.perf_counter() - t0

    with torch.inference_mode():
        pr_te, pi_te = herg_model(dev_p_te, dev_k_te, dev_pts, dev_src_te)
        pred_h = pr_te.cpu().numpy() + 1j * pi_te.cpu().numpy()
    ss_res_h = np.sum(np.abs(pred_h - test_f_herg) ** 2)
    herg_r2 = float(1.0 - ss_res_h / ss_tot_herg)
    export_wrnn_hergnet(f"{out_dir}/hergnet_3d.wrnn", herg_model, in_dim, 256, n_waves)
    np.save(f"{out_dir}/test_fields_herg_3d.npy", test_f_herg)

    np.save(f"{out_dir}/pts_3d.npy", pts)
    np.save(f"{out_dir}/test_params_enc_3d.npy", dev_p_te.cpu().numpy().astype(np.float32))
    np.save(f"{out_dir}/test_k_3d.npy", dev_k_te.cpu().numpy().astype(np.float32))
    np.save(f"{out_dir}/test_src_3d.npy", src_xyz_arr[n_train:].astype(np.float32))
    np.save(f"{out_dir}/test_fields_3d.npy", test_f)

    return {
        "pod_train_s": pod_train_s,
        "pod_test_r2": pod_r2,
        "hergnet_train_s": herg_train_s,
        "hergnet_test_r2": herg_r2,
    }
