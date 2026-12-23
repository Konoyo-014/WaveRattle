import json
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
import numpy as np

WR_MAGIC = 0x55525756


def _find_binary(binary_path: str | None = None) -> str:
    if binary_path is not None:
        return binary_path
    env_bin = os.environ.get("WAVERATTLE_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "bazel-bin" / "crates" / "waverattle" / "waverattle",
        repo_root / "build" / "waverattle",
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    which_bin = shutil.which("waverattle")
    if which_bin:
        return which_bin
    raise FileNotFoundError(
        "waverattle binary not found. Build it with CMake "
        "(`cmake -B build && cmake --build build -j`), Bazel "
        "(`bazel build --define=kernel=avx512 //crates/waverattle:waverattle`), "
        "or set WAVERATTLE_BIN=/path/to/waverattle."
    )


def _find_cuda_lib() -> str:
    env_lib = os.environ.get("WAVERATTLE_CUDA_LIB")
    if env_lib and Path(env_lib).is_file():
        return env_lib
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "native" / "libwave_cuda.so",
        repo_root / "build" / "libwave_cuda.so",
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    return ""


def _read_exact(stream, nbytes: int) -> bytes:
    buf = bytearray(nbytes)
    _read_exact_into(stream, memoryview(buf))
    return bytes(buf)


def _read_exact_into(stream, view: memoryview) -> None:
    total = len(view)
    pos = 0
    while pos < total:
        n = stream.readinto(view[pos:])
        if not n:
            raise EOFError("waverattle IPC stream closed unexpectedly")
        pos += n


def write_wrb_f32(path: str, arr: np.ndarray) -> None:
    arr_c = np.ascontiguousarray(arr, dtype=np.float32)
    with open(path, "wb") as f:
        f.write(b"WRB1")
        f.write(struct.pack("<II", arr_c.ndim, arr_c.size))
        for d in arr_c.shape:
            f.write(struct.pack("<I", d))
        f.write(arr_c.tobytes(order="C"))


def read_wrb_f32(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"WRB1":
            raise ValueError(f"Invalid WRB1 magic: {magic!r}")
        ndim, size = struct.unpack("<II", f.read(8))
        shape = struct.unpack(f"<{ndim}I", f.read(4 * ndim))
        data = np.frombuffer(f.read(size * 4), dtype=np.float32).copy()
        return data.reshape(shape)


class WaveRattle:
    def __init__(self, binary_path: str | None = None):
        self.binary = _find_binary(binary_path)
        self.binary_path = self.binary
        self._proc = None

    def _ensure_ipc(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        env = os.environ.copy()
        env.setdefault("GOMP_SPINCOUNT", "100000")
        cuda_lib = _find_cuda_lib()
        if cuda_lib:
            env.setdefault("WAVERATTLE_CUDA_LIB", cuda_lib)
        self._proc = subprocess.Popen(
            [self.binary, "serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )

    def __enter__(self):
        self._ensure_ipc()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
            finally:
                self._proc = None

    def _call(self, opcode: int, payload: bytes):
        self._ensure_ipc()
        hdr = struct.pack("<III", WR_MAGIC, opcode, len(payload))
        self._proc.stdin.write(hdr)
        if payload:
            self._proc.stdin.write(payload)
        self._proc.stdin.flush()

        status, compute_s, nf = struct.unpack("<IdI", _read_exact(self._proc.stdout, 16))
        if nf > 0:
            out_f = np.empty(nf, dtype=np.float32)
            _read_exact_into(self._proc.stdout, memoryview(out_f).cast("B"))
        else:
            out_f = np.empty(0, dtype=np.float32)
        (ni,) = struct.unpack("<I", _read_exact(self._proc.stdout, 4))
        if ni > 0:
            aux_i = np.empty(ni, dtype=np.int32)
            _read_exact_into(self._proc.stdout, memoryview(aux_i).cast("B"))
        else:
            aux_i = np.empty(0, dtype=np.int32)
        if status != 0:
            raise RuntimeError(f"waverattle opcode {opcode} failed with status={status}")
        return compute_s, out_f, aux_i

    def run_cmd(self, subcmd: str, cfg: dict, work_dir: str | None = None) -> dict:
        if work_dir is None:
            tmp_root = tempfile.gettempdir()
            os.makedirs(tmp_root, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="waverattle_", dir=tmp_root) as tmp:
                return self._exec(subcmd, cfg, tmp)
        return self._exec(subcmd, cfg, work_dir)

    def _exec(self, subcmd: str, cfg: dict, work_dir: str) -> dict:
        cfg_path = os.path.join(work_dir, "config.json")
        out_meta = os.path.join(work_dir, "result.json")
        with open(cfg_path, "w") as f:
            json.dump(cfg, f)
        proc = subprocess.run(
            [self.binary, subcmd, "--config", cfg_path, "--out", out_meta],
            capture_output=True,
            text=True,
            check=True,
        )
        with open(out_meta) as f:
            res = json.load(f)
        res["_stdout"] = proc.stdout
        return res

    def ping(self) -> dict[str, bool]:
        _, _, aux_i = self._call(99, b"")
        return {
            "cuda_available": bool(aux_i[0]) if len(aux_i) > 0 else False,
            "cudss_available": bool(aux_i[1]) if len(aux_i) > 1 else False,
        }

    def fdtd(
        self,
        nx,
        ny,
        nz,
        steps,
        dx,
        dt,
        c=343.0,
        src=(10, 10, 10),
        rec=(20, 20, 20),
        scheme="iwb27",
        boundary_mode=3,
        robin_alpha=0.0,
        pml_layers=8,
        ade_a=None,
        ade_b=None,
        solid_mask=None,
        use_gpu=False,
        threads=32,
    ):
        scheme_id = 1 if scheme in ("iwb27", "iwb27_separable", 1) else 0
        a_arr = np.asarray([] if ade_a is None else ade_a, dtype=np.float32)
        b_arr = np.asarray([] if ade_b is None else ade_b, dtype=np.float32)
        n_poles = len(a_arr)
        has_solid = 1 if solid_mask is not None else 0
        hdr = struct.pack(
            "<4i3f6i2if5i",
            int(nx), int(ny), int(nz), int(steps),
            float(dx), float(dt), float(c),
            int(src[0]), int(src[1]), int(src[2]),
            int(rec[0]), int(rec[1]), int(rec[2]),
            int(scheme_id), int(boundary_mode), float(robin_alpha),
            int(pml_layers), int(n_poles), int(1 if use_gpu else 0), int(threads), int(has_solid),
        )
        parts = [hdr]
        if n_poles > 0:
            parts.append(np.ascontiguousarray(a_arr, dtype=np.float32).tobytes())
            parts.append(np.ascontiguousarray(b_arr, dtype=np.float32).tobytes())
        if has_solid:
            parts.append(np.ascontiguousarray(solid_mask, dtype=np.uint8).tobytes())
        compute_s, out_f, _ = self._call(1, b"".join(parts))
        return out_f, compute_s

    def sgemm(self, A, B, alpha=1.0, beta=0.0, use_gpu=False, threads=64):
        A32 = np.ascontiguousarray(A, dtype=np.float32)
        B32 = np.ascontiguousarray(B, dtype=np.float32)
        M, K = A32.shape
        K2, N = B32.shape
        assert K == K2
        hdr = struct.pack("<3i2f2i", int(M), int(N), int(K), float(alpha), float(beta), int(1 if use_gpu else 0), int(threads))
        compute_s, out_f, _ = self._call(2, hdr + A32.tobytes() + B32.tobytes())
        return out_f.reshape(M, N), compute_s

    def pod_deeponet(
        self,
        params_batch,
        layer_dims,
        weights_flat,
        biases_flat,
        pod_real,
        pod_imag,
        mean_real,
        mean_imag,
        use_gpu=False,
        threads=1,
    ):
        p32 = np.ascontiguousarray(params_batch, dtype=np.float32)
        batch, in_dim = p32.shape
        ld = np.ascontiguousarray(layer_dims, dtype=np.int32).reshape(-1, 2)
        n_layers = ld.shape[0]
        pr = np.ascontiguousarray(pod_real, dtype=np.float32)
        pi = np.ascontiguousarray(pod_imag, dtype=np.float32)
        rank, n_pts = pr.shape
        hdr = struct.pack("<7i", int(batch), int(in_dim), int(n_layers), int(rank), int(n_pts), int(1 if use_gpu else 0), int(threads))
        payload = b"".join([
            hdr, ld.tobytes(), p32.tobytes(),
            np.ascontiguousarray(weights_flat, dtype=np.float32).tobytes(),
            np.ascontiguousarray(biases_flat, dtype=np.float32).tobytes(),
            pr.tobytes(), pi.tobytes(),
            np.ascontiguousarray(mean_real, dtype=np.float32).tobytes(),
            np.ascontiguousarray(mean_imag, dtype=np.float32).tobytes(),
        ])
        compute_s, out_f, _ = self._call(3, payload)
        cpx = out_f.reshape(batch, n_pts, 2)
        return cpx[..., 0] + 1j * cpx[..., 1], compute_s

    def hergnet(
        self,
        params_batch,
        ks,
        srcs,
        pts,
        layer_dims,
        weights_flat,
        biases_flat,
        dirs,
        use_gpu=False,
        threads=1,
    ):
        p32 = np.ascontiguousarray(params_batch, dtype=np.float32)
        batch, in_dim = p32.shape
        pts32 = np.ascontiguousarray(pts, dtype=np.float32)
        n_pts = pts32.shape[0]
        ld = np.ascontiguousarray(layer_dims, dtype=np.int32).reshape(-1, 2)
        n_layers = ld.shape[0]
        dirs32 = np.ascontiguousarray(dirs, dtype=np.float32)
        n_waves = dirs32.shape[0]
        hdr = struct.pack("<7i", int(batch), int(n_pts), int(in_dim), int(n_layers), int(n_waves), int(1 if use_gpu else 0), int(threads))
        payload = b"".join([
            hdr, ld.tobytes(), p32.tobytes(),
            np.ascontiguousarray(ks, dtype=np.float32).tobytes(),
            np.ascontiguousarray(srcs, dtype=np.float32).tobytes(),
            pts32.tobytes(),
            np.ascontiguousarray(weights_flat, dtype=np.float32).tobytes(),
            np.ascontiguousarray(biases_flat, dtype=np.float32).tobytes(),
            dirs32.tobytes(),
        ])
        compute_s, out_f, _ = self._call(4, payload)
        cpx = out_f.reshape(batch, n_pts, 2)
        return cpx[..., 0] + 1j * cpx[..., 1], compute_s

    def voxelize(self, verts, tris, origin, dx, grid_shape, threads=16):
        v32 = np.ascontiguousarray(verts, dtype=np.float32)
        t32 = np.ascontiguousarray(tris, dtype=np.int32)
        nx, ny, nz = grid_shape
        hdr = struct.pack("<2i4f4i", v32.shape[0], t32.shape[0], float(origin[0]), float(origin[1]), float(origin[2]), float(dx), int(nx), int(ny), int(nz), int(threads))
        _, _, aux_i = self._call(5, hdr + v32.tobytes() + t32.tobytes())
        return aux_i.astype(np.uint8).reshape(nz, ny, nx)

    def tet_mesh(self, verts, tris, h_target, max_nodes=200000, max_tets=1200000, max_bfaces=200000, threads=16):
        v32 = np.ascontiguousarray(verts, dtype=np.float32)
        t32 = np.ascontiguousarray(tris, dtype=np.int32)
        hdr = struct.pack("<2if4i", v32.shape[0], t32.shape[0], float(h_target), int(max_nodes), int(max_tets), int(max_bfaces), int(threads))
        _, out_f, aux_i = self._call(6, hdr + v32.tobytes() + t32.tobytes())
        nn, nt, nb = int(aux_i[0]), int(aux_i[1]), int(aux_i[2])
        nodes = out_f.reshape(nn, 3)
        tets = aux_i[3 : 3 + nt * 4].reshape(nt, 4)
        bfaces = aux_i[3 + nt * 4 : 3 + nt * 4 + nb * 4].reshape(nb, 4)
        return nodes, tets, bfaces

    def fem_solve(
        self,
        nodes,
        tets,
        bfaces,
        freqs,
        order=1,
        c=343.0,
        rho=1.21,
        patch_beta_re=None,
        patch_beta_im=None,
        pml_flag=None,
        pml_box=(0.0, 1.0, 0.0, 1.0, 0.0, 1.0),
        pml_sigma=0.0,
        src=(0.2, 0.2, 0.2),
        tol=1e-6,
        max_iter=4000,
        threads=16,
    ):
        n32 = np.ascontiguousarray(nodes, dtype=np.float32)
        t32 = np.ascontiguousarray(tets, dtype=np.int32)
        b32 = np.ascontiguousarray(bfaces, dtype=np.int32)
        f32 = np.ascontiguousarray(freqs, dtype=np.float32)
        if patch_beta_re is None:
            patch_beta_re = np.zeros(1, dtype=np.float32)
        if patch_beta_im is None:
            patch_beta_im = np.zeros(len(patch_beta_re), dtype=np.float32)
        pz_re = np.ascontiguousarray(patch_beta_re, dtype=np.float32)
        pz_im = np.ascontiguousarray(patch_beta_im, dtype=np.float32)
        has_pml = 1 if pml_flag is not None else 0
        hdr = struct.pack(
            "<5i2f2i11f2i",
            n32.shape[0], t32.shape[0], b32.shape[0], int(order), len(f32),
            float(c), float(rho), len(pz_re), int(has_pml),
            float(pml_box[0]), float(pml_box[1]), float(pml_box[2]),
            float(pml_box[3]), float(pml_box[4]), float(pml_box[5]),
            float(pml_sigma), float(src[0]), float(src[1]), float(src[2]),
            float(tol), int(max_iter), int(threads),
        )
        parts = [hdr, n32.tobytes(), t32.tobytes(), b32.tobytes(), f32.tobytes(), pz_re.tobytes(), pz_im.tobytes()]
        if has_pml:
            parts.append(np.ascontiguousarray(pml_flag, dtype=np.int32).tobytes())
        compute_s, out_f, aux_i = self._call(7, b"".join(parts))
        p_ri = out_f.reshape(len(f32), n32.shape[0], 2)
        return p_ri[..., 0] + 1j * p_ri[..., 1], int(aux_i[0]), compute_s

    def fem_eigenmodes(self, nodes, tets, c=343.0, order=1, n_modes=6, threads=16):
        n32 = np.ascontiguousarray(nodes, dtype=np.float32)
        t32 = np.ascontiguousarray(tets, dtype=np.int32)
        hdr = struct.pack("<2if3i", n32.shape[0], t32.shape[0], float(c), int(order), int(n_modes), int(threads))
        compute_s, out_f, _ = self._call(8, hdr + n32.tobytes() + t32.tobytes())
        freqs_hz = out_f[:n_modes]
        modes = out_f[n_modes:].reshape(n_modes, n32.shape[0])
        return freqs_hz, modes, compute_s

    def bem_solve(
        self,
        verts,
        tris,
        freqs,
        c=343.0,
        rho=1.21,
        is_scattering=True,
        src=(0.0, 0.0, 0.0),
        eval_pts=None,
        tol=1e-5,
        max_iter=400,
        use_gpu=False,
        threads=16,
    ):
        v32 = np.ascontiguousarray(verts, dtype=np.float32)
        t32 = np.ascontiguousarray(tris, dtype=np.int32)
        f32 = np.ascontiguousarray(freqs, dtype=np.float32)
        ep32 = np.ascontiguousarray(eval_pts, dtype=np.float32) if eval_pts is not None else np.empty((0, 3), dtype=np.float32)
        n_eval = ep32.shape[0]
        hdr = struct.pack(
            "<3i2fi3fif3i",
            v32.shape[0], t32.shape[0], len(f32), float(c), float(rho),
            int(1 if is_scattering else 0), float(src[0]), float(src[1]), float(src[2]),
            int(n_eval), float(tol), int(max_iter), int(1 if use_gpu else 0), int(threads),
        )
        parts = [hdr, v32.tobytes(), t32.tobytes(), f32.tobytes()]
        if n_eval > 0:
            parts.append(ep32.tobytes())
        compute_s, out_f, _ = self._call(9, b"".join(parts))
        surf_n = len(f32) * t32.shape[0] * 2
        ps_ri = out_f[:surf_n].reshape(len(f32), t32.shape[0], 2)
        p_surf = ps_ri[..., 0] + 1j * ps_ri[..., 1]
        if n_eval > 0:
            pe_ri = out_f[surf_n:].reshape(len(f32), n_eval, 2)
            p_eval = pe_ri[..., 0] + 1j * pe_ri[..., 1]
        else:
            p_eval = np.empty((len(f32), 0), dtype=np.complex64)
        return p_surf, p_eval, compute_s

    def bem_hmatrix(
        self,
        verts,
        tris,
        freqs,
        c=343.0,
        rho=1.21,
        is_scattering=True,
        src=(0.0, 0.0, 0.0),
        eval_pts=None,
        tol=1e-4,
        max_iter=150,
        threads=32,
    ):
        v32 = np.ascontiguousarray(verts, dtype=np.float32)
        t32 = np.ascontiguousarray(tris, dtype=np.int32)
        f32 = np.ascontiguousarray(freqs, dtype=np.float32)
        ep32 = np.ascontiguousarray(eval_pts, dtype=np.float32) if eval_pts is not None else np.empty((0, 3), dtype=np.float32)
        n_eval = ep32.shape[0]
        hdr = struct.pack(
            "<3i2fi3fif2i",
            v32.shape[0], t32.shape[0], len(f32), float(c), float(rho),
            int(1 if is_scattering else 0), float(src[0]), float(src[1]), float(src[2]),
            int(n_eval), float(tol), int(max_iter), int(threads),
        )
        parts = [hdr, v32.tobytes(), t32.tobytes(), f32.tobytes()]
        if n_eval > 0:
            parts.append(ep32.tobytes())
        compute_s, out_f, _ = self._call(16, b"".join(parts))
        surf_n = len(f32) * t32.shape[0] * 2
        eval_n = len(f32) * n_eval * 2
        ps_ri = out_f[:surf_n].reshape(len(f32), t32.shape[0], 2)
        p_surf = ps_ri[..., 0] + 1j * ps_ri[..., 1]
        if n_eval > 0:
            pe_ri = out_f[surf_n : surf_n + eval_n].reshape(len(f32), n_eval, 2)
            p_eval = pe_ri[..., 0] + 1j * pe_ri[..., 1]
        else:
            p_eval = np.empty((len(f32), 0), dtype=np.complex64)
        comp_ratio = float(out_f[-1])
        return p_surf, p_eval, comp_ratio, compute_s

    def dgtd(self, nodes, tets, c=343.0, rho=1.21, wall_refl=0.95, src=(0.2, 0.2, 0.2), rec=(0.7, 0.5, 0.3), dt=2e-5, steps=500, threads=16):
        n32 = np.ascontiguousarray(nodes, dtype=np.float32)
        t32 = np.ascontiguousarray(tets, dtype=np.int32)
        hdr = struct.pack(
            "<2i10f2i",
            n32.shape[0], t32.shape[0], float(c), float(rho), float(wall_refl),
            float(src[0]), float(src[1]), float(src[2]),
            float(rec[0]), float(rec[1]), float(rec[2]),
            float(dt), int(steps), int(threads),
        )
        compute_s, out_f, _ = self._call(10, hdr + n32.tobytes() + t32.tobytes())
        return out_f, compute_s

    def vibro_fsi(
        self,
        nodes,
        tets,
        elem_domain,
        freqs,
        rho_f=1.21,
        c_f=343.0,
        E_young=70e9,
        nu_poisson=0.33,
        rho_s=2700.0,
        eta_loss=0.01,
        force=(1.0, 0.0, 0.0),
        src_node=0,
        threads=16,
    ):
        n32 = np.ascontiguousarray(nodes, dtype=np.float32)
        t32 = np.ascontiguousarray(tets, dtype=np.int32)
        ed32 = np.ascontiguousarray(elem_domain, dtype=np.int32)
        f32 = np.ascontiguousarray(freqs, dtype=np.float32)
        hdr = struct.pack(
            "<3i9f2i",
            n32.shape[0], t32.shape[0], len(f32),
            float(rho_f), float(c_f), float(E_young), float(nu_poisson), float(rho_s), float(eta_loss),
            float(force[0]), float(force[1]), float(force[2]), int(src_node), int(threads),
        )
        compute_s, out_f, _ = self._call(11, hdr + n32.tobytes() + t32.tobytes() + ed32.tobytes() + f32.tobytes())
        pf_n = len(f32) * n32.shape[0] * 2
        pf_ri = out_f[:pf_n].reshape(len(f32), n32.shape[0], 2)
        us_ri = out_f[pf_n:].reshape(len(f32), n32.shape[0], 3, 2)
        return pf_ri[..., 0] + 1j * pf_ri[..., 1], us_ri[..., 0] + 1j * us_ri[..., 1], compute_s

    def thermoviscous(
        self,
        geom_kind,
        geom_param,
        length_m,
        freqs,
        rho0=1.21,
        c0=343.0,
        mu=1.84e-5,
        kappa_th=0.026,
        cp=1005.0,
        gamma_gas=1.4,
    ):
        f32 = np.ascontiguousarray(freqs, dtype=np.float32)
        hdr = struct.pack(
            "<i2fi6f",
            int(geom_kind), float(geom_param), float(length_m), len(f32),
            float(rho0), float(c0), float(mu), float(kappa_th), float(cp), float(gamma_gas),
        )
        compute_s, out_f, _ = self._call(12, hdr + f32.tobytes())
        nf = len(f32)
        k_c = out_f[:nf] + 1j * out_f[nf : 2 * nf]
        z_c = out_f[2 * nf : 3 * nf] + 1j * out_f[3 * nf : 4 * nf]
        return k_c, z_c, compute_s

    def thermoviscous_fem_3d(
        self,
        nodes,
        tets,
        freq_hz,
        rho0=1.21,
        c0=343.0,
        mu=1.84e-5,
        kappa_th=0.026,
        cp=1005.0,
        gamma_gas=1.4,
        threads=16,
    ):
        n32 = np.ascontiguousarray(nodes, dtype=np.float32)
        t32 = np.ascontiguousarray(tets, dtype=np.int32)
        hdr = struct.pack(
            "<2i7fi",
            n32.shape[0], t32.shape[0],
            float(freq_hz), float(rho0), float(c0), float(mu), float(kappa_th), float(cp), float(gamma_gas),
            int(threads),
        )
        compute_s, out_f, _ = self._call(17, hdr + n32.tobytes() + t32.tobytes())
        p_ri = out_f.reshape(n32.shape[0], 2)
        return p_ri[..., 0] + 1j * p_ri[..., 1], compute_s

    def aero_convected(self, nx, ny, nz, steps, dx, dt, c0=343.0, u0=(50.0, 0.0, 0.0), src=(16, 16, 16), rec=(32, 16, 16), pml_layers=6, threads=16):
        hdr = struct.pack(
            "<4i6f8i",
            int(nx), int(ny), int(nz), int(steps), float(dx), float(dt), float(c0),
            float(u0[0]), float(u0[1]), float(u0[2]),
            int(src[0]), int(src[1]), int(src[2]),
            int(rec[0]), int(rec[1]), int(rec[2]),
            int(pml_layers), int(threads),
        )
        compute_s, out_f, _ = self._call(13, hdr)
        return out_f, compute_s

    def aero_convected_nonuniform(self, u0x_field, u0y_field, u0z_field, steps, dx, dt, c0=343.0, src=(16, 24, 24), rec=(34, 24, 24), pml_layers=6, threads=16):
        ux = np.ascontiguousarray(u0x_field, dtype=np.float32)
        uy = np.ascontiguousarray(u0y_field, dtype=np.float32)
        uz = np.ascontiguousarray(u0z_field, dtype=np.float32)
        nz, ny, nx = ux.shape
        assert uy.shape == (nz, ny, nx) and uz.shape == (nz, ny, nx)
        hdr = struct.pack(
            "<4i3f8i",
            int(nx), int(ny), int(nz), int(steps), float(dx), float(dt), float(c0),
            int(src[0]), int(src[1]), int(src[2]),
            int(rec[0]), int(rec[1]), int(rec[2]),
            int(pml_layers), int(threads),
        )
        compute_s, out_f, _ = self._call(18, hdr + ux.tobytes() + uy.tobytes() + uz.tobytes())
        return out_f, compute_s

    def westervelt(self, nx, ny, nz, steps, dx, dt, c0=343.0, rho0=1.21, beta_nl=1.2, delta_diff=4e-5, freq_hz=2000.0, amp_pa=500.0, src=(12, 16, 16), rec=(28, 16, 16), pml_layers=6, threads=16):
        hdr = struct.pack(
            "<4i8f8i",
            int(nx), int(ny), int(nz), int(steps), float(dx), float(dt), float(c0),
            float(rho0), float(beta_nl), float(delta_diff), float(freq_hz), float(amp_pa),
            int(src[0]), int(src[1]), int(src[2]),
            int(rec[0]), int(rec[1]), int(rec[2]),
            int(pml_layers), int(threads),
        )
        compute_s, out_f, _ = self._call(14, hdr)
        return out_f, compute_s

    def bvh8_raytrace(
        self,
        verts,
        tris,
        src,
        rec,
        room_dim=None,
        fs=16000,
        duration_s=0.5,
        abs_6band=None,
        scattering=0.1,
        n_rays=20000,
        ism_order=3,
        ambisonics_order=1,
        enable_diffraction=True,
        threads=16,
    ):
        v32 = np.ascontiguousarray(verts, dtype=np.float32)
        t32 = np.ascontiguousarray(tris, dtype=np.int32)
        has_room = 1 if room_dim is not None else 0
        if abs_6band is None:
            abs_6band = np.full(6, 0.2, dtype=np.float32)
        a6 = np.ascontiguousarray(abs_6band, dtype=np.float32)
        hdr = struct.pack(
            "<3i6fi2f5i",
            v32.shape[0], t32.shape[0], int(has_room),
            float(src[0]), float(src[1]), float(src[2]),
            float(rec[0]), float(rec[1]), float(rec[2]),
            int(fs), float(duration_s), float(scattering),
            int(n_rays), int(ism_order), int(ambisonics_order),
            int(1 if enable_diffraction else 0), int(threads),
        )
        parts = [hdr, v32.tobytes(), t32.tobytes()]
        if has_room:
            parts.append(np.ascontiguousarray(room_dim, dtype=np.float32).tobytes())
        parts.append(a6.tobytes())
        compute_s, out_f, _ = self._call(15, b"".join(parts))
        n_ch = (ambisonics_order + 1) ** 2
        n_samp = int(fs * duration_s)
        return out_f.reshape(n_ch, n_samp), compute_s

    def bem_hrtf(
        self,
        verts,
        tris,
        freqs,
        src_tri_groups,
        eval_pts,
        src_q_groups=None,
        c=343.0,
        rho=1.21,
        velocity_mode=True,
        ref_center=(0.0, 0.0, 0.0),
        normalize_hrtf=True,
        tol=1e-4,
        max_iter=200,
        use_gpu=True,
        threads=32,
        return_surface=False,
    ):
        v32 = np.ascontiguousarray(verts, dtype=np.float32)
        t32 = np.ascontiguousarray(tris, dtype=np.int32)
        f32 = np.ascontiguousarray(freqs, dtype=np.float32)
        ep32 = np.ascontiguousarray(eval_pts, dtype=np.float32) if eval_pts is not None else np.empty((0, 3), dtype=np.float32)
        n_rhs = len(src_tri_groups)
        offsets = [0]
        idx_list = []
        q_list = []
        for r_i, g in enumerate(src_tri_groups):
            g_arr = np.asarray(g, dtype=np.int32).reshape(-1)
            idx_list.append(g_arr)
            offsets.append(offsets[-1] + len(g_arr))
            if src_q_groups is None:
                q_arr = np.ones(len(g_arr), dtype=np.complex64)
            else:
                q_arr = np.asarray(src_q_groups[r_i], dtype=np.complex64).reshape(-1)
                assert len(q_arr) == len(g_arr)
            q_list.append(np.stack([q_arr.real, q_arr.imag], axis=-1).astype(np.float32))
        off32 = np.asarray(offsets, dtype=np.int32)
        idx32 = np.concatenate(idx_list) if idx_list else np.empty(0, dtype=np.int32)
        q32 = np.concatenate(q_list, axis=0) if q_list else np.empty((0, 2), dtype=np.float32)
        n_eval = ep32.shape[0]
        want_surf = 1 if return_surface else 0
        hdr = struct.pack(
            "<3i2f2ii3fif4i",
            v32.shape[0], t32.shape[0], len(f32), float(c), float(rho),
            n_rhs, 1 if velocity_mode else 0, n_eval,
            float(ref_center[0]), float(ref_center[1]), float(ref_center[2]),
            1 if normalize_hrtf else 0, float(tol), int(max_iter),
            1 if use_gpu else 0, int(threads), want_surf,
        )
        parts = [hdr, v32.tobytes(), t32.tobytes(), f32.tobytes(), off32.tobytes(), idx32.tobytes(), q32.tobytes()]
        if n_eval > 0:
            parts.append(ep32.tobytes())
        compute_s, out_f, _ = self._call(19, b"".join(parts))
        surf_n = (len(f32) * n_rhs * t32.shape[0] * 2) if return_surface else 0
        eval_n = len(f32) * n_rhs * n_eval * 2
        if return_surface:
            ps_ri = out_f[:surf_n].reshape(len(f32), n_rhs, t32.shape[0], 2)
            p_surf = ps_ri[..., 0] + 1j * ps_ri[..., 1]
        else:
            p_surf = None
        if n_eval > 0:
            pe_ri = out_f[surf_n : surf_n + eval_n].reshape(len(f32), n_rhs, n_eval, 2)
            p_eval = pe_ri[..., 0] + 1j * pe_ri[..., 1]
        else:
            p_eval = np.empty((len(f32), n_rhs, 0), dtype=np.complex64)
        comp_ratio = float(out_f[-1])
        return p_eval, p_surf, comp_ratio, compute_s

    def create_room_scene(
        self,
        verts,
        tris,
        tri_mat_id=None,
        mat_abs_8band=None,
        mat_scat_8band=None,
        min_edge_len=0.05,
        max_dihedral_cos=0.85,
    ) -> int:
        v32 = np.ascontiguousarray(verts, dtype=np.float32)
        t32 = np.ascontiguousarray(tris, dtype=np.int32)
        n_tris = t32.shape[0]
        if tri_mat_id is None:
            tm32 = np.zeros(n_tris, dtype=np.int32)
        else:
            tm32 = np.ascontiguousarray(tri_mat_id, dtype=np.int32).reshape(n_tris)
        if mat_abs_8band is None:
            ma32 = np.full((1, 8), 0.2, dtype=np.float32)
        else:
            ma32 = np.ascontiguousarray(mat_abs_8band, dtype=np.float32).reshape(-1, 8)
        n_mats = ma32.shape[0]
        if mat_scat_8band is None:
            ms32 = np.full((n_mats, 8), 0.15, dtype=np.float32)
        else:
            ms32 = np.ascontiguousarray(mat_scat_8band, dtype=np.float32).reshape(n_mats, 8)
        hdr = struct.pack("<3i2f", v32.shape[0], n_tris, n_mats, float(min_edge_len), float(max_dihedral_cos))
        _, _, aux_i = self._call(20, b"".join([hdr, v32.tobytes(), t32.tobytes(), tm32.tobytes(), ma32.tobytes(), ms32.tobytes()]))
        return int(aux_i[0])

    def raytrace_batch(
        self,
        scene_id: int,
        srcs,
        recs,
        fs: int = 48000,
        duration_s: float = 1.0,
        n_rays: int = 4096,
        max_bounces: int = 48,
        rec_radius: float = 0.5,
        ambisonics_order: int = 0,
        enable_diffraction: bool = False,
        output_mode: str = "etc",
        use_gpu: bool = True,
        threads: int = 32,
    ):
        s32 = np.ascontiguousarray(srcs, dtype=np.float32).reshape(-1, 3)
        r32 = np.ascontiguousarray(recs, dtype=np.float32).reshape(-1, 3)
        assert s32.shape == r32.shape
        n_pairs = s32.shape[0]
        om = 1 if output_mode == "etc" else 0
        hdr = struct.pack(
            "<3if2if5i",
            int(scene_id), n_pairs, int(fs), float(duration_s), int(n_rays), int(max_bounces),
            float(rec_radius), int(ambisonics_order), int(1 if enable_diffraction else 0),
            om, int(1 if use_gpu else 0), int(threads),
        )
        compute_s, out_f, _ = self._call(21, hdr + s32.tobytes() + r32.tobytes())
        n_ch = (min(3, max(0, ambisonics_order)) + 1) ** 2
        if om == 1:
            n_bins = max(1, int(np.ceil(duration_s * 1000.0)))
            return out_f.reshape(n_pairs, n_ch, 8, n_bins), compute_s
        n_samp = max(1, int(duration_s * fs))
        return out_f.reshape(n_pairs, n_ch, n_samp), compute_s

    def destroy_room_scene(self, scene_id: int) -> None:
        self._call(22, struct.pack("<i", int(scene_id)))

    def voxelize_room_fast(self, verts, tris, origin, dx, nx, ny, nz, seeds=None):
        v32 = np.ascontiguousarray(verts, dtype=np.float32)
        t32 = np.ascontiguousarray(tris, dtype=np.int32)
        s32 = np.ascontiguousarray(seeds, dtype=np.float32).reshape(-1, 3) if seeds is not None else np.empty((0, 3), dtype=np.float32)
        hdr = struct.pack(
            "<2i4f4i",
            v32.shape[0], t32.shape[0],
            float(origin[0]), float(origin[1]), float(origin[2]), float(dx),
            int(nx), int(ny), int(nz), int(s32.shape[0]),
        )
        parts = [hdr, v32.tobytes(), t32.tobytes()]
        if s32.shape[0] > 0:
            parts.append(s32.tobytes())
        compute_s, _, aux_i = self._call(24, b"".join(parts))
        return aux_i.astype(np.uint8).reshape(nz, ny, nx), compute_s

    def fdtd_batch_recs(
        self,
        nx, ny, nz, steps, dx, dt, src_ijk, rec_ijk_list,
        c=343.0, robin_alpha=0.2, solid_mask=None,
        ambisonics_order=0, use_gpu=True, threads=64,
    ):
        r32 = np.ascontiguousarray(rec_ijk_list, dtype=np.int32).reshape(-1, 3)
        n_recs = int(r32.shape[0])
        has_solid = 1 if solid_mask is not None else 0
        hdr = struct.pack(
            "<4i3f4if4i",
            int(nx), int(ny), int(nz), int(steps),
            float(dx), float(dt), float(c),
            int(src_ijk[0]), int(src_ijk[1]), int(src_ijk[2]),
            n_recs, float(robin_alpha), has_solid,
            int(ambisonics_order), 1 if use_gpu else 0, int(threads),
        )
        parts = [hdr, r32.tobytes()]
        if has_solid:
            parts.append(np.ascontiguousarray(solid_mask, dtype=np.uint8).tobytes())
        compute_s, out_f, _ = self._call(23, b"".join(parts))
        n_ch = 4 if ambisonics_order >= 1 else 1
        return out_f.reshape(n_recs, n_ch, int(steps)), compute_s

    def simulate_room_rirs(
        self,
        verts,
        tris,
        srcs,
        recs,
        fs: int = 22050,
        duration_s: float = 1.0,
        mat_abs_8band=None,
        mat_scat_8band=None,
        tri_mat_id=None,
        n_rays: int = 4096,
        max_bounces: int = 48,
        rec_radius: float = 0.45,
        ambisonics_order: int = 0,
        crossover_hz: float = 350.0,
        fdtd_dx: float = 0.15,
        use_gpu: bool = True,
        threads: int = 64,
    ):
        import time
        from multiprocessing.shared_memory import SharedMemory
        from scipy.signal import butter

        t_start = time.perf_counter()
        v = np.asarray(verts, dtype=np.float64)
        f = np.asarray(tris, dtype=np.int32)
        s_arr = np.ascontiguousarray(srcs, dtype=np.float32).reshape(-1, 3)
        r_arr = np.ascontiguousarray(recs, dtype=np.float32).reshape(-1, 3)
        assert s_arr.shape == r_arr.shape
        n_pairs = len(s_arr)
        clamped_order = min(3, max(0, int(ambisonics_order)))
        n_ch = (clamped_order + 1) ** 2
        n_samp = max(1, int(duration_s * fs))

        if mat_abs_8band is None:
            ma = np.full((1, 8), 0.2, dtype=np.float32)
        else:
            ma = np.ascontiguousarray(mat_abs_8band, dtype=np.float32).reshape(-1, 8)
        if mat_scat_8band is None:
            ms = np.full((ma.shape[0], 8), 0.2, dtype=np.float32)
        else:
            ms = np.ascontiguousarray(mat_scat_8band, dtype=np.float32).reshape(-1, 8)

        # 1) Build persistent BVH + convex BTM wedge scene
        t0 = time.perf_counter()
        sid = self.create_room_scene(v, f, tri_mat_id=tri_mat_id, mat_abs_8band=ma, mat_scat_8band=ms)
        t_build = time.perf_counter() - t0

        # 2) Fast parallel voxelization + BFS interior air extraction for 3D Wave FDTD
        t0 = time.perf_counter()
        pad = 2.0 * fdtd_dx
        bmin = np.min(v, axis=0) - pad
        bmax = np.max(v, axis=0) + pad
        nx = int(np.ceil((bmax[0] - bmin[0]) / fdtd_dx)) + 1
        ny = int(np.ceil((bmax[1] - bmin[1]) / fdtd_dx)) + 1
        nz = int(np.ceil((bmax[2] - bmin[2]) / fdtd_dx)) + 1
        seeds = np.unique(np.vstack([s_arr, r_arr]), axis=0)
        solid_mask, _ = self.voxelize_room_fast(v, f, bmin, fdtd_dx, nx, ny, nz, seeds=seeds)
        solid_u8 = np.ascontiguousarray(solid_mask, dtype=np.uint8)
        t_vox = time.perf_counter() - t0

        # 3) Native fused hybrid solver (Opcode 25): multi-source FVM FDTD + BVH-BTM + double-precision zero-phase crossover
        sos_lp = np.ascontiguousarray(butter(4, [25.0, crossover_hz], btype="band", fs=fs, output="sos"), dtype=np.float64)
        sos_hp = np.ascontiguousarray(butter(4, crossover_hz, btype="high", fs=fs, output="sos"), dtype=np.float64)
        robin_alpha = float(np.mean(ma[:, :3]))
        total_bytes = n_pairs * n_ch * n_samp * 4
        use_shm = (total_bytes >= 4 * 1024 * 1024) and os.path.isdir("/dev/shm")

        shm = None
        try:
            shm_name_bytes = b""
            if use_shm:
                shm = SharedMemory(create=True, size=total_bytes)
                shm_name_bytes = shm.name.encode("utf-8")

            hdr = struct.pack(
                "<3if2if5i5f5i",
                int(sid), int(n_pairs), int(fs), float(duration_s),
                int(n_rays), int(max_bounces), float(rec_radius),
                clamped_order, 1,
                int(nx), int(ny), int(nz),
                float(bmin[0]), float(bmin[1]), float(bmin[2]),
                float(fdtd_dx), robin_alpha,
                int(sos_lp.shape[0]), int(sos_hp.shape[0]),
                1 if use_gpu else 0, int(threads), len(shm_name_bytes),
            )
            parts = [hdr, s_arr.tobytes(), r_arr.tobytes(), solid_u8.tobytes(), sos_lp.tobytes(), sos_hp.tobytes()]
            if shm_name_bytes:
                parts.append(shm_name_bytes)
            _, out_f, aux_i = self._call(25, b"".join(parts))

            if shm is not None:
                out_rirs = np.ndarray((n_pairs, n_ch, n_samp), dtype=np.float32, buffer=shm.buf).copy()
                t_fdtd, t_geom, t_merge, t_copy = (float(out_f[0]), float(out_f[1]), float(out_f[2]), float(out_f[3]))
            else:
                total_rirs = n_pairs * n_ch * n_samp
                out_rirs = out_f[:total_rirs].reshape(n_pairs, n_ch, n_samp).copy()
                t_fdtd, t_geom, t_merge, t_copy = (
                    float(out_f[total_rirs + 0]),
                    float(out_f[total_rirs + 1]),
                    float(out_f[total_rirs + 2]),
                    float(out_f[total_rirs + 3]),
                )
            fdtd_runs = int(aux_i[0]) if len(aux_i) > 0 else 0
            use_recip = bool(aux_i[1]) if len(aux_i) > 1 else False
        finally:
            if shm is not None:
                shm.close()
                shm.unlink()
            self.destroy_room_scene(sid)

        timing = {
            "build_s": t_build,
            "voxelize_s": t_vox,
            "geom_s": t_geom,
            "fdtd_s": t_fdtd,
            "merge_s": t_merge,
            "copy_s": t_copy,
            "total_s": time.perf_counter() - t_start,
            "fdtd_grid": [nx, ny, nz],
            "fdtd_runs": fdtd_runs,
            "used_reciprocity": use_recip,
        }
        return out_rirs, timing

    @staticmethod
    def _snap_to_air(solid_mask, ijk):
        nz, ny, nx = solid_mask.shape
        x0, y0, z0 = ijk
        for rad in range(1, 9):
            for dz in range(-rad, rad + 1):
                z = z0 + dz
                if z < 1 or z >= nz - 1:
                    continue
                for dy in range(-rad, rad + 1):
                    y = y0 + dy
                    if y < 1 or y >= ny - 1:
                        continue
                    for dx in range(-rad, rad + 1):
                        x = x0 + dx
                        if x < 1 or x >= nx - 1:
                            continue
                        if not solid_mask[z, y, x]:
                            return [x, y, z]
        return ijk


WaveRattleEngine = WaveRattle
WaveRattleSession = WaveRattle


def solve_fdtd(
    nx: int, ny: int, nz: int, dx: float, dt: float, steps: int,
    src_ijk: tuple[int, int, int], rec_ijk: tuple[int, int, int],
    scheme: str = "iwb27", c: float = 343.0, rho: float = 1.21,
    boundary: str = "rigid", robin_alpha: float = 0.0, pml_layers: int = 0,
    threads: int = 1, ambisonics_order: int = 0, binary_path: str | None = None,
) -> tuple[np.ndarray, dict]:
    eng = WaveRattle(binary_path)
    tmp_root = tempfile.gettempdir()
    os.makedirs(tmp_root, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wr_fdtd_", dir=tmp_root) as tmp:
        out_wrb = os.path.join(tmp, "rir.wrb")
        cfg = {
            "nx": nx, "ny": ny, "nz": nz, "dx": dx, "dt": dt, "steps": steps,
            "src": list(src_ijk), "rec": list(rec_ijk), "scheme": scheme,
            "c": c, "rho": rho, "boundary": boundary, "robin_alpha": robin_alpha,
            "pml_layers": pml_layers, "threads": threads,
            "ambisonics_order": ambisonics_order, "out_wrb": out_wrb,
        }
        meta = eng._exec("fdtd", cfg, tmp)
        return read_wrb_f32(out_wrb), meta


def solve_fdtd_heterogeneous(
    c_field: np.ndarray, rho_field: np.ndarray, dx: float, dt: float, steps: int,
    src_ijk: tuple[int, int, int], rec_ijk: tuple[int, int, int], binary_path: str | None = None,
) -> tuple[np.ndarray, dict]:
    nz, ny, nx = c_field.shape
    eng = WaveRattle(binary_path)
    tmp_root = tempfile.gettempdir()
    os.makedirs(tmp_root, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wr_het_", dir=tmp_root) as tmp:
        c_wrb = os.path.join(tmp, "c.wrb")
        rho_wrb = os.path.join(tmp, "rho.wrb")
        out_wrb = os.path.join(tmp, "rir.wrb")
        write_wrb_f32(c_wrb, c_field)
        write_wrb_f32(rho_wrb, rho_field)
        cfg = {
            "nx": nx, "ny": ny, "nz": nz, "dx": dx, "dt": dt, "steps": steps,
            "src": list(src_ijk), "rec": list(rec_ijk),
            "c_wrb": c_wrb, "rho_wrb": rho_wrb, "out_wrb": out_wrb,
        }
        meta = eng._exec("het", cfg, tmp)
        return read_wrb_f32(out_wrb), meta


def solve_helmholtz(
    nx: int, ny: int, nz: int, dx: float, freqs: list[float], c: float,
    src_ijk: tuple[int, int, int], damping: float = 1e-3, tol: float = 1e-6,
    max_iter: int = 1000, threads: int = 1, binary_path: str | None = None,
) -> tuple[np.ndarray, dict]:
    eng = WaveRattle(binary_path)
    tmp_root = tempfile.gettempdir()
    os.makedirs(tmp_root, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wr_helm_", dir=tmp_root) as tmp:
        out_wrb = os.path.join(tmp, "field.wrb")
        cfg = {
            "nx": nx, "ny": ny, "nz": nz, "dx": dx,
            "freqs": [float(f) for f in freqs], "c": c, "src": list(src_ijk),
            "damping": damping, "tol": tol, "max_iter": max_iter,
            "threads": threads, "out_wrb": out_wrb,
        }
        meta = eng._exec("helmholtz", cfg, tmp)
        raw = read_wrb_f32(out_wrb)
        return raw[..., 0] + 1j * raw[..., 1], meta


def solve_mfs(
    lx: float, ly: float, lz: float, freqs: list[float], c: float,
    src_xyz: tuple[float, float, float], eval_pts: np.ndarray,
    n_waves: int = 64, robin_alpha: float = 0.0, damping: float = 0.0,
    threads: int = 1, binary_path: str | None = None,
) -> tuple[np.ndarray, dict]:
    eng = WaveRattle(binary_path)
    tmp_root = tempfile.gettempdir()
    os.makedirs(tmp_root, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wr_mfs_", dir=tmp_root) as tmp:
        pts_wrb = os.path.join(tmp, "pts.wrb")
        out_wrb = os.path.join(tmp, "mfs_out.wrb")
        write_wrb_f32(pts_wrb, eval_pts)
        cfg = {
            "lx": lx, "ly": ly, "lz": lz, "freqs": [float(f) for f in freqs],
            "c": c, "src": list(src_xyz), "n_waves": n_waves,
            "robin_alpha": robin_alpha, "damping": damping, "threads": threads,
            "pts_wrb": pts_wrb, "out_wrb": out_wrb,
        }
        meta = eng._exec("mfs", cfg, tmp)
        raw = read_wrb_f32(out_wrb)
        return raw[..., 0] + 1j * raw[..., 1], meta


def solve_raytrace(
    room_dim: tuple[float, float, float] | None, obj_path: str | None,
    src_xyz: tuple[float, float, float], rec_xyz: tuple[float, float, float],
    fs: int = 16000, duration_s: float = 0.8, absorption: float = 0.2,
    scattering: float = 0.15, n_rays: int = 50000, ism_order: int = 4,
    ambisonics_order: int = 1, threads: int = 1, binary_path: str | None = None,
) -> tuple[np.ndarray, dict]:
    eng = WaveRattle(binary_path)
    tmp_root = tempfile.gettempdir()
    os.makedirs(tmp_root, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wr_rt_", dir=tmp_root) as tmp:
        out_wrb = os.path.join(tmp, "rir.wrb")
        cfg = {
            "room_dim": list(room_dim) if room_dim is not None else None,
            "obj_path": obj_path, "src": list(src_xyz), "rec": list(rec_xyz),
            "fs": fs, "duration_s": duration_s, "absorption": absorption,
            "scattering": scattering, "n_rays": n_rays, "ism_order": ism_order,
            "ambisonics_order": ambisonics_order, "threads": threads, "out_wrb": out_wrb,
        }
        meta = eng._exec("raytrace", cfg, tmp)
        return read_wrb_f32(out_wrb), meta


def solve_hybrid(
    room_dim: tuple[float, float, float], src_xyz: tuple[float, float, float],
    rec_xyz: tuple[float, float, float], fs: int = 16000, duration_s: float = 0.6,
    absorption: float = 0.2, scattering: float = 0.15, n_rays: int = 50000,
    threads: int = 64, binary_path: str | None = None,
) -> tuple[np.ndarray, dict]:
    eng = WaveRattle(binary_path)
    tmp_root = tempfile.gettempdir()
    os.makedirs(tmp_root, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wr_hyb_", dir=tmp_root) as tmp:
        out_wrb = os.path.join(tmp, "hybrid_rir.wrb")
        cfg = {
            "room_dim": list(room_dim), "src": list(src_xyz), "rec": list(rec_xyz),
            "fs": fs, "duration_s": duration_s, "absorption": absorption,
            "scattering": scattering, "n_rays": n_rays, "threads": threads,
            "out_wrb": out_wrb,
        }
        meta = eng._exec("hybrid", cfg, tmp)
        return read_wrb_f32(out_wrb), meta


def infer_surrogate(
    wrnn_path: str, params: np.ndarray, pts: np.ndarray | None = None,
    k: np.ndarray | None = None, src_xyz: np.ndarray | None = None,
    threads: int = 1, binary_path: str | None = None,
) -> tuple[np.ndarray, dict]:
    eng = WaveRattle(binary_path)
    tmp_root = tempfile.gettempdir()
    os.makedirs(tmp_root, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wr_surr_", dir=tmp_root) as tmp:
        p_wrb = os.path.join(tmp, "params.wrb")
        out_wrb = os.path.join(tmp, "out.wrb")
        write_wrb_f32(p_wrb, params)
        cfg = {"wrnn_path": wrnn_path, "params_wrb": p_wrb, "threads": threads, "out_wrb": out_wrb}
        if pts is not None:
            pts_wrb = os.path.join(tmp, "pts.wrb")
            write_wrb_f32(pts_wrb, pts)
            cfg["pts_wrb"] = pts_wrb
        if k is not None:
            k_wrb = os.path.join(tmp, "k.wrb")
            write_wrb_f32(k_wrb, k)
            cfg["k_wrb"] = k_wrb
        if src_xyz is not None:
            s_wrb = os.path.join(tmp, "src.wrb")
            write_wrb_f32(s_wrb, src_xyz)
            cfg["src_wrb"] = s_wrb
        meta = eng._exec("surrogate", cfg, tmp)
        raw = read_wrb_f32(out_wrb)
        return raw[..., 0] + 1j * raw[..., 1], meta


def export_tet_vtk(path: str, nodes: np.ndarray, tets: np.ndarray, point_scalar: np.ndarray | None = None, scalar_name: str = "pressure_mag") -> None:
    n_nodes = len(nodes)
    n_tets = len(tets)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# vtk DataFile Version 3.0\nWaveRattle Mesh\nASCII\nDATASET UNSTRUCTURED_GRID\n")
        f.write(f"POINTS {n_nodes} float\n")
        for x, y, z in nodes:
            f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")
        f.write(f"CELLS {n_tets} {n_tets * 5}\n")
        for a, b, c, d in tets:
            f.write(f"4 {a} {b} {c} {d}\n")
        f.write(f"CELL_TYPES {n_tets}\n")
        for _ in range(n_tets):
            f.write("10\n")
        if point_scalar is not None:
            f.write(f"POINT_DATA {n_nodes}\nSCALARS {scalar_name} float 1\nLOOKUP_TABLE default\n")
            for val in point_scalar:
                f.write(f"{float(val):.6e}\n")
