import os
import struct
import numpy as np


def load_obj(path: str) -> tuple[np.ndarray, np.ndarray]:
    verts = []
    tris = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if parts[0] == "v" and len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == "f" and len(parts) >= 4:
                idx = []
                for tok in parts[1:]:
                    vi = int(tok.split("/")[0])
                    idx.append(vi - 1 if vi > 0 else len(verts) + vi)
                for k in range(1, len(idx) - 1):
                    tris.append([idx[0], idx[k], idx[k + 1]])
    return np.asarray(verts, dtype=np.float32), np.asarray(tris, dtype=np.int32)


def save_obj(path: str, verts: np.ndarray, tris: np.ndarray) -> None:
    v32 = np.asarray(verts, dtype=np.float32).reshape(-1, 3)
    t32 = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
    with open(path, "w", encoding="utf-8") as f:
        for v in v32:
            f.write(f"v {v[0]:.7g} {v[1]:.7g} {v[2]:.7g}\n")
        for t in t32:
            f.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")


def _dedup_triangles(raw_tris: np.ndarray, tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    if len(raw_tris) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    flat = raw_tris.reshape(-1, 3)
    scale = 1.0 / tol
    keys = np.round(flat.astype(np.float64) * scale).astype(np.int64)
    _, first_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first_idx)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order), dtype=np.int64)
    verts = flat[first_idx[order]].astype(np.float32)
    tris = remap[inv].reshape(-1, 3).astype(np.int32)
    return verts, tris


def load_stl(path: str) -> tuple[np.ndarray, np.ndarray]:
    file_size = os.path.getsize(path)
    with open(path, "rb") as f:
        data = f.read()
    is_binary = False
    if len(data) >= 84:
        (n_tris,) = struct.unpack("<I", data[80:84])
        if 84 + 50 * n_tris == file_size:
            is_binary = True
    if is_binary:
        (n_tris,) = struct.unpack("<I", data[80:84])
        dt = np.dtype([
            ("nrm", "<f4", 3),
            ("v0", "<f4", 3),
            ("v1", "<f4", 3),
            ("v2", "<f4", 3),
            ("attr", "<u2"),
        ])
        rec = np.frombuffer(data[84 : 84 + 50 * n_tris], dtype=dt)
        raw = np.stack([rec["v0"], rec["v1"], rec["v2"]], axis=1)
        return _dedup_triangles(raw)

    text = data.decode("utf-8", errors="replace")
    raw_verts = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            p = s.split()
            if len(p) >= 4:
                raw_verts.append([float(p[1]), float(p[2]), float(p[3])])
    n_t = len(raw_verts) // 3
    raw = np.asarray(raw_verts[: 3 * n_t], dtype=np.float32).reshape(n_t, 3, 3)
    return _dedup_triangles(raw)


def save_stl_binary(path: str, verts: np.ndarray, tris: np.ndarray) -> None:
    v32 = np.asarray(verts, dtype=np.float32).reshape(-1, 3)
    t32 = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
    n_tris = len(t32)
    header = b"WaveRattle Binary STL".ljust(80, b"\0")
    dt = np.dtype([
        ("nrm", "<f4", 3),
        ("v0", "<f4", 3),
        ("v1", "<f4", 3),
        ("v2", "<f4", 3),
        ("attr", "<u2"),
    ])
    buf = np.zeros(n_tris, dtype=dt)
    if n_tris > 0:
        v0 = v32[t32[:, 0]]
        v1 = v32[t32[:, 1]]
        v2 = v32[t32[:, 2]]
        nrm = np.cross(v1 - v0, v2 - v0)
        ln = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = nrm / np.maximum(ln, 1e-12)
        buf["nrm"] = nrm
        buf["v0"] = v0
        buf["v1"] = v1
        buf["v2"] = v2
    with open(path, "wb") as f:
        f.write(header)
        f.write(struct.pack("<I", n_tris))
        f.write(buf.tobytes())


def load_msh(path: str) -> dict[str, np.ndarray]:
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f]
    version = 2.2
    node_map: dict[int, list[float]] = {}
    tris: list[list[int]] = []
    tets: list[list[int]] = []

    i = 0
    n_lines = len(lines)
    while i < n_lines:
        ln = lines[i]
        if ln == "$MeshFormat":
            i += 1
            if i < n_lines:
                version = float(lines[i].split()[0])
            while i < n_lines and lines[i] != "$EndMeshFormat":
                i += 1
        elif ln == "$Nodes":
            i += 1
            if version < 4.0:
                cnt = int(lines[i])
                i += 1
                for _ in range(cnt):
                    p = lines[i].split()
                    node_map[int(p[0])] = [float(p[1]), float(p[2]), float(p[3])]
                    i += 1
            else:
                hdr = lines[i].split()
                num_blocks = int(hdr[0])
                i += 1
                for _ in range(num_blocks):
                    bh = lines[i].split()
                    n_in_blk = int(bh[3])
                    i += 1
                    tags = []
                    for _ in range(n_in_blk):
                        tags.append(int(lines[i]))
                        i += 1
                    for tag in tags:
                        p = lines[i].split()
                        node_map[tag] = [float(p[0]), float(p[1]), float(p[2])]
                        i += 1
            while i < n_lines and lines[i] != "$EndNodes":
                i += 1
        elif ln == "$Elements":
            i += 1
            if version < 4.0:
                cnt = int(lines[i])
                i += 1
                for _ in range(cnt):
                    p = lines[i].split()
                    etype = int(p[1])
                    ntags = int(p[2])
                    conn = [int(x) for x in p[3 + ntags :]]
                    if etype == 2 and len(conn) >= 3:
                        tris.append(conn[:3])
                    elif etype == 4 and len(conn) >= 4:
                        tets.append(conn[:4])
                    i += 1
            else:
                hdr = lines[i].split()
                num_blocks = int(hdr[0])
                i += 1
                for _ in range(num_blocks):
                    bh = lines[i].split()
                    etype = int(bh[2])
                    n_in_blk = int(bh[3])
                    i += 1
                    for _ in range(n_in_blk):
                        p = lines[i].split()
                        conn = [int(x) for x in p[1:]]
                        if etype == 2 and len(conn) >= 3:
                            tris.append(conn[:3])
                        elif etype == 4 and len(conn) >= 4:
                            tets.append(conn[:4])
                        i += 1
            while i < n_lines and lines[i] != "$EndElements":
                i += 1
        i += 1

    sorted_tags = sorted(node_map.keys())
    tag_to_idx = {tag: idx for idx, tag in enumerate(sorted_tags)}
    nodes = np.asarray([node_map[t] for t in sorted_tags], dtype=np.float32)
    tri_arr = np.asarray([[tag_to_idx[v] for v in t] for t in tris], dtype=np.int32) if tris else np.zeros((0, 3), dtype=np.int32)
    tet_arr = np.asarray([[tag_to_idx[v] for v in e] for e in tets], dtype=np.int32) if tets else np.zeros((0, 4), dtype=np.int32)
    return {"nodes": nodes, "tris": tri_arr, "tets": tet_arr}


def save_vtk_unstructured(
    path: str,
    nodes: np.ndarray,
    tets: np.ndarray | None = None,
    tris: np.ndarray | None = None,
    point_data: dict[str, np.ndarray] | None = None,
) -> None:
    pts = np.asarray(nodes, dtype=np.float32).reshape(-1, 3)
    tet_arr = np.zeros((0, 4), dtype=np.int32) if tets is None else np.asarray(tets, dtype=np.int32).reshape(-1, 4)
    tri_arr = np.zeros((0, 3), dtype=np.int32) if tris is None else np.asarray(tris, dtype=np.int32).reshape(-1, 3)

    n_cells = len(tet_arr) + len(tri_arr)
    cell_list_size = len(tet_arr) * 5 + len(tri_arr) * 4

    with open(path, "w", encoding="utf-8") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("WaveRattle Unstructured Acoustic Mesh\n")
        f.write("ASCII\n")
        f.write("DATASET UNSTRUCTURED_GRID\n")
        f.write(f"POINTS {len(pts)} float\n")
        for p in pts:
            f.write(f"{p[0]:.7g} {p[1]:.7g} {p[2]:.7g}\n")

        f.write(f"CELLS {n_cells} {cell_list_size}\n")
        for e in tet_arr:
            f.write(f"4 {e[0]} {e[1]} {e[2]} {e[3]}\n")
        for t in tri_arr:
            f.write(f"3 {t[0]} {t[1]} {t[2]}\n")

        f.write(f"CELL_TYPES {n_cells}\n")
        for _ in range(len(tet_arr)):
            f.write("10\n")
        for _ in range(len(tri_arr)):
            f.write("5\n")

        if point_data:
            f.write(f"POINT_DATA {len(pts)}\n")
            for name, arr in point_data.items():
                vals = np.asarray(arr).reshape(-1)
                if np.iscomplexobj(vals):
                    f.write(f"SCALARS {name}_abs float 1\nLOOKUP_TABLE default\n")
                    for v in np.abs(vals):
                        f.write(f"{float(v):.7g}\n")
                    f.write(f"SCALARS {name}_phase float 1\nLOOKUP_TABLE default\n")
                    for v in np.angle(vals):
                        f.write(f"{float(v):.7g}\n")
                else:
                    f.write(f"SCALARS {name} float 1\nLOOKUP_TABLE default\n")
                    for v in vals:
                        f.write(f"{float(v):.7g}\n")


def load_mesh(path: str) -> dict[str, np.ndarray]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".obj":
        v, t = load_obj(path)
        return {"nodes": v, "tris": t, "tets": np.zeros((0, 4), dtype=np.int32)}
    if ext == ".stl":
        v, t = load_stl(path)
        return {"nodes": v, "tris": t, "tets": np.zeros((0, 4), dtype=np.int32)}
    if ext == ".msh":
        return load_msh(path)
    raise ValueError(f"Unsupported mesh format: {ext}")
