"""[Reference] Reader / writer for 3DGS point_cloud.ply files."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

_PLY_TYPES = {
    "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
    "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
    "ushort": "<u2", "uint16": "<u2", "short": "<i2", "int16": "<i2",
    "uint": "<u4", "uint32": "<u4", "int": "<i4", "int32": "<i4",
}


@dataclass
class GaussianScene:
    means: np.ndarray
    quats: np.ndarray
    scales: np.ndarray
    opacities: np.ndarray
    sh: np.ndarray
    sh_degree: int

    def __len__(self):
        return self.means.shape[0]

    def subset(self, mask):
        return GaussianScene(self.means[mask], self.quats[mask], self.scales[mask],
                             self.opacities[mask], self.sh[mask], self.sh_degree)


def _parse_header(f):
    header = []
    while True:
        line = f.readline()
        if not line:
            raise ValueError("unexpected EOF in PLY header")
        line = line.decode("ascii", errors="replace").strip()
        header.append(line)
        if line == "end_header":
            break
    n, props, in_vertex = None, [], False
    for h in header:
        tok = h.split()
        if not tok:
            continue
        if tok[0] == "element":
            in_vertex = tok[1] == "vertex"
            if in_vertex:
                n = int(tok[2])
        elif tok[0] == "property" and in_vertex:
            props.append((tok[2], _PLY_TYPES[tok[1]]))
    return header, n, np.dtype(props), f.tell()


def sample_means_opacity(path: str, max_points: int = 2_000_000, seed: int = 0):
    """Positions and activated opacities of (a strided subset of) the Gaussians, read through a memory map so that 100M-Gaussian files stay cheap."""
    if os.path.isdir(path):
        path = resolve_model_path(path)
    with open(path, "rb") as f:
        _, n, dtype, offset = _parse_header(f)
    mm = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(n,))
    step = max(1, n // max_points)
    sub = mm[::step]
    xyz = np.stack([sub["x"], sub["y"], sub["z"]], -1).astype(np.float64)
    op = 1.0 / (1.0 + np.exp(-sub["opacity"].astype(np.float64)))
    return xyz, op, n


def read_ply_vertices(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError("unexpected EOF in PLY header")
            line = line.decode("ascii", errors="replace").strip()
            header.append(line)
            if line == "end_header":
                break
        fmt = next(h for h in header if h.startswith("format"))
        if "binary_little_endian" not in fmt:
            raise ValueError(f"only binary_little_endian PLY is supported, got: {fmt}")
        n = None
        props = []
        in_vertex = False
        for h in header:
            tok = h.split()
            if not tok:
                continue
            if tok[0] == "element":
                in_vertex = tok[1] == "vertex"
                if in_vertex:
                    n = int(tok[2])
            elif tok[0] == "property" and in_vertex:
                if tok[1] == "list":
                    raise ValueError("list properties in the vertex element are not supported")
                props.append((tok[2], _PLY_TYPES[tok[1]]))
        dtype = np.dtype(props)
        data = np.fromfile(f, dtype=dtype, count=n)
    return data


def load_3dgs_ply(path: str, max_sh_degree: int = 3) -> GaussianScene:
    if os.path.isdir(path):
        path = resolve_model_path(path)
    v = read_ply_vertices(path)
    names = v.dtype.names
    means = np.stack([v["x"], v["y"], v["z"]], -1).astype(np.float32)
    opac = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float64)))
    scales = np.exp(np.stack([v[f"scale_{i}"] for i in range(3)], -1).astype(np.float64))
    q = np.stack([v[f"rot_{i}"] for i in range(4)], -1).astype(np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    dc = np.stack([v[f"f_dc_{i}"] for i in range(3)], -1).astype(np.float32)
    rest_names = sorted([n for n in names if n.startswith("f_rest_")], key=lambda s: int(s.split("_")[-1]))
    n_rest = len(rest_names) // 3
    deg = int(round(np.sqrt(n_rest + 1))) - 1 if n_rest > 0 else 0
    deg = min(deg, max_sh_degree)
    k = (deg + 1) ** 2
    sh = np.zeros((len(v), k, 3), dtype=np.float32)
    sh[:, 0, :] = dc
    if deg > 0:
        rest = np.stack([v[nm] for nm in rest_names], -1).astype(np.float32)
        rest = rest.reshape(len(v), 3, n_rest).transpose(0, 2, 1)
        sh[:, 1:, :] = rest[:, : k - 1, :]
    return GaussianScene(means, q.astype(np.float32), scales.astype(np.float32),
                         opac.astype(np.float32), sh, deg)


def resolve_model_path(path: str) -> str:
    """Same rule as GPS: a 3DGS output dir -> point_cloud/<alphabetically last>/point_cloud.ply."""
    pc = os.path.join(path, "point_cloud")
    subs = sorted(d for d in os.listdir(pc) if os.path.isdir(os.path.join(pc, d)))
    if not subs:
        raise FileNotFoundError(f"no iteration folder in {pc}")
    return os.path.join(pc, subs[-1], "point_cloud.ply")


def write_3dgs_ply(path: str, scene: GaussianScene):
    """Write a scene in 3DGS layout (used to build tiny synthetic test scenes)."""
    n = len(scene)
    k = scene.sh.shape[1]
    n_rest = (k - 1) * 3
    cols = [("x", scene.means[:, 0]), ("y", scene.means[:, 1]), ("z", scene.means[:, 2]),
            ("nx", np.zeros(n)), ("ny", np.zeros(n)), ("nz", np.zeros(n))]
    cols += [(f"f_dc_{i}", scene.sh[:, 0, i]) for i in range(3)]
    rest = scene.sh[:, 1:, :].transpose(0, 2, 1).reshape(n, n_rest) if k > 1 else np.zeros((n, 0))
    cols += [(f"f_rest_{i}", rest[:, i]) for i in range(n_rest)]
    op = np.clip(scene.opacities.astype(np.float64), 1e-7, 1 - 1e-7)
    cols += [("opacity", np.log(op / (1 - op)))]
    cols += [(f"scale_{i}", np.log(scene.scales[:, i])) for i in range(3)]
    cols += [(f"rot_{i}", scene.quats[:, i]) for i in range(4)]
    dtype = np.dtype([(nm, "<f4") for nm, _ in cols])
    arr = np.empty(n, dtype=dtype)
    for nm, c in cols:
        arr[nm] = c
    with open(path, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(f"element vertex {n}\n".encode())
        for nm, _ in cols:
            f.write(f"property float {nm}\n".encode())
        f.write(b"end_header\n")
        arr.tofile(f)
