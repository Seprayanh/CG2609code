"""[Evaluation tool] Builds 25M-98M Gaussian scenes by tiling a 3DGS scene (scaling study).

Usage:
    python eval/tools/replicate_scene.py data/models/bicycle --grid 4 4 --drop-sh \
        --out data/synthetic/bicycle_x16
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "reference"))
from ply_io import read_ply_vertices, resolve_model_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--grid", type=int, nargs=2, default=[2, 2], metavar=("NX", "NZ"))
    ap.add_argument("--gap", type=float, default=0.1)
    ap.add_argument("--drop-sh", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = resolve_model_path(a.model) if os.path.isdir(a.model) else a.model
    v = read_ply_vertices(src)
    keep = [n for n in v.dtype.names if not (a.drop_sh and n.startswith("f_rest_")) and n not in ("nx", "ny", "nz")]
    v = v[keep]
    lo = np.array([np.percentile(v[c], 1) for c in ("x", "y", "z")])
    hi = np.array([np.percentile(v[c], 99) for c in ("x", "y", "z")])
    step = (hi - lo) * (1 + a.gap)
    nx, nz = a.grid
    n = len(v) * nx * nz
    out_dir = os.path.join(a.out, "point_cloud", "iteration_30000")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "point_cloud.ply")
    with open(path, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(f"element vertex {n}\n".encode())
        for name in v.dtype.names:
            f.write(f"property float {name}\n".encode())
        f.write(b"end_header\n")
        for ix in range(nx):
            for iz in range(nz):
                c = v.copy()
                c["x"] += (ix - (nx - 1) // 2) * step[0]
                c["z"] += (iz - (nz - 1) // 2) * step[2]
                c.astype([(nm, "<f4") for nm in v.dtype.names]).tofile(f)
    base = a.model if os.path.isdir(a.model) else os.path.dirname(os.path.dirname(os.path.dirname(a.model)))
    cams = os.path.join(base, "cameras.json")
    if os.path.exists(cams):
        shutil.copy(cams, os.path.join(a.out, "cameras.json"))
    print(f"{n} Gaussians -> {path} ({os.path.getsize(path) / 2**30:.2f} GiB)")


if __name__ == "__main__":
    main()
