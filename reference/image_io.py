"""[Reference / Evaluation] Image I/O (PFM, PNG) in the 3DGS colour space."""

from __future__ import annotations

import os

import numpy as np


def write_pfm(path: str, img: np.ndarray):
    img = np.asarray(img, dtype=np.float32)
    color = img.ndim == 3 and img.shape[2] == 3
    h, w = img.shape[:2]
    with open(path, "wb") as f:
        f.write(b"PF\n" if color else b"Pf\n")
        f.write(f"{w} {h}\n".encode())
        f.write(b"-1.0\n")
        np.ascontiguousarray(np.flipud(img)).astype("<f4").tofile(f)


def read_pfm(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        kind = f.readline().strip()
        dims = f.readline().split()
        while len(dims) < 2:
            dims += f.readline().split()
        w, h = int(dims[0]), int(dims[1])
        scale = float(f.readline().strip())
        dtype = "<f4" if scale < 0 else ">f4"
        ch = 3 if kind == b"PF" else 1
        data = np.fromfile(f, dtype=dtype, count=w * h * ch)
    img = data.reshape(h, w, ch) if ch == 3 else data.reshape(h, w)
    return np.flipud(img).astype(np.float32)


def srgb_to_linear(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x <= 0.04045, x / 12.92, ((np.maximum(x, 0) + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 0), 1 / 2.4) - 0.055)


def write_png(path: str, img: np.ndarray):
    from PIL import Image
    a = np.clip(np.asarray(img, dtype=np.float64), 0.0, 1.0)
    Image.fromarray(np.round(a * 255.0).astype(np.uint8)).save(path)


def read_image(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pfm":
        return read_pfm(path)
    if ext == ".npy":
        return np.load(path).astype(np.float32)
    if ext == ".exr":
        import imageio.v3 as iio
        return np.asarray(iio.imread(path), dtype=np.float32)[..., :3]
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def write_image_set(base: str, img: np.ndarray, pfm=True, png=True, npy=False):
    os.makedirs(os.path.dirname(base) or ".", exist_ok=True)
    if pfm:
        write_pfm(base + ".pfm", img)
    if png:
        write_png(base + ".png", img)
    if npy:
        np.save(base + ".npy", np.asarray(img, dtype=np.float32))
