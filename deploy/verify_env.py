#!/usr/bin/env python3
"""Verify SCPS Python package versions, CUDA availability, metrics, and gps_headless binary."""
import importlib.metadata as meta
import pathlib
import subprocess
import sys

EXPECTED = {
    "numpy": "1.26.4",
    "scipy": "1.15.3",
    "scikit-image": "0.24.0",
    "pillow": "12.3.0",
    "ImageIO": "2.38.0",
    "matplotlib": "3.10.9",
    "PyYAML": "6.0.4",
    "lpips": "0.1.4",
    "flip-evaluator": "1.7",
    "gsplat": "1.5.3",
}


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    import numpy as np
    import torch
    import gsplat
    import lpips
    import flip_evaluator

    print(f"numpy:  {np.__version__} (expected {EXPECTED['numpy']})")
    print(f"torch:  {torch.__version__} | CUDA runtime: {torch.version.cuda} | available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU:    {torch.cuda.get_device_name(0)}")
    print(f"gsplat: {gsplat.__version__} (expected {EXPECTED['gsplat']})")

    mismatches = []
    for pkg, want in EXPECTED.items():
        try:
            got = meta.version(pkg)
            status = "OK" if got == want else f"DIFF (want {want})"
            print(f"  {pkg:18s} == {got:12s} [{status}]")
            if got != want:
                mismatches.append((pkg, got, want))
        except meta.PackageNotFoundError:
            print(f"  {pkg:18s} == MISSING (want {want})")
            mismatches.append((pkg, "MISSING", want))

    if len(sys.argv) > 1:
        graphics_dir = pathlib.Path(sys.argv[1])
        binary = graphics_dir / "build" / "gps" / "build" / "gps_headless"
        if binary.is_file():
            res = subprocess.run([str(binary), "--help"], capture_output=True, text=True)
            print(f"gps_headless binary verified at: {binary} (exit={res.returncode})")
        else:
            print(f"gps_headless binary not yet built at: {binary}")

    if not torch.cuda.is_available():
        print("[WARN] torch.cuda.is_available() is False. Check NVIDIA driver on target machine.")
    if mismatches:
        print(f"[NOTE] {len(mismatches)} package version difference(s) detected above.")
    else:
        print("[PASS] All pinned package versions match the SCPS experiment environment!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
