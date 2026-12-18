"""[Data] Downloads the pretrained 3DGS scenes used in the experiments and checks their SHA-256.

Sources, tried in this order:
  release  bicycle.zip / truck.zip from this repository's GitHub release v1.0.0
           (anonymous download if the repository is public, otherwise `gh release download`)
  inria    only the needed files of the official models.zip (HTTP range requests, ~2.1 GB)
Result: data/models/<scene>/{cameras.json, cfg_args, point_cloud/iteration_30000/point_cloud.ply},
checked against data/SHA256SUMS.

Usage:
    python scripts/fetch_scenes.py                    # bicycle truck
    python scripts/fetch_scenes.py bicycle --source inria
    python scripts/fetch_scenes.py --check-only       # only verify existing files
"""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "Seprayanh/CG2609code"
TAG = "v1.0.0"
RELEASE_URL = f"https://github.com/{REPO}/releases/download/{TAG}/{{scene}}.zip"
INRIA_URL = "https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/pretrained/models.zip"
SUMS = os.path.join(ROOT, "data", "SHA256SUMS")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(16 << 20), b""):
            h.update(b)
    return h.hexdigest()


def expected_sums():
    out = {}
    if os.path.exists(SUMS):
        for ln in open(SUMS):
            if ln.strip() and not ln.startswith("#"):
                h, p = ln.split(None, 1)
                out[p.strip()] = h
    return out


def check(scene, out_dir):
    ok = True
    for rel, h in expected_sums().items():
        if not rel.startswith(scene + "/"):
            continue
        p = os.path.join(out_dir, rel)
        if not os.path.exists(p):
            print(f"  missing   {rel}")
            ok = False
        elif sha256(p) != h:
            print(f"  MISMATCH  {rel}")
            ok = False
        else:
            print(f"  ok        {rel}")
    return ok


def from_release(scene, out_dir):
    with tempfile.TemporaryDirectory() as tmp:
        zp = os.path.join(tmp, f"{scene}.zip")
        try:
            print(f"{scene}: downloading {RELEASE_URL.format(scene=scene)}", flush=True)
            with urllib.request.urlopen(RELEASE_URL.format(scene=scene), timeout=60) as r, open(zp, "wb") as f:
                shutil.copyfileobj(r, f, length=16 << 20)
        except Exception as e:
            if shutil.which("gh") is None:
                print(f"{scene}: release download failed ({e}); gh not installed")
                return False
            print(f"{scene}: anonymous download failed ({e}), trying gh release download", flush=True)
            r = subprocess.run(["gh", "release", "download", TAG, "-R", REPO, "-p", f"{scene}.zip", "-D", tmp, "--clobber"])
            if r.returncode != 0 or not os.path.exists(zp):
                return False
        with zipfile.ZipFile(zp) as z:
            z.extractall(out_dir)
    return True


def from_inria(scene, out_dir, iteration="30000"):
    from remotezip import RemoteZip
    with RemoteZip(INRIA_URL) as z:
        names = z.namelist()
        cams = [n for n in names if re.search(rf"(^|/){re.escape(scene)}/cameras\.json$", n)]
        if not cams:
            print(f"{scene}: not found in the archive")
            return False
        prefix = cams[0][: -len("cameras.json")]
        ply = f"{prefix}point_cloud/iteration_{iteration}/point_cloud.ply"
        for n in (prefix + "cameras.json", prefix + "cfg_args", ply):
            if n not in names:
                continue
            target = os.path.join(out_dir, scene, n[len(prefix):])
            os.makedirs(os.path.dirname(target), exist_ok=True)
            print(f"{scene}: {n[len(prefix):]} ({z.getinfo(n).file_size / 2**20:.0f} MB)", flush=True)
            with z.open(n) as src, open(target + ".part", "wb") as out:
                shutil.copyfileobj(src, out, length=16 << 20)
            os.replace(target + ".part", target)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenes", nargs="*", default=["bicycle", "truck"])
    ap.add_argument("--source", choices=["auto", "release", "inria"], default="auto")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "models"))
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    bad = []
    for scene in a.scenes:
        if not a.check_only and not check(scene, a.out):
            done = False
            if a.source in ("auto", "release"):
                done = from_release(scene, a.out)
            if not done and a.source in ("auto", "inria"):
                done = from_inria(scene, a.out)
            if not done:
                print(f"{scene}: download failed")
        print(f"{scene}: checking SHA-256")
        if not check(scene, a.out):
            bad.append(scene)
    if bad:
        print("not verified:", " ".join(bad))
        return 1
    print("all scenes verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
