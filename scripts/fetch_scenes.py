"""[Data] Downloads only the needed files of the pretrained 3DGS scenes (HTTP range requests).

The official archive models.zip is ~14 GB. For each scene this fetches only
cameras.json, cfg_args and point_cloud/iteration_<N>/point_cloud.ply
(bicycle + truck: ~2.1 GB) into data/models/<scene>/.

Usage:
    python scripts/fetch_scenes.py                    # bicycle truck
    python scripts/fetch_scenes.py bicycle --iteration 30000
"""

import argparse
import os
import re
import shutil
import sys

URL = "https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/pretrained/models.zip"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenes", nargs="*", default=["bicycle", "truck"])
    ap.add_argument("--url", default=URL)
    ap.add_argument("--iteration", default="30000", help="training iteration to fetch, or 'last'")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "models"))
    a = ap.parse_args(argv)
    from remotezip import RemoteZip

    with RemoteZip(a.url) as z:
        names = z.namelist()
        for scene in a.scenes:
            cams = [n for n in names if re.search(rf"(^|/){re.escape(scene)}/cameras\.json$", n)]
            if not cams:
                print(f"{scene}: not found in the archive")
                continue
            prefix = cams[0][: -len("cameras.json")]
            plys = sorted(n for n in names if n.startswith(prefix + "point_cloud/iteration_") and n.endswith("point_cloud.ply"))
            if a.iteration != "last":
                plys = [n for n in plys if f"/iteration_{a.iteration}/" in n]
            if not plys:
                print(f"{scene}: no point_cloud.ply for iteration {a.iteration}")
                continue
            wanted = [prefix + "cameras.json", prefix + "cfg_args", plys[-1]]
            dst = os.path.join(a.out, scene)
            for n in wanted:
                if n not in names:
                    continue
                target = os.path.join(dst, n[len(prefix):])
                size = z.getinfo(n).file_size
                if os.path.exists(target) and os.path.getsize(target) == size:
                    print(f"{scene}: {n[len(prefix):]} already present")
                    continue
                os.makedirs(os.path.dirname(target), exist_ok=True)
                print(f"{scene}: {n[len(prefix):]} ({size / 2**20:.0f} MB)", flush=True)
                with z.open(n) as src, open(target + ".part", "wb") as out:
                    shutil.copyfileobj(src, out, length=16 << 20)
                os.replace(target + ".part", target)
            with open(os.path.join(dst, plys[-1][len(prefix):]), "rb") as f:
                head = f.read(2000).decode("latin-1")
            m = re.search(r"element vertex (\d+)", head)
            print(f"{scene}: {int(m.group(1)) if m else '?'} Gaussians -> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
