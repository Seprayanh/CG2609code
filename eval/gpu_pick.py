"""[Evaluation utility] Picks GPUs with enough free memory on a shared server.

Usage:
    python eval/gpu_pick.py --need-gb 10 --count 1
    python eval/gpu_pick.py --list
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

MAX_GPUS = 4


def query():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    gpus = []
    for line in out.strip().splitlines():
        idx, name, used, total, util = [x.strip() for x in line.split(",")]
        gpus.append({"index": int(idx), "name": name, "used_mb": float(used), "total_mb": float(total),
                     "free_mb": float(total) - float(used), "util": float(util) if util not in ("[N/A]", "") else 0.0})
    return gpus


def allowed():
    """Optional GPU_PICK_ALLOWED="4,5,6,7" restricts picking to these GPU indices."""
    s = os.environ.get("GPU_PICK_ALLOWED", "").strip()
    return {int(x) for x in s.split(",") if x.strip()} if s else None


def pick(need_gb: float, count: int = 1, margin: float = 0.2, max_util: float = 100.0, exclude=()):
    need_mb = need_gb * 1024.0 * (1.0 + margin)
    allow = allowed()
    ok = [g for g in query() if g["free_mb"] >= need_mb and g["util"] <= max_util and g["index"] not in exclude
          and (allow is None or g["index"] in allow)]
    ok.sort(key=lambda g: (g["used_mb"] / g["total_mb"], g["util"]))
    return ok[: min(count, MAX_GPUS)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--need-gb", type=float, required=True, help="memory one job needs")
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--margin", type=float, default=0.2, help="extra free memory fraction to keep (default 20%%)")
    ap.add_argument("--max-util", type=float, default=100.0, help="skip GPUs busier than this (%%)")
    ap.add_argument("--exclude", default="", help="comma separated indices to skip")
    ap.add_argument("--wait", action="store_true", help="poll every 60 s until enough GPUs qualify")
    ap.add_argument("--allow-fewer", action="store_true", help="accept fewer than --count GPUs")
    ap.add_argument("--list", action="store_true", help="print the GPU table and exit")
    a = ap.parse_args()
    if a.list:
        for g in query():
            print(f"{g['index']}: {g['name']}  used {g['used_mb']:.0f}/{g['total_mb']:.0f} MB  util {g['util']:.0f}%")
        return 0
    exclude = {int(x) for x in a.exclude.split(",") if x.strip()}
    count = min(a.count, MAX_GPUS)
    while True:
        sel = pick(a.need_gb, count, a.margin, a.max_util, exclude)
        if len(sel) >= count or (sel and a.allow_fewer):
            print(",".join(str(g["index"]) for g in sel))
            return 0
        if not a.wait:
            print(f"no GPU with {a.need_gb:.1f} GB (+{a.margin:.0%}) free; use --wait or lower --need-gb",
                  file=sys.stderr)
            return 1
        time.sleep(60)


if __name__ == "__main__":
    sys.exit(main())
