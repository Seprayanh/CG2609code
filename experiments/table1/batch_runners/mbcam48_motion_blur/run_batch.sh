#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
renderer="${SCPS_TOOLS:-$HOME/cg-experiments}/tools/bin/cg-env"
flock -x run.lock true
if ! "$renderer" gpsref python -B -u run_motion.py >> render.log 2>&1; then
    printf 'Retrying incomplete motion-blur scenes.\n' >&2
    "$renderer" gpsref python -B -u run_motion.py >> render.log 2>&1
fi
