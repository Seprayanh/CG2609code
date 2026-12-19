#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
runner="${SCPS_TOOLS:-$HOME/cg-experiments}/tools/bin/cg-env"
run_phase() {
    local phase="$1"
    printf '[%s] %s\n' "$(date -Is)" "$phase"
    if ! "$runner" gpsref python -B -u extension.py --phase "$phase" >> "$phase.log" 2>&1; then
        printf '[%s] Resuming %s after a failed pass. See %s.log\n' "$(date -Is)" "$phase" "$phase"
        "$runner" gpsref python -B -u extension.py --phase "$phase" >> "$phase.log" 2>&1
    fi
}
# Let the already-running method phase finish before resuming it.
flock -x run.lock true
run_phase methods
run_phase sampling
run_phase gpu
"$runner" gpsref python -B -u aggregate.py
