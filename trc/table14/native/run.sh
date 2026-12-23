#!/usr/bin/env bash
set -euo pipefail
export CORES_A=${CORES_A:-0-7} CORES_B=${CORES_B:-8-15}
cd "$(dirname "$0")/official"
p=$TRC_PYTHON
for dev in gpu cpu; do
  for m in mnl mixl panel; do
    taskset -c "$CORES_A" "$p" -u ../tor.py "$m" 1 10 "$dev" > "$dev"_"$m.log" 2>&1
  done
done
"$p" ../verify.py
for m in mnl mixl; do
  taskset -c "$CORES_A" "$p" -u ../bio.py "$m" 1 10 > "b_$m.log" 2>&1
done
for m in mixl panel mnl; do
  taskset -c "$CORES_B" Rscript ../ap.R "$m" 1 10 > "a_$m.log" 2>&1
done
for m in mnl mixl; do
  taskset -c "$CORES_B" "$p" -u ../xl.py "$m" 1 10 gpu > "x_$m.log" 2>&1
done
for i in $(seq 1 10); do
  log="x_panel_$i.log"
  taskset -c "$CORES_B" "$p" -u ../xl.py panel "$i" "$i" gpu > "$log" 2>&1 || tail -1 "$log"
done
# Keep the resource limit. Never fall back to an unrestricted panel fit.
systemd-run --user --scope --quiet -p MemoryMax=50G -p MemorySwapMax=512M \
  bash -ec 'for i in $(seq 1 10); do
    taskset -c "$CORES_A" "$TRC_PYTHON" -u ../bio.py panel "$i" "$i"
  done' > b_panel.log 2>&1 || echo "Biogeme panel job did not finish. Inspect b_panel.log and the system journal."
"$p" ../summary.py --fresh
