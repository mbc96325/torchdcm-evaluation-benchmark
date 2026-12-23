#!/usr/bin/env bash
# Run from a new workspace so all archived estimates and the release snapshot stay intact.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
mode=$1
case "$mode" in
  check|report|replay|smoke|gpu|london|cpu|table14) ;;
  *) echo "Usage: bash trc/run.sh {check|report|replay|smoke|gpu|london|cpu|table14}" >&2; exit 2 ;;
esac
work=$(mktemp -d "$root/trc-work.XXXXXXXX")
echo "Workspace: $work"
cp -R "$root/torchdcm" "$work/"
ln -s "$root/data" "$work/data"
cd "$work"
patch -p1 --batch --forward < "$root/trc/torchdcm.patch"
sha256sum -c "$root/trc/patched.sha256"
export PYTHONPATH="$work:$work/trc${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=True
export PYTHONDONTWRITEBYTECODE=1
export TRC_PYTHON
TRC_PYTHON=$(command -v python)
p="$TRC_PYTHON"
cp -R "$root/trc" "$work/trc"
cd trc
"$p" -c 'import torchdcm, pathlib; assert pathlib.Path(torchdcm.__file__).resolve().parents[1] == pathlib.Path.cwd().parent'
case "$mode" in
  check)
    "$p" audit.py
    "$p" tables.py --check
    "$p" summarize_extension.py
    (cd appendix_a && "$p" check.py)
    cd table14
    "$p" prepare.py
    cd native/official
    "$p" ../verify.py
    "$p" ../summary.py --tex
    ;;
  report)
    cd appendix_a
    mv swissmetro_mnl archived
    "$p" fit_report.py
    "$p" check.py
    "$p" render.py
    ;;
  replay) "$p" bench/validation.py ;;
  smoke)
    "$p" -m pytest -q bench/test_trc.py
    "$p" bench/paired.py --profile smoke --repeats 1 --output smoke.jsonl
    ;;
  gpu)
    mv results archived
    mkdir results
    "$p" bench/paired.py --profile full --families mnl nl --repeats 10 --output results/paired_torch.jsonl
    "$p" bench/paired.py --profile full --families mixl --repeats 10 --output results/paired_mixl.jsonl
    "$p" bench/validation.py
    "$p" summarize_extension.py
    ;;
  london)
    mv results archived
    mkdir results
    for m in mnl mixl panel; do
      "$p" london_models.py --model "$m" --device cuda --replicates 199 --holdout --output "results/$m"_cuda64.jsonl
    done
    for m in mixl panel; do
      "$p" london_models.py --model "$m" --device cuda --replicates 0 --draws 128 --prediction-draws 256 --output "results/$m"_cuda128.jsonl
    done
    "$p" summarize_extension.py
    ;;
  cpu)
    CORES_A=${CORES_A:-0-7}
    mv results archived
    mkdir results
    for m in mnl mixl panel; do
      taskset -c "$CORES_A" "$p" london_models.py --model "$m" --device cpu --threads 8 --replicates 10 --output "results/$m"_cpu8.jsonl
    done
    ;;
  table14)
    cd table14
    "$p" prepare.py
    cd native
    mv official archived
    mkdir inputs official
    "$p" prepare_torch.py
    bash run.sh
    ;;
esac
