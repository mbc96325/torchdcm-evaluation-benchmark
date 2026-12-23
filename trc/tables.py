"""Build the TRC table extracts from archived runs, or verify them with --check."""
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from summarize_extension import bootstrap_stats, load

root = Path(__file__).resolve().parent
if Path.cwd() != root:
    raise SystemExit("Run this command from the trc directory.")

def export(number, header, records):
    buf = io.StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(header.split())
    out.writerows(records)
    path = root / "tables" / f"table{number}.csv"
    content = buf.getvalue()
    if "--check" in sys.argv:
        assert content == path.read_text(), path
    else:
        path.parent.mkdir(exist_ok=True)
        path.write_text(content)
    print(f"Table {number} verified ({len(records)} rows)")

gpu = defaultdict(lambda: defaultdict(list))
for run in load("paired_torch.jsonl") + load("paired_mixl.jsonl"):
    gpu[run["case"]][run["backend"]].append(run)
assert len(gpu) == 11
times = []
for case, backends in gpu.items():
    model, sample = case.split("_")
    other = "xlogit" if model == "mixl" else "Torch-Choice"
    left, right = backends["TorchDCM"], backends[other]
    assert len(left) == len(right) == 10
    a, b = [np.median([r["fit_seconds"] for r in rows]) for rows in (left, right)]
    times.append([model, "London" if sample == "London" else "Synthetic", left[0]["n"],
                  f"{a:.5f}", other, f"{b:.5f}", f"{b/a:.2f}"])
export(8, "model data observations TorchDCM_s comparator comparator_s speedup", times)

fits, effects, native = [], [], []
for model in ("mnl", "mixl", "panel"):
    rows = load(model + "_cuda64.jsonl")
    full, draws, base, changes, deltas = bootstrap_stats(rows)
    assert [r["replicate"] for r in draws] == list(range(1, 200))
    assert rows[0]["modes"] == ["walk", "cycle", "pt", "drive"]
    test = rows[-1]
    b = full["parameters"]
    fits.append([model, f"{b[1]:.3f}", f"{b[0]:.3f}" if model == "mnl" else "",
                 "" if model == "mnl" else f"{b[0]:.3f}", "" if model == "mnl" else f"{b[5]:.3f}",
                 f"{test['test_negative_loglike_per_trip']:.4f}", f"{test['test_marginal_logloss']:.4f}"])
    for j in (2, 3):
        row = [model, rows[0]["modes"][j], f"{base[0,j]:.2f}"]
        for k in (0, 1):
            low, high = np.quantile(deltas[:, k, j], [.025, .975])
            row.extend(f"{x:.3f}" for x in (changes[k,j], low, high))
        effects.append(row)

    official = root / "table14/native/official"
    for key, name in (("gpu","TorchDCM"),("cpu","TorchDCM"),("biogeme","Biogeme"),
                      ("apollo","Apollo"),("xlogit","xlogit")):
        device = "GPU" if key == "gpu" or (key == "xlogit" and model != "mnl") else "CPU"
        path = official / f"{key}_{model}.jsonl"
        if model == "panel" and key in ("biogeme", "xlogit"):
            assert not path.exists()
            if key == "biogeme":
                assert "oom-kill" in (official / "biogeme_panel_oom.log.txt").read_text()
            else:
                logs = list(official.glob("x_panel*.log.txt"))
                assert len(logs) == 10 and all("SVD did not converge" in f.read_text() for f in logs)
            native.append([model,name,device,"Fail","","","",""])
            continue
        runs = [json.loads(line) for line in path.read_text().splitlines()]
        assert [r["replicate"] for r in runs] == list(range(1,11))
        est = np.array([r["estimation_seconds"] for r in runs])
        pred = np.array([r["prediction_seconds"] for r in runs])
        total = np.median(est + pred)
        shares = np.array([r["shares"] for r in runs])
        shifts = 100*(shares[:,1:] - shares[:,:1])
        if key == "gpu":
            ref_total, ref_shifts = total, shifts
        gap = np.abs(shifts-ref_shifts).max()
        native.append([model,name,device,*[f"{x:.8f}" for x in (np.median(est),np.median(pred),total)],
                       f"{total/ref_total:.2f}", "" if key == "gpu" else f"{gap:.6g}"])
export(12, "model cost fixed_time mu sigma sequence_loss trip_loss", fits)
export(13, "model mode baseline_pct fare_pp fare_low fare_high time_pp time_low time_high", effects)
export(14, "model software device estimation_s prediction_s total_s time_ratio max_gap_pp", native)
