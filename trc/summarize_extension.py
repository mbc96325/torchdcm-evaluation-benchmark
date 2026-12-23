"""Read completed London and GPU runs and report manuscript statistics."""
import json
from pathlib import Path
from collections import defaultdict

import numpy as np


def load(name):
    path = Path("results") / name
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def bootstrap_stats(rows):
    full = rows[1]
    fits = [row for row in rows[2:] if row["type"] == "fit"]
    base = np.asarray(full["shares"]) * 100
    changes = base[1:] - base[0]
    sims = np.stack([row["shares"] for row in fits])*100
    deltas = sims[:, 1:] - sims[:, :1]
    return full, fits, base, changes, deltas


def report_london():
    for model in ("mnl", "mixl", "panel"):
        rows = load(model+"_cuda64.jsonl")
        if len(rows) < 3:
            continue
        full, fits, base, changes, deltas = bootstrap_stats(rows)
        holdout = [row for row in rows if row["type"] == "holdout"]
        print(model, "bootstrap count",len(fits), "setup", rows[0]["setup"],
              "total seconds",rows[0]["setup"]+sum(r["estimation_seconds"]+r["prediction_seconds"] for r in [full,*fits]))
        print("  params",full["parameters"],"full avg LL",full["loss"],"base",base[0])
        print("  changes",changes,"interval",np.quantile(deltas,[.025,.975],axis=0))
        print("  largest optimization gradient",max(r["score_max"] for r in [full,*fits]),"holdout",holdout)
        print("  within model time-versus-fare car-share gap",changes[0,3]-changes[1,3],
              "CI",np.quantile(deltas[:,0,3]-deltas[:,1,3],[.025,.975]))
        print("  median GPU fit and prediction",np.median([r["estimation_seconds"] for r in fits]),
              np.median([r["prediction_seconds"] for r in fits]))
        hi=load(model+"_cuda128.jsonl")
        if len(hi)>1:
            x=np.array(hi[1]["shares"])*100
            print("  doubled draws: max change diff", np.max(np.abs((x[1:]-x[0])-changes)))
        cpu=load(model+"_cpu8.jsonl")
        if len(cpu)>2:
            cf=[r for r in cpu[2:] if r["type"]=="fit"]
            gf=fits[:len(cf)]
            a=np.array([r["shares"] for r in cf])
            b=np.array([r["shares"] for r in gf])
            gap=100*np.max(np.abs((a[:,1:]-a[:,:1])-(b[:,1:]-b[:,:1])))
            ct=np.array([r["estimation_seconds"]+r["prediction_seconds"] for r in cf])
            gt=np.array([r["estimation_seconds"]+r["prediction_seconds"] for r in gf])
            print("  CPU 8 matched replicates",len(cf),"CPU median",np.median(ct),"GPU median",np.median(gt),
                  "ratio",np.median(ct)/np.median(gt),"max gap pp",gap)


def report_gpu():
    reports=defaultdict(list)
    for filename in ("paired_torch.jsonl","paired_mixl.jsonl"):
        for row in load(filename):
            reports[row["case"]].append(row)
    for case, rows in reports.items():
        by=defaultdict(list)
        for r in rows:
            by[r["backend"]].append(r)
        if len(by)<2:
            print(case,"incomplete",list(by))
            continue
        x,y=by.values()
        timing_x=np.median([r["fit_seconds"] for r in x])
        timing_y=np.median([r["fit_seconds"] for r in y])
        n=rows[0]["n"]
        ll=[r["loglike"] for r in rows]
        gap=(max(ll)-min(ll))/n
        gradient=max(r["replay_gradient"] for r in rows)
        params=np.stack([r["params"] for r in rows])
        print(case,x[0]["backend"],len(x),f"{timing_x:.6g}",y[0]["backend"],len(y),f"{timing_y:.6g}",
              "ratio",timing_y/timing_x,"per-trip LL gap",gap,"max score",gradient,
              "parameter spread",np.max(params.max(axis=0)-params.min(axis=0)))


if __name__=="__main__":
    report_london()
    report_gpu()
