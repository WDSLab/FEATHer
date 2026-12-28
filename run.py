# -*- coding: utf-8 -*-
"""Single entry point: plans the added baselines' runs (scripts/train.py) and runs only the missing ones on GPUs.

    python run.py --check                               # what is missing
    python run.py --ngpu 3 --gpu 0 --jobs_per_gpu 2     # GPUs 0..2 (set CUDA_VISIBLE_DEVICES to pick others)
    python tools/results/merge_incoming.py              # results/_incoming/ -> results/baselines.csv

A run = (model, dataset, horizon, seed).  Done = it has a row in results/baselines.csv or in a shard of
results/_incoming/.  Workers append to results/_incoming/<host>.csv.
"""
import argparse
import glob
import os
import socket
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import train as T                                      # noqa: E402
from utils.dispatch_queue import run_on_gpus           # noqa: E402

RES = os.path.join(ROOT, "results")
BIG_FIRST = ["Electricity", "Traffic", "Weather", "Solar", "SML", "AirQuality", "ETTh2", "ETTh1"]   # long jobs first
# peak GPU memory of one run, GB (Traffic, 862 channels, H 720, measured 12-17); other models and datasets take less
NEED_GB = {"TimeMixer": 40, "iTransformer": 13, "PatchTST": 10, "MDMLP_EIA": 7, "SparseTSF": 5}


def plan(models, datas, seeds):       # model "search" = every run of T.search_for(data)
    return [(m, d, h, s) for d in datas for m in T.models_for(d) if m in models or "search" in models and m in T.search_for(d)
            for h in T.horizons(m, d) for s in seeds]


def done_runs(out=None):
    files = [out] if out else [os.path.join(RES, "baselines.csv")] + glob.glob(os.path.join(RES, "_incoming", "*.csv"))
    frames = [pd.read_csv(p) for p in files if os.path.exists(p)]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return set()
    d = pd.concat(frames, ignore_index=True)
    return set(zip(d.model, d.data, d.H.astype(int), d.seed.astype(int)))


def edge_lr(s, datas, seed):
    """A cell whose lowest val_MSE came from lr x10 (x0.1) gets one more step out, x100 (x0.01); once, same rule for all."""
    s = s[s.data.isin(datas)].copy()
    s["base"] = s.model.str.split("/").str[0]
    s["f"] = s.model.str.extract(r"lrx=([\d.e-]+)$")[0].astype(float).fillna(1.0)
    cells = []
    for (b, d, h), g in s.groupby(["base", "data", "H"]):
        best = g.loc[g.val_MSE.idxmin()]
        cfg = best.model.split("lrx=")[0].rstrip("/+")
        if best.f in (10, 0.1):
            cells.append((f"{cfg}{'+' if 'grid=' in cfg else '/'}lrx={best.f * (10 if best.f > 1 else 0.1):g}", d, int(h), seed))
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(["FEATHer"] + T.COMPARED))
    ap.add_argument("--data", default=",".join(T.DATA))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="run only the first N worker invocations (testing)")
    ap.add_argument("--ngpu", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--jobs_per_gpu", type=int, default=2)
    ap.add_argument("--host", default=socket.gethostname().split(".")[0])
    ap.add_argument("--seeds", default="", help="default: one run for the search, five otherwise")
    ap.add_argument("--out", default="", help="separate results file (default: results/_incoming/<host>.csv)")
    ap.add_argument("--feather_lr", default="", help="search results file: FEATHer's best grid setting of every cell on "
                                                     "--data with the learning rate times 0.1 and 10")
    ap.add_argument("--chosen", default="", help="search results file: final runs of all ten models on --data, a searched "
                                                 "cell with its lowest-val_MSE setting, any other cell with the official one")
    a = ap.parse_args()

    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else T.RUNS[:1] if a.models == "search" else T.RUNS
    if a.chosen:
        ext = edge_lr(pd.read_csv(a.chosen), a.data.split(","), seeds[0])
        if ext and not a.check:
            print(f"{len(ext)} cells chose an end of the learning-rate range: one more step")
            launch(a, ext, a.chosen)
        s = pd.read_csv(a.chosen)
        s["base"] = s.model.str.split("/").str[0]
        best = s.loc[s.groupby(["base", "data", "H"]).val_MSE.idxmin()]
        pick = {(b, d, int(h)): m for b, d, h, m in zip(best.base, best.data, best.H, best.model)}
        cells = [(pick.get((m, d, h), m), d, h, x) for d in a.data.split(",") for m in T.COMPARED + ["FEATHer"]
                 for h in T.horizons(m, d) for x in seeds]
        print(f"{len(pick)} searched cells in {a.chosen}")
    elif a.feather_lr:
        s = pd.read_csv(a.feather_lr)
        s = s[s.model.str.startswith("FEATHer/grid=") & ~s.model.str.contains("lrx")]
        best = s.loc[s.groupby(["data", "H"]).val_MSE.idxmin()]
        cells = [(f"{m}+lrx={f}", d, int(h), x) for m, d, h in zip(best.model, best.data, best.H)
                 if d in a.data.split(",") for f in (0.1, 10) for x in seeds]
    else:
        cells = plan(a.models.split(","), a.data.split(","), seeds)
    launch(a, cells, a.out)


def launch(a, cells, out_file):
    done = done_runs(out_file)
    missing = [c for c in cells if c not in done]
    print(f"{len(cells)} runs planned, {len(cells) - len(missing)} done, {len(missing)} missing")
    if missing:
        print(pd.DataFrame(missing, columns=["model", "data", "H", "seed"]).groupby("model").size().to_string())
    if a.check or not missing:
        return

    groups = {}
    for m, d, h, s in missing:
        groups.setdefault((m, d, h), []).append(s)
    out = out_file or os.path.join(RES, "_incoming", f"{a.host}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if not os.path.exists(out):     # header first, so concurrent workers only append rows
        open(out, "w", newline="").write(",".join(T.FIELDS) + "\n")
    jobs = [(f"{m} | {d} | H={h} | seeds={seeds}",
             [sys.executable, "scripts/train.py", "--models", m, "--data", d, "--horizons", str(h),
              "--seeds", ",".join(map(str, seeds)), "--out", out])
            for (m, d, h), seeds in sorted(groups.items(), key=lambda kv: (BIG_FIRST.index(kv[0][1]), kv[0]))]
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"\n>>> {len(jobs)} worker invocations -> {out}")
    failed = run_on_gpus(jobs, a.ngpu, base_gpu=a.gpu, jobs_per_gpu=a.jobs_per_gpu,
                         need=lambda label: NEED_GB.get(label.split("/")[0].split(" ")[0], 2))
    if failed:
        print(f"[WARN] {len(failed)} invocation(s) failed; their runs stay missing - re-run to retry.")


if __name__ == "__main__":
    main()
