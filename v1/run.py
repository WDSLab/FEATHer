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


def plan(models, datas):
    return [(m, d, h, s) for d in datas for m in T.models_for(d) if m in models
            for h in T.HS.get(d, [96, 192, 336, 720]) for s in T.RUNS]


def done_runs():
    files = [os.path.join(RES, "baselines.csv")] + glob.glob(os.path.join(RES, "_incoming", "*.csv"))
    frames = [pd.read_csv(p) for p in files if os.path.exists(p)]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return set()
    d = pd.concat(frames, ignore_index=True)
    return set(zip(d.model, d.data, d.H.astype(int), d.seed.astype(int)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(T.RERUN["Weather"] + T.MODELS))
    ap.add_argument("--data", default=",".join(T.DATA))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="run only the first N worker invocations (testing)")
    ap.add_argument("--ngpu", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--jobs_per_gpu", type=int, default=2)
    ap.add_argument("--host", default=socket.gethostname().split(".")[0])
    a = ap.parse_args()

    cells = plan(a.models.split(","), a.data.split(","))
    done = done_runs()
    missing = [c for c in cells if c not in done]
    print(f"{len(cells)} runs planned, {len(cells) - len(missing)} done, {len(missing)} missing")
    if missing:
        print(pd.DataFrame(missing, columns=["model", "data", "H", "seed"]).groupby("model").size().to_string())
    if a.check or not missing:
        return

    groups = {}
    for m, d, h, s in missing:
        groups.setdefault((m, d, h), []).append(s)
    out = os.path.join(RES, "_incoming", f"{a.host}.csv")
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
    failed = run_on_gpus(jobs, a.ngpu, base_gpu=a.gpu, jobs_per_gpu=a.jobs_per_gpu)
    if failed:
        print(f"[WARN] {len(failed)} invocation(s) failed; their runs stay missing - re-run to retry.")


if __name__ == "__main__":
    main()
