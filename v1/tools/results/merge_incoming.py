"""Merge run shards from results/_incoming/ into results/baselines.csv (a run already there keeps its newest row).

    python tools/results/merge_incoming.py      # shards stay; re-merging is harmless

Copy a shard from the server into results/_incoming/ first (any file name).
"""
import glob
import os
import shutil

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
KEY = ["model", "data", "H", "seed"]


def main():
    shards = sorted(glob.glob(os.path.join(RES, "_incoming", "*.csv")))
    new = [d for d in (pd.read_csv(p, on_bad_lines="skip") for p in shards) if not d.empty]
    if not new:
        print("no rows in results/_incoming/")
        return
    new = pd.concat(new, ignore_index=True).dropna(subset=KEY + ["time"])   # a row cut off by a running writer
    path = os.path.join(RES, "baselines.csv")
    old = pd.read_csv(path) if os.path.exists(path) else new.iloc[:0]
    allr = pd.concat([old, new], ignore_index=True) if len(old) else new
    allr = allr.sort_values("time", kind="stable").drop_duplicates(KEY, keep="last").sort_values(KEY)
    if os.path.exists(path):
        shutil.copyfile(path, path + ".bak")
    allr.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    print(f"baselines.csv: {len(old)} -> {len(allr)} rows")


if __name__ == "__main__":
    main()
