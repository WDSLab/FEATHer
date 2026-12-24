# -*- coding: utf-8 -*-
"""Table 5: parameters, operations and inference time of the ten models on ETTh1, Weather and Solar -> analysis/complexity.csv.

Each model is built as scripts/train.py builds it: FEATHer with the setting chosen in the search (lowest val_MSE,
as run.py --chosen picks it), the others with their official setting.  One forecast = batch 1, L = 96, all channels.
  params   trainable parameters, in real numbers (a complex weight of FITS = 2)
  FLOPs    operations of the forward pass, counted per executed operation with the counter of FEATHer-v2
           (tools/paper/count_flops.py): matrix products and convolutions = 2 x multiply-accumulates
           (torch.utils.flop_counter formulas), FFT = 2.5 N log2 N per real transform (5 N log2 N complex),
           every other arithmetic op = 1 per output element; views, copies and indexing = 0.
           Complex tensors in real operations: matrix products x 4, complex x complex multiply / divide = 6, other ops = 2
  time_ms  median of 200 forward passes on the GPU after 50 warm-up passes (cuda.synchronize around each pass)

    python tools/paper/complexity.py                  # -> analysis/complexity.csv
    python tools/paper/complexity.py --out FILE       # smoke tests: a temp folder
    python tools/paper/complexity.py --capacity       # Table 11: FEATHer on ETTh1, H = 96 with d_state halved / kept /
                                                      # doubled -> analysis/complexity_capacity.csv
    python tools/paper/complexity.py --by-dataset     # Fig. 2: params only, the ten models on all eight datasets, median
                                                      # over the horizons -> analysis/params_by_dataset.csv (no GPU)
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import flop_registry

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
import baselines as B              # noqa: E402
import train as T                  # noqa: E402

from utils import data_factory     # noqa: E402

DATA = ["ETTh1", "Weather", "Solar"]
SEARCH = os.path.join(ROOT, "results", "search.csv")                # run.py --models search and --feather_lr
NAME = {"MDMLP_EIA": "MDMLP-EIA", "DiPE_Linear": "DiPE-Linear"}     # names in the draft tables


def chosen():
    s = pd.read_csv(SEARCH)
    s = s[s.model.str.split("/").str[0] == "FEATHer"]
    best = s.loc[s.groupby(["data", "H"]).val_MSE.idxmin()]
    return {(d, int(h)): m for d, h, m in zip(best.data, best.H, best.model)}


def shape(data):
    """channels, time-feature columns and TimeMixer freq, as scripts/train.py run_one gets them."""
    old = T.OLD_NAME.get(data, data)
    root = os.path.join(ROOT, "data") + "/"
    df, freq, embed = data_factory.data_select(old, root)
    ds = data_factory.data_provider(root, old, "M", 1, T.SEQ_LEN, T.SEQ_LEN, 96, "test")[0]
    return df.shape[1] - 1, ds[0][2].shape[-1], freq if embed == "timeF" else "h"


MODELS = ["DLinear", "PatchTST", "iTransformer", "TQNet", "FITS", "SparseTSF", "TimeMixer", "MDMLP_EIA",
          "DiPE_Linear", "FEATHer"]


FREE = ("view", "_unsafe_view", "reshape", "copy", "clone", "detach", "expand", "permute", "transpose", "t.", "unsqueeze", "squeeze",
        "slice", "select", "index", "cat", "stack", "split", "chunk", "unbind", "contiguous", "alias", "as_strided",
        "empty", "zeros", "ones", "full", "fill", "arange", "lift", "_to_copy", "unfold", "flip", "roll", "pad",
        "constant_pad", "repeat", "gather", "scatter", "masked", "new_", "real", "imag", "view_as", "_conj", "lt.",
        "gt.", "le.", "ge.", "eq.", "ne.", "where", "isnan", "isfinite", "logical", "bitwise", "argmax", "sort", "topk")


class Count(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        name = str(func.overloadpacket.__name__) + "."
        o = out[0] if isinstance(out, (tuple, list)) else out
        cplx = isinstance(o, torch.Tensor) and o.is_complex()
        if func.overloadpacket in flop_registry:
            self.n += flop_registry[func.overloadpacket](*args, **kwargs, out_val=out) * (4 if cplx else 1)
        elif name.startswith("_fft"):
            real = o if name.startswith("_fft_c2r") else args[0]          # the side whose length is the transform's
            n = math.prod(real.shape[d] for d in args[1])
            self.n += (5.0 if name.startswith("_fft_c2c") else 2.5) * n * math.log2(max(n, 2)) * real.numel() / n
        elif isinstance(o, torch.Tensor) and not name.startswith(FREE) and (o.dtype.is_floating_point or cplx):
            both = all(a.is_complex() for a in args[:2] if isinstance(a, torch.Tensor))
            self.n += o.numel() * ((6 if both and name.startswith(("mul", "div")) else 2) if cplx else 1)
        return out


def build(model, data, H, d_state=None):
    C, n_mark, freq = SHAPE[data]
    _, s = T.settings(CHOSEN[(data, H)] if model == "FEATHer" else model, data, H)
    s.pop("loss", None)
    if d_state:
        s["d_state"] = d_state
    args = argparse.Namespace(seq_len=T.SEQ_LEN, pred_len=H, tm_freq=freq, **s)
    net = B.get_model(model, args, n_features=C, seq_len=T.SEQ_LEN, pred_len=H).float().eval()
    needs = getattr(net, "extra_inputs", ())

    def inputs(device):
        kw = {}
        if "x_mark" in needs:
            kw["x_mark"] = torch.zeros(1, T.SEQ_LEN, n_mark, device=device)
        if "row" in needs:
            kw["row"] = torch.zeros(1, dtype=torch.long, device=device)
        return torch.randn(1, T.SEQ_LEN, C, device=device), kw
    return net, inputs


def measure(model, data, H, device, d_state=None):
    torch.manual_seed(0)
    net, inputs = build(model, data, H, d_state)
    net = net.to(device)
    x, kw = inputs(device)
    counter = Count()
    with torch.no_grad(), counter:
        net(x, **kw)
    times = []
    with torch.no_grad():
        for i in range(250):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            net(x, **kw)
            torch.cuda.synchronize()
            if i >= 50:
                times.append(time.perf_counter() - t0)
    return dict(model=model, setting=CHOSEN[(data, H)] if model == "FEATHer" else "", data=data, H=H, params=count(net),
                FLOPs=int(counter.n),
                time_ms=round(float(np.median(times)) * 1e3, 4))


def count(net):
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in net.parameters())


def by_dataset():
    rows = [dict(data=d, model=NAME.get(m, m), H=h, params=count(build(m, d, h)[0])) for d in T.DATA
            for m in T.COMPARED + ["FEATHer"] for h in T.HS.get(d, [96, 192, 336, 720]) if m != "FEATHer" or (d, h) in CHOSEN]
    return pd.DataFrame(rows).groupby(["data", "model"], sort=False).params.median().reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--capacity", action="store_true")
    ap.add_argument("--by-dataset", action="store_true")
    a = ap.parse_args()
    name = "params_by_dataset.csv" if a.by_dataset else "complexity_capacity.csv" if a.capacity else "complexity.csv"
    out = a.out or os.path.join(ROOT, "analysis", name)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    global CHOSEN, SHAPE
    CHOSEN = chosen()
    SHAPE = {d: shape(d) for d in (T.DATA if a.by_dataset else DATA)}
    if a.by_dataset:
        by_dataset().to_csv(out, index=False)
        print(f"-> {out}")
        return
    device = torch.device("cuda:0")
    if a.capacity:
        d = T.settings(CHOSEN[("ETTh1", 96)], "ETTh1", 96)[1]["d_state"]
        rows = [dict(measure("FEATHer", "ETTh1", 96, device, s), d_state=s) for s in (d // 2, d, d * 2)]
    else:
        rows = [measure(m, d, H, device) for d in DATA for H in (96, 192, 336, 720) for m in MODELS]
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows)} settings -> {out} ({torch.cuda.get_device_name(0)})")


if __name__ == "__main__":
    main()
