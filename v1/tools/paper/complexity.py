# -*- coding: utf-8 -*-
"""Table 5: parameters, operations and inference time of the ten models on ETTh1, Weather and Solar -> analysis/complexity.csv.

Each model is built as scripts/train.py builds it (same settings).  One forecast = batch 1, L = 96, all channels.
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

# channels, time-feature columns of the old loader, freq passed to TimeMixer (scripts/train.py run_one)
DATA = {"ETTh1": (7, 4, "h"), "Weather": (21, 1, "m"), "Solar": (137, 4, "h")}
# FEATHer settings of the TPAMI numbers (hparam_analysis/best_configs.csv): period, kernel, d_state, bands
FEATHER = {"ETTh1": {96: (12, 6, 5, 4), 192: (6, 8, 10, 4), 336: (12, 8, 10, 3), 720: (12, 8, 15, 3)},
           "Weather": T.FEATHER["Weather"],
           "Solar": {96: (12, 6, 10, 2), 192: (12, 8, 15, 4), 336: (12, 6, 10, 4), 720: (6, 6, 5, 3)}}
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
    C, n_mark, freq = DATA[data]
    if model == "FEATHer":
        p, k, d, b = FEATHER[data][H]
        d = d_state or d
        s = {"period": p, "kernel_size": k, "d_state": d, "num_bands": b, "use_norm": True}
    else:
        _, s = T.settings(model, data, H)
        s.pop("loss", None)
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
    return dict(model=model, data=data, H=H, params=sum(p.numel() * (2 if p.is_complex() else 1) for p in net.parameters()),
                FLOPs=int(counter.n),
                time_ms=round(float(np.median(times)) * 1e3, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--capacity", action="store_true")
    a = ap.parse_args()
    out = a.out or os.path.join(ROOT, "analysis", "complexity_capacity.csv" if a.capacity else "complexity.csv")
    device = torch.device("cuda:0")
    if a.capacity:
        d = FEATHER["ETTh1"][96][2]
        rows = [dict(measure("FEATHer", "ETTh1", 96, device, s), d_state=s) for s in (d // 2, d, d * 2)]
    else:
        rows = [measure(m, d, H, device) for d in DATA for H in (96, 192, 336, 720) for m in MODELS]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows)} settings -> {out} ({torch.cuda.get_device_name(0)})")


if __name__ == "__main__":
    main()
