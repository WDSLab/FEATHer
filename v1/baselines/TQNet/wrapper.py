# -*- coding: utf-8 -*-
"""TQNet (ICML 2025) wrapper.

Reference:
    Lin, Lin, Wei, Wu, Xu, Wei, "Temporal Query Network for Efficient
    Multivariate Time Series Forecasting", ICML 2025.

Defaults = official run.py argparse defaults; per-dataset values in configs/TQNet.yaml.
The official model.forward also takes `cycle_index` (the window's position in the cycle); the training script passes
each window's first row and the wrapper computes it as the official data_loader does.
"""

import argparse
import os
import torch
import torch.nn as nn

from baselines._import_helper import isolated_import


_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.join(_HERE, "TQNet-main")


class _TQNetWrap(nn.Module):
    extra_inputs = ("row",)               # the training script passes the first input row of each window

    def __init__(self, inner, pred_len, seq_len, cycle):
        super().__init__()
        self.inner = inner
        self.pred_len = pred_len
        self.seq_len, self.cycle = seq_len, cycle

    def forward(self, x, row):
        # official data_loader.py:84,97: cycle_index = (row of the window end, counted from the file start) % cycle
        cycle_index = ((row + self.seq_len) % self.cycle).to(x.device)
        out = self.inner(x, cycle_index)
        if isinstance(out, tuple):
            out = out[0]
        return out[:, -self.pred_len:, :]


def build(args, n_features, seq_len, pred_len):
    mod = isolated_import(_REPO, "models.TQNet")
    cfg = argparse.Namespace(
        seq_len=seq_len,
        pred_len=pred_len,
        enc_in=n_features,
        # Cycle length — paper §3.2 + etth1.sh uses 24 (hourly).
        cycle=getattr(args, "tqnet_cycle", 24),
        # Head — paper §3.3 uses MLP variant for ETT (mlp default).
        model_type="mlp",
        d_model=getattr(args, "tqnet_d_model", 512),     # official run.py:64, no script changes it
        dropout=getattr(args, "tqnet_dropout", 0.0),     # official run.py:74; ETT / Weather scripts pass 0.5
        # Reversible Instance Norm — paper §3.2 keeps it on.
        use_revin=getattr(args, "tqnet_use_revin", True),
    )
    inner = mod.Model(cfg)
    return _TQNetWrap(inner, pred_len, seq_len, cfg.cycle)
