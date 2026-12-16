# -*- coding: utf-8 -*-
"""FEATHer with one component changed (ablation, Tables 7-10); the variants of the TPAMI submission's ablation code.

  bands  any subset of "PHML" (point, high, mid, low); one band = no gate
  dtk    full | none (identity) | linear (in / out projection without the convolution) | shallow (half latent width)
  gate   fft | none (sum of the bands) | uniform (mean of the bands) | softmax (linear layer on the time-mean input)
  head   spk | linear | mlp (L -> 2L -> H, GELU) | conv (two depthwise convolutions, GELU, linear L -> H)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines.FEATHer.FEATHer import DenseTemporalKernel, FFTFrequencyGate, SparsePeriodKernel


class _LinearDTK(nn.Module):
    def __init__(self, d_model, d_state):
        super().__init__()
        self.in_proj = nn.Linear(d_model, d_state, bias=False)
        self.out_proj = nn.Linear(d_state, d_model, bias=False)

    def forward(self, u):
        return self.out_proj(self.in_proj(u))


class _SoftmaxGate(nn.Module):
    def __init__(self, d_model, num_bands):
        super().__init__()
        self.gate = nn.Linear(d_model, num_bands)

    def forward(self, x):
        return torch.softmax(self.gate(x.mean(dim=1)), dim=-1)


class _ChannelHead(nn.Module):
    """A head that maps the time axis of every channel: (B, L, D) -> (B, H, D)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, h):
        return self.net(h.permute(0, 2, 1)).permute(0, 2, 1)


def _head(kind, seq_len, pred_len, d_model, period):
    if kind == "spk":
        return SparsePeriodKernel(seq_len, pred_len, d_model, period)
    if kind == "linear":
        return _ChannelHead(nn.Linear(seq_len, pred_len))
    if kind == "mlp":
        return _ChannelHead(nn.Sequential(nn.Linear(seq_len, 2 * seq_len), nn.GELU(), nn.Linear(2 * seq_len, pred_len)))
    conv = lambda: nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)     # noqa: E731
    return _ChannelHead(nn.Sequential(conv(), nn.GELU(), conv(), nn.GELU(), nn.Linear(seq_len, pred_len)))


class FEATHerAblation(nn.Module):
    def __init__(self, seq_len, pred_len, d_model, d_state=8, kernel_size=7, use_norm=True, period=24,
                 bands="PHML", dtk="full", gate="fft", head="spk"):
        super().__init__()
        assert bands and set(bands) <= set("PHML") and dtk in ("full", "none", "linear", "shallow")
        assert gate in ("fft", "none", "uniform", "softmax") and head in ("spk", "linear", "mlp", "conv")
        self.seq_len, self.pred_len, self.use_norm, self.gate = seq_len, pred_len, use_norm, gate
        self.bands = [b for b in "PHML" if b in bands]
        self.in_proj = nn.Linear(d_model, d_model)
        self.band_conv = nn.ModuleDict({b: nn.Conv1d(d_model, d_model, kernel_size=k, padding=k // 2, groups=d_model)
                                        for b, k in (("P", 1), ("H", 3), ("M", 5)) if b in self.bands})
        self.pool_low = nn.AvgPool1d(kernel_size=4, stride=4)
        self.dense_kernel = {"none": nn.Identity, "linear": lambda: _LinearDTK(d_model, d_state),
                             "shallow": lambda: DenseTemporalKernel(d_model, max(1, d_state // 2), kernel_size),
                             "full": lambda: DenseTemporalKernel(d_model, d_state, kernel_size)}[dtk]()
        self.freq_gate = None
        if len(self.bands) > 1 and gate == "fft":
            self.freq_gate = FFTFrequencyGate(seq_len=seq_len, num_bands=len(self.bands), kernel_size=5)
        elif len(self.bands) > 1 and gate == "softmax":
            self.freq_gate = _SoftmaxGate(d_model, len(self.bands))
        self.head = _head(head, seq_len, pred_len, d_model, period)

    def forward(self, x):
        if self.use_norm:
            means = x.mean(1, keepdim=True).detach()
            stdev = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5)
            x = (x - means) / stdev
        h_t = self.in_proj(x).permute(0, 2, 1)                       # (B, D, L)
        outs = []
        for b in self.bands:
            if b == "L":
                f = F.interpolate(self.pool_low(h_t), size=self.seq_len, mode="linear", align_corners=False)
            else:
                f = self.band_conv[b](h_t)
            outs.append(self.dense_kernel(f.permute(0, 2, 1)))       # (B, L, D)
        stacked = torch.stack(outs, dim=1)                           # (B, bands, L, D)
        if len(outs) == 1:
            hidden = outs[0]
        elif self.freq_gate is not None:
            hidden = (self.freq_gate(x).view(-1, len(outs), 1, 1) * stacked).sum(dim=1)
        else:
            hidden = stacked.mean(dim=1) if self.gate == "uniform" else stacked.sum(dim=1)
        y = self.head(hidden)
        if self.use_norm:
            y = y * stdev + means
        return y
