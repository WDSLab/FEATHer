# -*- coding: utf-8 -*-
"""
FEATHer: Fourier-Efficient Adaptive Temporal Hierarchy Forecaster (TPAMI submission model;
the submitted code with its optional top-k gate removed)

- FFT-based frequency gate (FFTFrequencyGate)
- multi-band decomposition with 1D convolutions (POINT / HIGH / MID / LOW)
- DenseTemporalKernel (depthwise temporal mixing + in/out projection)
- SparsePeriodKernel (period-aware sparse forecasting head)
- num_bands selects 2 / 3 / 4 bands
  * num_bands = 2: [POINT, LOW]
  * num_bands = 3: [POINT, MID, LOW]
  * num_bands = 4: [POINT, HIGH, MID, LOW]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------
# FFT-based Frequency Gate
# ---------------------------------------------------
class FFTFrequencyGate(nn.Module):
    """
    FFT magnitude -> Conv1d -> num_bands-way gate

    - input:  x : (B, L, D)
    - output: gate : (B, num_bands), softmax-normalized

    num_bands: number of bands (2, 3 or 4)
    """

    def __init__(self, seq_len: int, num_bands: int = 3, kernel_size: int = 5):
        super().__init__()
        self.seq_len = seq_len
        self.num_bands = num_bands

        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=num_bands,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=True,
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, L, D)
        return: (B, num_bands)
        """
        B, L, D = x.shape

        # float32 so that cuFFT does not fail under autocast(fp16)
        x32 = x.float()  # (B, L, D)
        Freq = torch.fft.rfft(x32, dim=1)   # (B, L_f, D)
        mag = torch.abs(Freq)               # (B, L_f, D)

        # channel mean -> (B, L_f, 1) -> (B, 1, L_f)
        mag_mean = mag.mean(dim=2, keepdim=True)    # (B, L_f, 1)
        mag_mean = mag_mean.permute(0, 2, 1)        # (B, 1, L_f)

        # Conv1d + Global Pooling
        z = self.conv(mag_mean)                     # (B, num_bands, L_f)
        z = self.pool(z).squeeze(-1)                # (B, num_bands)

        w = torch.softmax(z, dim=-1)                # (B, num_bands)
        return w


# ---------------------------------------------------
# DenseTemporalKernel: in_proj -> depthwise conv -> out_proj
# ---------------------------------------------------
class DenseTemporalKernel(nn.Module):
    """
    Learned depthwise convolution kernel for dense temporal mixing.
    Projects input to latent state space, applies channel-wise conv, then projects back.

    u: (B, L, D)
    y: (B, L, D)
    """

    def __init__(self, d_model: int, d_state: int, kernel_size: int = 7):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.kernel_size = kernel_size

        # projection to latent state
        self.in_proj = nn.Linear(d_model, d_state, bias=False)
        # projection back
        self.out_proj = nn.Linear(d_state, d_model, bias=False)

        # depthwise conv kernel: (S, K)
        self.kernel = nn.Parameter(torch.randn(d_state, kernel_size) * 0.01)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, L, D = u.size()  # (B, L, D)

        # (B, L, D) -> (B, S, L)
        x = self.in_proj(u).permute(0, 2, 1)  # (B, S, L)

        # depthwise conv: groups = S
        k = self.kernel.unsqueeze(1)          # (S, 1, K)
        y = F.conv1d(x, k, padding=self.kernel_size - 1, groups=self.d_state)
        y = y[:, :, :L]                       # (B, S, L) trim to length L

        # back to model dimension: (B, L, D)
        y = self.out_proj(y.permute(0, 2, 1))
        return y


# ---------------------------------------------------
# SparsePeriodKernel: period-aware forecasting head
# ---------------------------------------------------
class SparsePeriodKernel(nn.Module):
    """
    Period-aware sparse forecasting kernel (SparseTSF style)

    - seq_len: input length L
    - pred_len: forecast length H
    - period: window size (e.g., 24)
    """

    def __init__(self, seq_len: int, pred_len: int, d_model: int, period: int):
        super().__init__()
        assert seq_len % period == 0
        assert pred_len % period == 0

        self.seq_len = seq_len
        self.pred_len = pred_len
        self.d_model = d_model
        self.period = period

        self.n = seq_len // period   # input periods
        self.m = pred_len // period  # output periods

        # Sliding aggregation conv
        k = 2 * (period // 2) + 1
        self.agg_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=k,
            padding=k // 2,
            groups=d_model,
            bias=False
        )

        # Cross-period backbone
        self.backbone = nn.Linear(self.n, self.m, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        h: (B, L, D)
        return: (B, pred_len, D)
        """
        B, L, D = h.size()
        w, n, m, H = self.period, self.n, self.m, self.pred_len

        # residual + depthwise aggregation
        h_t = h.permute(0, 2, 1)                   # (B, D, L)
        h_agg = h_t + self.agg_conv(h_t)           # (B, D, L)

        # (B*D, L)
        x_merged = h_agg.reshape(B * D, L)

        # (B*D, n, w) -> (B*D, w, n)
        x_by_phase = x_merged.view(B * D, n, w).permute(0, 2, 1)  # (B*D, w, n)

        # shared backbone for each phase
        x_per_phase = x_by_phase.reshape(-1, n)    # (B*D*w, n)
        y_per_phase = self.backbone(x_per_phase)   # (B*D*w, m)
        y_by_phase = y_per_phase.view(B * D, w, m) # (B*D, w, m)

        # (B*D, H)
        y_reordered = y_by_phase.permute(0, 2, 1).reshape(B * D, H)

        # (B, H, D)
        y = y_reordered.view(B, D, H).permute(0, 2, 1)
        return y


# ---------------------------------------------------
# FEATHer (FFT-gated, multi-band)
# ---------------------------------------------------
class FEATHer(nn.Module):
    """
    FEATHer (TPAMI submission model)

    - Multi-band decomposition via depthwise Conv1d + pooling
    - DenseTemporalKernel (shared across bands)
    - FFT-based frequency gate (FFTFrequencyGate)
    - SparsePeriodKernel forecasting head

    num_bands:
        2 -> [POINT, LOW]
        3 -> [POINT, MID, LOW]
        4 -> [POINT, HIGH, MID, LOW]
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        d_model: int,
        d_state: int = 8,
        kernel_size: int = 7,
        use_norm: bool = True,
        period: int = 24,
        num_bands: int = 3,
    ):
        super().__init__()

        assert num_bands in [2, 3, 4], "num_bands must be one of {2, 3, 4}"
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.d_model = d_model
        self.d_state = d_state
        self.kernel_size = kernel_size
        self.use_norm = use_norm
        self.period = period
        self.num_bands = num_bands

        # -----------------------
        # Input projection
        # -----------------------
        self.in_proj = nn.Linear(d_model, d_model)

        # -----------------------
        # Multi-band 1D Conv decomposition
        # -----------------------
        # POINT: kernel 1, no dilation
        self.conv_point = nn.Conv1d(
            d_model, d_model, kernel_size=1, padding=0, groups=d_model
        )

        # HIGH (only when num_bands == 4)
        if num_bands == 4:
            self.conv_high = nn.Conv1d(
                d_model, d_model, kernel_size=3, padding=1, groups=d_model
            )
        else:
            self.conv_high = None

        # MID (when num_bands >= 3)
        if num_bands >= 3:
            self.conv_mid = nn.Conv1d(
                d_model, d_model, kernel_size=5, padding=2, groups=d_model
            )
        else:
            self.conv_mid = None

        # LOW: avg pooling (L -> L/4) then upsample
        self.pool_low = nn.AvgPool1d(kernel_size=4, stride=4)

        # -----------------------
        # Shared temporal kernel
        # -----------------------
        self.dense_kernel = DenseTemporalKernel(
            d_model=d_model,
            d_state=d_state,
            kernel_size=kernel_size
        )

        # -----------------------
        # FFT-based frequency gate
        # -----------------------
        self.freq_gate = FFTFrequencyGate(
            seq_len=seq_len,
            num_bands=num_bands,
            kernel_size=5,
        )

        # -----------------------
        # Sparse period-aware forecasting head
        # -----------------------
        self.sparse_head = SparsePeriodKernel(
            seq_len=seq_len,
            pred_len=pred_len,
            d_model=d_model,
            period=period,
        )

    def forward(self, x: torch.Tensor, return_components: bool = False):
        """
        x: (B, L, D)
        return:
            y: (B, pred_len, D)
            (optional) H: (num_bands, B, L, D) - temporal components after DTK
        """
        B, L, D = x.size()
        assert L == self.seq_len, f"Expected seq_len={self.seq_len}, got {L}"

        # ---------------------------------
        # Instance normalization
        # ---------------------------------
        if self.use_norm:
            means = x.mean(1, keepdim=True).detach()  # (B, 1, D)
            stdev = torch.sqrt(
                x.var(1, keepdim=True, unbiased=False) + 1e-5
            )  # (B, 1, D)
            x_norm = (x - means) / stdev
        else:
            means = None
            stdev = None
            x_norm = x

        # ---------------------------------
        # Input projection
        # ---------------------------------
        x_proj = self.in_proj(x_norm)          # (B, L, D)
        h_t = x_proj.permute(0, 2, 1)          # (B, D, L)

        # ---------------------------------
        # Multi-band decomposition
        # ---------------------------------
        # POINT
        fP = self.conv_point(h_t).permute(0, 2, 1)  # (B, L, D)
        oP = self.dense_kernel(fP)                  # (B, L, D)

        # HIGH (optional)
        oH = None
        if self.num_bands == 4 and self.conv_high is not None:
            fH = self.conv_high(h_t).permute(0, 2, 1)  # (B, L, D)
            oH = self.dense_kernel(fH)                 # (B, L, D)

        # MID (optional)
        oM = None
        if self.num_bands >= 3 and self.conv_mid is not None:
            fM = self.conv_mid(h_t).permute(0, 2, 1)   # (B, L, D)
            oM = self.dense_kernel(fM)                 # (B, L, D)

        # LOW
        fL_ds = self.pool_low(h_t).permute(0, 2, 1)    # (B, L/4, D)
        # upsample back to L
        fL = F.interpolate(
            fL_ds.permute(0, 2, 1),
            size=self.seq_len,
            mode="linear",
            align_corners=False
        ).permute(0, 2, 1)                             # (B, L, D)
        oL = self.dense_kernel(fL)                     # (B, L, D)

        # ---------------------------------
        # Collect bands according to num_bands
        # ---------------------------------
        bands_list = []
        if self.num_bands == 2:
            # [POINT, LOW]
            bands_list = [oP, oL]
        elif self.num_bands == 3:
            # [POINT, MID, LOW]
            bands_list = [oP, oM, oL]
        elif self.num_bands == 4:
            # [POINT, HIGH, MID, LOW]
            bands_list = [oP, oH, oM, oL]
        else:
            raise ValueError("num_bands must be 2, 3, or 4")

        # (B, num_bands, L, D)
        bands = torch.stack(bands_list, dim=1)

        # ---------------------------------
        # FFT-based gate
        # ---------------------------------
        g = self.freq_gate(x_norm)  # (B, num_bands)

        # (B, num_bands, 1, 1)
        g_expanded = g.view(B, self.num_bands, 1, 1)

        # weighted sum across bands -> (B, L, D)
        hidden = (g_expanded * bands).sum(dim=1)

        # ---------------------------------
        # SparsePeriodKernel forecasting head
        # ---------------------------------
        y = self.sparse_head(hidden)  # (B, pred_len, D)

        # ---------------------------------
        # Denormalization
        # ---------------------------------
        if self.use_norm:
            y = y * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            y = y + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)

        if return_components:
            # H: (num_bands, B, L, D) for analysis / visualization
            H = torch.stack(
                [b for b in bands_list], dim=0
            )  # (num_bands, B, L, D)
            return y, H

        return y
