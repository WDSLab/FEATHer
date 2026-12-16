# -*- coding: utf-8 -*-
"""FEATHer C port vs baselines/FEATHer/FEATHer.py, same weights (the port's own random init) and same input.

    gcc -O2 -DHOST_TEST -I<folder holding config.h> models/feather/main.c models/feather/feather.c -o host && ./host > out.txt
    python deployment/qemu/test/test_feather.py out.txt D d_state period kernel bands
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from baselines.FEATHer.FEATHer import FEATHer  # noqa: E402

L = H = 96


class Rand:                                         # rand_float() of feather.c
    def __init__(self):
        self.s = 13579

    def __call__(self, *shape):
        out = np.empty(int(np.prod(shape)), dtype=np.float32)
        for i in range(out.size):
            self.s = (self.s * 1103515245 + 12345) & 0xFFFFFFFF
            out[i] = (np.float32(self.s & 0x7FFF) / np.float32(32768.0) - np.float32(0.5)) * np.float32(0.6)
        return torch.from_numpy(out.reshape(shape))


def main():
    D, S, P, K, B = (int(v) for v in sys.argv[2:7])
    m = FEATHer(seq_len=L, pred_len=H, d_model=D, d_state=S, kernel_size=K, period=P, num_bands=B).eval()
    r = Rand()
    with torch.no_grad():                           # the order of feather_init()
        m.in_proj.weight.copy_(r(D, D)); m.in_proj.bias.copy_(r(D))
        m.conv_point.weight.copy_(r(D).view(D, 1, 1)); m.conv_point.bias.copy_(r(D))
        if B == 4:
            m.conv_high.weight.copy_(r(D, 3).view(D, 1, 3)); m.conv_high.bias.copy_(r(D))
        if B >= 3:
            m.conv_mid.weight.copy_(r(D, 5).view(D, 1, 5)); m.conv_mid.bias.copy_(r(D))
        m.dense_kernel.in_proj.weight.copy_(r(S, D))
        m.dense_kernel.out_proj.weight.copy_(r(D, S))
        m.dense_kernel.kernel.copy_(r(S, K))
        m.freq_gate.conv.weight.copy_(r(B, 5).view(B, 1, 5)); m.freq_gate.conv.bias.copy_(r(B))
        k = 2 * (P // 2) + 1
        m.sparse_head.agg_conv.weight.copy_(r(D, k).view(D, 1, k))
        m.sparse_head.backbone.weight.copy_(r(H // P, L // P))
        x = torch.tensor([[(t + d) * 0.01 + ((t * 7 + d * 3) % 11) * 0.05 for d in range(D)] for t in range(L)],
                         dtype=torch.float32)[None]
        ref = m(x)[0].numpy()
    out = np.loadtxt(sys.argv[1]).reshape(H, D)
    err = np.abs(out - ref).max()
    print(f"D={D} S={S} P={P} K={K} B={B}: params {sum(p.numel() for p in m.parameters())}, "
          f"max |C - PyTorch| = {err:.2e}, output range {ref.min():.3f} .. {ref.max():.3f}")
    sys.exit(0 if err < 1e-3 else 1)


if __name__ == "__main__":
    main()
