# -*- coding: utf-8 -*-
"""DiPE-Linear C port vs the official PyTorch model, same weights (the port's own random init) and same input.

    gcc -O2 -DHOST_TEST -I<folder holding config.h> models/dipe/main.c models/dipe/dipe.c -o dipe_host && ./dipe_host > out.txt
    python deployment/qemu/test/test_dipe.py etth1|weather out.txt
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from baselines._import_helper import isolated_import  # noqa: E402

CONFIG = {"etth1": dict(D=7, experts=1, revin=True), "weather": dict(D=21, experts=4, revin=False)}
L = H = 96


class Rand:                                         # rand_float() of dipe.c
    def __init__(self):
        self.s = 24680

    def __call__(self):
        self.s = (self.s * 1103515245 + 12345) & 0xFFFFFFFF
        return np.float32((np.float32(self.s & 0x7FFF) / np.float32(32768.0) - np.float32(0.5)) * np.float32(0.1))


def main():
    c = CONFIG[sys.argv[1]]
    D, E = c["D"], c["experts"]
    DiPE = isolated_import(os.path.join(ROOT, "baselines", "DiPE_Linear", "DiPE_Linear-main"), "timeprophet.models.DiPE").DiPE
    m = DiPE(input_len=L, output_len=H, input_features=D, output_features=D, num_experts=E, use_revin=c["revin"]).eval()
    r, F = Rand(), m.expert.freq_len
    with torch.no_grad():                           # the order of dipe_init()
        for e in range(E):
            m.freq_w.weight[0, e, 0] = torch.tensor([1 + r() for _ in range(L // 2 + 1)])
            m.time_w.weight[0, e, 0] = torch.tensor([1 + r() for _ in range(L)])
            w_re, w_im, b_re, b_im = ([r() for _ in range(F)] for _ in range(4))
            m.expert.weight[0, e, 0] = torch.complex(torch.tensor(w_re), torch.tensor(w_im))
            m.expert.bias[0, e, 0] = torch.complex(torch.tensor(b_re), torch.tensor(b_im))
        if E > 1:
            for e in range(E):
                m.route[0, e, :, 0] = torch.tensor([r() * np.float32(20.0) for _ in range(D)])
            m.temperature = 1.0
        x = torch.tensor([[(t + d) * 0.01 for d in range(D)] for t in range(L)], dtype=torch.float32)[None]
        ref = m(x)[0].numpy()
    out = np.loadtxt(sys.argv[2]).reshape(H, D)
    err = np.abs(out - ref).max()
    print(f"{sys.argv[1]}: params {sum(p.numel() for p in m.parameters())}, max |C - PyTorch| = {err:.2e}, "
          f"output range {ref.min():.3f} .. {ref.max():.3f}")
    sys.exit(0 if err < 1e-3 else 1)


if __name__ == "__main__":
    main()
