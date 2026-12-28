# -*- coding: utf-8 -*-
"""SparseTSF and FITS C ports vs the official PyTorch models, same weights (the port's own random init) and same input.

    gcc -O2 -DHOST_TEST -I<folder holding config.h> models/<m>/main.c models/<m>/<m>.c -o host && ./host > out.txt
    python deployment/qemu/test/test_ports.py sparsetsf|fits etth1|weather out.txt
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "paper"))
from complexity import build  # noqa: E402  (the model of Table 5: configs/<Model>.yaml)

L = H = 96
DATA = {"etth1": ("ETTh1", 7), "weather": ("Weather", 21)}
SEED = {"sparsetsf": (54321, 0.6), "fits": (77777, 0.1)}


class Rand:                                         # rand_float() of the port
    def __init__(self, seed, scale):
        self.s, self.scale = seed, np.float32(scale)

    def __call__(self, *shape):
        out = np.empty(int(np.prod(shape)), dtype=np.float32)
        for i in range(out.size):
            self.s = (self.s * 1103515245 + 12345) & 0xFFFFFFFF
            out[i] = (np.float32(self.s & 0x7FFF) / np.float32(32768.0) - np.float32(0.5)) * self.scale
        return torch.from_numpy(out.reshape(shape))


def main():
    name, key, path = sys.argv[1:4]
    data, D = DATA[key]
    m = build({"sparsetsf": "SparseTSF", "fits": "FITS"}[name], data, H)[0]
    r = Rand(*SEED[name])
    with torch.no_grad():
        if name == "sparsetsf":                     # the order of sparsetsf_init()
            m.conv1d.weight.copy_(r(*m.conv1d.weight.shape))
            for lin in (m.mlp[0], m.mlp[2]):
                lin.weight.copy_(r(*lin.weight.shape))
                lin.bias.copy_(r(*lin.bias.shape))
        else:                                       # the order of fits_init(): per layer, (re, im) pairs
            up = m.inner.freq_upsampler
            for lin in (up if isinstance(up, torch.nn.ModuleList) else [up]):
                w = r(*lin.weight.shape, 2)
                lin.weight.copy_(torch.complex(w[..., 0], w[..., 1]))
                b = r(*lin.bias.shape, 2)
                lin.bias.copy_(torch.complex(b[..., 0], b[..., 1]))
        x = torch.tensor([[(t + d) * 0.01 + ((t * 7 + d * 3) % 11) * 0.05 for d in range(D)] for t in range(L)],
                         dtype=torch.float32)[None]
        ref = m(x)[0].numpy()
    out = np.loadtxt(path).reshape(H, D)
    err = np.abs(out - ref).max()
    print(f"{name} {key}: params {sum(p.numel() for p in m.parameters())}, max |C - PyTorch| = {err:.2e}, "
          f"output range {ref.min():.3f} .. {ref.max():.3f}")
    sys.exit(0 if err < 1e-3 else 1)


if __name__ == "__main__":
    main()
