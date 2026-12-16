"""FEATHer v1 (arXiv 2601.11350) as a baseline: FEATHer.py = the v1 model file, copied unchanged from ../FEATHer-v1.

Keys carry the prefix v1_ (the worker's unprefixed period / num_bands / use_norm belong to FEATHer v2).
Defaults = the class defaults of the v1 model.
"""
from baselines.FEATHer_v1.FEATHer import FEATHer


def build(args, n_features, seq_len, pred_len):
    return FEATHer(seq_len=seq_len, pred_len=pred_len, d_model=n_features,
                   d_state=int(getattr(args, "v1_d_state", 8)),
                   kernel_size=int(getattr(args, "v1_kernel_size", 7)),
                   use_norm=bool(getattr(args, "v1_use_norm", True)),
                   period=int(getattr(args, "v1_period", 24)),
                   num_bands=int(getattr(args, "v1_num_bands", 3)))
