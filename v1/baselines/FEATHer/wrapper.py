"""Build FEATHer (TPAMI submission model) from an args namespace."""
from baselines.FEATHer.FEATHer import FEATHer


def build(args, n_features, seq_len, pred_len):
    return FEATHer(seq_len=seq_len, pred_len=pred_len, d_model=n_features, d_state=args.d_state,
                   kernel_size=args.kernel_size, use_norm=args.use_norm, period=args.period,
                   num_bands=args.num_bands)
