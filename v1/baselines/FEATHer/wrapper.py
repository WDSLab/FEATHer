"""Build FEATHer (TPAMI submission model), or one of its ablation variants, from an args namespace."""
from baselines.FEATHer.ablation import FEATHerAblation
from baselines.FEATHer.FEATHer import FEATHer


def build(args, n_features, seq_len, pred_len):
    kw = dict(seq_len=seq_len, pred_len=pred_len, d_model=n_features, d_state=args.d_state,
              kernel_size=args.kernel_size, use_norm=args.use_norm, period=args.period)
    variant = {k: getattr(args, k) for k in ("bands", "dtk", "gate", "head") if hasattr(args, k)}
    if variant:
        variant.setdefault("bands", {4: "PHML", 3: "PML", 2: "PL"}[args.num_bands])
        return FEATHerAblation(**kw, **variant)
    return FEATHer(num_bands=args.num_bands, **kw)
