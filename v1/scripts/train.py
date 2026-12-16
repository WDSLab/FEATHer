# -*- coding: utf-8 -*-
"""Training worker of all ten models under one procedure.

Data code of the submitted results (utils/, Traffic first 162 channels), L = 96, batch 32, Adam, 50 epochs, no early
stopping. After every epoch the validation and the test splits are evaluated.
Reported numbers: the test MSE, MAE and COR of the epoch with the lowest validation MSE (that epoch =
val_epoch).
Compared models: the official row for the dataset, else the model's ETTh1 row; the official lr schedule; MSE loss, or
the official loss through the wrapper's _train_loss (DiPE-Linear, MDMLP-EIA).
FEATHer: L1 loss, Adam 5e-3, cosine schedule, AMP, gradient clipping 1.0.
Settings chosen on the validation split (val_MSE = lowest validation MSE over the epochs), one seed:
"FEATHer/grid=<period>_<kernel>_<d_state>_<bands>" over GRID, and "<Model>/lrx=<factor>" = the lr times the factor
for every compared model on every dataset (search_for below). run.py --chosen then runs the
chosen setting of every cell with five seeds.
FEATHER below = the settings of the TPAMI submission (chosen there on the test split; kept for comparison only).
Ablation (Weather only): model "FEATHer/<option>=<value>" = FEATHer with one component changed
(baselines/FEATHer/ablation.py), trained as FEATHer.

    python scripts/train.py --models TimeMixer --gpu 0      (normally called by run.py)
"""
import argparse
import os
import random
import socket
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import baselines as B                              # noqa: E402
from utils import data_factory                     # noqa: E402

FEATHER = {"Weather": {96: (6, 6, 15, 4), 192: (6, 6, 15, 4), 336: (6, 6, 15, 3), 720: (6, 6, 5, 4)},  # period, kernel,
           "ETTh1": {96: (12, 6, 5, 4), 192: (6, 8, 10, 4), 336: (12, 8, 10, 3), 720: (12, 8, 15, 3)},  # d_state, bands
           "ETTh2": {96: (2, 2, 7, 4), 192: (2, 2, 7, 4), 336: (2, 2, 7, 4), 720: (2, 2, 7, 4)},
           "AirQuality": {96: (6, 8, 10, 4), 192: (6, 10, 10, 2), 336: (6, 10, 10, 2), 720: (6, 6, 10, 4)},
           "SML": {24: (12, 8, 10, 4), 48: (12, 10, 10, 2), 96: (12, 10, 10, 3), 192: (12, 8, 15, 3)},
           "Solar": {96: (12, 6, 10, 2), 192: (12, 8, 15, 4), 336: (12, 6, 10, 4), 720: (6, 6, 5, 3)},
           "Traffic": {96: (6, 6, 15, 4), 192: (6, 6, 15, 4), 336: (6, 6, 15, 3), 720: (6, 6, 10, 4)},
           "Electricity": {96: (6, 6, 5, 2), 192: (6, 6, 5, 3), 336: (6, 6, 5, 2), 720: (6, 6, 5, 2)}}
# lr after each epoch in the official scripts (the Weather scripts pass none): type1 = halve, type3 = decay
# (PatchTST Traffic / Electricity: lradj TST in the official scripts, see lr_schedule)
LRADJ = {"DLinear": (0.5, 1), "iTransformer": (0.5, 1), "PatchTST": (0.9, 3), "TQNet": (0.8, 3),
         "SparseTSF": (0.8, 3), "FITS": (0.95, 1)}
# Weather ablation: horizon -> variants.  Table 7 bands, Table 8 dtk, Table 9 gate (H = 96); Table 10 head (H = 720)
ABLATION = {96: ["bands=" + b for b in "P H M L PH PM PL HM HL ML PHM PHL PML HML".split()]
                + ["dtk=none", "dtk=linear", "dtk=shallow", "gate=none", "gate=uniform", "gate=softmax"],
            720: ["head=mlp", "head=conv", "head=linear"]}
GRID = [f"FEATHer/grid={p}_{k}_{d}_{b}" for p in (6, 12, 24, 48) for k in (6, 8, 10) for d in (5, 10, 15) for b in (2, 3, 4)]
COMPARED = ["DLinear", "PatchTST", "iTransformer", "TQNet", "FITS", "SparseTSF", "TimeMixer", "MDMLP_EIA", "DiPE_Linear"]
DATA = ["ETTh1", "ETTh2", "AirQuality", "SML", "Weather", "Solar", "Traffic", "Electricity"]
OLD_NAME = {"Solar": "nrel"}
HS = {"SML": [24, 48, 96, 192]}                    # old train.py s_pred_lst
RUNS = [0, 1, 2, 3, 4]
EPOCHS, BATCH, SEQ_LEN = 50, 32, 96
FIELDS = ["model", "data", "H", "seed", "MSE", "MAE", "COR", "val_epoch", "val_MSE", "settings", "params", "host", "time"]


def corr_mean(pred, true, chunk=256):
    """COR of the TPAMI tables = utils/metrics.py corr_mean of the old code: Pearson r over time of every (window,
    channel) pair (sample std, n - 1), then the mean over all pairs with a finite r.  Here in chunks of windows."""
    total, count = 0.0, 0
    for a in range(0, len(pred), chunk):
        x, y = pred[a:a + chunk].astype(np.float64), true[a:a + chunk].astype(np.float64)
        m = np.isfinite(x) & np.isfinite(y)
        cnt = m.sum(axis=1)
        valid = cnt >= 2
        x_mean = np.divide((x * m).sum(axis=1), cnt, where=valid)[:, None, :]
        y_mean = np.divide((y * m).sum(axis=1), cnt, where=valid)[:, None, :]
        xc = np.where(m, x - x_mean, 0.0)
        yc = np.where(m, y - y_mean, 0.0)
        denom = np.maximum(cnt - 1, 1)
        sx = np.sqrt(np.divide((xc ** 2).sum(axis=1), denom))
        sy = np.sqrt(np.divide((yc ** 2).sum(axis=1), denom))
        cov = np.divide((xc * yc).sum(axis=1), denom)
        ok = valid & (sx * sy > 0)
        r = cov[ok] / (sx * sy)[ok]
        total, count = total + float(np.nansum(r)), count + int(np.isfinite(r).sum())
    return total / count if count else float("nan")


class WithRows(torch.utils.data.Dataset):
    """the old dataset's (x, y, x_mark, y_mark) + the first row of the window in the whole series."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return (*self.ds[i], self.ds.border1 + i)


def models_for(data):
    ablation = [f"FEATHer/{v}" for vs in ABLATION.values() for v in vs] if data == "Weather" else []
    return ["FEATHer"] + COMPARED + ablation + search_for(data)


def search_for(data):
    return GRID + [f"{m}/lrx={f}" for m in COMPARED for f in (0.1, 1, 10)]


def horizons(model, data):
    hs = [h for h, vs in ABLATION.items() if model.partition("/")[2] in vs] or HS.get(data, [96, 192, 336, 720])
    p = int(model.split("grid=")[1].split("_")[0]) if "grid=" in model else 1
    return [h for h in hs if h % p == 0]            # the SPK needs H divisible by the period


def settings(model, data, H):
    base, _, variant = model.partition("/")          # variant = "key=value" options joined by "+"
    opts = dict(o.split("=") for o in variant.split("+")) if variant else {}
    f = float(opts.pop("lrx", 1))
    if base == "FEATHer":
        p, k, d, b = map(int, opts.pop("grid").split("_")) if "grid" in opts else FEATHER[data][H]
        return 5e-3 * f, {"period": p, "kernel_size": k, "d_state": d, "num_bands": b, "use_norm": True, **opts}
    rows = B._config(base).get("datasets", {})
    src = data if data in rows or not rows else "ETTh1"
    s = {**B.get_method_defaults(base), **B.get_dataset_overrides(base, src, H)}
    return s.pop("lr", 1e-3) * f, s


def lr_schedule(model, data, optimizer, lr, steps_per_epoch):
    """(per-batch step, per-epoch step) of the official schedule."""
    if model == "TimeMixer" or (model == "PatchTST" and data in ("Traffic", "Electricity")):   # lradj TST: OneCycle, pct_start 0.2, per batch
        sched = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, steps_per_epoch=steps_per_epoch,
                                                    pct_start=0.2, epochs=EPOCHS)
        return sched.step, lambda epoch: None
    if model == "MDMLP_EIA":       # lradj sigmoid (official utils/tools.py), set after each epoch
        def epoch_step(epoch, k=0.5, s=10, w=10):
            e = epoch + 1
            new = lr / (1 + np.exp(-k * (e - w))) - lr / (1 + np.exp(-k / s * (e - w * s)))
            for g in optimizer.param_groups:
                g["lr"] = new
        return lambda: None, epoch_step
    if model in LRADJ:             # official adjust_learning_rate(epoch + 1) after each epoch
        rate, start = LRADJ[model]

        def epoch_step(epoch):
            e = epoch + 1
            for g in optimizer.param_groups:
                g["lr"] = lr if e < start else lr * rate ** (e - start)
        return lambda: None, epoch_step
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)   # DiPE base.yaml, FEATHer
    return lambda: None, lambda epoch: sched.step()


def run_one(model_name, data, H, seed, device, root_path):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    old = OLD_NAME.get(data, data)
    df, freq, embed = data_factory.data_select(old, root_path)
    n_features = df.shape[1] - 1
    loader = {}
    for flag in ("train", "test"):              # the old loader settings: shuffle and drop_last for train only
        ds = data_factory.data_provider(root_path, old, "M", BATCH, SEQ_LEN, SEQ_LEN, H, flag)[0]
        loader[flag] = torch.utils.data.DataLoader(WithRows(ds), batch_size=BATCH, shuffle=flag == "train",
                                                   drop_last=flag == "train", num_workers=0)
    # own generator: reading the validation split draws nothing from the global RNG, so training stays as before
    ds = data_factory.data_provider(root_path, old, "M", BATCH, SEQ_LEN, SEQ_LEN, H, "val")[0]
    loader["val"] = torch.utils.data.DataLoader(WithRows(ds), batch_size=BATCH, shuffle=False, num_workers=0,
                                                generator=torch.Generator())
    # AirQuality: missing cells are filled by interpolation; validation and test errors use the measured cells only
    observed = (pd.read_csv(os.path.join(root_path, "AirQuality", "observed.csv"))[list(ds.df_raw.columns[1:])]
                .values.astype(bool) if data == "AirQuality" else None)

    lr, overrides = settings(model_name, data, H)
    overrides.pop("loss", None)                # the compared models' official loss is set by their wrappers
    # time features as the old loader makes them (old freq 'm' on Weather / SML = month only; non-timeF embeds = 4 columns)
    args = argparse.Namespace(seq_len=SEQ_LEN, pred_len=H, tm_freq=freq if embed == "timeF" else "h", **overrides)
    model = B.get_model(model_name.split("/")[0], args, n_features=n_features, seq_len=SEQ_LEN, pred_len=H)
    model = model.float().to(device)
    needs = getattr(model, "extra_inputs", ())
    feather = model_name.startswith("FEATHer")

    def forward(x, mark, rows):
        kw = {"x_mark": mark} if "x_mark" in needs else {}
        if "row" in needs:                    # TQNet: first row of each window in the whole series
            kw["row"] = rows
        return model(x, **kw)
    epoch_hook = getattr(model, "_epoch_start", None)
    loss_hook = getattr(model, "_train_loss", None)

    # official optimizers: Adam everywhere except MDMLP-EIA (AdamW, PyTorch default weight decay)
    optimizer = (torch.optim.AdamW if model_name.startswith("MDMLP_EIA") else torch.optim.Adam)(model.parameters(), lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=feather and device.type == "cuda")
    batch_step, epoch_step = lr_schedule(model_name.split("/")[0], data, optimizer, lr, len(loader["train"]))
    val_mse, at_val = np.inf, (np.nan, np.nan, np.nan, -1)

    def predict(split):
        preds, trues, starts = [], [], []
        with torch.no_grad():
            for x, y, x_mark, _, rows in loader[split]:
                x = x.float().to(device)[:, :, :n_features]
                preds.append(forward(x, x_mark.float().to(device), rows)[:, -H:].float().cpu().numpy())
                trues.append(y[:, -H:, :n_features].numpy())
                starts.append(rows.numpy())
        p, t = np.concatenate(preds), np.concatenate(trues)
        if observed is not None:
            t = np.where(observed[np.concatenate(starts)[:, None] + SEQ_LEN + np.arange(H)], t, np.nan)
        return p, t
    for epoch in range(EPOCHS):
        if epoch_hook is not None:
            epoch_hook(epoch)
        model.train()
        for x, y, x_mark, _, rows in loader["train"]:
            x = x.float().to(device)[:, :, :n_features]
            y = y.float().to(device)[:, -H:, :n_features]
            optimizer.zero_grad()
            if feather:                       # TPAMI FEATHer step: AMP, L1 loss, clip 1.0
                with torch.autocast("cuda", enabled=device.type == "cuda"):
                    loss = torch.nn.functional.l1_loss(model(x)[:, -H:], y)
                if torch.isfinite(loss):
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                continue
            out = forward(x, x_mark.float().to(device), rows)[:, -H:]
            loss = torch.nn.functional.mse_loss(out, y)
            if loss_hook is not None:
                loss = loss_hook(out, y, loss)
            loss.backward()
            optimizer.step()
            batch_step()
        epoch_step(epoch)

        model.eval()
        p, t = predict("val")
        v = float(np.nanmean((t - p) ** 2))
        p, t = predict("test")
        mse, mae, cor = float(np.nanmean((t - p) ** 2)), float(np.nanmean(np.abs(t - p))), corr_mean(p, t)
        if v < val_mse:                                                   # the epoch with the best validation MSE
            val_mse, at_val = v, (mse, mae, cor, epoch)
        print(f"  {model_name} {data} H{H} s{seed} ep {epoch + 1}/{EPOCHS} | val MSE {v:.4f} | test MSE {mse:.4f}"
              f" | at best val (ep {at_val[3] + 1}) {at_val[0]:.4f} / {at_val[1]:.4f} / {at_val[2]:.4f}", flush=True)

    return {"model": model_name, "data": data, "H": H, "seed": seed,
            "MSE": round(at_val[0], 6), "MAE": round(at_val[1], 6), "COR": round(at_val[2], 6), "val_epoch": at_val[3],
            "val_MSE": round(val_mse, 6),
            "settings": ";".join([f"lr={lr}"] + [f"{k}={v}" for k, v in sorted(overrides.items())]),
            "params": sum(q.numel() for q in model.parameters()), "host": socket.gethostname().split(".")[0],
            "time": datetime.now().strftime("%Y%m%d_%H%M%S")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default=",".join(["FEATHer"] + COMPARED))
    p.add_argument("--data", default=",".join(DATA))
    p.add_argument("--horizons", default="", help="comma list; default 96,192,336,720 (SML 24,48,96,192)")
    p.add_argument("--seeds", default=",".join(map(str, RUNS)))
    p.add_argument("--gpu", type=int, default=0)
    # data/ next to this folder, else the shared data/ at the top of WDSLab/FEATHer
    data = os.path.join(ROOT, "data")
    p.add_argument("--root_path", default=(data if os.path.isdir(data) else os.path.join(ROOT, "..", "data")) + "/")
    p.add_argument("--out", default=os.path.join(ROOT, "results", "baselines.csv"))
    p.add_argument("--epochs", type=int, default=EPOCHS, help="smoke tests only")
    a = p.parse_args()
    globals()["EPOCHS"] = a.epochs

    device = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(a.gpu)
    done = set()
    if os.path.exists(a.out):
        d = pd.read_csv(a.out)
        done = set(zip(d.model, d.data, d.H, d.seed))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for m in a.models.split(","):
        for data in a.data.split(","):
            if m not in models_for(data) and not (m.startswith("FEATHer/grid=") or "lrx=" in m):   # + lr steps
                continue
            hs = [int(h) for h in a.horizons.split(",")] if a.horizons else horizons(m, data)
            for H in hs:
                for seed in (int(s) for s in a.seeds.split(",")):
                    if (m, data, H, seed) in done:
                        continue
                    row = run_one(m, data, H, seed, device, a.root_path)
                    new = not os.path.exists(a.out)     # files from before val_MSE keep their header
                    cols = FIELDS if new else list(pd.read_csv(a.out, nrows=0).columns)
                    with open(a.out, "a", newline="") as f:
                        pd.DataFrame([row], columns=cols).to_csv(f, header=new, index=False)
                        f.flush()
                        os.fsync(f.fileno())
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
