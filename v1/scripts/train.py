# -*- coding: utf-8 -*-
"""Added baselines under the TPAMI-submission procedure, so they sit in the same table as its numbers.

TPAMI procedure: the data code of the submitted results (utils/, Traffic first 162 channels, Weather months
0-4 / 8-9 / 11-13),
L = 96, batch 32, Adam, 50 epochs, MSE loss, test after every epoch, best MSE, best MAE and best COR over epochs kept
separately, no validation, no early stopping, no gradient clipping. 3 runs per cell.
Model settings: the official row for the dataset, else the model's ETTh1 row; lr schedule = the official one.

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

MODELS = ["TimeMixer", "MDMLP_EIA", "DiPE_Linear"]
DATA = ["ETTh1", "ETTh2", "AirQuality", "SML", "Weather", "Solar", "Traffic", "Electricity"]
OLD_NAME = {"Solar": "nrel"}
HS = {"SML": [24, 48, 96, 192]}                    # old train.py s_pred_lst
RUNS = [2025, 2026, 2027]
EPOCHS, BATCH, SEQ_LEN = 50, 32, 96
FIELDS = ["model", "data", "H", "seed", "MSE", "MAE", "COR", "best_epoch_mse", "best_epoch_mae", "best_epoch_cor",
          "settings", "params", "host", "time"]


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


def settings(model, data, H):
    rows = B._config(model).get("datasets", {})
    src = data if data in rows or not rows else "ETTh1"
    s = {**B.get_method_defaults(model), **B.get_dataset_overrides(model, src, H)}
    return s.pop("lr", 1e-3), s


def lr_schedule(model, optimizer, lr, steps_per_epoch):
    """(per-batch step, per-epoch step) of the official schedule."""
    if model == "TimeMixer":       # lradj TST: OneCycle, pct_start 0.2, stepped per batch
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
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)   # DiPE base.yaml
    return lambda: None, lambda epoch: sched.step()


def run_one(model_name, data, H, seed, device, root_path):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    old = OLD_NAME.get(data, data)
    df, freq, embed = data_factory.data_select(old, root_path)
    n_features = df.shape[1] - 1
    loader = {flag: data_factory.data_provider(root_path, old, "M", BATCH, SEQ_LEN, SEQ_LEN, H, flag)[1]
              for flag in ("train", "test")}

    lr, overrides = settings(model_name, data, H)
    overrides.pop("loss", None)
    # time features as the old loader makes them (old freq 'm' on Weather / SML = month only; non-timeF embeds = 4 columns)
    args = argparse.Namespace(seq_len=SEQ_LEN, pred_len=H, tm_freq=freq if embed == "timeF" else "h", **overrides)
    model = B.get_model(model_name, args, n_features=n_features, seq_len=SEQ_LEN, pred_len=H).float().to(device)
    needs = getattr(model, "extra_inputs", ())
    forward = lambda x, mark: model(x, **({"x_mark": mark} if "x_mark" in needs else {}))
    epoch_hook = getattr(model, "_epoch_start", None)
    loss_hook = getattr(model, "_train_loss", None)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    batch_step, epoch_step = lr_schedule(model_name, optimizer, lr, len(loader["train"]))
    best = {"MSE": (np.inf, -1), "MAE": (np.inf, -1), "COR": (-np.inf, -1)}
    for epoch in range(EPOCHS):
        if epoch_hook is not None:
            epoch_hook(epoch)
        model.train()
        for x, y, x_mark, _ in loader["train"]:
            x = x.float().to(device)[:, :, :n_features]
            y = y.float().to(device)[:, -H:, :n_features]
            optimizer.zero_grad()
            out = forward(x, x_mark.float().to(device))[:, -H:]
            loss = torch.nn.functional.mse_loss(out, y)
            if loss_hook is not None:
                loss = loss_hook(out, y, loss)
            loss.backward()
            optimizer.step()
            batch_step()
        epoch_step(epoch)

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for x, y, x_mark, _ in loader["test"]:
                x = x.float().to(device)[:, :, :n_features]
                preds.append(forward(x, x_mark.float().to(device))[:, -H:].cpu().numpy())
                trues.append(y[:, -H:, :n_features].numpy())
        p, t = np.concatenate(preds), np.concatenate(trues)
        mse, mae, cor = float(np.mean((t - p) ** 2)), float(np.mean(np.abs(t - p))), corr_mean(p, t)
        for name, v in (("MSE", mse), ("MAE", mae)):
            if v < best[name][0]:
                best[name] = (v, epoch)
        if cor > best["COR"][0]:                                           # COR: higher is better
            best["COR"] = (cor, epoch)
        print(f"  {model_name} {data} H{H} s{seed} ep {epoch + 1}/{EPOCHS} | test MSE {mse:.4f}"
              f" | best {best['MSE'][0]:.4f} / {best['MAE'][0]:.4f} / {best['COR'][0]:.4f}", flush=True)

    return {"model": model_name, "data": data, "H": H, "seed": seed,
            "MSE": round(best["MSE"][0], 6), "MAE": round(best["MAE"][0], 6), "COR": round(best["COR"][0], 6),
            "best_epoch_mse": best["MSE"][1], "best_epoch_mae": best["MAE"][1], "best_epoch_cor": best["COR"][1],
            "settings": ";".join([f"lr={lr}"] + [f"{k}={v}" for k, v in sorted(overrides.items())]),
            "params": sum(q.numel() for q in model.parameters()), "host": socket.gethostname().split(".")[0],
            "time": datetime.now().strftime("%Y%m%d_%H%M%S")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default=",".join(MODELS))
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
            hs = [int(h) for h in a.horizons.split(",")] if a.horizons else HS.get(data, [96, 192, 336, 720])
            for H in hs:
                for seed in (int(s) for s in a.seeds.split(",")):
                    if (m, data, H, seed) in done:
                        continue
                    row = run_one(m, data, H, seed, device, a.root_path)
                    new = not os.path.exists(a.out)
                    with open(a.out, "a", newline="") as f:
                        pd.DataFrame([row], columns=FIELDS).to_csv(f, header=new, index=False)
                        f.flush()
                        os.fsync(f.fileno())
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
