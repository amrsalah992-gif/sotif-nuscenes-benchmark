#!/usr/bin/env python3
"""Proper deep anomaly-detection baselines (PyTorch) on the non-circular task.

Models (trained on NORMAL clips only; positive = rare safety-critical entity):
  * Autoencoder (AE)      - MLP reconstruction error.
  * Variational AE (VAE)  - negative ELBO (recon + KL).
  * Deep SVDD             - AE-pretrained encoder, center c = mean latent of
                            normal, objective min ||phi(x)-c||^2; score = that.
  * RealNVP flow          - normalizing flow density; score = negative log-lik.

Pooled (A) and scene-disjoint (B, GroupKFold by scene) AUC-ROC with bootstrap
95% CIs. Writes results/torch_deep_summary.json.

Run OUTSIDE the sandbox (OpenMP SHM), single-threaded for determinism:
  OMP_NUM_THREADS=1 .venv_torch/bin/python code/run_torch_deep.py
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(1)
DEV = torch.device("cpu")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed/nuscenes_features_v3.csv"
OUT = ROOT / "results/torch_deep_summary.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

BASE = ["velocity", "acceleration", "jerk", "yaw", "num_objects", "num_vehicles",
        "num_pedestrians", "min_distance_to_object", "time_of_day", "is_night",
        "has_rain", "has_jaywalker", "has_difficult_lighting", "has_construction",
        "high_pedestrian_activity"]
RICH = ["n_ann", "obj_range_min", "obj_range_mean", "obj_range_std",
        "obj_frac_within_10m", "obj_frac_within_20m", "obj_area_mean",
        "obj_area_std", "obj_lidarpts_mean", "obj_frac_moving", "obj_bearing_std"]
FEATURES = BASE + RICH
EPOCHS = 40
BATCH = 512
LR = 1e-3


def _loader(X):
    t = torch.tensor(X, dtype=torch.float32)
    return torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(t), batch_size=BATCH, shuffle=True)


# ---------------- Autoencoder ----------------
class AE(nn.Module):
    def __init__(self, d, h=32, z=8):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, z))
        self.dec = nn.Sequential(nn.Linear(z, h), nn.ReLU(), nn.Linear(h, d))

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


def train_ae(Xtr):
    m = AE(Xtr.shape[1]).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    for _ in range(EPOCHS):
        for (xb,) in _loader(Xtr):
            opt.zero_grad()
            xr, _ = m(xb)
            loss = ((xr - xb) ** 2).mean()
            loss.backward()
            opt.step()
    return m


def score_ae(m, Xte):
    m.eval()
    with torch.no_grad():
        xr, _ = m(torch.tensor(Xte, dtype=torch.float32))
        return ((xr - torch.tensor(Xte, dtype=torch.float32)) ** 2).mean(1).numpy()


def score_svdd(m, Xtr, Xte):
    """Deep SVDD score using the pretrained AE encoder + center."""
    m.eval()
    with torch.no_grad():
        c = m.enc(torch.tensor(Xtr, dtype=torch.float32)).mean(0)
        # fine-tune encoder toward the center (one-class objective)
    enc = m.enc
    for p in enc.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(enc.parameters(), lr=LR)
    for _ in range(EPOCHS):
        for (xb,) in _loader(Xtr):
            opt.zero_grad()
            loss = ((enc(xb) - c) ** 2).sum(1).mean()
            loss.backward()
            opt.step()
    enc.eval()
    with torch.no_grad():
        return ((enc(torch.tensor(Xte, dtype=torch.float32)) - c) ** 2).sum(1).numpy()


# ---------------- VAE ----------------
class VAE(nn.Module):
    def __init__(self, d, h=32, z=8):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU())
        self.mu = nn.Linear(h, z)
        self.lv = nn.Linear(h, z)
        self.dec = nn.Sequential(nn.Linear(z, h), nn.ReLU(), nn.Linear(h, d))

    def forward(self, x):
        h = self.enc(x)
        mu, lv = self.mu(h), self.lv(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        return self.dec(z), mu, lv


def train_vae(Xtr):
    m = VAE(Xtr.shape[1]).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    for _ in range(EPOCHS):
        for (xb,) in _loader(Xtr):
            opt.zero_grad()
            xr, mu, lv = m(xb)
            recon = ((xr - xb) ** 2).sum(1)
            kl = -0.5 * (1 + lv - mu.pow(2) - lv.exp()).sum(1)
            (recon + kl).mean().backward()
            opt.step()
    return m


def score_vae(m, Xte):
    m.eval()
    x = torch.tensor(Xte, dtype=torch.float32)
    with torch.no_grad():
        xr, mu, lv = m(x)
        recon = ((xr - x) ** 2).sum(1)
        kl = -0.5 * (1 + lv - mu.pow(2) - lv.exp()).sum(1)
        return (recon + kl).numpy()


# ---------------- RealNVP normalizing flow ----------------
class Coupling(nn.Module):
    def __init__(self, d, mask, h=64):
        super().__init__()
        self.register_buffer("mask", mask)
        self.s = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, d), nn.Tanh())
        self.t = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, d))

    def forward(self, x):
        xm = x * self.mask
        s = self.s(xm) * (1 - self.mask)
        t = self.t(xm) * (1 - self.mask)
        y = xm + (1 - self.mask) * (x * torch.exp(s) + t)
        return y, s.sum(1)


class RealNVP(nn.Module):
    def __init__(self, d, n_layers=8, h=64):
        super().__init__()
        masks = []
        for i in range(n_layers):
            m = torch.zeros(d)
            m[i % 2::2] = 1
            masks.append(m)
        self.layers = nn.ModuleList([Coupling(d, masks[i], h) for i in range(n_layers)])
        self.d = d

    def forward(self, x):
        logdet = torch.zeros(x.shape[0])
        z = x
        for layer in self.layers:
            z, ld = layer(z)
            logdet = logdet + ld
        return z, logdet

    def log_prob(self, x):
        z, logdet = self.forward(x)
        base = -0.5 * (z ** 2).sum(1) - 0.5 * self.d * np.log(2 * np.pi)
        return base + logdet


def train_flow(Xtr):
    m = RealNVP(Xtr.shape[1]).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=LR, weight_decay=1e-5)
    for _ in range(EPOCHS):
        for (xb,) in _loader(Xtr):
            opt.zero_grad()
            loss = -m.log_prob(xb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step()
    return m


def score_flow(m, Xte):
    m.eval()
    with torch.no_grad():
        return (-m.log_prob(torch.tensor(Xte, dtype=torch.float32))).numpy()


def boot_ci(y, s, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    auc = roc_auc_score(y, s)
    idx = np.arange(len(y))
    aucs = []
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[b])) == 2:
            aucs.append(roc_auc_score(y[b], s[b]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return {"auc": float(auc), "ci_low": float(lo), "ci_high": float(hi)}


def score_all(Xtr, Xte):
    ae = train_ae(Xtr)
    out = {"Autoencoder (torch)": score_ae(ae, Xte)}
    out["VAE"] = score_vae(train_vae(Xtr), Xte)
    out["RealNVP flow"] = score_flow(train_flow(Xtr), Xte)
    out["Deep SVDD"] = score_svdd(ae, Xtr, Xte)  # reuses pretrained AE
    return out


def main():
    df = pd.read_csv(DATA).fillna(0.0)
    X = df[FEATURES].values.astype(np.float32)
    y = df["rare_event"].values.astype(int)
    scenes = df["scene_token"].values
    normal = y == 0
    print(f"clips={len(df)} pos={y.sum()} feat={len(FEATURES)}", flush=True)

    sc = StandardScaler().fit(X[normal])
    A = score_all(sc.transform(X[normal]), sc.transform(X))
    pooled = {k: boot_ci(y, v) for k, v in A.items()}
    for k, v in pooled.items():
        print(f"[A] {k:22s} {v['auc']:.3f}", flush=True)

    names = list(A.keys())
    oof = {k: np.full(len(df), np.nan) for k in names}
    gkf = GroupKFold(n_splits=10)
    for i, (tr, te) in enumerate(gkf.split(X, y, groups=scenes)):
        ntr = tr[y[tr] == 0]
        s = StandardScaler().fit(X[ntr])
        out = score_all(s.transform(X[ntr]), s.transform(X[te]))
        for k in names:
            oof[k][te] = out[k]
        print(f"  fold {i+1}/10 done", flush=True)
    disjoint = {}
    for k, s in oof.items():
        v = ~np.isnan(s)
        disjoint[k] = boot_ci(y[v], s[v])
        print(f"[B] {k:22s} {disjoint[k]['auc']:.3f}", flush=True)

    OUT.write_text(json.dumps({
        "task": "rare safety-critical road user/hazard detection (non-circular)",
        "framework": "pytorch " + torch.__version__,
        "epochs": EPOCHS, "n_features": len(FEATURES),
        "protocol_a_pooled": pooled,
        "protocol_b_scene_disjoint": disjoint,
    }, indent=2))
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
