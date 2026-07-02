#!/usr/bin/env python3
"""Domain-adversarial autoencoder for unsupervised rare-event detection.

Tests the Discussion hypothesis: since unsupervised anomaly scores are dominated
by operating-domain (city) structure (domain AUC ~0.996), a representation that
is INVARIANT to city might let rare events surface.

Model: encoder + decoder (reconstruction) + a city classifier attached to the
latent through a Gradient Reversal Layer (GRL). Training on NORMAL clips only
minimizes reconstruction while adversarially removing city information from the
latent. Anomaly score = reconstruction error.

We compare, scene-disjoint (GroupKFold), the plain autoencoder vs the
domain-adversarial autoencoder, and report a latent city-probe AUC for each to
confirm the adversary actually reduced domain information.

Run OUTSIDE the sandbox: OMP_NUM_THREADS=1 .venv_torch/bin/python code/run_domain_adversarial.py
Writes results/domain_adversarial_summary.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed/nuscenes_features_v3.csv"
OUT = ROOT / "results/domain_adversarial_summary.json"

BASE = ["velocity", "acceleration", "jerk", "yaw", "num_objects", "num_vehicles",
        "num_pedestrians", "min_distance_to_object", "time_of_day", "is_night",
        "has_rain", "has_jaywalker", "has_difficult_lighting", "has_construction",
        "high_pedestrian_activity"]
RICH = ["n_ann", "obj_range_min", "obj_range_mean", "obj_range_std",
        "obj_frac_within_10m", "obj_frac_within_20m", "obj_area_mean",
        "obj_area_std", "obj_lidarpts_mean", "obj_frac_moving", "obj_bearing_std"]
FEATURES = BASE + RICH
EPOCHS = 40


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lamb):
        ctx.lamb = lamb
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lamb * g, None


class DANNAE(nn.Module):
    def __init__(self, d, z=8, adversarial=True):
        super().__init__()
        self.adversarial = adversarial
        self.enc = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, z))
        self.dec = nn.Sequential(nn.Linear(z, 32), nn.ReLU(), nn.Linear(32, d))
        self.dom = nn.Sequential(nn.Linear(z, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x, lamb=0.0):
        z = self.enc(x)
        xr = self.dec(z)
        dlogit = self.dom(GRL.apply(z, lamb)).squeeze(1) if self.adversarial else None
        return xr, z, dlogit


def train(Xtr, dtr, adversarial):
    d = Xtr.shape[1]
    m = DANNAE(d, adversarial=adversarial)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    bce = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    dt = torch.tensor(dtr, dtype=torch.float32)
    n = len(Xt)
    for ep in range(EPOCHS):
        lamb = 0.5 * (ep / EPOCHS) if adversarial else 0.0
        perm = torch.randperm(n)
        for i in range(0, n, 512):
            idx = perm[i:i+512]
            opt.zero_grad()
            xr, z, dl = m(Xt[idx], lamb)
            loss = ((xr - Xt[idx]) ** 2).mean()
            if adversarial:
                loss = loss + bce(dl, dt[idx])
            loss.backward()
            opt.step()
    return m


def recon_score(m, Xte):
    m.eval()
    with torch.no_grad():
        xr, _, _ = m(torch.tensor(Xte, dtype=torch.float32))
        return ((xr - torch.tensor(Xte, dtype=torch.float32)) ** 2).mean(1).numpy()


def latent(m, X):
    m.eval()
    with torch.no_grad():
        return m.enc(torch.tensor(X, dtype=torch.float32)).numpy()


def main():
    df = pd.read_csv(DATA).fillna(0.0)
    X = df[FEATURES].values.astype(np.float32)
    y = df["rare_event"].values.astype(int)
    city = df["is_boston"].values.astype(int)
    scenes = df["scene_token"].values
    normal = y == 0
    print(f"clips={len(df)} pos={y.sum()}", flush=True)

    gkf = GroupKFold(n_splits=5)
    out = {}
    for tag, adv in [("plain_ae", False), ("domain_adversarial_ae", True)]:
        oof = np.full(len(df), np.nan)
        probe_auc = []
        for k, (tr, te) in enumerate(gkf.split(X, y, groups=scenes)):
            ntr = tr[normal[tr]]
            sc = StandardScaler().fit(X[ntr])
            m = train(sc.transform(X[ntr]), city[ntr], adversarial=adv)
            oof[te] = recon_score(m, sc.transform(X[te]))
            # city-probe on latent of test clips (lower AUC = more domain-invariant)
            Zte = latent(m, sc.transform(X[te]))
            if len(np.unique(city[te])) == 2:
                lp = LogisticRegression(max_iter=500).fit(Zte, city[te])
                probe_auc.append(roc_auc_score(city[te], lp.predict_proba(Zte)[:, 1]))
            print(f"  [{tag}] fold {k+1}/5 done", flush=True)
        v = ~np.isnan(oof)
        out[tag] = {
            "rare_event_auc_scene_disjoint": float(roc_auc_score(y[v], oof[v])),
            "latent_city_probe_auc": float(np.mean(probe_auc)),
        }
        print(f"[{tag}] rare-event AUC={out[tag]['rare_event_auc_scene_disjoint']:.3f}  "
              f"latent-city-probe AUC={out[tag]['latent_city_probe_auc']:.3f}", flush=True)

    OUT.write_text(json.dumps({"framework": "pytorch " + torch.__version__,
                               "epochs": EPOCHS, "n_splits": 5, "results": out}, indent=2))
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
