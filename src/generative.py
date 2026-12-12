"""Tabular encoder, VAE, WGAN-GP and evaluation metrics for synthetic patients."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline

from src.data import CAT_COLS, CATEGORIES, FEATURES, NUM_COLS, TARGET, make_preprocessor

torch.set_num_threads(2)
GEN_CAT = CAT_COLS + [TARGET]
GEN_CATEGORIES = {**CATEGORIES, TARGET: ["0", "1"]}


# --------------------------------------------------------------------------- encoding
class TabularCodec:
    """numeric -> median-imputed, standardised; categorical (+target) -> one-hot groups."""

    def fit(self, df: pd.DataFrame) -> "TabularCodec":
        self.med = df[NUM_COLS].median()
        num = df[NUM_COLS].fillna(self.med)
        self.mu, self.sd = num.mean(), num.std()
        self.lo, self.hi = num.min(), num.max()
        self.groups = []
        start = len(NUM_COLS)
        for c in GEN_CAT:
            n = len(GEN_CATEGORIES[c])
            self.groups.append((c, start, start + n))
            start += n
        self.dim = start
        return self

    def encode(self, df: pd.DataFrame) -> np.ndarray:
        num = ((df[NUM_COLS].fillna(self.med) - self.mu) / self.sd).values
        cats = []
        for c, _, _ in self.groups:
            vals = df[c].astype(str).values
            cats.append(np.stack([(vals == lvl) for lvl in GEN_CATEGORIES[c]], 1).astype(float))
        return np.hstack([num] + cats).astype(np.float32)

    def decode(self, x: np.ndarray) -> pd.DataFrame:
        out = pd.DataFrame(x[:, : len(NUM_COLS)] * self.sd.values + self.mu.values, columns=NUM_COLS)
        out = out.clip(self.lo.values, self.hi.values, axis=1)
        out[["age", "trestbps", "chol", "thalch"]] = out[["age", "trestbps", "chol", "thalch"]].round()
        out["oldpeak"] = out["oldpeak"].round(1)
        for c, a, b in self.groups:
            out[c] = np.array(GEN_CATEGORIES[c])[x[:, a:b].argmax(1)]
        out[TARGET] = out[TARGET].astype(int)
        return out


def group_activation(h: torch.Tensor, codec: TabularCodec, hard: bool = False, tau: float = 0.2) -> torch.Tensor:
    parts = [h[:, : len(NUM_COLS)]]
    for _, a, b in codec.groups:
        logits = h[:, a:b]
        parts.append(F.gumbel_softmax(logits, tau=tau, hard=hard) if not hard else F.one_hot(
            logits.argmax(1), b - a).float())
    return torch.cat(parts, 1)


def mlp(i, o, h=128):
    return nn.Sequential(nn.Linear(i, h), nn.LeakyReLU(0.2), nn.Linear(h, h), nn.LeakyReLU(0.2), nn.Linear(h, o))


# --------------------------------------------------------------------------- VAE
class TabVAE(nn.Module):
    def __init__(self, dim: int, latent: int = 4):
        super().__init__()
        self.latent = latent
        self.enc = mlp(dim, 2 * latent, 64)
        self.dec = mlp(latent, dim, 64)

    def encode(self, x):
        mu, logvar = self.enc(x).chunk(2, 1)
        return mu, logvar

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return self.dec(z), mu, logvar


def vae_loss(recon, x, mu, logvar, codec: TabularCodec, beta: float):
    n = len(NUM_COLS)
    rec = F.mse_loss(recon[:, :n], x[:, :n], reduction="sum")
    for _, a, b in codec.groups:
        rec = rec + F.cross_entropy(recon[:, a:b], x[:, a:b].argmax(1), reduction="sum")
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return (rec + beta * kl) / len(x), rec.item() / len(x), kl.item() / len(x)


def train_vae(X: np.ndarray, codec: TabularCodec, beta=1.0, latent=4, epochs=300, seed=0, lr=1e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TabVAE(X.shape[1], latent)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.tensor(X)
    hist = []
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        tot = rec_s = kl_s = 0.0
        for i in range(0, len(Xt), 64):
            xb = Xt[perm[i:i + 64]]
            recon, mu, logvar = model(xb)
            loss, r, k = vae_loss(recon, xb, mu, logvar, codec, beta)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
            rec_s += r * len(xb)
            kl_s += k * len(xb)
        hist.append((tot / len(Xt), rec_s / len(Xt), kl_s / len(Xt)))
    model.eval()
    return model, hist


@torch.no_grad()
def sample_vae(model: TabVAE, codec: TabularCodec, n: int, seed=0) -> np.ndarray:
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, model.latent, generator=g)
    return group_activation(model.dec(z), codec, hard=True).numpy()


# --------------------------------------------------------------------------- WGAN-GP
class Generator(nn.Module):
    def __init__(self, noise, dim, codec):
        super().__init__()
        self.net, self.codec, self.noise = mlp(noise, dim), codec, noise

    def forward(self, z, hard=False):
        return group_activation(self.net(z), self.codec, hard=hard)


def gradient_penalty(critic, real, fake):
    eps = torch.rand(len(real), 1)
    mix = (eps * real + (1 - eps) * fake).requires_grad_(True)
    grad = torch.autograd.grad(critic(mix).sum(), mix, create_graph=True)[0]
    return ((grad.norm(2, dim=1) - 1) ** 2).mean()


def train_wgan(X: np.ndarray, codec: TabularCodec, epochs=400, seed=0, noise=32, n_critic=5, gp=10.0,
               track_every=0, track_fn=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    G, D = Generator(noise, X.shape[1], codec), mlp(X.shape[1], 1)
    og = torch.optim.Adam(G.parameters(), 1e-4, betas=(0.5, 0.9))
    od = torch.optim.Adam(D.parameters(), 1e-4, betas=(0.5, 0.9))
    Xt = torch.tensor(X)
    hist, track = [], []
    step = 0
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 64):
            real = Xt[perm[i:i + 64]]
            fake = G(torch.randn(len(real), noise)).detach()
            d_loss = D(fake).mean() - D(real).mean() + gp * gradient_penalty(D, real, fake)
            od.zero_grad()
            d_loss.backward()
            od.step()
            step += 1
            if step % n_critic == 0:
                g_loss = -D(G(torch.randn(64, noise))).mean()
                og.zero_grad()
                g_loss.backward()
                og.step()
        hist.append(float(d_loss.item()))
        if track_every and (ep + 1) % track_every == 0:
            G.eval()
            track.append((ep + 1, track_fn(sample_gan(G, len(X), seed=ep))))
            G.train()
    G.eval()
    return G, hist, track


@torch.no_grad()
def sample_gan(G: Generator, n: int, seed=0) -> np.ndarray:
    g = torch.Generator().manual_seed(seed)
    return G(torch.randn(n, G.noise, generator=g), hard=True).numpy()


# --------------------------------------------------------------------------- baselines
def independent_marginals(train: pd.DataFrame, n: int, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cols = NUM_COLS + GEN_CAT
    return pd.DataFrame({c: rng.choice(train[c].values, n) for c in cols})


# --------------------------------------------------------------------------- metrics
def tstr_auc(syn: pd.DataFrame, test: pd.DataFrame) -> float:
    """Train on synthetic, test on real (logistic regression, same pipeline as the deployed model)."""
    if syn[TARGET].nunique() < 2:
        return 0.5
    clf = make_pipeline(make_preprocessor(), LogisticRegression(max_iter=2000))
    clf.fit(syn[FEATURES], syn[TARGET])
    return float(roc_auc_score(test[TARGET], clf.predict_proba(test[FEATURES])[:, 1]))


def c2st_auc(Xreal: np.ndarray, Xsyn: np.ndarray, seed=0) -> float:
    """Classifier two-sample test: AUC of a random forest telling real from synthetic. 0.5 = indistinguishable."""
    n = min(len(Xreal), len(Xsyn))
    X = np.vstack([Xreal[:n], Xsyn[:n]])
    y = np.r_[np.zeros(n), np.ones(n)]
    p = cross_val_predict(RandomForestClassifier(200, min_samples_leaf=3, random_state=seed), X, y, cv=5,
                          method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def precision_recall_knn(Xreal: np.ndarray, Xsyn: np.ndarray, k: int = 5) -> tuple[float, float]:
    """Kynkaanniemi et al. (2019) improved precision/recall. Low recall = mode collapse."""
    def radii(X):
        d, _ = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
        return d[:, -1]

    rr, rs = radii(Xreal), radii(Xsyn)
    d_sr, i_sr = NearestNeighbors(n_neighbors=1).fit(Xreal).kneighbors(Xsyn)
    precision = float(np.mean(d_sr[:, 0] <= rr[i_sr[:, 0]]))
    d_rs, i_rs = NearestNeighbors(n_neighbors=1).fit(Xsyn).kneighbors(Xreal)
    recall = float(np.mean(d_rs[:, 0] <= rs[i_rs[:, 0]]))
    return precision, recall


def category_coverage(real: pd.DataFrame, syn: pd.DataFrame) -> float:
    """Share of real (cp, sex, exang, y) combinations that the generator ever produces."""
    key = ["cp", "sex", "exang", TARGET]
    r = set(map(tuple, real[key].astype(str).values))
    s = set(map(tuple, syn[key].astype(str).values))
    return len(r & s) / len(r)


def privacy(Xtrain: np.ndarray, Xhold: np.ndarray, Xsyn: np.ndarray) -> dict:
    """Distance to closest record (DCR) + a distance-based membership-inference attack."""
    nn_train = NearestNeighbors(n_neighbors=1).fit(Xtrain)
    dcr_syn = nn_train.kneighbors(Xsyn)[0][:, 0]
    dcr_hold = nn_train.kneighbors(Xhold)[0][:, 0]
    thr = np.quantile(dcr_hold, 0.05)
    nn_syn = NearestNeighbors(n_neighbors=1).fit(Xsyn)
    d_in = nn_syn.kneighbors(Xtrain)[0][:, 0]
    d_out = nn_syn.kneighbors(Xhold)[0][:, 0]
    y = np.r_[np.ones(len(d_in)), np.zeros(len(d_out))]
    mia = roc_auc_score(y, -np.r_[d_in, d_out])
    return {
        "dcr_syn_median": float(np.median(dcr_syn)),
        "dcr_holdout_median": float(np.median(dcr_hold)),
        "share_closer_than_p5_holdout": float(np.mean(dcr_syn < thr)),
        "exact_copies": int(np.sum(dcr_syn < 1e-6)),
        "mia_auc": float(mia),
    }


def diversity_ratio(Xreal: np.ndarray, Xsyn: np.ndarray, n=400, seed=0) -> float:
    rng = np.random.default_rng(seed)
    a = Xreal[rng.choice(len(Xreal), min(n, len(Xreal)), replace=False)]
    b = Xsyn[rng.choice(len(Xsyn), min(n, len(Xsyn)), replace=False)]
    pd_ = lambda M: np.mean(np.linalg.norm(M[:, None] - M[None], axis=-1))  # noqa: E731
    return float(pd_(b) / pd_(a))
