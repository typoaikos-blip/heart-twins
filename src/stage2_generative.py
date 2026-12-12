"""Stage 2 - synthetic patients: VAE (beta sweep) and WGAN-GP, evaluated for quality, utility and privacy.

All generators are trained on the training split only; the test split is the "real" data for
train-on-synthetic-test-on-real (TSTR) and the hold-out reference for privacy checks.
Every stochastic result is reported as mean +- std over 5 seeds.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

from src.data import FIG_DIR, NUM_COLS, RES_DIR, SEEDS, TARGET, ensure_dirs, load_clean, split
from src.generative import (
    TabularCodec,
    c2st_auc,
    category_coverage,
    diversity_ratio,
    group_activation,
    independent_marginals,
    precision_recall_knn,
    privacy,
    sample_gan,
    sample_vae,
    train_vae,
    train_wgan,
    tstr_auc,
)

BETAS = [0.1, 0.5, 1.0, 2.0, 4.0, 8.0]
VAE_EPOCHS = 300
GAN_EPOCHS = 2000


def evaluate(name, seed, syn_df, codec, train, test, Xtr, Xte):
    Xs = codec.encode(syn_df)
    p, r = precision_recall_knn(Xtr, Xs)
    return {"model": name, "seed": seed, "tstr_auc": tstr_auc(syn_df, test), "c2st_auc": c2st_auc(Xtr, Xs, seed),
            "precision": p, "recall": r, "coverage": category_coverage(train, syn_df),
            "diversity_ratio": diversity_ratio(Xtr, Xs, seed=seed), **privacy(Xtr, Xte, Xs)}


def plot_tracking_and_frontier(res: pd.DataFrame, gan_track: list[dict]) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    ep = [t["epoch"] for t in gan_track]
    for k in ["recall", "coverage", "tstr"]:
        ax[0].plot(ep, [t[k] for t in gan_track], marker="o", label=k)
    ax[0].set(xlabel="epoch", title="WGAN-GP during training (seed 0): mode-collapse indicators")
    ax[0].legend()
    for name, d in res.groupby("model", sort=False):
        ax[1].errorbar(d.share_closer_than_p5_holdout.mean(), d.tstr_auc.mean(), d.tstr_auc.std(),
                       d.share_closer_than_p5_holdout.std(), marker="o", capsize=3, label=name)
    ax[1].axvline(0.05, c="grey", ls=":", label="real hold-out patients (5% by construction)")
    ax[1].set(xlabel="privacy risk: share of synthetic rows suspiciously close to a training patient",
              ylabel="utility: TSTR AUC (real test set)", title="Privacy-utility frontier (5 seeds)")
    ax[1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "stage2_privacy_utility.png", dpi=120)
    plt.close()


def main():
    ensure_dirs()
    df = load_clean()
    train, test = split(df)
    codec = TabularCodec().fit(train)
    Xtr, Xte = codec.encode(train), codec.encode(test)
    n = len(train)
    rows, vae_curves = [], {}

    # --- baselines -------------------------------------------------------------------------
    rows.append(evaluate("copy of real train (no privacy)", 0, train.assign(**{TARGET: train[TARGET]}),
                         codec, train, test, Xtr, Xte))
    for s in SEEDS:
        rows.append(evaluate("independent marginals", s, independent_marginals(train, n, s), codec, train, test,
                             Xtr, Xte))

    # --- VAE beta sweep ------------------------------------------------------------------------
    models = {}
    for beta in BETAS:
        for s in SEEDS:
            m, hist = train_vae(Xtr, codec, beta=beta, epochs=VAE_EPOCHS, seed=s)
            syn = codec.decode(sample_vae(m, codec, n, seed=s))
            row = evaluate(f"VAE beta={beta}", s, syn, codec, train, test, Xtr, Xte)
            row.update({"beta": beta, "recon": hist[-1][1], "kl": hist[-1][2]})
            rows.append(row)
            if s == 0:
                vae_curves[beta] = hist
                models[beta] = m
        print("VAE beta", beta, "done")

    # --- WGAN-GP ---------------------------------------------------------------------------
    track_fn = lambda X: {  # noqa: E731
        "recall": precision_recall_knn(Xtr, X)[1],
        "coverage": category_coverage(train, codec.decode(X)),
        "tstr": tstr_auc(codec.decode(X), test),
    }
    gan_track = None
    for s in SEEDS:
        G, hist, track = train_wgan(Xtr, codec, epochs=GAN_EPOCHS, seed=s,
                                    track_every=200 if s == 0 else 0, track_fn=track_fn)
        if s == 0:
            gan_track = track
        rows.append(evaluate("WGAN-GP", s, codec.decode(sample_gan(G, n, seed=s)), codec, train, test, Xtr, Xte))
        print("GAN seed", s, "done")

    res = pd.DataFrame(rows)
    res.to_csv(RES_DIR / "stage2_all_runs.csv", index=False)
    metrics = ["tstr_auc", "c2st_auc", "precision", "recall", "coverage", "diversity_ratio",
               "share_closer_than_p5_holdout", "mia_auc", "dcr_syn_median"]
    summary = res.groupby("model", sort=False)[metrics + ["recon", "kl"]].agg(["mean", "std"]).round(3)
    summary.to_csv(RES_DIR / "stage2_summary.csv")
    print(summary[metrics].to_string())

    # --- figure: beta sweep ---------------------------------------------------------------
    vae = res[res.model.str.startswith("VAE")].groupby("beta")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for col, lab in [("recon", "reconstruction loss"), ("kl", "KL term")]:
        ax[0].errorbar(BETAS, vae[col].mean(), vae[col].std(), marker="o", label=lab)
    ax[0].set(xscale="log", xlabel="beta", title="VAE losses vs beta")
    ax[0].legend()
    for col in ["tstr_auc", "recall", "coverage"]:
        ax[1].errorbar(BETAS, vae[col].mean(), vae[col].std(), marker="o", label=col)
    ax[1].set(xscale="log", xlabel="beta", title="Utility & diversity vs beta (5 seeds)")
    ax[1].legend()
    for col in ["mia_auc", "share_closer_than_p5_holdout"]:
        ax[2].errorbar(BETAS, vae[col].mean(), vae[col].std(), marker="o", label=col)
    ax[2].axhline(0.5, ls=":", c="grey")
    ax[2].set(xscale="log", xlabel="beta", title="Privacy risk vs beta")
    ax[2].legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "stage2_beta_sweep.png", dpi=120)
    plt.close()

    # --- figure: latent space + interpolation (VAE beta=1, seed 0) ---------------------------
    m = models[1.0]
    with torch.no_grad():
        mu, _ = m.encode(torch.tensor(Xtr))
    Z = PCA(2).fit_transform(mu.numpy())
    a_idx = test[(test.sex == "Female") & (test.y == 0)].sort_values("age").index[0]
    b_idx = test[(test.sex == "Male") & (test.y == 1) & (test.cp == "asymptomatic")].sort_values("oldpeak").index[-1]
    with torch.no_grad():
        za = m.encode(torch.tensor(codec.encode(test.loc[[a_idx]])))[0]
        zb = m.encode(torch.tensor(codec.encode(test.loc[[b_idx]])))[0]
        alphas = np.linspace(0, 1, 9)
        zs = torch.cat([(1 - a) * za + a * zb for a in alphas])
        dec = m.dec(zs)
        traj = codec.decode(group_activation(dec, codec, hard=True).numpy())
        p_disease = torch.softmax(dec[:, codec.groups[-1][1]:codec.groups[-1][2]], 1)[:, 1].numpy()
    traj.insert(0, "alpha", alphas)
    traj["p_disease_decoder"] = p_disease.round(3)
    traj.to_csv(RES_DIR / "stage2_interpolation.csv", index=False)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].scatter(Z[:, 0], Z[:, 1], c=train[TARGET], cmap="coolwarm", s=8)
    ax[0].set_title("VAE latent means (PCA of 4-D), colour = disease")
    ax[1].scatter(Z[:, 0], Z[:, 1], c=(train.sex == "Female"), cmap="PiYG", s=8)
    ax[1].set_title("same latent space, colour = female")
    for c in ["age", "thalch", "oldpeak"]:
        ax[2].plot(alphas, (traj[c] - traj[c].min()) / (traj[c].max() - traj[c].min() + 1e-9), marker="o", label=c)
    ax[2].plot(alphas, traj["p_disease_decoder"], "k--", marker="s", label="P(disease) from decoder")
    for a, cp, sex in zip(alphas, traj.cp, traj.sex):
        ax[2].annotate(f"{cp[:4]}\n{sex[0]}", (a, -0.12), fontsize=7, ha="center")
    ax[2].set(xlabel="interpolation alpha (A=young healthy woman -> B=diseased man)", ylim=(-0.25, 1.05),
              title="Latent interpolation (numeric features min-max scaled)")
    ax[2].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "stage2_latent_interpolation.png", dpi=120)
    plt.close()

    plot_tracking_and_frontier(res, [{"epoch": e, **t} for e, t in gan_track])

    out = {
        "trtr_auc": float(res.loc[res.model.str.startswith("copy"), "tstr_auc"].iloc[0]),
        "summary": {m_: {k: {"mean": float(v["mean"]), "std": float(v["std"]) if pd.notna(v["std"]) else 0.0}
                         for k, v in summary.loc[m_].unstack().iterrows()} for m_ in summary.index},
        "gan_track": [{"epoch": e, **t} for e, t in gan_track],
        "interpolation_endpoints": {"A": test.loc[a_idx].astype(str).to_dict(), "B": test.loc[b_idx].astype(str).to_dict()},
    }
    (RES_DIR / "stage2.json").write_text(json.dumps(out, indent=2))
    print(traj[["alpha"] + NUM_COLS + ["cp", "sex", "exang", "y", "p_disease_decoder"]].to_string())


if __name__ == "__main__":
    main()
