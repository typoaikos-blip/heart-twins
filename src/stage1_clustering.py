"""Stage 1 - patient subgroups: clustering + dimensionality reduction.

* 3 clustering methods: K-Means, Gaussian Mixture, Agglomerative (Ward)
* 3 dimensionality-reduction methods: PCA, t-SNE (3 perplexities), UMAP
* k chosen by 4 criteria: silhouette, Calinski-Harabasz, Davies-Bouldin, GMM BIC
* stability: 20 bootstrap samples, Adjusted Rand Index
* trap: null models (column-permuted data, Gaussian with same covariance)
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

from src.data import FEATURES, FIG_DIR, RES_DIR, SEED, SEEDS, ensure_dirs, load_clean, make_preprocessor

K_RANGE = range(2, 9)
N_BOOT = 20
N_NULL = 20


def fit_labels(method: str, X: np.ndarray, k: int, seed: int) -> np.ndarray:
    if method == "kmeans":
        return KMeans(k, n_init=10, random_state=seed).fit_predict(X)
    if method == "gmm":
        return GaussianMixture(k, covariance_type="diag", n_init=3, random_state=seed).fit(X).predict(X)
    if method == "agglo":
        return AgglomerativeClustering(k, linkage="ward").fit_predict(X)
    raise ValueError(method)


def choose_k(X: np.ndarray) -> tuple[pd.DataFrame, dict]:
    rows = []
    for k in K_RANGE:
        for seed in SEEDS:
            lab = fit_labels("kmeans", X, k, seed)
            gmm = GaussianMixture(k, covariance_type="diag", n_init=3, random_state=seed).fit(X)
            rows.append({
                "k": k, "seed": seed,
                "silhouette": silhouette_score(X, lab),
                "calinski_harabasz": calinski_harabasz_score(X, lab),
                "davies_bouldin": davies_bouldin_score(X, lab),
                "gmm_bic": gmm.bic(X),
                "agglo_silhouette": silhouette_score(X, fit_labels("agglo", X, k, seed)),
            })
    df = pd.DataFrame(rows)
    agg = df.groupby("k").agg(["mean", "std"])
    votes = {
        "silhouette": int(agg[("silhouette", "mean")].idxmax()),
        "calinski_harabasz": int(agg[("calinski_harabasz", "mean")].idxmax()),
        "davies_bouldin": int(agg[("davies_bouldin", "mean")].idxmin()),
        "gmm_bic": int(agg[("gmm_bic", "mean")].idxmin()),
    }
    return agg, votes


def bootstrap_ari(X: np.ndarray, method: str, k: int, ref: np.ndarray, n: int = N_BOOT) -> list[float]:
    rng = np.random.default_rng(SEED)
    out = []
    for b in range(n):
        idx = np.unique(rng.choice(len(X), len(X), replace=True))
        lab = fit_labels(method, X[idx], k, seed=b)
        out.append(adjusted_rand_score(ref[idx], lab))
    return out


def null_experiment(X: np.ndarray, k: int) -> dict:
    """Same pipeline on data that has, by construction, no cluster structure."""
    rng = np.random.default_rng(SEED)
    res = {"permuted": [], "gaussian": []}
    mu, cov = X.mean(0), np.cov(X, rowvar=False)
    for r in range(N_NULL):
        Xp = np.column_stack([rng.permutation(col) for col in X.T])
        Xg = rng.multivariate_normal(mu, cov, size=len(X))
        res["permuted"].append(silhouette_score(Xp, fit_labels("kmeans", Xp, k, r)))
        res["gaussian"].append(silhouette_score(Xg, fit_labels("kmeans", Xg, k, r)))
    # null silhouette curve over k for the plot
    curve = {"k": list(K_RANGE), "permuted": [], "gaussian": []}
    for kk in K_RANGE:
        Xp = np.column_stack([rng.permutation(col) for col in X.T])
        Xg = rng.multivariate_normal(mu, cov, size=len(X))
        curve["permuted"].append(silhouette_score(Xp, fit_labels("kmeans", Xp, kk, 0)))
        curve["gaussian"].append(silhouette_score(Xg, fit_labels("kmeans", Xg, kk, 0)))
    # stability on structureless data: a stable partition is not proof of real clusters
    Xg = rng.multivariate_normal(mu, cov, size=len(X))
    ref = fit_labels("kmeans", Xg, k, SEED)
    res["gaussian_bootstrap_ari"] = bootstrap_ari(Xg, "kmeans", k, ref)
    return res, curve


def profile(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    d = df.assign(cluster=labels)
    g = d.groupby("cluster")
    prof = pd.DataFrame({
        "n": g.size(),
        "disease_rate": g.y.mean(),
        "female_share": g.sex.apply(lambda s: (s == "Female").mean()),
        "age": g.age.mean(),
        "chol": g.chol.mean(),
        "thalch": g.thalch.mean(),
        "oldpeak": g.oldpeak.mean(),
        "asymptomatic_cp": g.cp.apply(lambda s: (s == "asymptomatic").mean()),
        "exang_true": g.exang.apply(lambda s: (s == "TRUE").mean()),
        "slope_missing": g.slope.apply(lambda s: (s == "missing").mean()),
        "chol_missing": g.chol.apply(lambda s: s.isna().mean()),
    })
    hosp = pd.crosstab(d.cluster, d.dataset, normalize="index")
    return pd.concat([prof, hosp.add_prefix("site_")], axis=1).round(3)


def main():
    ensure_dirs()
    df = load_clean()
    X = make_preprocessor().fit_transform(df[FEATURES])
    X = np.asarray(X.todense()) if hasattr(X, "todense") else X

    agg, votes = choose_k(X)
    k = max(set(votes.values()), key=list(votes.values()).count)
    print("votes", votes, "-> k =", k)

    labels = {m: fit_labels(m, X, k, SEED) for m in ["kmeans", "gmm", "agglo"]}
    sil_seeds = [silhouette_score(X, fit_labels("kmeans", X, k, s)) for s in SEEDS]
    agreement = {
        "kmeans_vs_gmm": adjusted_rand_score(labels["kmeans"], labels["gmm"]),
        "kmeans_vs_agglo": adjusted_rand_score(labels["kmeans"], labels["agglo"]),
        "gmm_vs_agglo": adjusted_rand_score(labels["gmm"], labels["agglo"]),
    }
    stability = {m: bootstrap_ari(X, m, k, labels[m]) for m in labels}
    null, null_curve = null_experiment(X, k)
    # Does structure follow the hospital rather than the patient?
    ari_site = {m: adjusted_rand_score(df.dataset, labels[m]) for m in labels}
    ari_target = {m: adjusted_rand_score(df.y, labels[m]) for m in labels}
    ari_sex = {m: adjusted_rand_score(df.sex, labels[m]) for m in labels}

    prof = profile(df, labels["kmeans"])
    prof.to_csv(RES_DIR / "stage1_cluster_profiles.csv")
    print(prof.T)

    # --- dimensionality reduction ---
    pca = PCA(random_state=SEED).fit(X)
    Zp = pca.transform(X)[:, :2]
    tsne = {p: TSNE(2, perplexity=p, random_state=SEED, init="pca").fit_transform(X) for p in [5, 30, 50]}
    Zu = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=SEED).fit_transform(X)

    # --- figures ---
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    m = agg.index.values
    ax[0].errorbar(m, agg[("silhouette", "mean")], agg[("silhouette", "std")], marker="o", label="K-Means (real)")
    ax[0].plot(m, agg[("agglo_silhouette", "mean")], marker="s", label="Agglomerative (real)")
    ax[0].plot(null_curve["k"], null_curve["permuted"], "--", label="K-Means on permuted null")
    ax[0].plot(null_curve["k"], null_curve["gaussian"], ":", label="K-Means on Gaussian null")
    ax[0].set(xlabel="k", ylabel="silhouette", title="Silhouette: real vs null")
    ax[0].legend(fontsize=7)
    ax[1].plot(m, agg[("calinski_harabasz", "mean")], marker="o", color="C2")
    ax[1].set(xlabel="k", title="Calinski-Harabasz (higher better)")
    ax1b = ax[1].twinx()
    ax1b.plot(m, agg[("davies_bouldin", "mean")], marker="s", color="C3")
    ax1b.set_ylabel("Davies-Bouldin (lower better)", color="C3")
    ax[2].plot(m, agg[("gmm_bic", "mean")], marker="o", color="C4")
    ax[2].set(xlabel="k", title="GMM BIC (lower better)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "stage1_choose_k.png", dpi=120)
    plt.close()

    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    embeds = {"PCA": Zp, "UMAP": Zu, "t-SNE perplexity 30": tsne[30]}
    for j, (name, Z) in enumerate(embeds.items()):
        ax[0, j].scatter(Z[:, 0], Z[:, 1], c=labels["kmeans"], cmap="tab10", s=8)
        ax[0, j].set_title(f"{name}: coloured by K-Means cluster")
        for i, site in enumerate(sorted(df.dataset.unique())):
            mask = (df.dataset == site).values
            ax[1, j].scatter(Z[mask, 0], Z[mask, 1], s=8, label=site, color=f"C{i}")
        ax[1, j].set_title(f"{name}: coloured by hospital")
    ax[1, 0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "stage1_embeddings.png", dpi=120)
    plt.close()

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for j, p in enumerate([5, 30, 50]):
        ax[j].scatter(tsne[p][:, 0], tsne[p][:, 1], c=df.y, cmap="coolwarm", s=8)
        ax[j].set_title(f"t-SNE perplexity={p} (colour = disease)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "stage1_tsne_perplexity.png", dpi=120)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([stability[m] for m in labels], tick_labels=list(labels))
    ax.set(ylabel="ARI vs full-data labels", title=f"Bootstrap stability ({N_BOOT} resamples, k={k})")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "stage1_stability.png", dpi=120)
    plt.close()

    ms = lambda v: {"mean": float(np.mean(v)), "std": float(np.std(v))}  # noqa: E731
    out = {
        "k_votes": votes, "k": int(k),
        "criteria_by_k": {str(kk): {c: float(agg.loc[kk, (c, "mean")]) for c in
                                    ["silhouette", "calinski_harabasz", "davies_bouldin", "gmm_bic", "agglo_silhouette"]}
                          for kk in agg.index},
        "silhouette_kmeans_5seeds": ms(sil_seeds),
        "method_agreement_ari": agreement,
        "bootstrap_ari": {m: ms(v) for m, v in stability.items()},
        "null_silhouette": {kk: ms(v) for kk, v in null.items()},
        "ari_with_hospital": ari_site, "ari_with_target": ari_target, "ari_with_sex": ari_sex,
        "pca_explained_variance_2d": float(pca.explained_variance_ratio_[:2].sum()),
        "pca_components_for_80pct": int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.8) + 1),
    }
    (RES_DIR / "stage1.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({kk: v for kk, v in out.items() if kk != "criteria_by_k"}, indent=1))


if __name__ == "__main__":
    main()
