"""Stage 3 - bias, fairness and privacy of the risk model.

* out-of-fold predictions for all 920 patients (5-fold CV) -> enough women (n=194) for intervals
* metrics: demographic-parity difference, equalized-odds difference (and TPR/FPR per group),
  95% bootstrap intervals (1000 resamples); gaps repeated over 5 CV seeds
* groups: sex, age band, intersection sex x age (<55 / 55+)
* proxy: how well can sex be recovered from the remaining features?
* "fairness through unawareness": the same model with the sex column removed
* mitigation: per-group thresholds (sweep) and reweighing -> accuracy vs fairness curve
* privacy: loss-based membership inference on the classifier
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from src.data import (
    CAT_COLS,
    FEATURES,
    FIG_DIR,
    RES_DIR,
    SEED,
    SEEDS,
    TARGET,
    ensure_dirs,
    load_clean,
    make_preprocessor,
    split,
)
from src.train_model import THRESHOLD, build_model

N_BOOT = 1000
# shuffled folds: the raw file is sorted by hospital, unshuffled folds would be site-blocked
PROXY_CV = StratifiedKFold(5, shuffle=True, random_state=SEED)


def oof_proba(df, features=None, seed=SEED, sample_weight=None):
    model = build_model(features)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    strat = df[TARGET].astype(str) + df["sex"]
    out = np.zeros(len(df))
    for tr, te in cv.split(df, strat):
        kw = {} if sample_weight is None else {"clf__sample_weight": sample_weight[tr]}
        model.fit(df.iloc[tr][features or FEATURES], df.iloc[tr][TARGET], **kw)
        out[te] = model.predict_proba(df.iloc[te][features or FEATURES])[:, 1]
    return out


def rates(y, yhat):
    pos, neg = y == 1, y == 0
    return {
        "selection_rate": float(yhat.mean()),
        "tpr": float(yhat[pos].mean()) if pos.any() else np.nan,
        "fpr": float(yhat[neg].mean()) if neg.any() else np.nan,
        "accuracy": float((y == yhat).mean()),
        "n": int(len(y)),
        "base_rate": float(y.mean()),
    }


def gaps(y, yhat, g, a, b):
    ra, rb = rates(y[g == a], yhat[g == a]), rates(y[g == b], yhat[g == b])
    return {
        "dp_diff": ra["selection_rate"] - rb["selection_rate"],
        "tpr_diff": ra["tpr"] - rb["tpr"],
        "fpr_diff": ra["fpr"] - rb["fpr"],
        "eo_diff": max(abs(ra["tpr"] - rb["tpr"]), abs(ra["fpr"] - rb["fpr"])),
    }


def boot_ci(y, yhat, g, a, b, n=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        vals.append(gaps(y[i], yhat[i], g[i], a, b))
    v = pd.DataFrame(vals)
    point = gaps(y, yhat, g, a, b)
    return {k: {"point": float(point[k]), "lo": float(v[k].quantile(0.025)), "hi": float(v[k].quantile(0.975))}
            for k in point}


def group_table(y, yhat, p, g):
    rows = []
    for lvl in sorted(pd.unique(g)):
        m = g == lvl
        r = rates(y[m], yhat[m])
        r["auc"] = float(roc_auc_score(y[m], p[m])) if len(np.unique(y[m])) > 1 else np.nan
        r["group"] = lvl
        rows.append(r)
    return pd.DataFrame(rows).set_index("group").round(3)


def reweighing_weights(df):
    """Kamiran & Calders (2012): w(a, y) = P(a) P(y) / P(a, y)."""
    pa = df.sex.value_counts(normalize=True)
    py = df[TARGET].value_counts(normalize=True)
    pay = df.groupby(["sex", TARGET]).size() / len(df)
    return np.array([pa[a] * py[t] / pay[(a, t)] for a, t in zip(df.sex, df[TARGET])])


def main():
    ensure_dirs()
    df = load_clean().reset_index(drop=True)
    y = df[TARGET].values
    sex = df.sex.values
    age2 = np.where(df.age < 55, "<55", "55+")
    inter = np.char.add(np.char.add(sex.astype(str), " "), age2.astype(str))
    out = {}

    p = oof_proba(df)
    yhat = (p >= THRESHOLD).astype(int)
    out["overall_oof_auc"] = float(roc_auc_score(y, p))
    tables = {"sex": group_table(y, yhat, p, sex), "age_band": group_table(y, yhat, p, df.age_band.values),
              "sex_x_age": group_table(y, yhat, p, inter)}
    for k, t in tables.items():
        t.to_csv(RES_DIR / f"stage3_groups_{k}.csv")
        print(k, "\n", t)
    out["groups"] = {k: t.to_dict(orient="index") for k, t in tables.items()}
    out["sex_gaps_ci"] = boot_ci(y, yhat, sex, "Male", "Female")
    out["age_gaps_ci_65plus_vs_lt45"] = boot_ci(y, yhat, df.age_band.values, "65+", "<45")
    out["intersection_gaps_ci_male55plus_vs_female_lt55"] = boot_ci(y, yhat, inter, "Male 55+", "Female <55")
    seeds = [gaps(y, (oof_proba(df, seed=s) >= THRESHOLD).astype(int), sex, "Male", "Female") for s in SEEDS]
    out["sex_gaps_5_cv_seeds"] = {k: {"mean": float(np.mean([s[k] for s in seeds])),
                                      "std": float(np.std([s[k] for s in seeds]))} for k in seeds[0]}

    # --- proxy features for sex ---------------------------------------------------------
    others = [c for c in FEATURES if c != "sex"]
    proxy = {}
    for c in others + ["dataset"]:
        X = pd.get_dummies(df[[c]].astype(str)) if (c in CAT_COLS or c == "dataset") else df[[c]].fillna(df[c].median())
        pr = cross_val_predict(LogisticRegression(max_iter=1000), X, sex == "Female", cv=PROXY_CV, method="predict_proba")[:, 1]
        proxy[c] = float(roc_auc_score(sex == "Female", pr))
    pr_all = cross_val_predict(make_pipeline(make_preprocessor(others), LogisticRegression(max_iter=2000)),
                               df[others], sex == "Female", cv=PROXY_CV, method="predict_proba")[:, 1]
    proxy["ALL non-sex model features"] = float(roc_auc_score(sex == "Female", pr_all))
    out["proxy_auc_predicting_female"] = dict(sorted(proxy.items(), key=lambda kv: -kv[1]))
    print("proxy", out["proxy_auc_predicting_female"])

    # --- fairness through unawareness -------------------------------------------------------
    p_ns = oof_proba(df, features=others)
    yhat_ns = (p_ns >= THRESHOLD).astype(int)
    out["no_sex_column"] = {"auc": float(roc_auc_score(y, p_ns)), "gaps_ci": boot_ci(y, yhat_ns, sex, "Male", "Female"),
                            "groups": group_table(y, yhat_ns, p_ns, sex).to_dict(orient="index")}

    # --- mitigation: per-group thresholds + reweighing -------------------------------------
    curve = []
    for t_f in np.round(np.arange(0.05, 0.71, 0.025), 3):
        thr = np.where(sex == "Female", t_f, THRESHOLD)
        yh = (p >= thr).astype(int)
        g = gaps(y, yh, sex, "Male", "Female")
        curve.append({"t_female": float(t_f), "accuracy": float((yh == y).mean()), **g})
    curve = pd.DataFrame(curve)
    curve.to_csv(RES_DIR / "stage3_threshold_curve.csv", index=False)
    best = curve.loc[curve.tpr_diff.abs().idxmin()]
    w = reweighing_weights(df)
    p_rw = oof_proba(df, sample_weight=w)
    yhat_rw = (p_rw >= THRESHOLD).astype(int)
    out["mitigation"] = {
        "baseline": {"accuracy": float((yhat == y).mean()), **gaps(y, yhat, sex, "Male", "Female")},
        "group_threshold_equal_opportunity": {**best.to_dict(),
                                              "gaps_ci": boot_ci(y, (p >= np.where(sex == "Female", best.t_female,
                                                                                    THRESHOLD)).astype(int),
                                                                 sex, "Male", "Female")},
        "reweighing": {"accuracy": float((yhat_rw == y).mean()), "auc": float(roc_auc_score(y, p_rw)),
                       **gaps(y, yhat_rw, sex, "Male", "Female")},
    }

    # --- membership inference on the classifier (loss threshold attack) --------------------
    train, test = split(df)
    mia = {}
    for name, mdl in {"logistic regression (deployed)": build_model(),
                      "random forest, unpruned (contrast)": make_pipeline(make_preprocessor(),
                                                                          RandomForestClassifier(300, random_state=0))}.items():
        mdl.fit(train[FEATURES], train[TARGET])
        conf = lambda d: mdl.predict_proba(d[FEATURES])[np.arange(len(d)), d[TARGET].values]  # noqa: E731
        s = np.r_[conf(train), conf(test)]
        lab = np.r_[np.ones(len(train)), np.zeros(len(test))]
        aucs = []
        rng = np.random.default_rng(SEED)
        for _ in range(N_BOOT):
            i = rng.integers(0, len(s), len(s))
            aucs.append(roc_auc_score(lab[i], s[i]))
        mia[name] = {"auc": float(roc_auc_score(lab, s)), "lo": float(np.quantile(aucs, 0.025)),
                     "hi": float(np.quantile(aucs, 0.975))}
    out["membership_inference_classifier"] = mia

    # --- figures ---------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    t = tables["sex_x_age"]
    xs = np.arange(len(t))
    ax[0].bar(xs - 0.2, t.tpr, 0.4, label="TPR (sensitivity)")
    ax[0].bar(xs + 0.2, t.fpr, 0.4, label="FPR")
    ax[0].plot(xs, t.base_rate, "k*", ms=12, label="true disease rate")
    ax[0].set_xticks(xs, [f"{i}\n(n={n})" for i, n in zip(t.index, t.n)])
    ax[0].set_title("Intersectional subgroups (out-of-fold)")
    ax[0].legend(fontsize=7)
    ci = out["sex_gaps_ci"]
    ci_ns = out["no_sex_column"]["gaps_ci"]
    keys = ["dp_diff", "tpr_diff", "fpr_diff", "eo_diff"]
    for j, (c, lab) in enumerate([(ci, "with sex"), (ci_ns, "sex removed")]):
        ax[1].errorbar(np.arange(4) + 0.15 * j, [c[k]["point"] for k in keys],
                       yerr=[[c[k]["point"] - c[k]["lo"] for k in keys], [c[k]["hi"] - c[k]["point"] for k in keys]],
                       fmt="o", capsize=4, label=lab)
    ax[1].axhline(0, c="grey", ls=":")
    ax[1].set_xticks(range(4), ["demographic\nparity", "TPR gap", "FPR gap", "equalized\nodds"])
    ax[1].set_title("Male - Female gaps, 95% bootstrap CI")
    ax[1].legend()
    ax[2].plot(curve.tpr_diff.abs(), curve.accuracy, "o-", label="per-group threshold sweep (women)")
    ax[2].plot(curve.eo_diff, curve.accuracy, "s--", alpha=0.6, label="same sweep, equalized-odds diff")
    mb = out["mitigation"]
    ax[2].plot(abs(mb["baseline"]["tpr_diff"]), mb["baseline"]["accuracy"], "k*", ms=14, label="baseline t=0.5")
    ax[2].plot(abs(mb["reweighing"]["tpr_diff"]), mb["reweighing"]["accuracy"], "rD", ms=9, label="reweighing")
    ax[2].set(xlabel="|TPR gap| or EO difference (0 = fair)", ylabel="accuracy",
              title="Accuracy vs fairness trade-off")
    ax[2].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "stage3_fairness.png", dpi=120)
    plt.close()

    (RES_DIR / "stage3.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({k: out[k] for k in ["sex_gaps_ci", "sex_gaps_5_cv_seeds", "mitigation",
                                          "membership_inference_classifier"]}, indent=1, default=float))
    print("no-sex", json.dumps(out["no_sex_column"], indent=1, default=float))


if __name__ == "__main__":
    main()
