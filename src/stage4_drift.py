"""Stage 4 - monitoring simulation: population change (data drift) and label-definition change (concept drift).

Scenario A (data drift): the model is built at the "home" hospitals (Cleveland + Hungary). Eight weekly
batches of 60 patients arrive; the share coming from new partner hospitals (VA Long Beach, Switzerland)
rises from 0% to 100%. We track PSI and KS per feature, prediction drift and - once labels arrive - AUC.

Scenario B (concept drift): the feature distribution stays the same (home hospital patients), but the
clinical definition of the outcome changes ("disease" = num >= 2 instead of num >= 1). Feature drift
tests cannot see this; only performance monitoring does.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.data import CAT_COLS, FEATURES, FIG_DIR, NUM_COLS, RES_DIR, SEED, SEEDS, TARGET, ensure_dirs, load_clean
from src.drift import KS_ALPHA, PSI_ALERT, ks_pvalue, psi_categorical, psi_numeric
from src.train_model import THRESHOLD, build_model

N_WEEKS, BATCH = 8, 100
N_NULL = 200


def monitor(ref: pd.DataFrame, batch: pd.DataFrame, model, ref_scores: np.ndarray, y=None,
            psi_thr: float = PSI_ALERT) -> dict:
    row = {}
    for c in NUM_COLS:
        row[f"psi_{c}"] = psi_numeric(ref[c], batch[c])
        row[f"ks_p_{c}"] = ks_pvalue(ref[c], batch[c])
    for c in CAT_COLS:
        row[f"psi_{c}"] = psi_categorical(ref[c], batch[c])
    s = model.predict_proba(batch[FEATURES])[:, 1]
    row["psi_score"] = psi_numeric(ref_scores, s)
    row["positive_rate"] = float((s >= THRESHOLD).mean())
    row["max_feature_psi"] = max(v for k, v in row.items() if k.startswith("psi_") and k != "psi_score")
    n_tests = len(NUM_COLS)
    row["ks_alerts"] = int(sum(row[f"ks_p_{c}"] < KS_ALPHA / n_tests for c in NUM_COLS))  # Bonferroni
    row["alert_naive_psi_0.2"] = bool(row["max_feature_psi"] > PSI_ALERT)
    row["alert"] = bool(row["max_feature_psi"] > psi_thr or row["ks_alerts"] > 0)
    if y is not None and len(np.unique(y)) > 1:
        row["auc"] = float(roc_auc_score(y, s))
        row["accuracy"] = float(((s >= THRESHOLD) == y).mean())
    return row


def main():
    ensure_dirs()
    df = load_clean()
    home = df[df.dataset.isin(["Cleveland", "Hungary"])]
    new = df[df.dataset.isin(["VA Long Beach", "Switzerland"])]
    ref, home_stream = train_test_split(home, test_size=0.4, random_state=SEED, stratify=home[TARGET])
    model = build_model().fit(ref[FEATURES], ref[TARGET])
    ref_scores = model.predict_proba(ref[FEATURES])[:, 1]

    # PSI=0.2 is a large-sample rule of thumb. With 100 patients per batch and 11 features, the max PSI
    # under NO drift is already high, so we calibrate the threshold on simulated no-drift batches.
    rng0 = np.random.default_rng(SEED)
    null_max = [monitor(ref, home_stream.sample(BATCH, random_state=rng0.integers(1e9)), model, ref_scores)
                ["max_feature_psi"] for _ in range(N_NULL)]
    psi_thr = float(np.quantile(null_max, 0.99))
    print(f"no-drift max-PSI: median {np.median(null_max):.3f}, 99th pct {psi_thr:.3f}; "
          f"naive 0.2 rule false-alarm rate {np.mean(np.array(null_max) > PSI_ALERT):.2f}")

    runs = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for w in range(N_WEEKS):
            share = w / (N_WEEKS - 1)
            n_new = int(round(share * BATCH))
            b = pd.concat([home_stream.sample(BATCH - n_new, random_state=rng.integers(1e9)),
                           new.sample(n_new, random_state=rng.integers(1e9))])
            runs.append({"scenario": "A_population_change", "seed": seed, "week": w, "share_new_hospital": share,
                         **monitor(ref, b, model, ref_scores, b[TARGET].values, psi_thr)})
            # Scenario B: same patients' distribution, new outcome definition phased in at week 4
            bb = home_stream.sample(BATCH, random_state=rng.integers(1e9))
            yb = (bb["num"] >= 2).astype(int).values if w >= 4 else bb[TARGET].values
            runs.append({"scenario": "B_label_definition_change", "seed": seed, "week": w, "share_new_hospital": 0.0,
                         **monitor(ref, bb, model, ref_scores, yb, psi_thr)})
    res = pd.DataFrame(runs)
    res.to_csv(RES_DIR / "stage4_drift_runs.csv", index=False)
    cols = ["max_feature_psi", "psi_chol", "psi_score", "ks_alerts", "alert_naive_psi_0.2", "alert", "positive_rate", "auc", "accuracy"]
    summ = res.groupby(["scenario", "week"])[cols].agg(["mean", "std"]).round(3)
    summ.to_csv(RES_DIR / "stage4_drift_summary.csv")
    print(summ.xs("mean", axis=1, level=1).to_string())

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    A = res[res.scenario == "A_population_change"].groupby("week")
    B = res[res.scenario == "B_label_definition_change"].groupby("week")
    for c in ["age", "chol", "thalch", "oldpeak"]:
        ax[0].errorbar(A[f"psi_{c}"].mean().index, A[f"psi_{c}"].mean(), A[f"psi_{c}"].std(), marker="o", label=c)
    ax[0].errorbar(A.psi_cp.mean().index, A.psi_cp.mean(), A.psi_cp.std(), marker="s", label="cp (categorical)")
    ax[0].axhline(PSI_ALERT, c="grey", ls=":", label="naive PSI=0.2")
    ax[0].axhline(psi_thr, c="r", ls="--", label=f"calibrated max-PSI={psi_thr:.2f}")
    ax[0].set(xlabel="week (share from new hospitals rises 0 -> 100%)", ylabel="PSI",
              title="A: population change - feature PSI")
    ax[0].legend(fontsize=7)
    ax[1].errorbar(A.auc.mean().index, A.auc.mean(), A.auc.std(), marker="o", label="A: AUC")
    ax[1].errorbar(A.positive_rate.mean().index, A.positive_rate.mean(), A.positive_rate.std(), marker="s",
                   label="A: predicted positive rate")
    ax[1].set(xlabel="week", title="A: performance and prediction drift (5 seeds)")
    ax[1].legend(fontsize=7)
    ax[2].errorbar(B.max_feature_psi.mean().index, B.max_feature_psi.mean(), B.max_feature_psi.std(), marker="o",
                   label="B: max feature PSI")
    ax[2].errorbar(B.accuracy.mean().index, B.accuracy.mean(), B.accuracy.std(), marker="s", label="B: accuracy")
    ax[2].errorbar(B.auc.mean().index, B.auc.mean(), B.auc.std(), marker="^", label="B: AUC")
    ax[2].axhline(psi_thr, c="r", ls="--")
    ax[2].axvline(3.5, c="grey", ls=":")
    ax[2].set(xlabel="week (new outcome definition from week 4)", title="B: concept drift is invisible to PSI")
    ax[2].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "stage4_drift.png", dpi=120)
    plt.close()

    first_alert = A.alert.mean()
    out = {
        "reference_size": int(len(ref)), "batch_size": BATCH,
        "null_max_psi_median": float(np.median(null_max)), "calibrated_psi_threshold": psi_thr,
        "naive_rule_false_alarm_rate": float(np.mean(np.array(null_max) > PSI_ALERT)),
        "first_week_alert_rate_ge_0.5": int(first_alert[first_alert >= 0.5].index.min()),
        "naive_alert_rate_by_week_A": A["alert_naive_psi_0.2"].mean().round(2).to_dict(),
        "alert_rate_by_week_A": first_alert.round(2).to_dict(),
        "alert_rate_by_week_B": B.alert.mean().round(2).to_dict(),
        "auc_week0_A": {"mean": float(A.auc.mean()[0]), "std": float(A.auc.std()[0])},
        "auc_week7_A": {"mean": float(A.auc.mean()[N_WEEKS - 1]), "std": float(A.auc.std()[N_WEEKS - 1])},
        "accuracy_B_before": float(res[(res.scenario.str.startswith("B")) & (res.week < 4)].accuracy.mean()),
        "accuracy_B_after": float(res[(res.scenario.str.startswith("B")) & (res.week >= 4)].accuracy.mean()),
        "psi_chol_week7_A": float(A.psi_chol.mean()[N_WEEKS - 1]),
    }
    (RES_DIR / "stage4.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
