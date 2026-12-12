"""EDA: missingness by hospital, target balance, feature distributions."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import FIG_DIR, NUM_COLS, RES_DIR, ensure_dirs, load_clean, load_raw


def main():
    ensure_dirs()
    raw = load_raw()
    raw_miss = raw.assign(chol=raw.chol.where(raw.chol != 0)).isna().groupby(raw["dataset"]).mean().round(2)
    df = load_clean()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    cols = ["trestbps", "chol", "fbs", "thalch", "oldpeak", "slope", "ca", "thal"]
    im = axes[0].imshow(raw_miss[cols].values, cmap="Reds", vmin=0, vmax=1)
    axes[0].set_xticks(range(len(cols)), cols, rotation=45)
    axes[0].set_yticks(range(len(raw_miss)), raw_miss.index)
    axes[0].set_title("Share missing by hospital")
    plt.colorbar(im, ax=axes[0])
    ct = df.groupby(["dataset", "sex"]).y.mean().unstack()
    ct.plot.bar(ax=axes[1], rot=0)
    axes[1].set_title("Disease rate by hospital and sex")
    axes[1].set_ylabel("P(num > 0)")
    for c in NUM_COLS:
        axes[2].hist((df[c] - df[c].mean()) / df[c].std(), bins=30, alpha=0.4, label=c)
    axes[2].legend()
    axes[2].set_title("Standardised numeric features")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda.png", dpi=120)
    plt.close()

    summary = {
        "n": int(len(df)),
        "disease_rate": round(float(df.y.mean()), 3),
        "by_hospital": df.groupby("dataset").y.agg(["size", "mean"]).round(3).to_dict(),
        "by_sex": df.groupby("sex").y.agg(["size", "mean"]).round(3).to_dict(),
        "by_age_band": df.groupby("age_band").y.agg(["size", "mean"]).round(3).to_dict(),
        "missing_raw_by_hospital": raw_miss[cols].to_dict(),
    }
    (RES_DIR / "eda.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["by_sex"], indent=1), json.dumps(summary["by_age_band"], indent=1))


if __name__ == "__main__":
    main()
