"""Stage 2b - do synthetic patients represent women? (links Stage 2 to Stage 3)

For the main generators we measure the share of women, the disease rate among synthetic women,
and the TSTR AUC evaluated on real women only. 5 seeds each.
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from src.data import FEATURES, RES_DIR, SEEDS, TARGET, load_clean, make_preprocessor, split
from src.generative import TabularCodec, sample_gan, sample_vae, train_vae, train_wgan
from src.stage2_generative import GAN_EPOCHS, VAE_EPOCHS


def stats(name, seed, syn, test):
    clf = make_pipeline(make_preprocessor(), LogisticRegression(max_iter=2000)).fit(syn[FEATURES], syn[TARGET])
    p = clf.predict_proba(test[FEATURES])[:, 1]
    f, m = (test.sex == "Female").values, (test.sex == "Male").values
    yhat = p >= 0.5
    return {"model": name, "seed": seed,
            "female_share": float((syn.sex == "Female").mean()),
            "disease_rate_female": float(syn.loc[syn.sex == "Female", TARGET].mean()) if (syn.sex == "Female").any() else np.nan,
            "disease_rate_male": float(syn.loc[syn.sex == "Male", TARGET].mean()),
            "tstr_auc_women": float(roc_auc_score(test[TARGET][f], p[f])),
            "tstr_auc_men": float(roc_auc_score(test[TARGET][m], p[m])),
            "tstr_tpr_women": float(yhat[f & (test[TARGET] == 1).values].mean()),
            "tstr_tpr_men": float(yhat[m & (test[TARGET] == 1).values].mean())}


def main():
    df = load_clean()
    train, test = split(df)
    codec = TabularCodec().fit(train)
    Xtr = codec.encode(train)
    rows = [stats("real train", 0, train, test)]
    for s in SEEDS:
        for beta in [0.1, 1.0]:
            m, _ = train_vae(Xtr, codec, beta=beta, epochs=VAE_EPOCHS, seed=s)
            rows.append(stats(f"VAE beta={beta}", s, codec.decode(sample_vae(m, codec, len(train), seed=s)), test))
        G, _, _ = train_wgan(Xtr, codec, epochs=GAN_EPOCHS, seed=s)
        rows.append(stats("WGAN-GP", s, codec.decode(sample_gan(G, len(train), seed=s)), test))
        print("seed", s, "done")
    res = pd.DataFrame(rows)
    summ = res.drop(columns="seed").groupby("model", sort=False).agg(["mean", "std"]).round(3)
    summ.to_csv(RES_DIR / "stage2b_minority.csv")
    print(summ.to_string())
    out = {m: {c: {"mean": float(summ.loc[m, (c, "mean")]),
                   "std": float(summ.loc[m, (c, "std")]) if pd.notna(summ.loc[m, (c, "std")]) else 0.0}
               for c in summ.columns.levels[0]} for m in summ.index}
    (RES_DIR / "stage2b.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
