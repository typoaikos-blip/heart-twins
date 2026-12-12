# Digital Patient Twins — ML II Final Project (RK2), Variant 4

**Question:** a hospital cannot share records. Can synthetic patients replace real ones?
**Thesis:** *Synthetic patients are private only if they are useless.*
**Data:** UCI Heart Disease, 920 patients from 4 hospitals (public, anonymised), `data/heart_disease_uci.csv`.

The report is in `reports/report.pdf` (with the Model Card as an appendix). The Model Card is also in `MODEL_CARD.md`.
The AI-use statement is in `AI_USAGE.md`.

## Repository layout

```
data/                     raw CSV (Kaggle "heart-disease-data", UCI combined)
src/data.py               loading, cleaning, preprocessing, splits (single source of truth)
src/stage0_eda.py         EDA
src/stage1_clustering.py  K-Means / GMM / Ward, PCA / t-SNE / UMAP, k by 4 criteria, bootstrap ARI, null model
src/generative.py         tabular codec, VAE, WGAN-GP, metrics (TSTR, C2ST, precision/recall, DCR, MIA)
src/stage2_generative.py  beta sweep, GAN, latent plot, interpolation, privacy-utility frontier
src/stage2b_minority.py   how well synthetic data represents women
src/train_model.py        risk model served by the API, MLflow tracking
src/stage3_fairness.py    fairness metrics + bootstrap CIs, intersectional, proxy, mitigation, MIA
src/drift.py              PSI / KS
src/stage4_drift.py       drift simulation (population change + concept drift)
src/build_report.py       builds reports/report.pdf and MODEL_CARD.md from results/*.json
app/main.py               FastAPI service (/health, /predict)
tests/                    11 pytest tests
notebooks/walkthrough.ipynb  results walkthrough (reads results/, re-runs nothing heavy)
results/  reports/figures/   every number and figure in the report
```

## Run

```bash
pip install -r requirements.txt
make all        # all stages + report; ~30 min on a laptop CPU (Stage 2 is ~25 min)
make test       # trains the model if needed, runs pytest
make api        # http://localhost:8000/docs
```

Single stages: `python -m src.stage1_clustering` etc. Seeds are fixed (`src/data.py`: `SEED=42`, `SEEDS=[0..4]`);
results that depend on randomness are mean ± std over 5 seeds.

### Docker

```bash
docker build -t heart-twins-api:1.0.0 .
docker run -p 8000:8000 heart-twins-api:1.0.0
curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"age":58,"sex":"Male","cp":"asymptomatic","thalch":120,"exang":true,"oldpeak":2.0}'
```

The image retrains the pinned model at build time, so the artefact is reproducible from the data and seed.

### MLflow

`python -m src.train_model` logs to `mlflow.db` (SQLite). View with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.
Set `MODEL_VERSION=1.1.0` to log a new version.

### CI

`.github/workflows/ci.yml`: **lint** (ruff) → **test** (train + pytest) → **build** (docker build + container smoke test
on `/health` and `/predict`). What it does **not** check: model quality thresholds, fairness regressions, the heavy
research stages (too slow for CI), and the Stage-2 generators.

## Monitoring

`src/stage4_drift.py` checks PSI and KS per feature on every batch. The alert threshold for max-PSI is **calibrated**
on simulated no-drift batches (99th percentile), because the usual "PSI > 0.2" rule assumes large samples. Concept
drift (a change in what the label means) is invisible to feature drift tests, so labelled audit batches are part of
monitoring.

## Rollback plan

Every released model = an immutable Docker image tag (`heart-twins-api:<semver>`) + an MLflow run with the same
`model_version`. `/health` always reports the running version.

**Rollback triggers** (any one):
1. labelled audit batch: AUC < 0.80, or sensitivity for women < 0.60;
2. calibrated drift alarm fires two weekly batches in a row;
3. service error rate > 1% or p95 latency > 500 ms for 15 min;
4. a clinical-safety report from a user.

**Procedure:**
1. Redeploy the previous tag: `docker run -d -p 8000:8000 heart-twins-api:<previous>` (or, in a non-container setup,
   point `MODEL_PATH` at the previous `model.joblib` from its MLflow run and restart).
2. Verify: `curl /health` shows the previous `model_version`; run the CI smoke-test request.
3. Stop the faulty version; keep its image and MLflow run for investigation (never delete).
4. Write an incident note (trigger, time, impact, version numbers).
5. Root-cause: data drift → collect labelled data from the new population and retrain; concept drift → re-label
   and retrain; bug → fix, add a regression test, release a new patch version through CI.

## Main results (details and intervals in the report)

| Stage | Result |
|---|---|
| 1 | k = 2 (silhouette, CH); clusters = "exertional high-risk" vs "atypical low-risk". Null-model trap: silhouette 0.151 vs 0.133 on a structureless Gaussian, which is even more bootstrap-stable → a risk *gradient*, not discrete types. UMAP islands = hospitals. |
| 2 | WGAN-GP TSTR AUC 0.917 vs real 0.927, membership attack at chance; VAE beta ≥ 4 collapses; perfectly private generators are useless (TSTR 0.5). Synthetic data under-serves women. |
| 3 | Sensitivity women 0.66 vs men 0.87; removing sex does not fix it (proxy AUC 0.68). Reweighing closes the TPR gap at −2 pp accuracy. |
| 4 | FastAPI + Docker + 11 tests + CI + MLflow; population drift detected by week 2 (AUC 0.90 → 0.71); concept drift invisible to PSI. |
| 5 | Case: Epic Sepsis Model external validation; essay: the project in 2030. |

## Demo

Live demo at the viva: start the API (uvicorn app.main:app --port 8000), open /docs,
call /health and /predict, and show that invalid input returns 422.
The same checks run automatically in CI (job build: container smoke test).
