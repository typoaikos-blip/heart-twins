"""Generates notebooks/walkthrough.ipynb (results walkthrough). Run: python notebooks/make_notebook.py"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Digital Patient Twins — results walkthrough\n\nVariant 4, ML II RK2. Heavy training lives in `src/` "
       "(run `make all`); this notebook reads `results/` and shows every table and figure used in the report. "
       "Set `RERUN = True` to recompute the fast stages (0, 1, 3, 4) from scratch inside the notebook."),
    code("import json, os, sys\nfrom pathlib import Path\nimport pandas as pd\nfrom IPython.display import Image, display\n"
         "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\nos.chdir(ROOT); sys.path.insert(0, str(ROOT))\n"
         "RES, FIG = ROOT / 'results', ROOT / 'reports' / 'figures'\nRERUN = False\n"
         "J = lambda f: json.loads((RES / f).read_text())"),
    code("if RERUN:\n    from src import stage0_eda, stage1_clustering, train_model, stage3_fairness, stage4_drift\n"
         "    for m in [stage0_eda, stage1_clustering, train_model, stage3_fairness, stage4_drift]:\n        m.main()"),
    md("## Data and EDA"),
    code("from src.data import load_clean\ndf = load_clean()\nprint(df.shape)\n"
         "display(df.groupby(['dataset', 'sex']).y.agg(['size', 'mean']).round(3))\ndisplay(Image(FIG / 'eda.png'))"),
    md("## Stage 1 — clustering and dimensionality reduction"),
    code("s1 = J('stage1.json')\nprint('k votes:', s1['k_votes'], '-> k =', s1['k'])\n"
         "print('silhouette real:', s1['silhouette_kmeans_5seeds'], '\\nnull:', s1['null_silhouette'])\n"
         "print('bootstrap ARI:', s1['bootstrap_ari'])\n"
         "display(pd.read_csv(RES / 'stage1_cluster_profiles.csv', index_col=0).T)\n"
         "for f in ['stage1_choose_k.png', 'stage1_embeddings.png', 'stage1_tsne_perplexity.png', 'stage1_stability.png']:\n"
         "    display(Image(FIG / f))"),
    md("## Stage 2 — VAE and WGAN-GP"),
    code("display(pd.read_csv(RES / 'stage2_summary.csv', header=[0, 1], index_col=0))\n"
         "display(pd.read_csv(RES / 'stage2b_minority.csv', header=[0, 1], index_col=0))\n"
         "display(pd.read_csv(RES / 'stage2_interpolation.csv'))\n"
         "for f in ['stage2_beta_sweep.png', 'stage2_latent_interpolation.png', 'stage2_privacy_utility.png']:\n"
         "    display(Image(FIG / f))"),
    md("## Stage 3 — fairness, proxy, mitigation, membership inference"),
    code("s3 = J('stage3.json')\nfor k in ['sex', 'age_band', 'sex_x_age']:\n"
         "    display(pd.read_csv(RES / f'stage3_groups_{k}.csv', index_col=0))\n"
         "print(json.dumps({k: s3[k] for k in ['sex_gaps_ci', 'proxy_auc_predicting_female', 'mitigation', "
         "'membership_inference_classifier']}, indent=1))\ndisplay(Image(FIG / 'stage3_fairness.png'))"),
    md("## Stage 4 — model, API and drift"),
    code("print(json.dumps(json.loads((ROOT / 'models' / 'metadata.json').read_text())['metrics'], indent=1))\n"
         "print(json.dumps(J('stage4.json'), indent=1))\ndisplay(Image(FIG / 'stage4_drift.png'))"),
    code("from fastapi.testclient import TestClient\nfrom app.main import app\nwith TestClient(app) as c:\n"
         "    print(c.get('/health').json())\n"
         "    print(c.post('/predict', json={'age': 58, 'sex': 'Male', 'cp': 'asymptomatic', 'thalch': 120, "
         "'exang': True, 'oldpeak': 2.0}).json())"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, Path(__file__).with_name("walkthrough.ipynb"))
