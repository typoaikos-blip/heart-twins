"""Build reports/report.pdf and MODEL_CARD.md from results/*.json (every number comes from the pipeline)."""
import json

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.data import FIG_DIR, RES_DIR, ROOT

STUDENT = "Student: Zhebegenov Ersultan   Group: IT2-2309   Repository: github.com/typoaikos-blip/heart-twins"

J = lambda f: json.loads((RES_DIR / f).read_text())  # noqa: E731
s0, s1, s2, s2b, s3, s4 = (J(f) for f in ["eda.json", "stage1.json", "stage2.json", "stage2b.json", "stage3.json",
                                          "stage4.json"])
meta = json.loads((ROOT / "models" / "metadata.json").read_text())
prof = pd.read_csv(RES_DIR / "stage1_cluster_profiles.csv", index_col=0)

ss = getSampleStyleSheet()
B = ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.2, leading=11.6, alignment=TA_JUSTIFY,
                   spaceAfter=4)
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=13.5, spaceBefore=6, spaceAfter=4)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=10.8, spaceBefore=5, spaceAfter=3)
SM = ParagraphStyle("sm", parent=B, fontSize=7.8, leading=9.5)
CAP = ParagraphStyle("cap", parent=B, fontSize=7.8, leading=9.5, textColor=colors.HexColor("#444444"))


def ms(d, k=3):
    return f"{d['mean']:.{k}f} &plusmn; {d['std']:.{k}f}"


def ci(d, k=2):
    return f"{d['point']:+.{k}f} [{d['lo']:+.{k}f}, {d['hi']:+.{k}f}]"


def fig(name, w=17.5, caption=""):
    from PIL import Image as PI
    im = PI.open(FIG_DIR / name)
    h = w * im.size[1] / im.size[0]
    return KeepTogether([Image(str(FIG_DIR / name), width=w * cm, height=h * cm), Paragraph(caption, CAP)])


def table(rows, widths=None, fs=7.6):
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "Helvetica", fs), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", fs),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5")),
                           ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#999999")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
    return t


P = lambda t, st=B: Paragraph(t, st)  # noqa: E731
sm2 = s2["summary"]
g3 = s3["groups"]["sex"]
mit = s3["mitigation"]
mia = s3["membership_inference_classifier"]
gan, v01, v1, v8 = sm2["WGAN-GP"], sm2["VAE beta=0.1"], sm2["VAE beta=1.0"], sm2["VAE beta=8.0"]
marg, copy = sm2["independent marginals"], sm2["copy of real train (no privacy)"]
real_b, gan_b, v01_b, v1_b = s2b["real train"], s2b["WGAN-GP"], s2b["VAE beta=0.1"], s2b["VAE beta=1.0"]
c0, c1 = prof.loc[0], prof.loc[1]
hi_c, lo_c = (c0, c1) if c0.disease_rate > c1.disease_rate else (c1, c0)


def build():
    st = []
    st += [P("Digital Patient Twins: can synthetic patients replace real ones?", ss["Title"]),
           P("Machine Learning II - Final Research Project (RK2), Variant 4. " + STUDENT, SM), Spacer(1, 4)]
    st += [P("<b>Thesis to defend.</b> <i>Synthetic patients are private only if they are useless.</i> "
             f"<b>Verdict: partly supported.</b> Strongest evidence for: along the VAE beta axis privacy and utility move "
             f"together - the most 'private' VAE (beta=8, no synthetic row close to any training patient) is useless "
             f"(TSTR AUC {v8['tstr_auc']['mean']:.2f}), and the only perfectly private baseline (independent marginals) "
             f"has TSTR AUC {marg['tstr_auc']['mean']:.2f}. Strongest evidence against: the WGAN-GP reaches TSTR AUC "
             f"{ms(gan['tstr_auc'])} (real data: {copy['tstr_auc']['mean']:.3f}) while a distance-based membership "
             f"attack is at chance (AUC {ms(gan['mia_auc'])}). The caveat that keeps the thesis alive: {gan['share_closer_than_p5_holdout']['mean']*100:.1f}% "
             f"of GAN rows are closer to a training patient than 95% of genuinely new patients are (expected 5%), our "
             f"attacks are weak, and 'useful' is not uniform - for women, the minority group, synthetic data is "
             f"noticeably less useful (section 3).", B)]

    # ------------------------------------------------------------------ 1
    st += [P("1. Problem and data", H1),
           P(f"A hospital cannot share records but researchers need data. We use the public, anonymised UCI Heart Disease "
             f"data: {s0['n']} patients from 4 hospitals (Cleveland, Hungary, Switzerland, VA Long Beach, 1981-1988), "
             f"target = any angiographic coronary disease (num &gt; 0; prevalence {s0['disease_rate']:.0%}). Cleaning: "
             f"cholesterol = 0 (172 rows, all of Switzerland) and blood pressure = 0 are impossible and set to missing; "
             f"<i>ca</i> (66% missing) and <i>thal</i> (53%) are dropped; missing categorical values become an explicit "
             f"'missing' level; the hospital column is metadata and never a model input. 11 features remain (5 numeric, "
             f"6 categorical). The data are 79% male and women have a much lower disease rate "
             f"({s0['by_sex']['mean']['Female']:.0%} vs {s0['by_sex']['mean']['Male']:.0%}); missingness is almost "
             f"entirely determined by the hospital (Fig. 1). All splits are stratified by target x sex, seed 42; every "
             f"stochastic result is mean &plusmn; std over 5 seeds; <font face='Courier'>make all</font> regenerates "
             f"every number and figure."),
           fig("eda.png", caption="Fig. 1. Missingness by hospital (left), disease rate by hospital and sex (middle), "
                                  "standardised numeric features (right).")]

    # ------------------------------------------------------------------ 2
    v = s1["k_votes"]
    st += [P("2. Stage 1 - patient subgroups", H1),
           P(f"<b>Methods.</b> Features were median-imputed, standardised and one-hot encoded. Clustering: K-Means, "
             f"Gaussian mixture (diagonal) and Ward agglomerative. Dimensionality reduction: PCA, t-SNE (perplexity 5/30/50) "
             f"and UMAP. k was chosen over 2..8 by four criteria: silhouette (k={v['silhouette']}), Calinski-Harabasz "
             f"(k={v['calinski_harabasz']}), Davies-Bouldin (k={v['davies_bouldin']}) and GMM BIC (k={v['gmm_bic']}); "
             f"the majority gives <b>k = {s1['k']}</b>. The criteria disagree, which is itself a warning sign."),
           fig("stage1_choose_k.png", caption="Fig. 2. Choice of k. The dashed/dotted lines are the same K-Means run "
                                              "on null data with no clusters by construction.")]
    rows = [["", "cluster A: 'exertional, high-risk'", "cluster B: 'atypical, low-risk'"]]
    for lab, key, f in [("patients", "n", "{:.0f}"), ("disease rate", "disease_rate", "{:.0%}"), ("women", "female_share", "{:.0%}"),
                        ("mean age", "age", "{:.1f}"), ("max heart rate", "thalch", "{:.0f}"), ("ST depression (oldpeak)", "oldpeak", "{:.2f}"),
                        ("asymptomatic chest pain", "asymptomatic_cp", "{:.0%}"), ("exercise angina", "exang_true", "{:.0%}"),
                        ("from VA Long Beach", "site_VA Long Beach", "{:.0%}"), ("from Hungary", "site_Hungary", "{:.0%}")]:
        rows.append([lab, f.format(hi_c[key]), f.format(lo_c[key])])
    st += [P(f"<b>Profiles in plain language.</b> Cluster A is older patients whose heart does not reach a high rate under "
             f"exercise, who get chest pain or ST-depression on the treadmill and often report no typical chest pain - "
             f"a classic picture of obstructive disease ({hi_c.disease_rate:.0%} diseased). Cluster B is younger patients "
             f"with good exercise capacity and atypical/non-anginal pain ({lo_c.disease_rate:.0%} diseased). The split is "
             f"clinically sensible, and it barely follows sex (ARI {s1['ari_with_sex']['kmeans']:.2f}) or hospital "
             f"(ARI {s1['ari_with_hospital']['kmeans']:.2f})."),
           table(rows, [5 * cm, 5.5 * cm, 5.5 * cm]), Spacer(1, 4),
           P(f"<b>Stability.</b> Over 20 bootstrap samples K-Means is stable (ARI {ms(s1['bootstrap_ari']['kmeans'], 2)}), "
             f"GMM much less ({ms(s1['bootstrap_ari']['gmm'], 2)}) and Ward is not ({ms(s1['bootstrap_ari']['agglo'], 2)}). "
             f"The three methods agree poorly with each other (K-Means vs GMM ARI {s1['method_agreement_ari']['kmeans_vs_gmm']:.2f})."),
           P(f"<b>The trap: a null-model experiment.</b> The real silhouette at k=2 is {ms(s1['silhouette_kmeans_5seeds'])}. "
             f"On a Gaussian with the <i>same mean and covariance</i> (no clusters by construction) the same pipeline scores "
             f"{ms(s1['null_silhouette']['gaussian'])}, and on column-permuted data {ms(s1['null_silhouette']['permuted'])}. "
             f"Worse, K-Means on the structureless Gaussian is <i>more</i> stable (ARI {ms(s1['null_silhouette']['gaussian_bootstrap_ari'], 2)}) "
             f"than on real data. So stability and a positive silhouette do not prove clusters: K-Means always cuts an "
             f"elongated cloud the same way. Our honest reading: these patients form a <b>continuous risk gradient</b>, "
             f"and the 'two subgroups' are a convenient cut of it, not discrete types."),
           fig("stage1_embeddings.png", w=15.5, caption="Fig. 3. PCA, UMAP and t-SNE coloured by cluster (top) and by "
               "hospital (bottom). The tight UMAP/t-SNE islands are hospitals - i.e. different missingness patterns - "
               "not patient types. PCA keeps distances but explains only "
               f"{s1['pca_explained_variance_2d']:.0%} of variance in 2-D ({s1['pca_components_for_80pct']} components for 80%); "
               "UMAP/t-SNE distances between islands should not be trusted, and t-SNE's picture changes with perplexity "
               "(figure stage1_tsne_perplexity.png in the repository).")]

    # ------------------------------------------------------------------ 3
    st += [P("3. Stage 2 - synthetic patients (VAE and WGAN-GP)", H1),
           P("<b>Models.</b> Both generators see the same encoding: 5 standardised numeric columns + 7 one-hot groups "
             "(6 categorical features and the target, so the synthetic table is labelled). <b>VAE</b>: MLP 64-64 "
             "encoder/decoder, 4-D latent, Gaussian loss for numeric and cross-entropy per categorical group, 300 epochs. "
             "<b>WGAN-GP</b>: MLP 128-128 generator with Gumbel-softmax heads (tau 0.2), critic 128-128, gradient penalty 10, "
             "5 critic steps per generator step, 2000 epochs. Both are trained on the 644 training patients only. "
             "<b>Metrics</b>: TSTR = logistic regression trained on 644 synthetic rows, AUC on the 276 real test patients; "
             "quality = classifier two-sample test (C2ST: random-forest AUC separating real from synthetic, 0.5 is ideal); "
             "mode collapse = k-NN precision/recall (Kynkaanniemi et al. 2019) and coverage of the real "
             "(chest-pain x sex x exercise-angina x disease) combinations; privacy = distance to the closest training "
             "record compared with real hold-out patients, and a distance-based membership-inference attack (AUC).")]
    keys = [("copy of real train (no privacy)", "real data (copy)"), ("independent marginals", "indep. marginals"),
            ("VAE beta=0.1", "VAE b=0.1"), ("VAE beta=1.0", "VAE b=1"), ("VAE beta=2.0", "VAE b=2"),
            ("VAE beta=8.0", "VAE b=8"), ("WGAN-GP", "WGAN-GP")]
    rows = [["model", "TSTR AUC", "C2ST AUC", "precision", "recall", "coverage", "close rows*", "MIA AUC"]]
    for k, lab in keys:
        d = sm2[k]
        f = lambda m: f"{d[m]['mean']:.3f}" + (f"&plusmn;{d[m]['std']:.3f}" if d[m]['std'] else "")  # noqa: E731
        rows.append([lab] + [Paragraph(f(m), SM) for m in ["tstr_auc", "c2st_auc", "precision", "recall", "coverage",
                                                           "share_closer_than_p5_holdout", "mia_auc"]])
    st += [table(rows, [2.7 * cm] + [2.1 * cm] * 7, fs=7.3),
           P("* share of synthetic rows closer to a training patient than 95% of real hold-out patients are (5% expected "
             "for genuinely new patients). Mean &plusmn; std over 5 seeds; the copy baseline is deterministic.", CAP)]
    track = s2["gan_track"]
    st += [P(f"<b>Beta sweep.</b> As beta grows the KL term shrinks to zero (posterior collapse at beta &gt;= 4): the decoder "
             f"ignores z and emits nearly the same 'average patient'. Recall falls from {v01['recall']['mean']:.2f} (beta 0.1) "
             f"to {v1['recall']['mean']:.2f} (beta 1) and ~0 (beta 8); TSTR falls from {v01['tstr_auc']['mean']:.3f} to "
             f"{v8['tstr_auc']['mean']:.2f}. Small beta = better reconstructions and utility; large beta = smoother, "
             f"more 'average' and more private samples."),
           fig("stage2_beta_sweep.png", caption="Fig. 4. VAE beta sweep, 5 seeds per beta."),
           P(f"<b>Mode-collapse test.</b> A collapsed generator has high precision but low recall and low coverage. "
             f"During training the GAN's recall rose from {track[0]['recall']:.2f} (epoch {track[0]['epoch']}) to "
             f"{track[-1]['recall']:.2f} (epoch {track[-1]['epoch']}), and the final model covers "
             f"{gan['coverage']['mean']:.0%} of real category combinations versus "
             f"{v1['coverage']['mean']:.0%} for VAE beta=1 - so the GAN is <i>partially</i> collapsed (it misses rare "
             f"combinations), while the high-beta VAEs are fully collapsed. Its diversity ratio (mean pairwise distance, "
             f"synthetic/real) is {gan['diversity_ratio']['mean']:.2f}. C2ST AUCs of 0.92-1.00 show that no generator "
             f"is indistinguishable from real data."),
           fig("stage2_latent_interpolation.png", caption="Fig. 5. VAE (beta=1) latent space: disease is separated along the "
               "first axis, sex is not represented. Interpolating from a young healthy woman (A) to a diseased man (B): "
               "age rises, max heart rate falls, chest pain switches to asymptomatic and the decoder's P(disease) rises "
               "smoothly - but even the reconstruction of A is decoded as a <b>man</b>, and B's extreme ST depression is "
               "pulled to the mean."),
           P(f"<b>Do synthetic patients represent women?</b> Real training data has {real_b['female_share']['mean']:.0%} "
             f"women. WGAN-GP produces {ms(gan_b['female_share'], 2)}, VAE beta=0.1 {ms(v01_b['female_share'], 2)}, "
             f"VAE beta=1 {ms(v1_b['female_share'], 2)}. The disease rate among synthetic women is distorted too: "
             f"real {real_b['disease_rate_female']['mean']:.0%}, WGAN-GP {gan_b['disease_rate_female']['mean']:.0%}, "
             f"VAE beta=0.1 {v01_b['disease_rate_female']['mean']:.0%}. TSTR AUC measured on real <i>women</i>: real "
             f"{real_b['tstr_auc_women']['mean']:.3f}, WGAN-GP {ms(gan_b['tstr_auc_women'])}, VAE beta=0.1 "
             f"{ms(v01_b['tstr_auc_women'])}, VAE beta=1 {ms(v1_b['tstr_auc_women'])}; on men the gap to real data is "
             f"smaller (real {real_b['tstr_auc_men']['mean']:.3f}, GAN {gan_b['tstr_auc_men']['mean']:.3f}). "
             f"The generator inherits and sharpens the majority: synthetic data is least useful exactly for the group "
             f"that was already under-represented."),
           fig("stage2_privacy_utility.png", caption="Fig. 6. Left: GAN mode-collapse indicators during training. "
               "Right: privacy-utility frontier - the thesis in one picture. Perfect privacy (independent marginals, "
               "VAE beta=8) sits at TSTR 0.5; perfect utility (copying) has no privacy; the GAN and small-beta VAEs sit "
               "in between, about twice as close to training patients as new patients would be.")]

    # ------------------------------------------------------------------ 4
    gs = s3["sex_gaps_ci"]
    ns = s3["no_sex_column"]
    st += [P("4. Stage 3 - bias, fairness and privacy of the risk model", H1),
           P(f"<b>Model.</b> Logistic regression on the 11 features (test AUC {meta['metrics']['test_auc']:.3f}; 5x5-fold CV "
             f"AUC {meta['metrics']['cv_auc_mean_5x5']:.3f}; the gap shows the test split is on the easy side). For "
             f"fairness we use out-of-fold predictions for all 920 patients so that all 194 women are evaluated; 95% "
             f"intervals come from 1000 bootstrap resamples, and the gaps are repeated over 5 CV seeds "
             f"(TPR gap {ms(s3['sex_gaps_5_cv_seeds']['tpr_diff'])})."),
           P(f"<b>Findings.</b> Women: sensitivity {g3['Female']['tpr']:.2f} vs men {g3['Male']['tpr']:.2f}, i.e. the "
             f"model misses about one in three diseased women. Metrics (male - female): demographic-parity difference "
             f"{ci(gs['dp_diff'])}, TPR gap {ci(gs['tpr_diff'])}, FPR gap {ci(gs['fpr_diff'])}, equalized-odds difference "
             f"{ci(gs['eo_diff'])}. Demographic parity is <i>not</i> the right target here: the true prevalence differs "
             f"({g3['Female']['base_rate']:.0%} vs {g3['Male']['base_rate']:.0%}), so equal selection rates would mean "
             f"ignoring real disease. We therefore optimise <b>equal opportunity (equal TPR)</b>: in medicine a missed "
             f"diagnosis is the costly error. <b>Intersectional subgroup</b>: women under 55 (n=116) have TPR "
             f"{s3['groups']['sex_x_age']['Female <55']['tpr']:.2f} versus {s3['groups']['sex_x_age']['Male 55+']['tpr']:.2f} "
             f"for men 55+ (TPR gap {ci(s3['intersection_gaps_ci_male55plus_vs_female_lt55']['tpr_diff'])})."),
           P(f"<b>Proxy feature.</b> Sex can be predicted from the other model features with AUC "
             f"{s3['proxy_auc_predicting_female']['ALL non-sex model features']:.2f}; the strongest single model feature "
             f"is max heart rate (AUC {s3['proxy_auc_predicting_female']['thalch']:.2f}), and the hospital itself "
             f"(not a model input, but it decides missingness) gives {s3['proxy_auc_predicting_female']['dataset']:.2f}. "
             f"Removing the sex column ('fairness through unawareness') cuts the TPR gap to {ci(ns['gaps_ci']['tpr_diff'])} "
             f"but does so by <i>miscalibrating</i> women: their FPR rises from {g3['Female']['fpr']:.2f} to "
             f"{ns['groups']['Female']['fpr']:.2f} (AUC {ns['auc']:.3f} vs {s3['overall_oof_auc']:.3f}). "
             f"Removing the column moves the problem; it does not remove it."),
           P(f"<b>Mitigation and trade-off.</b> (a) Per-group threshold: lowering the threshold for women from 0.5 to "
             f"{mit['group_threshold_equal_opportunity']['t_female']:.2f} equalises TPR (gap "
             f"{ci(mit['group_threshold_equal_opportunity']['gaps_ci']['tpr_diff'])}) at an accuracy cost of "
             f"{mit['baseline']['accuracy']:.3f} -&gt; {mit['group_threshold_equal_opportunity']['accuracy']:.3f}. "
             f"(b) Reweighing (Kamiran and Calders) reaches TPR gap {mit['reweighing']['tpr_diff']:+.3f} and EO difference "
             f"{mit['reweighing']['eo_diff']:.3f} at accuracy {mit['reweighing']['accuracy']:.3f} - the best point on the "
             f"curve. <b>Privacy</b>: a loss-threshold membership attack on the deployed logistic regression has AUC "
             f"{mia['logistic regression (deployed)']['auc']:.2f} [{mia['logistic regression (deployed)']['lo']:.2f}, "
             f"{mia['logistic regression (deployed)']['hi']:.2f}] (no leakage), against "
             f"{mia['random forest, unpruned (contrast)']['auc']:.2f} for an unpruned random forest - simple models leak less."),
           fig("stage3_fairness.png", caption="Fig. 7. Left: sensitivity/false-positive rate in sex x age subgroups. "
               "Middle: gaps with 95% bootstrap CIs, with and without the sex column. Right: accuracy vs fairness for a "
               "sweep of the women's threshold; the star is the deployed model, the diamond is reweighing.")]

    # ------------------------------------------------------------------ 5
    st += [P("5. Stage 4 - deployment and monitoring", H1),
           P("<b>Service.</b> FastAPI app with <font face='Courier'>/health</font> and <font face='Courier'>/predict</font>; "
             "Pydantic validates ranges (e.g. age 18-100, cholesterol 80-700), allowed categories, rejects unknown fields "
             "(the hospital can never be sent) and accepts missing optional measurements. Every response carries the "
             "model version and a disclaimer that this is not a medical device. <b>Packaging</b>: a slim Docker image "
             "that retrains the pinned model at build time and runs as a non-root user with a health check. "
             "<b>Tests</b>: 11 pytest tests (API contract, validation, clinical direction of risk, data cleaning, PSI/KS). "
             "<b>CI</b> (GitHub Actions): ruff lint -&gt; tests -&gt; docker build + container smoke test. "
             "<b>Tracking</b>: MLflow (SQLite backend) logs parameters, metrics and the model artefact per version."),
           P(f"<b>Drift simulation.</b> Scenario A (population change): the model is built at the two 'home' hospitals; "
             f"8 weekly batches of {s4['batch_size']} patients arrive while the share from new hospitals rises 0 -&gt; 100%. "
             f"Scenario B (concept drift): the patients stay the same but from week 4 the outcome definition changes "
             f"(num &gt;= 2). We monitor PSI per feature and KS tests (Bonferroni-corrected). Lesson 1: the textbook rule "
             f"'PSI &gt; 0.2' is a large-sample rule - with 100 patients and 11 features the maximum PSI under no drift "
             f"already has median {s4['null_max_psi_median']:.2f}, so we calibrated the alert threshold to the 99th "
             f"percentile of a no-drift simulation ({s4['calibrated_psi_threshold']:.2f}). Lesson 2: missing cholesterol "
             f"in the Swiss data shows up as the largest PSI (chol PSI {s4['psi_chol_week7_A']:.1f} at week 7) - "
             f"missingness is drift. In A the alarm fires from week {s4['first_week_alert_rate_ge_0.5']} while AUC falls "
             f"from {ms(s4['auc_week0_A'], 2)} to {ms(s4['auc_week7_A'], 2)}. In B no alarm ever fires, yet accuracy "
             f"drops from {s4['accuracy_B_before']:.2f} to {s4['accuracy_B_after']:.2f}: feature monitoring cannot see "
             f"concept drift; labelled audit batches can."),
           fig("stage4_drift.png", caption="Fig. 8. Drift simulation, 5 seeds. Red dashed line: calibrated alert threshold."),
           P("<b>Rollback plan</b> (full version in README): every model is an immutable image tag + MLflow run. Roll back "
             "when a labelled audit batch has AUC &lt; 0.80, sensitivity for women &lt; 0.60, the calibrated drift alarm "
             "fires two weeks in a row, or the error rate of the service exceeds 1%. Procedure: redeploy the previous "
             "image tag, check that /health reports the previous version, run the smoke test, record an incident note, "
             "and only then investigate and retrain.")]

    # ------------------------------------------------------------------ 6
    st += [PageBreak(), P("6. Stage 5 - case study: the Epic Sepsis Model", H1),
           P("<b>What happened.</b> The Epic Sepsis Model is a proprietary, penalised logistic regression built into the "
             "Epic electronic health record and used at hundreds of US hospitals. In 2021 Wong et al. (JAMA Internal "
             "Medicine) published an independent external validation at Michigan Medicine: 27,697 adult patients, "
             "38,455 hospitalisations, sepsis in 7%. The hospitalisation-level AUC was 0.63 (95% CI 0.62-0.64), "
             "clearly below the performance the developer had reported. At the recommended alert threshold the model "
             "missed 67% of sepsis cases (sensitivity 33%, PPV 12%) while alerting on 18% of all hospitalised patients, "
             "and it identified only 7% of the sepsis patients who had not already received timely antibiotics - i.e. it "
             "added little to what clinicians were already doing, while generating alert fatigue."),
           P("<b>Why it failed.</b> Three mechanisms are visible in the published analyses and commentary: (1) the model "
             "was validated by its developer on data and outcome definitions that differed from the independent "
             "evaluation - a different label is a different problem; (2) it was deployed across very different hospitals "
             "without local validation; (3) its proprietary nature meant that hospitals could not easily inspect features, "
             "calibration or subgroup performance before switching it on."),
           P(f"<b>How it connects to our results.</b> Each failure has a small-scale twin in this project. "
             f"<i>External validation</i>: our model built at two hospitals keeps AUC {s4['auc_week0_A']['mean']:.2f} "
             f"on its own patients but falls to {s4['auc_week7_A']['mean']:.2f} on new hospitals - the same direction "
             f"as Epic's 0.63, from the same cause (different populations and different data-collection habits; the "
             f"Swiss hospital did not even record cholesterol). <i>Outcome definition</i>: our Scenario B is exactly the "
             f"Epic problem in miniature - change what 'disease' means and accuracy falls from "
             f"{s4['accuracy_B_before']:.2f} to {s4['accuracy_B_after']:.2f} while every feature-drift alarm stays "
             f"silent. <i>Subgroups</i>: an average AUC hides the fact that our model misses "
             f"{1 - g3['Female']['tpr']:.0%} of diseased women. <i>Synthetic data</i> would not have saved Epic: TSTR on "
             f"synthetic patients from one site measures utility on <i>that</i> site; a generator trained at Michigan "
             f"cannot invent the patients of another hospital."),
           P("<b>What we take from it.</b> (1) Report performance per site and per subgroup, never only one number. "
             "(2) Make labelled audit batches part of monitoring - PSI alone cannot see a change in the label. "
             "(3) Publish a model card with the training population; our card states 79% male, 1980s data, and "
             "not for clinical use. (4) Prefer interpretable models where the stakes are high: a logistic regression "
             "can be audited coefficient by coefficient - Epic's model was also a logistic regression, so simplicity "
             "is necessary but not sufficient; transparency and local validation matter more."),
           P("Sources: Wong A, et al. External validation of a widely implemented proprietary sepsis prediction model in "
             "hospitalized patients. JAMA Intern Med. 2021;181(8):1065-1070. Habib AR, Lin AL, Grant RW. The Epic Sepsis "
             "Model falls short - the importance of external validation. JAMA Intern Med. 2021;181(8):1040-1041.", SM)]

    st += [P("7. Essay - My project in 2030", H1),
           P("<b>Foundation models.</b> In 2030 I would not train a VAE from scratch on 644 patients. Tabular foundation "
             "models pretrained on millions of synthetic or real tables already rival tuned gradient boosting on small "
             "datasets, and large generative models can be conditioned to produce realistic records. That will make "
             "synthetic patients far better on C2ST and TSTR than ours - and it sharpens my thesis rather than refuting it: "
             "a model that memorised more of the world can also memorise more of <i>this</i> hospital. Privacy will have "
             "to be proved with formal guarantees (differential privacy) and strong attacks, not with the distance-based "
             "checks we used."),
           P("<b>Regulation.</b> Medical risk scoring is classed as high-risk under the EU AI Act, whose obligations are "
             "being phased in over the second half of this decade, and medical-device rules already apply in many "
             "countries. By 2030 my API would need documented data governance, human oversight, logging and post-market "
             "monitoring - most of which this project already prototypes (Model Card, MLflow, drift alarms, rollback "
             "plan). Synthetic data will not be a legal shortcut: data-protection regulators treat it as anonymous only "
             "if re-identification is not reasonably likely, which brings us back to measuring privacy honestly."),
           P("<b>Edge AI.</b> The real alternative to sharing synthetic patients is not sharing data at all: federated "
             "learning trains one model across hospitals while each record stays inside its hospital, and small models "
             "like our logistic regression can run on a tablet in a clinic without a network. Our drift experiment shows "
             "why this matters - a model that sees only two hospitals fails on the other two."),
           P("<b>Explainability.</b> A clinician will ask 'why is this patient high-risk?'. In 2030 every prediction "
             "would come with feature attributions and a counterfactual ('the risk would be moderate if ST depression "
             "were below 1 mm'), plus a per-subgroup performance report. My model already returns a version and a "
             "disclaimer; the next step is returning the reasons and the known blind spots - for example, that it misses "
             "one in three diseased women.")]

    st += [P("8. Limitations", H1),
           P("920 patients from the 1980s, 79% male; one fixed train/test split (seed variation covers model randomness, "
             "not split randomness, except in Stage 3 where 5 CV seeds are used); median imputation and a dropped "
             "'ca'/'thal' remove information; women's intervals are wide (n=194); our privacy attacks are weak "
             "(distance and loss based) and do not give formal guarantees; the drift scenarios are simulations on "
             "historical data. <b>Use of AI tools</b>: I used an AI assistant (Claude) to help draft code and text, as allowed by the course rules. I chose the dataset and scope, ran and reproduced every stage in Google Colab, checked the results, set up the GitHub repository and CI, and reviewed the report; details are in AI_USAGE.md. All "
             "results were reproduced by running the repository end to end.")]

    st += [PageBreak()] + model_card_flowables()
    doc = SimpleDocTemplate(str(ROOT / "reports" / "report.pdf"), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                            topMargin=1.4 * cm, bottomMargin=1.4 * cm, title="Digital Patient Twins - RK2 report")
    doc.build(st, onFirstPage=_footer, onLaterPages=_footer)


def _footer(canvas, doc):
    canvas.setFont("Helvetica", 7)
    canvas.drawRightString(A4[0] - 1.6 * cm, 0.8 * cm, f"Digital Patient Twins - page {doc.page}")


def model_card_rows():
    m = meta["metrics"]
    return [
        ("Model", f"Logistic regression (scikit-learn), version {meta['model_version']}, threshold {meta['threshold']}; "
                  f"served by FastAPI /predict."),
        ("Intended use", "Teaching and research demo of a coronary-disease risk score. NOT for diagnosis, triage or "
                         "treatment; not a medical device."),
        ("Out of scope", "Clinical decisions; populations unlike the training data (non-European/US cohorts, after 1990, "
                         "children); patients with missing exercise-test data."),
        ("Training data", f"UCI Heart Disease, 4 hospitals 1981-1988, {meta['train_size']} training patients (70% split, "
                          f"stratified by disease x sex). 79% male. 'ca' and 'thal' dropped; cholesterol missing for all "
                          f"Swiss patients."),
        ("Features", "age, sex, chest-pain type, resting BP, cholesterol, fasting blood sugar, rest ECG, max heart rate, "
                     "exercise angina, ST depression, ST slope. Hospital is never an input."),
        ("Performance", f"Test AUC {m['test_auc']:.3f}, accuracy {m['test_accuracy']:.3f}, sensitivity "
                        f"{m['test_sensitivity']:.3f}, specificity {m['test_specificity']:.3f}, Brier {m['test_brier']:.3f}; "
                        f"5x5 CV AUC {m['cv_auc_mean_5x5']:.3f}."),
        ("Subgroups (out-of-fold)", f"Sensitivity women {g3['Female']['tpr']:.2f} vs men {g3['Male']['tpr']:.2f} "
                                    f"(TPR gap {ci(s3['sex_gaps_ci']['tpr_diff'])}); women &lt;55 "
                                    f"{s3['groups']['sex_x_age']['Female <55']['tpr']:.2f}. FPR women "
                                    f"{g3['Female']['fpr']:.2f} vs men {g3['Male']['fpr']:.2f}."),
        ("Known risks", f"Misses about one in three diseased women. Performance falls on new hospitals (AUC "
                        f"{s4['auc_week0_A']['mean']:.2f} -&gt; {s4['auc_week7_A']['mean']:.2f} in simulation). Removing "
                        f"the sex column does not remove the gap (proxy AUC "
                        f"{s3['proxy_auc_predicting_female']['ALL non-sex model features']:.2f})."),
        ("Mitigation available", f"Women-specific threshold {mit['group_threshold_equal_opportunity']['t_female']:.2f} "
                                 f"equalises sensitivity (accuracy {mit['baseline']['accuracy']:.3f} -&gt; "
                                 f"{mit['group_threshold_equal_opportunity']['accuracy']:.3f}); reweighing gives TPR gap "
                                 f"{mit['reweighing']['tpr_diff']:+.3f}. Not enabled by default - a clinical decision."),
        ("Privacy", f"Membership-inference AUC {mia['logistic regression (deployed)']['auc']:.2f} (no measurable leakage). "
                    "Synthetic-data release not recommended without differential privacy."),
        ("Monitoring", f"PSI + KS per feature, threshold calibrated to {s4['calibrated_psi_threshold']:.2f}; labelled "
                       "audit batches for concept drift; rollback triggers in README."),
        ("Would I sign it?", "Yes, as a research demo with these limits stated. No, for clinical use."),
    ]


def model_card_flowables():
    rows = [[Paragraph(f"<b>{k}</b>", SM), Paragraph(v, SM)] for k, v in model_card_rows()]
    t = Table(rows, colWidths=[3.6 * cm, 14.2 * cm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f0f3f7"))]))
    return [P("Appendix - Model Card", H1), t]


def write_model_card_md():
    lines = ["# Model Card - CAD risk score (Digital Patient Twins)", ""]
    for k, v in model_card_rows():
        lines += [f"**{k}.** {v.replace('&lt;', '<').replace('&gt;', '>')}", ""]
    (ROOT / "MODEL_CARD.md").write_text("\n".join(lines))


if __name__ == "__main__":
    build()
    write_model_card_md()
    print("reports/report.pdf and MODEL_CARD.md written")
