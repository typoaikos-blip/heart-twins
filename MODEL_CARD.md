# Model Card - CAD risk score (Digital Patient Twins)

**Model.** Logistic regression (scikit-learn), version 1.0.0, threshold 0.5; served by FastAPI /predict.

**Intended use.** Teaching and research demo of a coronary-disease risk score. NOT for diagnosis, triage or treatment; not a medical device.

**Out of scope.** Clinical decisions; populations unlike the training data (non-European/US cohorts, after 1990, children); patients with missing exercise-test data.

**Training data.** UCI Heart Disease, 4 hospitals 1981-1988, 644 training patients (70% split, stratified by disease x sex). 79% male. 'ca' and 'thal' dropped; cholesterol missing for all Swiss patients.

**Features.** age, sex, chest-pain type, resting BP, cholesterol, fasting blood sugar, rest ECG, max heart rate, exercise angina, ST depression, ST slope. Hospital is never an input.

**Performance.** Test AUC 0.927, accuracy 0.866, sensitivity 0.908, specificity 0.813, Brier 0.106; 5x5 CV AUC 0.887.

**Subgroups (out-of-fold).** Sensitivity women 0.66 vs men 0.86 (TPR gap +0.20 [+0.07, +0.34]); women <55 0.59. FPR women 0.09 vs men 0.30.

**Known risks.** Misses about one in three diseased women. Performance falls on new hospitals (AUC 0.90 -> 0.71 in simulation). Removing the sex column does not remove the gap (proxy AUC 0.68).

**Mitigation available.** Women-specific threshold 0.10 equalises sensitivity (accuracy 0.814 -> 0.776); reweighing gives TPR gap +0.004. Not enabled by default - a clinical decision.

**Privacy.** Membership-inference AUC 0.45 (no measurable leakage). Synthetic-data release not recommended without differential privacy.

**Monitoring.** PSI + KS per feature, threshold calibrated to 0.35; labelled audit batches for concept drift; rollback triggers in README.

**Would I sign it?.** Yes, as a research demo with these limits stated. No, for clinical use.
