# Use of AI tools

The course rules allow AI tools if their use is stated. This project was produced with the help of an AI
assistant (Claude, Anthropic).

**Where and how it was used**
- Code: the assistant drafted the scripts in `src/`, the API in `app/`, the tests, the Dockerfile and the CI workflow.
- Experiments: it ran the pipeline and fixed bugs found along the way (unshuffled cross-validation split by
  hospital, an uncalibrated PSI threshold that fired without drift).
- Writing: it drafted the report text, the Stage 5 case study, the 2030 essay and the Model Card. Facts in the
  case study were checked against the published sources listed in the report.

**My own contribution (Ersultan, IT2-2309)**
- [x] Chose the variant and the dataset (UCI Heart Disease).
- [x] Ran the project in Google Colab: trained the model, ran the tests (11 passed), rebuilt the report.
- [x] Created the GitHub repository and pushed the project; checked the CI pipeline.
- [ ] Recorded the API demo video.
- [x] Studied every stage and prepared the viva (silhouette vs null model, beta in VAE, equal opportunity,
      calibrated PSI threshold).
