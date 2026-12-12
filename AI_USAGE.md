# Use of AI tools

The course rules allow AI tools if their use is stated. This project was produced with the help of an AI
assistant (Claude, Anthropic).

**Where and how it was used**
- Code: the assistant drafted the scripts in `src/`, the API in `app/`, the tests, the Dockerfile and the CI workflow.
- Experiments: it ran the pipeline and fixed bugs it found along the way (for example, unshuffled cross-validation
  that was split by hospital, and an uncalibrated PSI threshold that fired without drift).
- Writing: it drafted the report text, the Stage 5 case study, the 2030 essay and the Model Card. Facts in the case
  study were checked against the published sources listed in the report.

**What I did / must be able to do**
- [ ] Re-ran `make all` and `make test` on my own machine and checked that the numbers match the report.
- [ ] Read every script and can explain each method choice in the viva (why K-Means/GMM/Ward, why WGAN-GP,
      what beta does, why equal opportunity instead of demographic parity, why the PSI threshold is calibrated).
- [ ] Edited the report text into my own words where needed.
- [ ] Committed the work to my own Git repository.

*(Tick the boxes that are true before submitting, and edit this file to describe your own contribution.)*
