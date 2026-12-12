export MLFLOW_DISABLE_AGENT_HINT=1
export DO_NOT_TRACK=1
PY ?= python

.PHONY: all eda stage1 stage2 stage3 stage4 train test lint report api docker

all: eda stage1 train stage2 stage3 stage4 report   ## every number in the report, ~30 min on a laptop CPU

eda:    ; $(PY) -m src.stage0_eda
stage1: ; $(PY) -m src.stage1_clustering
train:  ; $(PY) -m src.train_model
stage2: ; $(PY) -m src.stage2_generative && $(PY) -m src.stage2b_minority
stage3: ; $(PY) -m src.stage3_fairness
stage4: ; $(PY) -m src.stage4_drift
report: ; $(PY) -m src.build_report

test: train ; $(PY) -m pytest -v
lint:   ; ruff check .
api:    ; uvicorn app.main:app --reload --port 8000
docker: ; docker build -t heart-twins-api:1.0.0 . && docker run --rm -p 8000:8000 heart-twins-api:1.0.0
