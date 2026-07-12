# DoseMonotonicity pipeline. Stages 1-6 are CPU-only.
# Usage: `make setup` then `make test`; later stages: make data | pseudobulk | ...
.PHONY: all setup test lint data pseudobulk baselines models confounder orthogonality figures clean help

PY := .venv/bin/python
PIP := .venv/bin/pip
CONFIG := config/config.yaml

help:
	@echo "Targets:"
	@echo "  setup        create .venv and install the CPU statistical stack (requirements.txt)"
	@echo "  test         run the metrics test suite (pytest)"
	@echo "  data         [Etap 2/5/6] download + subsample Tahoe & Sci-Plex   (scripts/01,02)"
	@echo "  pseudobulk   [Etap 2]     build plate-matched pseudobulk + deltas  (scripts/03)"
	@echo "  baselines    [Etap 4]     run all 6 baselines + CIs + perm p-vals  (scripts/04)"
	@echo "  models       [Etap 7]     run DL models (STATE / chemCPA / CPA)    (scripts/05)"
	@echo "  confounder   [Etap 3/7]   cytotoxicity confounder analysis         (scripts/06)"
	@echo "  orthogonality[Etap 8]     H1: metric orthogonality vs MSE/Pearson  (scripts/07)"
	@echo "  figures      [Etap 8]     build all figures + REPORT.md            (scripts/08)"
	@echo "  all          full pipeline end-to-end"

# ---- Stage 0: environment ----
.venv:
	/usr/bin/python3 -m venv .venv
	$(PIP) install --upgrade pip

setup: .venv
	$(PIP) install -r requirements.txt

# ---- Stage 1: metrics (works today) ----
test:
	$(PY) -m pytest

# ---- Stages 2-8: pipeline (scripts added in later stages) ----
data:
	$(PY) scripts/01_download_tahoe.py --config $(CONFIG)
	$(PY) scripts/02_download_sciplex.py --config $(CONFIG)

pseudobulk:
	$(PY) scripts/03_build_pseudobulk.py --config $(CONFIG)

baselines:
	$(PY) scripts/04_run_baselines.py --config $(CONFIG)

models:
	$(PY) scripts/05_run_models.py --config $(CONFIG)

confounder:
	$(PY) scripts/06_confounder_analysis.py --config $(CONFIG)

orthogonality:
	$(PY) scripts/07_metric_orthogonality.py --config $(CONFIG)

figures:
	$(PY) scripts/08_make_figures.py --config $(CONFIG)

all: setup test data pseudobulk baselines confounder models orthogonality figures

clean:
	rm -rf results/figures/*.png results/figures/*.pdf results/logs/*
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache
