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
	@echo "  data         download Tahoe DE (0..TAHOE_END) + Sci-Plex from GEO  (scripts/01,02)"
	@echo "  pseudobulk   Tahoe dose-series + Sci-Plex streamed pseudobulk      (scripts/03,12)"
	@echo "  baselines    6 baselines, leave-drug-out, both datasets            (scripts/04)"
	@echo "  confounder   cytotoxicity confounder + DE noise check              (scripts/06,09)"
	@echo "  orthogonality H1: wMVR vs accuracy                                 (scripts/07)"
	@echo "  cells        OPTIONAL real-cell E-distance validation (Tahoe)      (scripts/10)"
	@echo "  figures      consolidate -> results/REPORT.md + figures            (scripts/13)"
	@echo "  models       learned model (CPU) + STATE/chemCPA note (GPU)        (scripts/05)"
	@echo "  all          full CPU pipeline end-to-end"

# ---- Stage 0: environment ----
.venv:
	/usr/bin/python3 -m venv .venv
	$(PIP) install --upgrade pip

setup: .venv
	$(PIP) install -r requirements.txt

# ---- Stage 1: metrics (works today) ----
test:
	$(PY) -m pytest

# ---- Stages 2-8: CPU pipeline (no GPU) ----
# TAHOE_END = number of DE files to pull (each cell line ~18-28 files; 0-63 = 3 lines).
TAHOE_END ?= 64

data:                     # download DE (Tahoe) + Sci-Plex from GEO
	$(PY) scripts/01_download_tahoe.py --config $(CONFIG) --start 0 --end $(TAHOE_END)
	$(PY) scripts/02_download_sciplex.py --config $(CONFIG)

pseudobulk:               # Tahoe dose-series (DE) + Sci-Plex streamed pseudobulk
	$(PY) scripts/03_build_pseudobulk.py --config $(CONFIG)
	$(PY) scripts/12_sciplex_pseudobulk.py --config $(CONFIG)

baselines:                # 6 baselines, leave-drug-out, both datasets -> main_table.csv
	$(PY) scripts/04_run_baselines.py --config $(CONFIG) --dataset both

confounder:               # cytotoxicity confounder + DE magnitude noise check
	$(PY) scripts/06_confounder_analysis.py --config $(CONFIG)
	$(PY) scripts/09_de_noise_check.py --config $(CONFIG)

orthogonality:            # H1: wMVR vs accuracy
	$(PY) scripts/07_metric_orthogonality.py --config $(CONFIG)

cells:                    # OPTIONAL: validate E-distance on real Tahoe cells (5 shards)
	$(PY) scripts/10_cell_edist_demo.py --config $(CONFIG)

figures:                  # consolidate results -> REPORT.md + cross-dataset figure
	$(PY) scripts/13_compare_datasets.py --config $(CONFIG)

paper:                    # headline DL figure for the preprint (results/PREPRINT.md)
	$(PY) scripts/18_paper_figure.py

models:                   # CPU baseline model + a real neural net (Apple MPS); STATE/chemCPA need CUDA
	$(PY) scripts/05_run_models.py --config $(CONFIG) --dataset both
	$(PY) scripts/15_torch_model.py --config $(CONFIG)      # MoA net (needs torch, MPS/CUDA/CPU)
	$(PY) scripts/16_torch_model_v2.py --config $(CONFIG)   # ECFP4+residual, 5-fold LODO (needs torch+rdkit)
	$(PY) scripts/17_torch_multidose.py --config $(CONFIG)  # multi-dose heads: over-smoothing is intrinsic
	$(PY) scripts/19_multiseed_sweep.py --config $(CONFIG)  # LONG (~18min): 3 arch x 5 seeds, aleatoric CIs
	@echo "Named virtual-cell models (STATE/chemCPA/CPA) need a CUDA GPU; adapters in domo/models.py."

all: setup test data pseudobulk baselines models confounder orthogonality figures

clean:
	rm -rf results/figures/*.png results/figures/*.pdf results/logs/*
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache
