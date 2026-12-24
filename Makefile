# Retail Intelligence - Makefile (Windows-friendly)

PYTHON := .venv/Scripts/python.exe
PY := $(PYTHON)

.DEFAULT_GOAL := help
.PHONY: help setup install install-dev data eda test lint format typecheck train dashboard api clean

help:
	@echo "Retail Intelligence - available targets:"
	@echo "  make setup         Create .venv and install dependencies"
	@echo "  make install       Install runtime deps only"
	@echo "  make install-dev   Install dev deps (pytest, ruff, ...)"
	@echo "  make data          Download & prepare dataset (Phase 1)"
	@echo "  make eda           Run EDA notebook (Phase 1)"
	@echo "  make lint          Run ruff check"
	@echo "  make format        Run ruff format"
	@echo "  make typecheck     Run mypy (optional)"
	@echo "  make test          Run pytest"
	@echo "  make train         Run all training pipelines"
	@echo "  make dashboard     Launch Streamlit dashboard"
	@echo "  make api           Launch FastAPI server"
	@echo "  make clean         Remove caches and build artifacts"

setup:
	py -3.11 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev]"
	@echo "Done. Activate with: .venv\Scripts\Activate.ps1"

install:
	$(PY) -m pip install -e .

install-dev:
	$(PY) -m pip install -e ".[dev]"

data:
	$(PY) -m retail_intel.pipelines.download_data

eda:
	$(PY) -m jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --inplace

lint:
	$(PY) -m ruff check src tests

format:
	$(PY) -m ruff format src tests
	$(PY) -m ruff check --fix src tests

typecheck:
	$(PY) -m mypy src

test:
	$(PY) -m pytest

train:
	$(PY) -m retail_intel.pipelines.train_all

dashboard:
	$(PY) -m streamlit run src/retail_intel/dashboard/app.py --server.port 8501

api:
	$(PY) -m uvicorn retail_intel.serving.api:app --reload --port 8000

clean:
	-@$(PY) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['.pytest_cache', '.ruff_cache', '.mypy_cache', '.coverage', 'htmlcov', 'build', 'dist', 'src/retail_intel.egg-info']]"
	@echo "Cleaned."

# Docker
docker-build:
	docker build -t retail-intelligence:local .

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f
