
.PHONY: setup lint test data data-download train api web

PYTHON := .venv/bin/python
PIP := .venv/bin/pip

setup:
	$(PIP) install --no-build-isolation -e '.[dev]'

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

test:
	$(PYTHON) -m pytest

data:
	$(PYTHON) -m tvp.data.clean

data-download:
	$(PYTHON) -m tvp.data.download

train:
	@echo "Training pipeline not implemented yet."

api:
	$(PYTHON) -m uvicorn api.main:app --reload

web:
	cd web && pnpm dev
