PYTHON := .venv/bin/python

.PHONY: setup test smoke download prepare reproduce train evaluate report
setup:
	python3.12 -m venv .venv
	$(PYTHON) -m pip install -r requirements.lock.txt
	$(PYTHON) -m pip install -e . --no-deps --no-build-isolation
test:
	OMP_NUM_THREADS=1 $(PYTHON) -m pytest -q
smoke:
	OMP_NUM_THREADS=1 $(PYTHON) scripts/smoke.py
download:
	$(PYTHON) scripts/download_data.py
prepare:
	$(PYTHON) -m dfalpha.cli prepare
reproduce:
	$(PYTHON) scripts/reproduce.py --attempt local_rerun
train:
	OMP_NUM_THREADS=1 $(PYTHON) -m dfalpha.cli train
evaluate:
	OMP_NUM_THREADS=1 $(PYTHON) -m dfalpha.cli evaluate
report:
	$(PYTHON) -m dfalpha.cli report
