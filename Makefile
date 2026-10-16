# One-command reproducibility: trains everything and regenerates results/figures/report.
PY ?= python

.PHONY: all data train compare figures report

all:
	$(PY) scripts/run_all.py

data:
	$(PY) scripts/download_solar_pvgis.py
	$(PY) scripts/generate_load_profile.py
	$(PY) scripts/build_energy_dataset.py

compare:
	$(PY) scripts/compare_all.py

figures:
	$(PY) scripts/make_figures.py

report:
	$(PY) scripts/make_report.py
