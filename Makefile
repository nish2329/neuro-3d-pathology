# One-command entry points. Everything runs on CPU in <16 GB RAM.
PY := .venv/bin/python
XVFB := $(shell command -v xvfb-run >/dev/null && echo "xvfb-run -a -s '-screen 0 1920x1200x24'")

.PHONY: install demo test lint part1 part2 agreement figures animation all

install:            ## create .venv from the lockfile
	uv sync --group dev

demo: install       ## small end-to-end demo (~13 min on 4 CPU cores): downloads 30 MB + 4 brains x 25 um grids
	$(PY) scripts/run_part2.py --quick
	$(PY) scripts/run_part1.py --demo
	@echo "Demo outputs in results/demo/ (NOT the reported results)"

test:
	$(PY) -m pytest

lint:
	.venv/bin/ruff check src scripts tests

part2:              ## full leave-one-volume-out evaluation (~4 h CPU)
	$(PY) scripts/run_part2.py

part1:              ## 11 brains, 25 um + 10 um grids (~750 MB download)
	$(PY) scripts/run_part1.py

agreement:          ## own detection on 3 raw sections (~1.4 GB download)
	$(PY) scripts/run_plaque_agreement.py

figures:
	$(XVFB) $(PY) scripts/make_figures_part1.py
	$(PY) scripts/make_figures_part2.py
	$(PY) scripts/make_readme_figure.py

animation:
	$(XVFB) $(PY) scripts/make_animation.py

all: part2 part1 agreement figures animation
