.DEFAULT_GOAL := help

WORK_DIR ?= experiment/runs/reproduce_three_class_component_feedback
OUTPUT_DIR ?= pipline_result
CONDA := $(or $(CONDA_EXE),$(shell command -v conda 2>/dev/null),$(HOME)/miniconda3/bin/conda)
export CONDA_EXE := $(CONDA)
export WORK_DIR OUTPUT_DIR
RUN = "$(CONDA)" run --no-capture-output -n prompt-search
FEEDBACK = $(RUN) python -B scripts/reproduce_component_feedback.py --work-dir "$$WORK_DIR" --output-dir "$$OUTPUT_DIR"

.PHONY: help env data prepare reproduce report
help:
	@echo 'make prepare     Check the three-seed experiment and its inputs offline'
	@echo 'make reproduce   Run three-class DepSign component feedback and export results'
	@echo 'make report      Regenerate figures and JSON from WORK_DIR without inference'
	@echo 'Override WORK_DIR, OUTPUT_DIR or CUDA_VISIBLE_DEVICES as needed.'

env:
	@bash setup_env.sh --skip-cuda-check

data: env
	@if [ ! -s data/processed/depsign/dev_v1/dev_clean.tsv ] || [ ! -s data/processed/depsign/dev_v1/summary.json ]; then \
		$(RUN) python -B scripts/clean_depsign_dev.py; \
	fi
	@if [ ! -s data/processed/depsign/dev_100.tsv ] || [ ! -s data/processed/depsign/dev_100.manifest.json ]; then \
		$(RUN) python -B scripts/sample_depsign_dev.py; \
	fi

prepare: data
	$(FEEDBACK) --stage prepare

reproduce: data
	$(FEEDBACK) --stage run

report: env
	$(FEEDBACK) --stage report
