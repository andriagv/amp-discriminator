# make audit / train / report / test
PY ?= python3
DATA := data/raw/amp_discriminate_v2.xlsx

.PHONY: help install audit train report test predict clean all

help:
	@echo "make install  - install pinned dependencies"
	@echo "make audit    - stage 1: reports/data_audit.md + figures"
	@echo "make train    - full CV, models/model.joblib, reports/report.json, reports/results.md"
	@echo "make report   - re-render reports/results.md from reports/report.json"
	@echo "make test     - pytest"
	@echo "make predict  - INPUT=<file> OUT=preds.csv"
	@echo "make all      - audit, train, test"

install:
	$(PY) -m pip install -e ".[dev,explain]"

$(DATA):
	@echo "ERROR: $(DATA) is missing."
	@echo "Raw data is not kept in git. Put the workbook supplied by the project"
	@echo "owner at $(DATA) (see README, 'Getting the data')."
	@exit 1

audit: $(DATA)
	$(PY) -m ampid.audit

train: $(DATA)
	$(PY) -m ampid.train

report:
	$(PY) -m ampid.report

test:
	$(PY) -m pytest

predict:
	@test -n "$(INPUT)" || (echo "usage: make predict INPUT=<file.xlsx> [OUT=preds.csv]"; exit 1)
	$(PY) -m ampid.predict --model models/model.joblib --input "$(INPUT)" --out "$(or $(OUT),preds.csv)"

all: audit train test

clean:
	rm -rf reports/figures/*.png reports/*.json reports/*.md models/*.joblib preds.csv
	find . -name __pycache__ -type d -exec rm -rf {} +
