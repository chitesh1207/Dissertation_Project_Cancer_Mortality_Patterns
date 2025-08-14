.PHONY: preprocess train evaluate explain clean

VENV=.venv
PY=$(VENV)/bin/python
PIP=$(VENV)/bin/pip

preprocess:
	$(PY) -m src.data_ingest
	$(PY) -m src.data_processing
	$(PY) -m src.feature_engineering

train:
	$(PY) -m src.train

evaluate:
	$(PY) -m src.evaluate --stage evaluate

explain:
	$(PY) -m src.evaluate --stage explain

clean:
	rm -rf artifacts/* models/* data/interim/* data/processed/*