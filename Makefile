PYTHON ?= python3
NOTEBOOK := notebooks/analysis.ipynb

.PHONY: install data analysis notebook figures clean

install:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) scripts/download_data.py

analysis:
	$(PYTHON) scripts/run_analysis.py

notebook:
	$(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace $(NOTEBOOK) --ExecutePreprocessor.timeout=1200

figures: analysis

clean:
	rm -rf reports figures/*.png
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
