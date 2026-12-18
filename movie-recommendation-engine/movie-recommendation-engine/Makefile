.PHONY: install data data-100k synthetic test evaluate train app

install:
	pip install -e ".[app,dev]"

data:            ## download MovieLens ml-latest-small (~1 MB) into data/
	python scripts/download_movielens.py

data-100k:       ## download the fixed ml-100k benchmark (recommended for reported numbers)
	python scripts/download_movielens.py --dataset ml-100k

synthetic:       ## offline demo data (NOT valid for reported metrics)
	python -m movierec.synthetic --out data/synthetic

test:
	pytest

evaluate:        ## hold-out evaluation -> results/metrics.json + results/RESUME_VALUES.md
	python -m movierec.evaluate --data-dir data/ml-latest-small

train:           ## fit on all ratings and write artifacts/ for the dashboard
	python -m movierec.train --data-dir data/ml-latest-small

app:
	streamlit run app/streamlit_app.py
