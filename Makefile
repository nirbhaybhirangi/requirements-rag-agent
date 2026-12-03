.PHONY: install test lint format samples eval demo api ui

install:
	pip install -e ".[dev]"

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

test:
	pytest -q

samples:
	python scripts/make_samples.py

eval:
	python scripts/eval_ocr.py
	python scripts/eval_retrieval.py
	python scripts/eval_extraction.py

demo:
	reqrag generate data/sample/synthetic_brief_scanned.pdf --provider heuristic --out out/

api:
	uvicorn reqrag.api:app --reload

ui:
	streamlit run app/streamlit_app.py
