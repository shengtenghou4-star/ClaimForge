.PHONY: install test lint demo api dashboard clean

install:
	python -m pip install -e ".[dev,dashboard]"

test:
	pytest

lint:
	ruff check .

demo:
	python scripts/demo.py

api:
	uvicorn claimforge.service:app --reload

dashboard:
	streamlit run app/dashboard.py

clean:
	rm -rf artifacts data/generated .pytest_cache .ruff_cache htmlcov .coverage
