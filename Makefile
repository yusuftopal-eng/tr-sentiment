.PHONY: install test lint data train serve demo

install:
	uv sync --all-extras

test:
	uv run pytest -q

lint:
	uv run ruff check . && uv run ruff format --check .

data:            ## download the dataset (40 MB, CC BY-SA 4.0), checksum verified
	uv run trsent download

train: data      ## grid search, evaluate, export src/trsent/model.json and reports/metrics.json (~5 min)
	uv run trsent train

serve:           ## API + browser demo on http://localhost:8000
	uv run trsent serve

demo:            ## static demo only, no Python server needed
	mkdir -p site && cp web/* site/ && cp src/trsent/model.json site/ && cd site && python3 -m http.server 8080
