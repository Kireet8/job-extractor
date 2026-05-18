.PHONY: install test lint extract eval compare scaffold

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests

extract:
	@test -n "$(FILE)" || (echo "usage: make extract FILE=path/to/posting.txt"; exit 1)
	extractor extract $(FILE)

eval:
	extractor eval --strategy $(or $(STRATEGY),single_shot)

compare:
	extractor compare

scaffold:
	python scripts/scaffold_labels.py
