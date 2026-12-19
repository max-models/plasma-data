# Development environment (uv), README (Quarto) and the documentation site (docs/, Astro + Starlight).
# Notebook tool: starlight-notebooks, from @max-models/maxpages (docs/node_modules).
PYTHON ?= .venv/bin/python
NOTEBOOKS = cd docs && $(DOCS_ENV) npx starlight-notebooks
DOCS_ENV = DOCS_PYTHON=$(shell $(PYTHON) -c "import sys; print(sys.executable)")
FORCE ?=

.PHONY: help install test lint readme readme-check docs-install docs-notebooks docs-examples docs-dev docs-build docs-preview docs-clean

help:  ## list the targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

install:  ## uv sync with the dev extra, and the pre-commit hooks
	uv sync --extra dev
	uv run pre-commit install

test:  ## pytest with coverage
	uv run pytest --cov .

lint:  ## ruff, ssort and pyright
	uv run ruff check .
	uv run ruff format --check .
	uvx ssort --check --diff .
	uv run pyright src/

readme:  ## render README.md from README.qmd with quarto
	quarto render README.qmd --to gfm

readme-check:  ## fail if README.md is out of date with README.qmd
	$(MAKE) readme
	git diff --exit-code README.md

docs-install:  ## Python docs extra and the npm packages
	$(PYTHON) -m pip install -e ".[docs]"
	cd docs && npm ci

docs-notebooks:  ## execute the changed notebooks and convert all of them (FORCE=1 reruns all)
	$(NOTEBOOKS) execute $(if $(FORCE),--force,)
	$(NOTEBOOKS) convert

docs-examples:  ## run the example scripts and generate pages with their plots
	$(PYTHON) docs/tools/examples.py

docs-dev:  ## live preview at http://localhost:4321/plasma-data/
	$(NOTEBOOKS) convert
	$(PYTHON) docs/tools/examples.py
	cd docs && $(DOCS_ENV) DOCS_VALIDATE_LINKS=false npm run dev

docs-build:  ## the static site in docs/dist, as in CI
	$(NOTEBOOKS) convert
	$(PYTHON) docs/tools/examples.py
	cd docs && npm run check:mdx && $(DOCS_ENV) npm run build

docs-preview:  ## serve docs/dist
	cd docs && npm run preview

docs-clean:  ## remove generated pages, assets and build output
	$(NOTEBOOKS) clean
	rm -rf docs/src/content/docs/example-scripts docs/public/example-scripts
	rm -rf docs/dist docs/.astro
