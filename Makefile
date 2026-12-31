PYTHON := conda run -n llm_reconstruction python
PYTEST := conda run -n llm_reconstruction pytest
FIXTURE_OUTPUT ?= /tmp/cognate-reconstruction-fixture.json

.PHONY: help env install test prepare-fixture smoke-lexibank cli-help

help:  ## Show supported harness targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  %-22s %s\n", $$1, $$2}'

env:  ## Update the llm_reconstruction Conda environment
	conda env update -f environment.yml --prune

install:  ## Install the harness and LiteLLM adapter in editable mode
	$(PYTHON) -m pip install -e '.[agent]'

test:  ## Run the complete supported harness suite
	$(PYTEST) -q

prepare-fixture:  ## Convert the checked-in CLDF fixture with its supplied tree
	$(PYTHON) -m cognate_reconstruction.cli prepare-lexibank \
		--dataset examples/lexibank_fixture \
		--newick-file examples/lexibank_fixture/tree.nwk \
		--output $(FIXTURE_OUTPUT)

smoke-lexibank:  ## List and prepare the checked-in local Lexibank fixture
	$(PYTHON) -m cognate_reconstruction.cli list-lexibank-varieties \
		--dataset examples/lexibank_fixture
	$(MAKE) prepare-fixture

cli-help:  ## Show the supported command-line workflow
	$(PYTHON) -m cognate_reconstruction.cli --help
