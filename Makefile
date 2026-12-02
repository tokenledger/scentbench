# ScentBench. `make help` lists targets.

PY             ?= python
MODELS         ?= 0.6B,1.7B
PER_LEVEL      ?= 40
EXP            ?= verify_only
MODEL          ?= 0.6B
PRECISION      ?= bf16
MLX_PER_LEVEL  ?= 10
ARGS           ?=

HF_DATASET     := tokenledger/scentbench
HF_REVISION    := icicip2027
HF_DIRS        := results prompts schemas tasks traces

KAGGLE_DATASET := ledecanteur/fragrantica-perfumes
CATALOG        := data/raw/perfumes.csv
CATALOG_SHA256 := cec1ea0b498853032bcf44d33ad52ac83e2ed2896b67d5a2765d90a0345cc055

SHA256         := $(shell command -v sha256sum >/dev/null 2>&1 && echo "sha256sum" || echo "shasum -a 256")

.DEFAULT_GOAL := help

.PHONY: help install install-local data catalog catalog-verify bfcl \
        selfcheck score check-published audit tasks traces \
        matrix constrained diagnose verify-only prompt-variants forced-first thinking \
        finetune steering logit-margin \
        bfcl-run bfcl-score selection cross-env heldout withheld \
        analyze mlx mlx-report clean

help:  ## list targets
	@grep -hE '^[a-z][a-z0-9-]*:.*##' $(MAKEFILE_LIST) \
	  | sed -e 's/:[^#]*##/|/' \
	  | awk -F'|' '{printf "%-18s %s\n", $$1, $$2}'

# --- setup ----------------------------------------------------------------

install:  ## editable install
	$(PY) -m pip install -e .

install-local:  ## editable install plus the OpenAI-compatible client
	$(PY) -m pip install -e ".[local]"

data:  ## fetch the Hugging Face dataset at tag icicip2027 and link it into place
	huggingface-cli download $(HF_DATASET) --repo-type dataset \
	  --revision $(HF_REVISION) --local-dir hf_data
	@for d in $(HF_DIRS); do \
	  if [ -e "$$d" ]; then echo "keeping existing ./$$d"; \
	  else ln -s "hf_data/$$d" "$$d" && echo "linked ./$$d -> hf_data/$$d"; fi; \
	done

catalog:  ## download the Kaggle perfume catalog (requires Kaggle credentials)
	mkdir -p data/raw
	kaggle datasets download -d $(KAGGLE_DATASET) -p data/raw --unzip

catalog-verify:  ## check the catalog against the digest used in the paper
	@test -f $(CATALOG) || { echo "$(CATALOG) missing; run: make catalog"; exit 1; }
	@got=$$($(SHA256) $(CATALOG) | cut -d' ' -f1); \
	if [ "$$got" = "$(CATALOG_SHA256)" ]; then echo "match: $$got"; \
	else echo "MISMATCH"; echo "  expected $(CATALOG_SHA256)"; echo "  got      $$got"; exit 1; fi

bfcl:  ## fetch the BFCL v3 subsets into data/bfcl/
	bash experiments/external/fetch_bfcl.sh

# --- no GPU, no model -----------------------------------------------------

score:  ## score the diagnostic triple; pass ARGS='--csv path.csv'
	$(PY) score_triple.py $(ARGS)

check-published:  ## assert the four published Qwen3-0.6B cells
	$(PY) score_triple.py --check-published

selfcheck:  ## environment and parser sanity check (needs the catalog)
	$(PY) -m scripts.selfcheck

audit:  ## catalog audit -> results/data_audit.{json,md}
	$(PY) -m scentbench.data_audit

tasks:  ## regenerate a task suite (see the determinism note in the README)
	PYTHONHASHSEED=0 $(PY) -m scentbench.tasks --per-level $(PER_LEVEL) --seed 0

traces:  ## build oracle traces for fine-tuning
	$(PY) -m scripts.make_traces tasks
	$(PY) -m scripts.make_traces traces

# --- model runs (Modal + GPU) ---------------------------------------------

matrix:  ## main model x condition matrix
	modal run modal_app/scentbench_modal.py --models "$(MODELS)"

constrained:  ## grammar-constrained decoding arms
	modal run modal_app/constrained_tool.py --models "$(MODELS)"

diagnose:  ## single-episode trace for inspection
	modal run modal_app/diagnose_tool.py

verify-only:  ## schema / prompt / environment variant arm
	modal run experiments/interventions/modal_interventions.py::main \
	  --exp verify_only --models "$(MODELS)" --per-level $(PER_LEVEL)

prompt-variants:  ## system-prompt robustness sweep
	modal run experiments/interventions/modal_interventions.py::main \
	  --exp prompt_variants --models "$(MODELS)" --per-level $(PER_LEVEL)

forced-first:  ## forced first call and call-only grammar arms
	modal run experiments/interventions/modal_interventions.py::main \
	  --exp forced_first --models "$(MODELS)" --per-level $(PER_LEVEL)

thinking:  ## reasoning-mode arm
	modal run experiments/interventions/modal_interventions.py::main \
	  --exp thinking --models "$(MODELS)" --per-level $(PER_LEVEL)

finetune:  ## LoRA fine-tune and evaluate
	modal run modal_app/finetune.py

steering:  ## activation steering at the decision position
	modal run experiments/interventions/steering.py::main

logit-margin:  ## logit-margin probe at the decision token
	modal run experiments/interventions/logit_margin.py::main

bfcl-run:  ## BFCL inference across the prompt library
	modal run experiments/external/bfcl_prompts.py::main

# --- aggregation ----------------------------------------------------------

analyze:  ## paired per-arm summary; EXP=prompt_variants
	$(PY) -m experiments.interventions.analyze $(EXP)

bfcl-score:  ## BFCL accuracy by model and variant
	$(PY) -m experiments.external.analyze_bfcl $(ARGS)

selection:  ## per-model prompt selection on the synthetic BFCL dev split
	$(PY) -m experiments.external.selection_experiment

cross-env:  ## compare selection across ScentBench and BFCL
	$(PY) -m experiments.external.cross_env_selection

heldout:  ## evaluate the frozen rule on the held-out live subsets
	$(PY) -m experiments.external.heldout_eval

withheld:  ## withheld-filter-argument probe -> withheld_stats.csv
	$(PY) experiments/verify_only/proto_withheld.py

# --- Apple Silicon cross-run ----------------------------------------------

mlx:  ## MLX run; MODEL=0.6B PRECISION=bf16 MLX_PER_LEVEL=10
	$(PY) -m scripts.run_mlx --model $(MODEL) --precision $(PRECISION) \
	  --per-level $(MLX_PER_LEVEL)

mlx-report:  ## summarise the MLX runs
	$(PY) -m scripts.mlx_analyze

# --- housekeeping ---------------------------------------------------------

clean:  ## remove caches and build artifacts
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf build dist *.egg-info
