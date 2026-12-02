# ScentBench — code

Code accompanying "Diagnosing Tool-Use Failures in Small Language Models: Separating the
Decision to Call from the Ability to Call" (Avinash Goutham Aluguvelly, IEEE ICICIP 2027).

ScentBench is a tool-use benchmark for small language-model agents: 320 templated
recommendation requests over a perfume catalog (40 per level L1–L8; 280 satisfiable, 40
unsatisfiable), each solvable by a single correct filter call. The environment exposes search,
similarity and verification tools. The scorer separates whether a model decided to call a tool
from whether the call it made was usable — the diagnostic triple of invocation rate P(call),
success given a call P(ok | call), and malformed-episode rate.

This repository holds code only: the environment, task generator, action parser, validator, the
Modal/vLLM run configurations, the intervention and external-benchmark experiments, and a
CPU-only scorer. `make help` lists every target.

## Data

Tasks, prompts, tool schemas, action grammars, per-episode result CSVs and episode traces are
published as a Hugging Face dataset, under CC BY-NC-SA 4.0:

    https://huggingface.co/datasets/tokenledger/scentbench

The dataset will change over time. The evaluated data is the tag `icicip2027`; load that tag
(`revision="icicip2027"`), not `main`.

```bash
make data
```

This downloads the tag into `hf_data/` and links `results/`, `prompts/`, `schemas/`, `tasks/`
and `traces/` into the repository root, where the scripts expect them. Existing directories are
left untouched.

Two inputs are not redistributed and must be fetched separately:

```bash
make catalog         # Kaggle perfume catalog, CC-BY-NC-SA-4.0; needs Kaggle credentials
make catalog-verify  # check against the digest used in the paper
make bfcl            # BFCL v3 subsets, Apache-2.0
```

The catalog is Kaggle `ledecanteur/fragrantica-perfumes`, a scrape of Fragrantica community
data. Code reads `data/raw/perfumes.csv`, or the path in `SCENTBENCH_CSV`. The file used in the
paper has SHA-256 `cec1ea0b498853032bcf44d33ad52ac83e2ed2896b67d5a2765d90a0345cc055` and
131,930 perfumes.

The current Kaggle version does not match. Version 3 (September 2026) has 140,228 perfumes and
changed the note columns to carry per-note weights (`Bergamot:49|Lemon:5` instead of
`Bergamot|Lemon`); `scentbench/normalize.py` expects the older pipe-separated form. The file
used predates v3; which of v1 and v2 carries this digest has not been established. Download
each with `kaggle datasets download -d ledecanteur/fragrantica-perfumes -v 1` and check it
against the digest.

The BFCL scorer in `experiments/external/` is a simplified reimplementation of the
abstract-syntax check; absolute accuracies are not leaderboard-comparable.

## Install

```bash
make install        # editable install
make install-local  # also installs openai, for an OpenAI-compatible local server
```

Python >= 3.10; dependencies in `pyproject.toml`. There is no lockfile — see Versions.

## Reproduce without a GPU

`score_triple.py` recomputes the diagnostic triple from the per-episode CSVs. Standard library
only, tested with Python 3.9 and 3.13.

```bash
make check-published                              # assert the four published Qwen3-0.6B cells
make score                                        # every model and arm, with per-level tables
make score ARGS='--csv hf_data/results/raw/prompt_variants/all.csv'
```

The default file set resolves relative to `score_triple.py`'s own directory, so `make data` must
have run first. `--csv` takes explicit paths instead.

Definitions: invocation rate is the share of episodes with `n_tool_calls > 0`; success given a
call is the share of those with `success == 1`; malformed rate is the share with
`malformed_actions > 0`.

Aggregation targets for the saved CSVs:

```bash
make analyze EXP=prompt_variants   # paired per-arm summary with exact McNemar tests
make bfcl-score                    # BFCL accuracy by model and prompt variant
make selection                     # per-model prompt selection on the synthetic BFCL dev split
make cross-env                     # selection compared across ScentBench and BFCL
make heldout                       # the frozen rule on the held-out live subsets
```

## Re-run model episodes

Episodes cannot be re-run from this repository alone. They need the catalog, a GPU (A10G for
Qwen3-0.6B/1.7B/4B, L40S for 8B/14B, per `GPU_FOR`), a Modal account with volumes
`scentbench-data` and `scentbench-hf-cache` and a secret named `huggingface` supplying
`HF_TOKEN` for the gated Llama-3.2 and Gemma-3 weights, and vLLM `0.10.1.1`. Only those names
appear in the code; no credential values are included.

```bash
make selfcheck                     # environment and parser sanity (needs the catalog)
make matrix MODELS=0.6B,1.7B       # main model x condition matrix
make prompt-variants               # system-prompt robustness sweep
make forced-first                  # forced first call and call-only grammar arms
make verify-only                   # schema / prompt / environment variant
make thinking                      # reasoning-mode arm
make constrained                   # grammar-constrained decoding arms
make finetune                      # LoRA fine-tune and evaluate
make steering                      # activation steering at the decision position
make logit-margin                  # logit-margin probe at the decision token
make bfcl-run                      # BFCL inference across the prompt library
make mlx MODEL=0.6B PRECISION=bf16 # Apple Silicon cross-run
```

`MODELS` and `PER_LEVEL` override the defaults on any Modal target.

### Determinism

- Set `PYTHONHASHSEED`. `retrieve()` in `scentbench/agent.py` builds L5/L6 RAG queries from a
  Python set of note strings and ranks with `Counter.most_common`, so candidate lists depend on
  the process hash seed. The seed used for the published runs was not recorded.
- `make tasks` does not reproduce the published suite under any hash seed tried. The dataset's
  `results/tasks.jsonl` is the authoritative task artifact.
- Multi-turn runs are not bit-deterministic: up to 2.2 points of success spread across repeats
  of the Qwen3-0.6B prompt arms, 1.3–4.1 points on Llama-3.2-1B and Gemma-3-1B. Single-turn
  BFCL inference was bit-identical across repeats.

## Layout

| Path | Contents |
|---|---|
| `scentbench/` | catalog loading and normalisation, constraint semantics, the tool environment (`tools.py`), task generator (`tasks.py`), action parser (`llm.py:parse_action`), agent loop (`agent.py`), scorer (`validator.py`), batched vLLM driver (`vllm_runner.py`), catalog audit (`data_audit.py`) |
| `score_triple.py` | CPU-only, standard-library scorer for the diagnostic triple |
| `modal_app/` | Modal + vLLM run configurations: main matrix (`scentbench_modal.py`), grammar and forcing arms (`constrained_tool.py`), single-episode diagnosis (`diagnose_tool.py`), LoRA fine-tuning and its evaluation (`finetune.py`) |
| `experiments/interventions/` | prompt sweep, grammar, forcing and thinking arms (`modal_interventions.py`), logit-margin probe (`logit_margin.py`), activation steering (`steering.py`), aggregation (`analyze.py`) |
| `experiments/external/` | BFCL transfer: `fetch_bfcl.sh`, inference (`bfcl_prompts.py`), scoring and selection (`analyze_bfcl.py`, `selection_experiment.py`, `cross_env_selection.py`, `heldout_eval.py`) |
| `experiments/verify_only/` | withheld-filter-argument probe (`proto_withheld.py`) |
| `experiments/abstract_queries/` | catalog-free abstract-query task prototype; shares the `scentbench` primitives, not used by the ICICIP paper |
| `scripts/` | trace construction for fine-tuning (`make_traces.py`), Apple Silicon MLX cross-run (`run_mlx.py`, `mlx_analyze.py`), environment self-check (`selfcheck.py`), row-level validator check (`validate_rows.py`) |
| `Makefile` | every command in this README |

## Versions

- vLLM `0.10.1.1`, a hard pin. `transformers>=4.55,<5`: vLLM 0.10.1.1 requires >= 4.55, and 5.x
  breaks its tokenizer handling. The fine-tuning image pins `transformers==4.55.4` and
  `torch==2.7.1`; the steering and logit-margin images use `torch==2.8.0` with forward hooks in
  bfloat16.
- Python 3.11 in the Modal images (`debian_slim(python_version="3.11")`), pandas >= 2.2,
  numpy >= 1.26.
- Analysis-side runs used Python 3.13.5, pandas 3.0.5, numpy 2.5.2, matplotlib 3.11.1.
- Not recorded: the exact installed versions of torch, vLLM's dependencies, and the CUDA driver
  on the Modal workers.

## Limitations

1. One templated task suite over one catalog. Every satisfiable task is solved by a one-call
   oracle, and every unsatisfiable (L7) request ends with "If none exists, say so." — no
   satisfiable request does.
2. The validator checks catalog existence and constraint satisfaction. It does not check that a
   returned id actually appeared in a tool observation.
3. Raw turn text of the full-grammar arm was not saved, so the account of residual malformed
   episodes there rests on completion-token counts.
4. `make analyze EXP=verify_only` reads `experiments/verify_only/withheld_stats.csv`, a run
   output that is not shipped. Regenerate it with `make withheld` (needs the catalog).

## Licence

Not assigned. See `LICENSE_PENDING.md`. Nothing here is offered under an open licence until the
author chooses one.

## Citation

See `CITATION.cff` and `CITATION.bib`.

```bibtex
@inproceedings{aluguvelly2027diagnosing,
  author    = {Aluguvelly, Avinash Goutham},
  title     = {Diagnosing Tool-Use Failures in Small Language Models: Separating the Decision to Call from the Ability to Call},
  booktitle = {Proc. IEEE Int. Conf. Intelligent Control and Information Processing (ICICIP)},
  year      = {2027},
  publisher = {IEEE}
}
```
