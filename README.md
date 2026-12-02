# ScentBench — code

Code accompanying "Diagnosing Tool-Use Failures in Small Language Models: Separating the
Decision to Call from the Ability to Call" (Avinash Goutham Aluguvelly, IEEE ICICIP 2027).
DOI to be added when assigned.

ScentBench is a tool-use benchmark for small language-model agents: 320 templated
recommendation requests over a perfume catalog (40 per task level L1-L8, 280 satisfiable, 40
unsatisfiable), each solvable by a single correct filter call. The environment exposes search,
similarity and verification tools; the scorer separates *whether* a model decided to call a
tool from *whether* the call it made was usable, which is the paper's diagnostic triple:
invocation rate P(call), success given a call P(ok | call), and malformed-episode rate.

**This repository is code only.** It holds the environment, task generator, action parser,
validator, the Modal/vLLM run configurations, the intervention and external-benchmark
experiments, and a CPU-only scorer.

## Where the data is

The 320-task evaluation suite, the control system prompt and the seven prompt-sweep variants,
the tool schemas and action grammars (full-schema, loose, first-turn call-only), the generator
settings and steering split, the per-episode result CSVs behind the paper's tables, and five
representative episode traces are published as a **Hugging Face dataset**:

```
<HF_DATASET_ID>          # revision / git tag: icicip2027
```

> The dataset repository will change over time. The data the paper evaluated is the git tag
> `icicip2027`; cite and load that tag (`revision="icicip2027"`), not `main`.

That dataset is released under CC BY-NC-SA 4.0. Nothing in it is duplicated here.

```bash
# pulls the dataset files, including results/ and prompts/, at the evaluated revision
huggingface-cli download <HF_DATASET_ID> --repo-type dataset --revision icicip2027 \
  --local-dir hf_data
```

Several scripts here expect those files at repository-relative paths — `results/tasks.jsonl`,
`results/raw/<run>/all.csv`, `prompts/`, `schemas/`. Either copy the downloaded tree into the
repository root or pass explicit paths where a script accepts them.

## Install

```bash
pip install -e .                 # or: uv pip install -e .
pip install -e ".[local]"        # adds openai, for an OpenAI-compatible local server
```

Python >= 3.10. Dependencies are declared in `pyproject.toml`. There is no lockfile; the
versions that matter for reproduction are listed under "Versions" below.

## Run the scorer (no model, no GPU, no catalog)

`score_triple.py` recomputes the diagnostic triple from the per-episode CSVs. Standard library
only (tested with Python 3.9 and 3.13).

```bash
python score_triple.py --csv hf_data/results/raw/prompt_variants/all.csv
python score_triple.py --model 0.6B --no-levels          # uses the default file set
python score_triple.py --check-published                 # asserts the four published Qwen3-0.6B cells
```

It resolves its default file list relative to **its own directory** (`./results/raw/...`), so
the default invocations and `--check-published` require the Hugging Face dataset's `results/`
tree to sit next to `score_triple.py` at the repository root. Use `--csv` to point at the files
wherever you downloaded them. The script was not rewritten for this repository.

Definitions: invocation rate = share of episodes with `n_tool_calls > 0`; success given a call =
share of those episodes with `success == 1`; malformed rate = share of episodes with
`malformed_actions > 0`.

## Layout

| Path | What it is |
|---|---|
| `scentbench/` | the benchmark package: catalog loading and normalisation, constraint semantics, the tool environment (`tools.py`), task generator (`tasks.py`), action parser (`llm.py:parse_action`), agent loop (`agent.py`), scorer (`validator.py`), batched vLLM driver (`vllm_runner.py`), catalog audit (`data_audit.py`) |
| `score_triple.py` | CPU-only, standard-library scorer for the diagnostic triple |
| `modal_app/` | Modal + vLLM run configurations: main matrix (`scentbench_modal.py`), grammar/forcing arms (`constrained_tool.py`), single-episode diagnosis (`diagnose_tool.py`), LoRA fine-tuning and its evaluation (`finetune.py`) |
| `experiments/interventions/` | prompt sweep, grammar, forcing and thinking arms (`modal_interventions.py`), logit-margin probe (`logit_margin.py`), activation steering (`steering.py`), aggregation (`analyze.py`) |
| `experiments/external/` | BFCL transfer: `fetch_bfcl.sh`, inference (`bfcl_prompts.py`), scoring and selection analyses (`analyze_bfcl.py`, `selection_experiment.py`, `cross_env_selection.py`, `heldout_eval.py`) |
| `experiments/verify_only/` | withheld-filter-argument probe (`proto_withheld.py`) |
| `experiments/abstract_queries/` | a catalog-free abstract-query task prototype, kept because it shares `scentbench` primitives; not used by the ICICIP paper |
| `scripts/` | trace construction for fine-tuning (`make_traces.py`), Apple-Silicon MLX cross-run (`run_mlx.py`, `mlx_analyze.py`), environment self-check (`selfcheck.py`), row-level validator check (`validate_rows.py` with `validator_output_shape.json`) |

## Re-running model episodes

**Episodes cannot be re-run from this repository alone.** They need:

1. **The catalog** (not redistributed, see below).
2. **A GPU** — the code requests A10G for Qwen3-0.6B/1.7B/4B and L40S for 8B/14B (`GPU_FOR`).
3. **Modal** — your own account, plus volumes `scentbench-data` and `scentbench-hf-cache` and a
   secret named `huggingface` supplying `HF_TOKEN` for the gated Llama-3.2 and Gemma-3 weights.
   Only those names appear in the code; no credential values are included.
4. **vLLM `0.10.1.1`** — a hard pin. A floating pin broke runs; see the comments in
   `modal_app/scentbench_modal.py`.

```bash
python scripts/selfcheck.py                                     # environment + parser sanity (needs the catalog)
modal run modal_app/scentbench_modal.py                         # main matrix
modal run experiments/interventions/modal_interventions.py::main --exp prompt_variants --models "0.6B,1.7B"
```

### Determinism caveats

- **Set `PYTHONHASHSEED`.** `retrieve()` in `scentbench/agent.py` builds L5/L6 RAG queries from a
  Python set of note strings and ranks with `Counter.most_common`, so candidate lists depend on
  the process hash seed. The seed used for the published runs was not recorded.
- The task generator has the same dependency: `python -m scentbench.tasks --per-level 40 --seed 0`
  does **not** reproduce the published suite under any hash seed tried. Treat the dataset's
  `results/tasks.jsonl` as the authoritative artifact.
- Multi-turn runs are not bit-deterministic: up to 2.2 points of success spread across repeats
  of the Qwen3-0.6B prompt arms, 1.3-4.1 points on Llama-3.2-1B and Gemma-3-1B. Single-turn
  BFCL inference was bit-identical across repeats.

## Data not redistributed

### Perfume catalog (required to re-run anything that touches the environment)

Kaggle dataset `ledecanteur/fragrantica-perfumes`, a scrape of Fragrantica community data,
licensed **CC-BY-NC-SA-4.0**. It is not included here or in the Hugging Face dataset. Code reads
`data/raw/perfumes.csv`, or the path in the `SCENTBENCH_CSV` environment variable.

```bash
pip install kaggle        # Kaggle API credentials must be configured by you
kaggle datasets download -d ledecanteur/fragrantica-perfumes -p data/raw --unzip
shasum -a 256 data/raw/perfumes.csv      # sha256sum on Linux
```

The file used in the paper has SHA-256

```
cec1ea0b498853032bcf44d33ad52ac83e2ed2896b67d5a2765d90a0345cc055
```

and 131,930 perfumes. **The current Kaggle version will not match.** Version 3 (September 2026)
has 140,228 perfumes and changed the note columns to carry per-note weights
(`Bergamot:49|Lemon:5` instead of `Bergamot|Lemon`); `scentbench/normalize.py` expects the older
plain pipe-separated form. The file used predates v3 — it is v1 or v2, which of the two has this
digest has not been checked. Try `kaggle datasets download -d ledecanteur/fragrantica-perfumes -v 1`,
then `-v 2`, checking each against the digest; if neither matches, say so rather than using v3.

### BFCL (required only for the external-transfer experiments)

Berkeley Function-Calling Leaderboard v3 data, Apache-2.0, not redistributed. Fetch it with

```bash
bash experiments/external/fetch_bfcl.sh            # writes data/bfcl/
modal volume put scentbench-data data/bfcl /bfcl --force
```

The BFCL scorer in `experiments/external/` is a simplified reimplementation of the
abstract-syntax check; absolute accuracies are not leaderboard-comparable.

## Versions that matter

- vLLM `0.10.1.1` (hard pin), `transformers>=4.55,<5` (vLLM 0.10.1.1 needs >=4.55; 5.x breaks
  its tokenizer handling). The fine-tuning image pins `transformers==4.55.4` and `torch==2.7.1`;
  the steering and logit-margin images use `torch==2.8.0` with forward hooks in bfloat16.
- Python 3.11 in the Modal images (`debian_slim(python_version="3.11")`), pandas >=2.2, numpy >=1.26.
- Analysis-side runs used Python 3.13.5, pandas 3.0.5, numpy 2.5.2, matplotlib 3.11.1.
- `score_triple.py`: standard library only.
- Not recorded: exact installed versions of `torch`, vLLM's dependencies and the CUDA driver on
  the Modal workers.

## Limitations

1. One templated task suite over one catalog. Every satisfiable task is solved by a one-call
   oracle, and every unsatisfiable (L7) request ends with "If none exists, say so." — no
   satisfiable request does.
2. The validator checks catalog existence and constraint satisfaction. It does **not** check that
   a returned id actually appeared in a tool observation.
3. Raw turn text of the full-grammar arm was not saved, so the account of residual malformed
   episodes there rests on completion-token counts.
4. `experiments/interventions/analyze.py` reads `experiments/verify_only/withheld_stats.csv`,
   which is a run output and is not shipped; regenerate it with
   `python experiments/verify_only/proto_withheld.py` (needs the catalog).

## Licence

**Not assigned.** See `LICENSE_PENDING.md`. Until the author chooses a licence, nothing here is
offered under an open licence.

## Citation

`CITATION.cff` and `CITATION.bib`.

```bibtex
@inproceedings{aluguvelly2027diagnosing,
  author    = {Aluguvelly, Avinash Goutham},
  title     = {Diagnosing Tool-Use Failures in Small Language Models: Separating the Decision to Call from the Ability to Call},
  booktitle = {Proc. IEEE Int. Conf. Intelligent Control and Information Processing (ICICIP)},
  year      = {2027},
  publisher = {IEEE}
}
```
