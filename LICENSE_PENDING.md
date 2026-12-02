# Licence: not yet assigned

No licence has been chosen for this repository. Until the author assigns one, nothing here is
offered under an open licence. Facts the choice has to account for:

- **Code only.** This repository contains source code: the `scentbench` package, the Modal/vLLM
  run configurations, the experiment drivers and `score_triple.py`. No catalog data, no task
  files, no per-episode results and no traces are included.
- **Upstream catalog.** The Kaggle dataset `ledecanteur/fragrantica-perfumes` (a scrape of
  Fragrantica community data) is CC-BY-NC-SA-4.0. The catalog is not included or redistributed,
  but the environment, task generator and validator are written against it.
- **Derived data lives elsewhere.** The evaluation suite, prompts, schemas, per-episode result
  CSVs and traces are published as a separate Hugging Face dataset under CC BY-NC-SA 4.0
  (share-alike, non-commercial, attribution to the upstream Kaggle dataset and Fragrantica),
  because they embed catalog integer ids, short perfume names and brands. A licence chosen for
  this code does not change that dataset's terms.
- **Third-party material reachable from this code.** BFCL data (Apache-2.0) is fetched, not
  vendored, by `experiments/external/fetch_bfcl.sh`. Model outputs the code produces come from
  Qwen3, Llama-3.2, Gemma-3 and SmolLM2, whose own licences or use terms may apply to outputs or
  derivatives.
- **Prior statement.** An earlier release of a different task suite from the same project stated
  that three modules copied from it (`catalog.py`, `constraints.py`, `normalize.py`) are MIT.
  That is not a licence grant for this repository as a whole, and the versions here are not
  necessarily identical.

A licence must be chosen before this repository is made public.
