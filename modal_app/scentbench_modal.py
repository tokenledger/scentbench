"""Modal app: SELF-CONTAINED offline batched ScentBench eval (no live server).

Each call loads one model in-process with vLLM, runs the whole task suite with
batched generation, returns metrics, and releases the GPU. Nothing is served.

Usage (from repo root):
  modal run modal_app/scentbench_modal.py::main --models "0.6B,1.7B,4B,8B,14B" --per-level 40
  modal run modal_app/scentbench_modal.py::main --smoke
"""
from __future__ import annotations

import time

import modal

APP = modal.App("scentbench")

# Qwen3 dense family (2025): a clean single-recipe size sweep that maps onto the
# handout's targets (0.6/1.7/4/8B) with 14B as a larger same-family control.
MODELS = {
    "0.6B": ("Qwen/Qwen3-0.6B", 0.60),
    "1.7B": ("Qwen/Qwen3-1.7B", 1.72),
    "4B": ("Qwen/Qwen3-4B", 4.02),
    "8B": ("Qwen/Qwen3-8B", 8.19),
    "14B": ("Qwen/Qwen3-14B", 14.77),
}
# GPU per model: keep small models on cheap GPUs; only the big ones need L40S.
GPU_FOR = {"0.6B": "A10G", "1.7B": "A10G", "4B": "A10G", "8B": "L40S", "14B": "L40S"}

# vLLM is hard-pinned. An open ">=0.8.5" floated to 0.28.0, which ships torch 2.13 +
# CUDA-13 wheels that shell out to nvcc at startup and die with
# "Could not find nvcc and default cuda_home='/usr/local/cuda' doesn't exist".
# Qwen3 support landed in vLLM 0.8.5; 0.10.x is a stable Qwen3-capable line whose
# torch 2.7/cu128 wheels are self-contained, so no CUDA toolkit is needed at runtime
# and the nvcc lookup never happens. That lets us stay on plain debian_slim (no
# devel base image, no CUDA_HOME, no .entrypoint([]) override).
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm==0.10.1.1",
        "pandas>=2.2",
        "numpy>=1.26",
        # Same failure class as the vllm pin above: an open ">=4.51" floated to
        # transformers 5.16.1, which dropped Tokenizer.all_special_tokens_extended.
        # vLLM 0.10.1.1 calls that attribute unconditionally in get_cached_tokenizer,
        # so loading any model died with
        # "AttributeError: Qwen2Tokenizer has no attribute all_special_tokens_extended".
        # vLLM 0.10.1.1 requires transformers>=4.55, so cap below the 5.x break.
        "transformers>=4.55,<5",
        "tqdm>=4.66",
        "huggingface_hub>=0.26",
        "hf_transfer>=0.1.6",  # legacy; superseded by the Xet fast path (env below)
    )
    .env({"SCENTBENCH_CSV": "/data/perfumes.csv", "VLLM_LOGGING_LEVEL": "WARNING",
          "TOKENIZERS_PARALLELISM": "false",
          # hf_transfer is deprecated/inert in current huggingface_hub (the smoke log
          # warns it "is not used anymore"); the Xet fast path is the live equivalent.
          "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("scentbench")
)

data_vol = modal.Volume.from_name("scentbench-data", create_if_missing=True)
cache_vol = modal.Volume.from_name("scentbench-hf-cache", create_if_missing=True)


def _subsample(tasks, per_level):
    if not per_level:
        return tasks
    from collections import defaultdict
    byl = defaultdict(list)
    for t in tasks:
        byl[t.level].append(t)
    return [t for lvl in sorted(byl) for t in byl[lvl][:per_level]]


@APP.function(image=image, volumes={"/data": data_vol, "/root/.cache/huggingface": cache_vol},
              timeout=60 * 90)  # 14B x tool runs up to 8 turns over 320 tasks; 45min overruns
def run_eval(model_slug: str, conditions: list[str], per_level: int = 40):
    from vllm import LLM, SamplingParams
    from scentbench.catalog import Catalog
    from scentbench.tasks import load_tasks
    from scentbench.vllm_runner import run_all

    hf_name, params_b = MODELS[model_slug]
    print(f"[{model_slug}] loading {hf_name} ...", flush=True)
    t_load = time.time()
    llm = LLM(model=hf_name, dtype="bfloat16", gpu_memory_utilization=0.90,
              max_model_len=8192, enforce_eager=True, disable_log_stats=True)
    sp = SamplingParams(temperature=0.0, max_tokens=512)
    load_s = time.time() - t_load

    cat = Catalog.load()
    tasks = _subsample(load_tasks("/data/tasks.jsonl"), per_level)
    print(f"[{model_slug}] loaded in {load_s:.0f}s. {len(tasks)} tasks x {conditions}", flush=True)

    t0 = time.time()
    # Qwen3 non-thinking mode: controlled comparison + meaningful accuracy-per-token.
    rows = run_all(llm, cat, tasks, conditions, model_slug, sp,
                   chat_template_kwargs={"enable_thinking": False})
    wall = time.time() - t0

    tot_ct = sum(m.completion_tokens for m in rows)
    out = []
    for m in rows:
        d = m.as_row()
        d["params_b"] = params_b
        d["weight_gb"] = round(params_b * 2, 2)
        d["gpu"] = GPU_FOR.get(model_slug, "L40S")
        out.append(d)
    print(f"[{model_slug}] eval {wall:.0f}s, gen_tokens={tot_ct}, tok/s={tot_ct/max(wall,1):.0f}", flush=True)
    return {"model": model_slug, "hf_name": hf_name, "params_b": params_b,
            "load_s": load_s, "wall_s": wall, "gen_tokens": tot_ct, "rows": out}


@APP.local_entrypoint()
def main(models: str = "0.6B,1.7B,4B,8B,14B", conditions: str = "parametric,rag,tool",
         per_level: int = 40, smoke: bool = False, out_dir: str = "results/raw"):
    """--out-dir redirects the CSVs so a partial re-run (e.g. rag only) cannot
    clobber the published full-matrix files in results/raw/."""
    import pandas as pd
    from pathlib import Path

    if smoke:
        models, conditions, per_level = "0.6B", "parametric,rag,tool", 3

    model_list = [m.strip() for m in models.split(",") if m.strip()]
    cond_list = [c.strip() for c in conditions.split(",") if c.strip()]
    print(f"Self-contained runs: {model_list} x {cond_list} @ {per_level}/level")

    handles = {}
    for m in model_list:
        fn = run_eval.with_options(gpu=GPU_FOR.get(m, "L40S"))
        handles[m] = fn.spawn(m, cond_list, per_level)

    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    frames, summary = [], []
    for m, h in handles.items():
        res = h.get()
        df = pd.DataFrame(res["rows"])
        df.to_csv(out / f"{m}.csv", index=False)
        frames.append(df)
        summary.append({"model": m, "params_b": res["params_b"], "load_s": round(res["load_s"]),
                        "wall_s": round(res["wall_s"]), "gen_tokens": res["gen_tokens"]})
        print(f"saved {out}/{m}.csv ({len(df)} rows) load={res['load_s']:.0f}s eval={res['wall_s']:.0f}s")

    if frames:
        full = pd.concat(frames, ignore_index=True)
        full.to_csv(out / "all.csv", index=False)
        print("\n=== success by model x condition ===")
        print(full.groupby(["model", "condition"])['success'].mean().unstack().round(3))
        print("\n=== summary ===")
        print(pd.DataFrame(summary).to_string(index=False))
        print(f"\nsaved {out}/all.csv")
