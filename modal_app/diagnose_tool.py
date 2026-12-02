"""Diagnostic: capture RAW generations for the TOOL condition on Qwen3-0.6B.

Question this answers: is the tool condition's near-zero success + huge
malformed_actions count (a) a genuine tool-orchestration failure of a 0.6B model,
or (b) a measurement artifact of our JSON action format vs Qwen3's preferred
output shape?

The result CSVs store metrics only, so we must re-run and keep the text. This is
a read-only observer: it mirrors `scentbench.vllm_runner.run_tool_batch` exactly
(same prompts, same parser, same tool env, same sampling) and additionally
records, for every turn of every episode, the raw generated text and what
`parse_action` made of it.

Usage (from repo root):
  modal run modal_app/diagnose_tool.py::main
  modal run modal_app/diagnose_tool.py::main --per-level 3
  modal run modal_app/diagnose_tool.py::main --model-slug 1.7B --hf-name Qwen/Qwen3-1.7B
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import modal

APP = modal.App("scentbench-diagnose")

MODEL_SLUG = "0.6B"          # default; override with --model-slug / --hf-name
HF_NAME = "Qwen/Qwen3-0.6B"
GPU = "A10G"                 # all diagnostic models so far are <=2B

# --- image: byte-for-byte the same build as modal_app/scentbench_modal.py -----
# (copied rather than imported so `modal run` on this file is self-contained and
# does not depend on modal_app/ being an importable package)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm==0.10.1.1",
        "pandas>=2.2",
        "numpy>=1.26",
        "transformers>=4.55,<5",
        "tqdm>=4.66",
        "huggingface_hub>=0.26",
        "hf_transfer>=0.1.6",
    )
    .env({"SCENTBENCH_CSV": "/data/perfumes.csv", "VLLM_LOGGING_LEVEL": "WARNING",
          "TOKENIZERS_PARALLELISM": "false",
          "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("scentbench")
)

data_vol = modal.Volume.from_name("scentbench-data", create_if_missing=True)
cache_vol = modal.Volume.from_name("scentbench-hf-cache", create_if_missing=True)


def _subsample(tasks, per_level):
    """Identical to scentbench_modal._subsample so we see the same 24 tasks."""
    if not per_level:
        return tasks
    from collections import defaultdict
    byl = defaultdict(list)
    for t in tasks:
        byl[t.level].append(t)
    return [t for lvl in sorted(byl) for t in byl[lvl][:per_level]]


@APP.function(image=image, volumes={"/data": data_vol, "/root/.cache/huggingface": cache_vol},
              gpu=GPU, timeout=60 * 45)
def diagnose(per_level: int = 3, max_turns: int = 8,
             model_slug: str = MODEL_SLUG, hf_name: str = HF_NAME):
    from vllm import LLM, SamplingParams
    from scentbench.catalog import Catalog
    from scentbench.tasks import load_tasks
    from scentbench.agent import build_tool_messages, _truncate
    from scentbench.llm import parse_action
    from scentbench.tools import ToolEnv
    from scentbench.validator import score

    print(f"[diag] loading {hf_name} (slug={model_slug}) ...", flush=True)
    t_load = time.time()
    llm = LLM(model=hf_name, dtype="bfloat16", gpu_memory_utilization=0.90,
              max_model_len=8192, enforce_eager=True, disable_log_stats=True)
    sp = SamplingParams(temperature=0.0, max_tokens=512)
    ctk = {"enable_thinking": False}
    print(f"[diag] loaded in {time.time() - t_load:.0f}s", flush=True)

    cat = Catalog.load()
    tasks = _subsample(load_tasks("/data/tasks.jsonl"), per_level)
    print(f"[diag] {len(tasks)} tasks, tool condition only, max_turns={max_turns}", flush=True)

    # episode state (mirrors vllm_runner._Ep)
    eps = []
    for t in tasks:
        eps.append({
            "task_id": t.id, "level": t.level, "kind": t.kind, "prompt": t.prompt,
            "task": t, "env": ToolEnv(cat), "messages": build_tool_messages(t),
            "done": False, "answer": {"action": "final_answer", "perfumes": []},
            "turns": 0, "malformed": 0, "pt": 0, "ct": 0, "log": [],
        })

    t0 = time.time()
    for turn in range(max_turns):
        active = [e for e in eps if not e["done"]]
        if not active:
            break
        outs = llm.chat([e["messages"] for e in active], sampling_params=sp,
                        use_tqdm=False, chat_template_kwargs=ctk)
        for e, o in zip(active, outs):
            text = o.outputs[0].text or ""
            n_ct = len(o.outputs[0].token_ids)
            finish = getattr(o.outputs[0], "finish_reason", None)
            e["pt"] += len(o.prompt_token_ids)
            e["ct"] += n_ct
            e["turns"] += 1

            act = parse_action(text)
            rec = {
                "turn": turn + 1,
                "raw_text": text,
                "completion_tokens": n_ct,
                "finish_reason": finish,
                "truncated_at_cap": bool(finish == "length" or n_ct >= 512),
                "parsed": act,
                "parsed_action": (act or {}).get("action"),  # None / call_tool / final_answer / abstain
            }

            if act is None:
                e["malformed"] += 1
                e["messages"].append({"role": "assistant", "content": text})
                e["messages"].append({"role": "user", "content": "Invalid format. Reply with exactly one JSON action object."})
                e["log"].append(rec)
                continue
            if act["action"] == "call_tool":
                obs = e["env"].call(act.get("tool", ""), act.get("args", {}))
                rec["tool_observation_head"] = json.dumps(obs)[:400]
                e["messages"].append({"role": "assistant", "content": text})
                e["messages"].append({"role": "user", "content": _truncate("OBSERVATION: " + json.dumps(obs))})
                e["log"].append(rec)
                continue
            e["answer"] = act
            e["done"] = True
            e["log"].append(rec)
    wall = time.time() - t0
    print(f"[diag] {wall:.0f}s of generation", flush=True)

    episodes = []
    for e in eps:
        try:
            m = score(cat, e["task"], e["answer"], condition="tool", model=model_slug,
                      env=e["env"], n_turns=e["turns"], malformed=e["malformed"],
                      prompt_tokens=e["pt"], completion_tokens=e["ct"])
            row = m.as_row()
        except Exception as ex:  # never lose the raw text to a scoring bug
            row = {"score_error": f"{type(ex).__name__}: {ex}"}
        episodes.append({
            "task_id": e["task_id"], "level": e["level"], "kind": e["kind"],
            "prompt": e["prompt"],
            "n_turns": e["turns"], "malformed": e["malformed"],
            "tool_calls": e["env"].call_names(),
            "final_answer": e["answer"],
            "metrics": row,
            "turns": e["log"],
        })

    n_malformed = sum(e["malformed"] for e in episodes if isinstance(e["malformed"], int))
    print(f"[diag] episodes={len(episodes)} malformed_total={n_malformed}", flush=True)
    return {"model": model_slug, "hf_name": hf_name, "n_tasks": len(tasks),
            "max_turns": max_turns, "wall_s": wall, "episodes": episodes}


@APP.local_entrypoint()
def main(per_level: int = 3, max_turns: int = 8,
         model_slug: str = MODEL_SLUG, hf_name: str = HF_NAME, out_path: str = ""):
    res = diagnose.remote(per_level, max_turns, model_slug, hf_name)
    suffix = "" if model_slug == "0.6B" else f"_{model_slug}"
    out = Path(out_path or f"results/diagnostic_tool_raw{suffix}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str))
    print(f"saved {out} ({out.stat().st_size} bytes, {len(res['episodes'])} episodes)")

    # quick turn-1 breakdown so the log alone tells the headline
    from collections import Counter
    c = Counter()
    for e in res["episodes"]:
        t1 = e["turns"][0] if e["turns"] else None
        c[(t1 or {}).get("parsed_action") or "UNPARSED"] += 1
    print("turn-1 breakdown:", dict(c))
    print("episodes with >=1 tool call:",
          sum(1 for e in res["episodes"] if e["tool_calls"]), "/", len(res["episodes"]))
