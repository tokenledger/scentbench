"""Constrained-decoding ablation of the TOOL condition (grammar-guided JSON).

Question this answers: is the "orchestration threshold" (0.6B 14.7% vs 1.7B 70.0%
tool success) a real capability boundary, or an artifact of *unconstrained* JSON
decoding? Qwen3-0.6B emits zero tool calls in 79.1% of tool episodes and
degenerates from turn 2 onward into repetition loops that run to the 512-token
cap. If the failure is purely one of emitting well-formed JSON, forcing
well-formed JSON with vLLM's structured-output support should dissolve the gap.

This file is a *read-only observer* with respect to the rest of the codebase:
nothing under `scentbench/` is modified or monkeypatched. The multi-turn loop
below is a line-for-line mirror of `scentbench.vllm_runner.run_tool_batch` --
same prompt builders (`build_tool_messages`), same parser (`parse_action`), same
tool env, same observation truncation, same scorer, same max_turns=8, same
greedy T=0 / max_tokens=512 / max_model_len=8192 / enforce_eager / bf16 /
enable_thinking=False. The ONLY difference is that `SamplingParams` carries a
`guided_decoding` JSON schema.

WHAT THE GRAMMAR ENFORCES (and nothing more)
--------------------------------------------
The schema is generated mechanically from `scentbench.tools.TOOL_SCHEMAS` -- the
exact same source that renders the tool documentation inside `TOOL_SYS`. It is
the union of the three legal protocol actions:

    {"action":"call_tool","tool":<one of the 4 tool names>,"args":{...}}
    {"action":"final_answer","perfumes":[{"id":<int>}, ...]}
    {"action":"abstain","reason":"<string>"}

It does NOT: pick a tool, pick an argument set, constrain any note/accord/id
*value*, bound the number of returned perfumes, or inject any catalog knowledge.
Argument objects are constrained only to their already-declared JSON types and
already-declared enums (the same enums spelled out verbatim in the prompt).
Free-text/opaque fields (`required_notes`, `excluded_notes`, `required_accords`,
`excluded_accords`, `reason`, and `validate`'s nested `constraints` object in
`loose` mode) stay unconstrained strings/objects.

Modes:
  full  : per-tool `args` schemas (declared types + declared enums). This is the
          strongest form of the reviewer's objection -- standard constrained
          function calling.
  loose : `args` is any JSON object; only `action` + `tool` name are constrained.
  flat  : single object, `action` enum + all optional keys (fallback if the
          grammar backend cannot compile `anyOf`).

Usage (from repo root):
  modal run modal_app/constrained_tool.py::probe_main
  modal run modal_app/constrained_tool.py::main --models "0.6B,1.7B,4B" --per-level 40
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import modal

APP = modal.App("scentbench-constrained")

MODELS = {
    "0.6B": ("Qwen/Qwen3-0.6B", 0.60),
    "1.7B": ("Qwen/Qwen3-1.7B", 1.72),
    "4B": ("Qwen/Qwen3-4B", 4.02),
    "8B": ("Qwen/Qwen3-8B", 8.19),
    "14B": ("Qwen/Qwen3-14B", 14.77),
}
GPU_FOR = {"0.6B": "A10G", "1.7B": "A10G", "4B": "A10G", "8B": "L40S", "14B": "L40S"}

# --- image: byte-for-byte the same build as modal_app/scentbench_modal.py -----
# Copied (not imported) so `modal run` on this file is self-contained. DO NOT
# float any pin: vllm>=0.8.5 floated to 0.28.0 (nvcc at import) and
# transformers>=4.51 floated to 5.16.1 (broke vLLM get_cached_tokenizer).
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
    """Identical to scentbench_modal._subsample so subsets line up exactly."""
    if not per_level:
        return tasks
    from collections import defaultdict
    byl = defaultdict(list)
    for t in tasks:
        byl[t.level].append(t)
    return [t for lvl in sorted(byl) for t in byl[lvl][:per_level]]


# --------------------------------------------------------------------------
# Schema construction -- mechanically derived from the declared tool specs.
# --------------------------------------------------------------------------
def _strip_docs(node):
    """Drop `description`/`title` keys (pure documentation) from a JSON schema."""
    if isinstance(node, dict):
        return {k: _strip_docs(v) for k, v in node.items() if k not in ("description", "title")}
    if isinstance(node, list):
        return [_strip_docs(v) for v in node]
    return node


def build_action_schema(mode: str = "full") -> dict:
    """Union of the three legal actions in `scentbench.agent.PROTOCOL`.

    `mode` only changes how much of the *already declared* argument spec is
    handed to the grammar. No task knowledge is introduced in any mode.
    """
    from scentbench.tools import TOOL_SCHEMAS, TOOL_NAMES

    final_answer = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["final_answer"]},
            # No minItems/maxItems: the model stays free to answer with zero,
            # one, or many ids (zero == the abstain-equivalent the scorer reads).
            "perfumes": {
                "type": "array",
                "items": {"type": "object",
                          "properties": {"id": {"type": "integer"}},
                          "required": ["id"]},
            },
        },
        "required": ["action", "perfumes"],
    }
    abstain = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["abstain"]},
            "reason": {"type": "string"},
        },
        "required": ["action", "reason"],
    }

    if mode == "flat":
        return {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["call_tool", "final_answer", "abstain"]},
                "tool": {"type": "string", "enum": list(TOOL_NAMES)},
                "args": {"type": "object"},
                "perfumes": final_answer["properties"]["perfumes"],
                "reason": {"type": "string"},
            },
            "required": ["action"],
        }

    if mode == "loose":
        call_branches = [{
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["call_tool"]},
                "tool": {"type": "string", "enum": list(TOOL_NAMES)},
                "args": {"type": "object"},
            },
            "required": ["action", "tool", "args"],
        }]
    else:  # "full": per-tool argument schemas, verbatim from TOOL_SCHEMAS
        call_branches = []
        for t in TOOL_SCHEMAS:
            f = t["function"]
            params = _strip_docs(copy.deepcopy(f["parameters"]))
            params.setdefault("type", "object")
            call_branches.append({
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["call_tool"]},
                    "tool": {"type": "string", "enum": [f["name"]]},
                    "args": params,
                },
                "required": ["action", "tool", "args"],
            })

    return {"anyOf": call_branches + [final_answer, abstain]}


def build_call_only_schema(mode: str = "full") -> dict:
    """SCAFFOLDING DIAGNOSTIC -- not a constrained-decoding condition.

    The `call_tool` branches only, i.e. the model is *forced* to make some tool
    call. This deliberately encodes policy ("you must use a tool"), which the
    headline grammar deliberately does not, so it can never be reported as
    "constrained decoding". Its only job is to split the observed threshold into
    two mechanisms: failure to *decide* to call a tool, vs. inability to choose
    a call and use its result. Turn 1 only; turns 2..8 use the normal union
    grammar, so nothing about the rest of the episode is scaffolded. The tool
    and all argument values remain entirely the model's choice.
    """
    full = build_action_schema(mode)
    branches = [b for b in full["anyOf"]
                if b["properties"]["action"]["enum"] == ["call_tool"]]
    return {"anyOf": branches} if len(branches) > 1 else branches[0]


# --------------------------------------------------------------------------
# SamplingParams with structured output -- API discovered, not guessed.
# --------------------------------------------------------------------------
def guided_api_report() -> dict:
    """Introspect the installed vLLM's structured-output API surface."""
    import vllm
    rep = {"vllm_version": getattr(vllm, "__version__", "?")}
    try:
        from vllm.sampling_params import GuidedDecodingParams
        rep["GuidedDecodingParams"] = sorted(GuidedDecodingParams.__dataclass_fields__)
    except Exception as e:
        rep["GuidedDecodingParams"] = f"unavailable: {type(e).__name__}: {e}"
    try:
        from vllm.sampling_params import StructuredOutputsParams  # 0.11+
        rep["StructuredOutputsParams"] = sorted(StructuredOutputsParams.__dataclass_fields__)
    except Exception:
        rep["StructuredOutputsParams"] = "unavailable"
    try:
        from vllm import SamplingParams
        rep["SamplingParams_fields"] = sorted(SamplingParams.__struct_fields__) \
            if hasattr(SamplingParams, "__struct_fields__") else sorted(SamplingParams.__dataclass_fields__)
    except Exception as e:
        rep["SamplingParams_fields"] = f"{type(e).__name__}: {e}"
    return rep


def make_sampling_params(schema: dict | None, *, disable_ws: bool = False,
                         backend: str = "", max_tokens: int = 512):
    """Greedy SamplingParams, optionally carrying a guided-JSON constraint.

    Everything except `guided_decoding` matches the unconstrained runs exactly.
    """
    from vllm import SamplingParams
    base = dict(temperature=0.0, max_tokens=max_tokens)
    if schema is None:
        return SamplingParams(**base)

    from vllm.sampling_params import GuidedDecodingParams
    fields = set(GuidedDecodingParams.__dataclass_fields__)
    gkw: dict = {"json": schema}
    if backend and "backend" in fields:
        gkw["backend"] = backend
    if disable_ws and "disable_any_whitespace" in fields:
        gkw["disable_any_whitespace"] = True
    return SamplingParams(**base, guided_decoding=GuidedDecodingParams(**gkw))


# --------------------------------------------------------------------------
# Multi-turn tool loop -- mirrors scentbench.vllm_runner.run_tool_batch.
# --------------------------------------------------------------------------
def run_constrained_tool_batch(llm, cat, tasks, sp, max_turns=8, ctk=None, n_raw=16,
                               sp_first=None):
    """Returns (rows, diag). `rows` are EpisodeMetrics, exactly as run_tool_batch.

    `sp_first` (optional) overrides the sampling params for turn 1 only. It is
    used ONLY by the `forced_first_call` scaffolding diagnostic, which is not
    part of the constrained-decoding result: see build_call_only_schema.
    """
    from scentbench.agent import build_tool_messages, _truncate
    from scentbench.llm import parse_action
    from scentbench.tools import ToolEnv
    from scentbench.validator import score

    eps = []
    for t in tasks:
        eps.append({"task": t, "env": ToolEnv(cat), "messages": build_tool_messages(t),
                    "done": False, "answer": {"action": "final_answer", "perfumes": []},
                    "turns": 0, "malformed": 0, "pt": 0, "ct": 0, "log": []})

    cap_hits = 0
    turn_gens = 0
    finish_reasons: dict = {}
    turn_action_counts: list = []  # per turn index: {action: n}

    for turn in range(max_turns):
        active = [e for e in eps if not e["done"]]
        if not active:
            break
        sp_turn = sp_first if (turn == 0 and sp_first is not None) else sp
        outs = llm.chat([e["messages"] for e in active], sampling_params=sp_turn,
                        use_tqdm=False, **({"chat_template_kwargs": ctk} if ctk else {}))
        counts: dict = {}
        for e, o in zip(active, outs):
            text = o.outputs[0].text or ""
            n_ct = len(o.outputs[0].token_ids)
            finish = getattr(o.outputs[0], "finish_reason", None)
            e["pt"] += len(o.prompt_token_ids)
            e["ct"] += n_ct
            e["turns"] += 1
            turn_gens += 1
            finish_reasons[str(finish)] = finish_reasons.get(str(finish), 0) + 1
            if finish == "length" or n_ct >= 512:
                cap_hits += 1

            act = parse_action(text)
            key = (act or {}).get("action") or "UNPARSED"
            counts[key] = counts.get(key, 0) + 1
            rec = {"turn": turn + 1, "raw_text": text[:1200], "completion_tokens": n_ct,
                   "finish_reason": finish, "parsed_action": (act or {}).get("action")}

            if act is None:
                e["malformed"] += 1
                e["messages"].append({"role": "assistant", "content": text})
                e["messages"].append({"role": "user", "content": "Invalid format. Reply with exactly one JSON action object."})
                e["log"].append(rec)
                continue
            if act["action"] == "call_tool":
                obs = e["env"].call(act.get("tool", ""), act.get("args", {}))
                rec["tool"] = act.get("tool")
                rec["obs_head"] = json.dumps(obs)[:300]
                e["messages"].append({"role": "assistant", "content": text})
                e["messages"].append({"role": "user", "content": _truncate("OBSERVATION: " + json.dumps(obs))})
                e["log"].append(rec)
                continue
            e["answer"] = act
            e["done"] = True
            e["log"].append(rec)
        turn_action_counts.append(counts)

    rows = []
    for e in eps:
        rows.append(score(cat, e["task"], e["answer"], condition="tool", model=None,
                          env=e["env"], n_turns=e["turns"], malformed=e["malformed"],
                          prompt_tokens=e["pt"], completion_tokens=e["ct"]))
    diag = {
        "n_generations": turn_gens,
        "cap_hits": cap_hits,
        "cap_hit_rate": round(cap_hits / max(turn_gens, 1), 4),
        "finish_reasons": finish_reasons,
        "turn_action_counts": turn_action_counts,
        # Strided so the sample spans all 8 levels, not just L1.
        "raw_sample": [{"task_id": e["task"].id, "level": e["task"].level,
                        "tool_calls": e["env"].call_names(),
                        "final_answer": e["answer"], "turns": e["log"]}
                       for e in eps[::max(1, len(eps) // max(n_raw, 1))][:n_raw]],
    }
    return rows, diag


def _summarize(rows) -> dict:
    n = max(len(rows), 1)
    return {
        "n": len(rows),
        "success": round(sum(r.success for r in rows) / n, 4),
        "malformed_per_ep": round(sum(r.malformed_actions for r in rows) / n, 4),
        "zero_call_pct": round(sum(1 for r in rows if r.n_tool_calls == 0) / n, 4),
        "mean_tool_calls": round(sum(r.n_tool_calls for r in rows) / n, 4),
        "mean_turns": round(sum(r.n_turns for r in rows) / n, 4),
        "mean_completion_tokens": round(sum(r.completion_tokens for r in rows) / n, 2),
        "abstained": round(sum(r.abstained for r in rows) / n, 4),
    }


# --------------------------------------------------------------------------
# Modal functions
# --------------------------------------------------------------------------
@APP.function(image=image, volumes={"/data": data_vol, "/root/.cache/huggingface": cache_vol},
              gpu="A10G", timeout=60 * 60)
def probe(per_level: int = 5, model_slug: str = "0.6B"):
    """One-container API check + small-N sweep over grammar variants.

    Prints the installed structured-output API, the exact schemas, whether each
    compiles, and a 40-task tool-condition result per variant. Designed so a
    single `modal run` tells us which variant to spend the full budget on.
    """
    from scentbench.catalog import Catalog
    from scentbench.tasks import load_tasks

    out: dict = {"api": guided_api_report()}
    print("[probe] API:", json.dumps(out["api"], indent=2), flush=True)

    schemas = {}
    for mode in ("full", "loose", "flat"):
        try:
            schemas[mode] = build_action_schema(mode)
            print(f"[probe] schema[{mode}] OK:", json.dumps(schemas[mode])[:1400], flush=True)
        except Exception as e:
            print(f"[probe] schema[{mode}] BUILD FAILED: {type(e).__name__}: {e}", flush=True)
    out["schemas"] = schemas

    hf_name, _ = MODELS[model_slug]
    print(f"[probe] loading {hf_name} ...", flush=True)
    t0 = time.time()
    from vllm import LLM
    llm = LLM(model=hf_name, dtype="bfloat16", gpu_memory_utilization=0.90,
              max_model_len=8192, enforce_eager=True, disable_log_stats=True)
    print(f"[probe] loaded in {time.time() - t0:.0f}s", flush=True)

    cat = Catalog.load()
    tasks = _subsample(load_tasks("/data/tasks.jsonl"), per_level)
    ctk = {"enable_thinking": False}
    print(f"[probe] {len(tasks)} tasks", flush=True)

    # 1) cheap compile check: one 32-token generation per candidate schema
    compile_ok = {}
    for mode, schema in schemas.items():
        for ws in (False, True):
            key = f"{mode}{'/nows' if ws else ''}"
            try:
                sp = make_sampling_params(schema, disable_ws=ws, max_tokens=64)
                o = llm.chat([[{"role": "system", "content": "Reply with one JSON action."},
                               {"role": "user", "content": "Find a woody perfume with vetiver."}]],
                             sampling_params=sp, use_tqdm=False, chat_template_kwargs=ctk)
                compile_ok[key] = {"ok": True, "text": (o[0].outputs[0].text or "")[:300]}
            except Exception as e:
                compile_ok[key] = {"ok": False, "err": f"{type(e).__name__}: {e}"[:400]}
            print(f"[probe] compile {key}: {json.dumps(compile_ok[key])[:400]}", flush=True)
    out["compile"] = compile_ok

    # 2) small-N tool runs for every variant that compiled, plus an unconstrained control
    variants = [("unconstrained", None, False)]
    for mode in ("full", "loose"):
        if compile_ok.get(mode, {}).get("ok"):
            variants.append((mode, mode, False))
        if compile_ok.get(f"{mode}/nows", {}).get("ok"):
            variants.append((f"{mode}_nows", mode, True))
    if not any(v[1] for v in variants) and compile_ok.get("flat", {}).get("ok"):
        variants.append(("flat", "flat", False))

    results = {}
    for name, mode, ws in variants:
        schema = schemas[mode] if mode else None
        sp = make_sampling_params(schema, disable_ws=ws)
        t = time.time()
        rows, diag = run_constrained_tool_batch(llm, cat, tasks, sp, ctk=ctk, n_raw=6)
        s = _summarize(rows)
        s["wall_s"] = round(time.time() - t)
        s["cap_hit_rate"] = diag["cap_hit_rate"]
        s["finish_reasons"] = diag["finish_reasons"]
        results[name] = {"summary": s, "diag": diag}
        print(f"[probe] {name}: {json.dumps(s)}", flush=True)
    out["results"] = results
    return out


@APP.function(image=image, volumes={"/data": data_vol, "/root/.cache/huggingface": cache_vol},
              timeout=60 * 120)
def run_constrained(model_slug: str, per_level: int = 40, modes: str = "full",
                    disable_ws: bool = False, also_unconstrained: bool = True):
    from vllm import LLM
    from scentbench.catalog import Catalog
    from scentbench.tasks import load_tasks

    hf_name, params_b = MODELS[model_slug]
    print(f"[{model_slug}] loading {hf_name} ...", flush=True)
    t_load = time.time()
    llm = LLM(model=hf_name, dtype="bfloat16", gpu_memory_utilization=0.90,
              max_model_len=8192, enforce_eager=True, disable_log_stats=True)
    load_s = time.time() - t_load

    cat = Catalog.load()
    tasks = _subsample(load_tasks("/data/tasks.jsonl"), per_level)
    ctk = {"enable_thinking": False}
    mode_list = [m.strip() for m in modes.split(",") if m.strip()]
    # "force:<base>" = scaffolding diagnostic (call-only grammar on turn 1 only).
    schemas, first_schemas = {}, {}
    for m in mode_list:
        base = m.split(":", 1)[1] or "full" if m.startswith("force:") else m
        schemas[m] = build_action_schema(base)
        first_schemas[m] = build_call_only_schema(base) if m.startswith("force:") else None
    print(f"[{model_slug}] loaded in {load_s:.0f}s. {len(tasks)} tasks, modes={mode_list}, "
          f"disable_ws={disable_ws}", flush=True)

    # The matched unconstrained control runs FIRST, in the same container, on the
    # same 320 tasks: it re-derives the published baseline so any drift is visible.
    variants = []
    if also_unconstrained:
        variants.append(("unconstrained", None, False, "none", None))
    for i, m in enumerate(mode_list):
        if m.startswith("force:"):
            vname = "forced_first_call"
        else:
            vname = "constrained" if i == 0 else f"constrained_{m}"
        variants.append((vname, schemas[m], disable_ws, m, first_schemas[m]))

    payload = {"model": model_slug, "hf_name": hf_name, "params_b": params_b,
               "load_s": load_s, "mode": mode_list[0], "modes": mode_list,
               "disable_ws": disable_ws, "schema": schemas[mode_list[0]],
               "all_schemas": schemas, "variants": {}}
    for vname, sch, ws, vmode, sch_first in variants:
        sp = make_sampling_params(sch, disable_ws=ws)
        sp_first = make_sampling_params(sch_first, disable_ws=ws) if sch_first else None
        t0 = time.time()
        rows, diag = run_constrained_tool_batch(llm, cat, tasks, sp, ctk=ctk, n_raw=32,
                                                sp_first=sp_first)
        wall = time.time() - t0
        out_rows = []
        for m in rows:
            d = dict(m.as_row())
            d["model"] = model_slug
            d["params_b"] = params_b
            d["weight_gb"] = round(params_b * 2, 2)
            d["gpu"] = GPU_FOR.get(model_slug, "L40S")
            d["decoding"] = vname
            d["grammar_mode"] = vmode
            out_rows.append(d)
        summ = _summarize(rows)
        summ["wall_s"] = round(wall)
        print(f"[{model_slug}/{vname}] {json.dumps(summ)}", flush=True)
        payload["variants"][vname] = {"rows": out_rows, "summary": summ,
                                      "diag": {k: v for k, v in diag.items() if k != "raw_sample"},
                                      "raw_sample": diag["raw_sample"]}
    return payload


# --------------------------------------------------------------------------
# Local entrypoints
# --------------------------------------------------------------------------
@APP.local_entrypoint()
def probe_main(per_level: int = 5, model_slug: str = "0.6B", out_path: str = ""):
    res = probe.remote(per_level, model_slug)
    out = Path(out_path or "results/raw/constrained/probe.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str))
    print(f"\nsaved {out}")
    print("\n=== probe summary ===")
    for k, v in (res.get("results") or {}).items():
        print(f"{k:>18}: {json.dumps(v['summary'])}")


@APP.local_entrypoint()
def main(models: str = "0.6B,1.7B,4B", per_level: int = 40, modes: str = "full,loose",
         disable_ws: bool = False, also_unconstrained: bool = True, tag: str = ""):
    import pandas as pd

    model_list = [m.strip() for m in models.split(",") if m.strip()]
    print(f"Constrained tool runs: {model_list} @ {per_level}/level, modes={modes}, "
          f"disable_ws={disable_ws}, also_unconstrained={also_unconstrained}")

    handles = {}
    for m in model_list:
        fn = run_constrained.with_options(gpu=GPU_FOR.get(m, "L40S"))
        handles[m] = fn.spawn(m, per_level, modes, disable_ws, also_unconstrained)

    outdir = Path("results/raw/constrained")
    outdir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{tag}" if tag else ""
    frames, summary = [], []
    for m, h in handles.items():
        res = h.get()
        for vname, v in res["variants"].items():
            df = pd.DataFrame(v["rows"])
            df.to_csv(outdir / f"{m}_{vname}{suffix}.csv", index=False)
            frames.append(df)
            row = {"model": m, "decoding": vname,
                   "mode": (df["grammar_mode"].iloc[0] if len(df) else res["mode"]),
                   "disable_ws": res["disable_ws"]}
            row.update(v["summary"])
            summary.append(row)
            print(f"saved {outdir}/{m}_{vname}{suffix}.csv ({len(df)} rows)")
        meta = {k: res[k] for k in ("model", "hf_name", "params_b", "load_s", "mode", "disable_ws", "schema")}
        meta["variants"] = {vn: {"summary": v["summary"], "diag": v["diag"],
                                 "raw_sample": v["raw_sample"]}
                            for vn, v in res["variants"].items()}
        (outdir / f"{m}_meta{suffix}.json").write_text(json.dumps(meta, indent=2, default=str))

    if frames:
        full = pd.concat(frames, ignore_index=True)
        allp = outdir / f"all{suffix}.csv"
        if allp.exists():
            prev = pd.read_csv(allp)
            key = ["task_id", "model", "decoding", "grammar_mode"]
            full = pd.concat([prev, full], ignore_index=True).drop_duplicates(subset=key, keep="last")
        full.to_csv(allp, index=False)
        print(f"\nsaved {allp} ({len(full)} rows)")
        print("\n=== summary ===")
        print(pd.DataFrame(summary).to_string(index=False))
