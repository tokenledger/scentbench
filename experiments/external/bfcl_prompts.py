"""BFCL v3 prompt-variant sweep: external validation of the invocation result.

ScentBench showed that Qwen3-0.6B's decision to invoke a tool is largely prompt-determined
(success .003-.784 across eight system prompts on fixed tasks). That result is worth
nothing outside ScentBench unless it reproduces on a benchmark we did not build.

BFCL v3 is the standard reference and, unlike ScentBench, it tests BOTH directions:
  simple / multiple      -- a tool applies; not calling is a failure  (under-calling)
  irrelevance            -- no tool applies; calling is a failure     (over-calling)

That matters because a prompt that raises P(call) may simply trade one error for the other.
ScentBench cannot detect that; BFCL can, and it is the sharper question.

The eight variants are ports of the ScentBench transformation *classes* -- imperative voice,
a worked example, spec ordering, spec length, descriptive voice, and the answer exemplar's
fillable slot -- re-instantiated on a domain-neutral base prompt. Porting the literal
ScentBench text would test nothing, since it names perfumes.

  modal run experiments/external/bfcl_prompts.py::main
  modal run experiments/external/bfcl_prompts.py::main --limit 20 --models 0.6B   # smoke
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

APP = modal.App("bfcl-prompt-variants")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.10.1.1", "pandas>=2.2", "numpy>=1.26", "transformers>=4.55,<5",
                 "huggingface_hub>=0.26", "hf_transfer>=0.1.6")
    .env({"VLLM_LOGGING_LEVEL": "WARNING", "TOKENIZERS_PARALLELISM": "false",
          "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("experiments")
)
data_vol = modal.Volume.from_name("scentbench-data")
cache_vol = modal.Volume.from_name("scentbench-hf-cache", create_if_missing=True)

MODELS = {
    "0.6B": ("Qwen/Qwen3-0.6B", 0.60), "1.7B": ("Qwen/Qwen3-1.7B", 1.72),
    "4B": ("Qwen/Qwen3-4B", 4.02),
    "llama-3.2-1b": ("meta-llama/Llama-3.2-1B-Instruct", 1.24),
    "gemma-3-1b": ("google/gemma-3-1b-it", 1.00),
    "smollm2-1.7b": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", 1.71),
}
QWEN3 = {"0.6B", "1.7B", "4B"}
MAX_MODEL_LEN = 8192

# Subsets: (file, must_call). irrelevance inverts the correct action.
# (file, must_call). The `live_*` subsets are real user-contributed queries rather than
# synthetic templates, and are the HELD-OUT environment: the selection rule and prompt library
# are frozen on the synthetic subsets, then evaluated here. Nothing live is used for selection.
SYNTHETIC = [("BFCL_v3_simple.json", True), ("BFCL_v3_multiple.json", True),
             ("BFCL_v3_irrelevance.json", False)]
LIVE = [("BFCL_v3_live_simple.json", True), ("BFCL_v3_live_relevance.json", True),
        ("BFCL_v3_live_irrelevance.json", False)]
SUBSETS = SYNTHETIC

PROTOCOL = (
    "You must reply with EXACTLY ONE JSON object and nothing else. No prose, no markdown.\n"
    "Allowed actions:\n"
    '  {"action":"call_tool","tool":"<name>","args":{...}}\n'
    '  {"action":"final_answer","answer":"<text>"}\n'
)
PROTOCOL_NO_SLOT = (
    "You must reply with EXACTLY ONE JSON object and nothing else. No prose, no markdown.\n"
    "Allowed actions:\n"
    '  {"action":"call_tool","tool":"<name>","args":{...}}\n'
    '  {"action":"final_answer","answer":"<your reply, only when no tool applies>"}\n'
)
HEAD = ("You are a precise assistant with access to tools. Decide whether a tool applies to "
        "the request, call it with correct arguments if so, and otherwise answer directly. "
        "Use only the tools listed and only their documented arguments.\n\n")
SHORT_HEAD = "You have tools. Use one if it applies, else answer directly.\n\n"
DESCRIPTIVE_HEAD = ("This is a tool-use setting. Tools are listed below and may or may not apply "
                    "to a given request. When one applies, calling it with correct arguments is "
                    "the appropriate response; when none applies, a direct reply is.\n\n")
MUST = ("You MUST call a tool whenever one of the listed tools can address the request; "
        "answering directly in that case is an error. ")
WORKED = ('\nEXAMPLE:\n  user: What is the weather in Paris?\n'
          '  you:  {"action":"call_tool","tool":"get_weather","args":{"city":"Paris"}}\n')


def render_tools(fns: list[dict]) -> str:
    out = []
    for f in fns:
        p = f.get("parameters", {}) or {}
        props = p.get("properties", {}) or {}
        req = set(p.get("required", []) or [])
        lines = [f"{f['name']}({', '.join(props.keys())})", f"    {f.get('description','')}"]
        for n, spec in props.items():
            t = spec.get("type", "any")
            if spec.get("enum"):
                t = "|".join(json.dumps(v) for v in spec["enum"])
            bit = f"    - {n}: {t}" + (" (required)" if n in req else " (optional)")
            if spec.get("description"):
                bit += " - " + str(spec["description"])[:160]
            lines.append(bit)
        out.append("\n".join(lines))
    return "\n\n".join(out)


VARIANTS = ["control", "imperative", "worked_example", "spec_first",
            "short_spec", "descriptive", "no_slot_exemplar", "imperative_no_slot"]


def build_prompt(variant: str, fns: list[dict]) -> str:
    tools = render_tools(fns)
    if variant == "control":
        return HEAD + "TOOLS:\n" + tools + "\n\n" + PROTOCOL
    if variant == "imperative":
        return HEAD.rstrip() + " " + MUST.rstrip() + "\n\n" + "TOOLS:\n" + tools + "\n\n" + PROTOCOL
    if variant == "worked_example":
        return HEAD + "TOOLS:\n" + tools + "\n\n" + PROTOCOL + WORKED
    if variant == "spec_first":
        return "TOOLS:\n" + tools + "\n\n" + HEAD.rstrip() + "\n\n" + PROTOCOL
    if variant == "short_spec":
        return SHORT_HEAD + "TOOLS:\n" + tools + "\n\n" + PROTOCOL
    if variant == "descriptive":
        return DESCRIPTIVE_HEAD + "TOOLS:\n" + tools + "\n\n" + PROTOCOL
    if variant == "no_slot_exemplar":
        return HEAD + "TOOLS:\n" + tools + "\n\n" + PROTOCOL_NO_SLOT
    if variant == "imperative_no_slot":
        return HEAD.rstrip() + " " + MUST.rstrip() + "\n\n" + "TOOLS:\n" + tools + "\n\n" + PROTOCOL_NO_SLOT
    raise ValueError(variant)


# --------------------------------------------------------------------------
# Parsing and scoring
# --------------------------------------------------------------------------
def parse_action(text: str):
    """Tolerant single-JSON-object extraction, matching the ScentBench parser's leniency:
    strip code fences, take the first balanced {...}. Returns None if nothing parses."""
    import re
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S).strip()
    start = t.find("{")
    if start < 0:
        return None
    depth, instr, esc = 0, False, False
    for i in range(start, len(t)):
        c = t[i]
        if instr:
            esc = (c == "\\") and not esc
            if c == '"' and not esc:
                instr = False
            continue
        if c == '"':
            instr = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    o = json.loads(t[start:i + 1])
                except Exception:
                    return None
                return o if isinstance(o, dict) else None
    return None


def is_call(act: dict | None, tool_names: set[str]) -> bool:
    """A call is any action naming a tool, however the model spells the action field.

    Llama-3.2-1B writes {"action":"<tool_name>","tool":...}; counting that as a
    non-call is what corrupted the first cross-family read on ScentBench.
    """
    if not act:
        return False
    if act.get("action") == "call_tool":
        return True
    return called_tool(act, tool_names) is not None


def called_tool(act: dict, tool_names: set[str]) -> str | None:
    """Resolve the named tool, tolerating a dropped namespace.

    BFCL function names are often dotted (`math.factorial`); models frequently emit only
    the last segment. Requiring an exact match would score those as "did not call" and
    silently inflate the zero-call rate, which is the quantity under study.
    """
    tail = {n.split(".")[-1]: n for n in tool_names}
    for cand in (act.get("tool"), act.get("action")):
        if not isinstance(cand, str):
            continue
        if cand in tool_names:
            return cand
        if cand.split(".")[-1] in tail:
            return tail[cand.split(".")[-1]]
    return None


def _val_ok(pred, allowed: list) -> bool:
    """BFCL golds list every acceptable value; "" means the argument may be omitted."""
    for a in allowed:
        if pred == a:
            return True
        if isinstance(a, str) and isinstance(pred, str) and pred.strip().lower() == a.strip().lower():
            return True
        try:
            if a != "" and pred is not None and float(pred) == float(a):
                return True
        except (TypeError, ValueError):
            pass
        if isinstance(a, list) and isinstance(pred, list) and len(a) == len(pred):
            if all(_val_ok(p, [x]) for p, x in zip(pred, a)):
                return True
    return False


def ast_match(act: dict, gold: list, tool_names: set[str]) -> bool:
    """Simplified BFCL AST check: right function, and every gold parameter satisfied.

    Not bit-identical to the official checker (which has richer type coercion), so absolute
    accuracies are not leaderboard-comparable. It is applied identically to every arm, which
    is all the within-experiment comparisons require.
    """
    name = called_tool(act, tool_names)
    if not name:
        return False
    for entry in gold:
        for gname, gargs in entry.items():
            if gname.split(".")[-1] != name.split(".")[-1]:
                continue
            args = act.get("args") or {}
            if not isinstance(args, dict):
                return False
            ok = True
            for k, allowed in gargs.items():
                if k not in args:
                    if "" in allowed or None in allowed:
                        continue
                    ok = False
                    break
                if not _val_ok(args[k], allowed):
                    ok = False
                    break
            if ok:
                return True
    return False


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------
def load_bfcl(root: str = "/data/bfcl", limit: int = 0, subsets=None):
    items = []
    for fname, must_call in (subsets or SUBSETS):
        recs = [json.loads(l) for l in open(f"{root}/{fname}") if l.strip()]
        gold = {}
        gp = Path(f"{root}/possible_answer/{fname}")
        if gp.exists():
            gold = {g["id"]: g["ground_truth"] for g in
                    (json.loads(l) for l in open(gp) if l.strip())}
        if limit:
            recs = recs[:limit]
        for r in recs:
            msgs = r["question"][0] if r["question"] and isinstance(r["question"][0], list) else r["question"]
            user = next((m["content"] for m in msgs if m.get("role") == "user"), "")
            items.append({"id": r["id"], "subset": fname.replace("BFCL_v3_", "").replace(".json", ""),
                          "must_call": must_call, "user": user, "functions": r["function"],
                          "gold": gold.get(r["id"])})
    return items


@APP.function(image=image, volumes={"/data": data_vol, "/root/.cache/huggingface": cache_vol},
              secrets=[modal.Secret.from_name("huggingface")], timeout=60 * 180)
def run_model(slug: str, limit: int = 0, variants: str = "", max_tokens: int = 512, rep: int = 0,
              suite: str = "synthetic"):
    from vllm import LLM, SamplingParams
    hf, params_b = MODELS[slug]
    llm = LLM(model=hf, dtype="bfloat16", gpu_memory_utilization=0.90,
              max_model_len=MAX_MODEL_LEN, enforce_eager=True, disable_log_stats=True)
    ctk = {"enable_thinking": False} if slug in QWEN3 else None
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    items = load_bfcl(limit=limit, subsets=(LIVE if suite == "live" else SYNTHETIC))
    names = [v.strip() for v in (variants or ",".join(VARIANTS)).split(",") if v.strip()]

    rows = []
    for v in names:
        convs, keep = [], []
        for it in items:
            convs.append([{"role": "system", "content": build_prompt(v, it["functions"])},
                          {"role": "user", "content": it["user"]}])
            keep.append(it)
        outs = llm.chat(convs, sampling_params=sp, use_tqdm=False,
                        **({"chat_template_kwargs": ctk} if ctk else {}))
        for it, o in zip(keep, outs):
            raw = o.outputs[0].text or ""
            act = parse_action(raw)
            tool_names = {f["name"] for f in it["functions"]}
            call = is_call(act, tool_names)
            # An unparseable response is NOT a valid abstention. Scoring `not call` alone
            # credits garbage on the irrelevance subset -- it inflated Qwen3-1.7B's
            # irrelevance accuracy by 23 points (54/240 rows) before this was fixed.
            if it["must_call"]:
                # live_relevance ships no gold: the graded question there is only whether the
                # model recognised a tool applies, so score the call decision alone.
                correct = (bool(act) and call and ast_match(act, it["gold"], tool_names)
                           if it["gold"] else bool(act) and call)
            else:
                correct = bool(act) and not call
            if act is None:
                label = "truncated" if o.outputs[0].finish_reason == "length" else "malformed"
            elif not call:
                label = "valid_no_call"
            elif not it["must_call"]:
                label = "valid_call_wrong_tool"          # any call here is inappropriate
            elif not called_tool(act, tool_names):
                label = "valid_call_wrong_tool"
            elif correct:
                label = "valid_call_correct"
            else:
                label = "valid_call_wrong_args"
            rows.append({"model": slug, "params_b": params_b, "variant": v, "id": it["id"],
                         "rep": rep, "label": label,
                         "subset": it["subset"], "must_call": int(it["must_call"]),
                         "parsed": int(act is not None), "called": int(call),
                         "correct": int(bool(correct)),
                         "completion_tokens": len(o.outputs[0].token_ids),
                         "raw": raw[:1200]})
        d = [r for r in rows if r["variant"] == v]
        mc = [r for r in d if r["must_call"]]
        ir = [r for r in d if not r["must_call"]]
        print(f"[{slug}/{v}] must_call: P(call)={sum(r['called'] for r in mc)/max(len(mc),1):.3f} "
              f"acc={sum(r['correct'] for r in mc)/max(len(mc),1):.3f} | "
              f"irrelevance: P(call)={sum(r['called'] for r in ir)/max(len(ir),1):.3f} "
              f"acc={sum(r['correct'] for r in ir)/max(len(ir),1):.3f} | "
              f"unparsed={1-sum(r['parsed'] for r in d)/max(len(d),1):.3f}", flush=True)
    return rows


@APP.local_entrypoint()
def main(models: str = "0.6B,1.7B,4B,llama-3.2-1b,gemma-3-1b", limit: int = 0,
         variants: str = "", out_dir: str = "results/raw/bfcl_prompts", rep: int = 0,
         suite: str = "synthetic"):
    import pandas as pd
    slugs = [m.strip() for m in models.split(",") if m.strip()]
    handles = {m: run_model.with_options(gpu="A10G").spawn(m, limit, variants, 512, rep, suite) for m in slugs}
    od = Path(out_dir); od.mkdir(parents=True, exist_ok=True)
    frames = []
    for m, h in handles.items():
        df = pd.DataFrame(h.get()); df.to_csv(od / (f"{m}_{suite}.csv" if suite != "synthetic" else (f"{m}.csv" if not rep else f"{m}_rep{rep}.csv")), index=False); frames.append(df)
    full = pd.concat(frames, ignore_index=True)
    p = od / "all.csv"
    if p.exists():
        full = pd.concat([pd.read_csv(p), full], ignore_index=True).drop_duplicates(
            subset=["model", "variant", "id", "rep"], keep="last")
    full.to_csv(p, index=False)
    print(f"\nsaved {p}  ({len(full)} rows)")
