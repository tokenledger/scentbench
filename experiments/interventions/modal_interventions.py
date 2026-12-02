"""Interface interventions on the ScentBench TOOL condition (ready to run; nothing under
scentbench/ or results/ is modified or monkeypatched).

Three interventions, all mirroring `scentbench.vllm_runner.run_tool_batch` line for line
(same prompt builders, parser, tool env, truncation, scorer, greedy T=0, bf16, eager):

  verify_only  : the crowd-vote attributes (seasons / daypart / longevity / sillage) are
                 REMOVED from `search_perfumes` (schema + prompt + env) but stay visible in
                 `get_perfume` and checkable in `validate`. Gold is unchanged. A one-call
                 policy can no longer solve L4/L8: it must search on the editorial part,
                 then verify. Prototype numbers (experiments/verify_only/proto_withheld.py):
                 on the 54/80 L4+L8 tasks whose searchable top-10 contains >=1 gold id,
                 guessing the first returned id succeeds 22.2%, echoing the list 0%, and a
                 search->validate(k<=9)->answer oracle 100%.
  thinking     : identical to the published tool condition except enable_thinking=True and
                 a larger completion cap; <think>...</think> is stripped before parsing and
                 never fed back into history (Qwen3 recommendation).
  forced_first : turn-1 grammar restricted to the call_tool branches (the scaffolding
                 diagnostic from modal_app/constrained_tool.py), for non-Qwen models.

Usage (repo root):
  modal run experiments/interventions/modal_interventions.py::main --exp verify_only --models "0.6B,1.7B,4B,8B,14B,ft-all"
  modal run experiments/interventions/modal_interventions.py::main --exp thinking    --models "0.6B,1.7B,4B" --max-tokens 2048
  modal run experiments/interventions/modal_interventions.py::main --exp forced_first --models "smollm2-1.7b,llama-3.2-1b"
  modal run experiments/interventions/modal_interventions.py::main --exp verify_only --models 0.6B --per-level 3   # smoke
  # second task seed (generate locally, upload, run the plain tool condition = the "control" arm of verify_only
  # on all levels with the published 8-turn cap):
  #   PYTHONHASHSEED=0 .venv/bin/python -m scentbench.tasks --per-level 40 --seed 1 --out experiments/interventions/tasks_seed1.jsonl
  #   modal volume put scentbench-data experiments/interventions/tasks_seed1.jsonl tasks_seed1.jsonl
  #   modal run experiments/interventions/modal_interventions.py::main --exp forced_first --models "0.6B,1.7B" \
  #        --tasks-path /data/tasks_seed1.jsonl --tag seed1

Outputs: experiments/interventions/out/<exp>/<model>_<arm>.csv (+ _meta.json, all.csv).
"""
from __future__ import annotations

import copy
import json
import re
import time
from pathlib import Path

import modal

APP = modal.App("scentbench-interventions")

MODELS = {
    "0.6B": ("Qwen/Qwen3-0.6B", 0.60), "1.7B": ("Qwen/Qwen3-1.7B", 1.72),
    "4B": ("Qwen/Qwen3-4B", 4.02), "8B": ("Qwen/Qwen3-8B", 8.19), "14B": ("Qwen/Qwen3-14B", 14.77),
    # merged LoRA checkpoints written by modal_app/finetune.py onto the scentbench-data volume
    "ft-all": ("/data/ft/qwen3-0.6b-tool-all", 0.60),
    "ft-l14": ("/data/ft/qwen3-0.6b-tool-l14", 0.60),
    # cross-family (~1B) checks. Open: SmolLM2. Gated (needs HF_TOKEN secret): Llama-3.2, Gemma-3.
    "smollm2-360m": ("HuggingFaceTB/SmolLM2-360M-Instruct", 0.36),
    "smollm2-1.7b": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", 1.71),
    "llama-3.2-1b": ("meta-llama/Llama-3.2-1B-Instruct", 1.24),
    "gemma-3-1b": ("google/gemma-3-1b-it", 1.00),
}
GPU_FOR = {"8B": "L40S", "14B": "L40S"}
QWEN3 = {"0.6B", "1.7B", "4B", "8B", "14B", "ft-all", "ft-l14"}
WITHHELD = ("seasons", "daypart", "longevity", "sillage")
MAX_MODEL_LEN = 8192   # unchanged from the published runs

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.10.1.1", "pandas>=2.2", "numpy>=1.26", "transformers>=4.55,<5",
                 "tqdm>=4.66", "huggingface_hub>=0.26", "hf_transfer>=0.1.6")
    .env({"SCENTBENCH_CSV": "/data/perfumes.csv", "VLLM_LOGGING_LEVEL": "WARNING",
          "TOKENIZERS_PARALLELISM": "false", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("scentbench", "experiments")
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


# --------------------------------------------------------------------------
# verify_only: schema / prompt / env variant
# --------------------------------------------------------------------------
def verify_only_schemas() -> list[dict]:
    from scentbench.tools import TOOL_SCHEMAS
    schemas = copy.deepcopy(TOOL_SCHEMAS)
    for t in schemas:
        f = t["function"]
        if f["name"] == "search_perfumes":
            for k in WITHHELD:
                f["parameters"]["properties"].pop(k, None)
            f["description"] += (
                " Crowd-vote attributes (season, daypart, longevity, sillage) are NOT searchable: "
                "they are only visible per record via get_perfume and checkable via validate.")
        if f["name"] == "validate":
            f["parameters"]["properties"]["constraints"]["description"] = (
                "Fields: required_notes, excluded_notes, required_accords, excluded_accords, gender, "
                "seasons, daypart, longevity, sillage, min_rating.")
    return schemas


def compact_tools(schemas: list[dict]) -> str:
    """Same renderer as scentbench.agent._compact_tools, parameterised by the schema list."""
    from scentbench.agent import _render_type
    blocks = []
    for t in schemas:
        f = t["function"]
        params = f["parameters"]
        props = params.get("properties", {})
        required = set(params.get("required", []))
        block = [f"{f['name']}({', '.join(props.keys())})", f"    {f['description']}"]
        for name, spec in props.items():
            bits = f"    - {name}: {_render_type(spec)}" + (" (required)" if name in required else " (optional)")
            if spec.get("description"):
                bits += " — " + spec["description"]
            block.append(bits)
        blocks.append("\n".join(block))
    return ("\n\n".join(blocks)
            + "\n\nArgument rules: omit any optional argument you do not want to constrain — "
              "there is no wildcard value, and an omitted filter is simply not applied. "
              "For an argument with listed values, only those exact lowercase values are accepted; "
              "anything else is rejected as an invalid argument.")


def verify_only_system_prompt() -> str:
    """TOOL_SYS with only the tool block swapped, so every other byte is identical."""
    from scentbench.agent import TOOL_SYS, _compact_tools
    orig = _compact_tools()
    assert orig in TOOL_SYS
    return TOOL_SYS.replace(orig, compact_tools(verify_only_schemas()))


def make_verify_only_env_cls():
    from scentbench.tools import ToolEnv, ToolCall

    class VerifyOnlyEnv(ToolEnv):
        """search_perfumes rejects crowd-vote filters with a structured error (same style as
        the existing invalid_argument error); everything else is the base environment."""
        def call(self, name, args):
            if name == "search_perfumes" and isinstance(args, dict):
                for k in WITHHELD:
                    v = args.get(k)
                    if v not in (None, [], ""):
                        self.calls.append(ToolCall(name, args, False, "unknown_argument"))
                        allowed = [p for p in self.cat_search_keys() if p not in WITHHELD]
                        return {"error": "unknown_argument", "argument": k, "allowed": allowed,
                                "hint": "crowd-vote attributes are not searchable; check them with get_perfume or validate"}
            return super().call(name, args)

        @staticmethod
        def cat_search_keys():
            from scentbench.tools import TOOL_SCHEMAS
            return list(TOOL_SCHEMAS[0]["function"]["parameters"]["properties"].keys())
    return VerifyOnlyEnv


# --------------------------------------------------------------------------
# prompt_variants: system-prompt robustness sweep.
#
# Tests the standing objection to the invocation result -- "0.6B does not call because the
# prompt is bad". Every variant is built by surgical replacement on TOOL_SYS with an assert,
# so nothing outside the edited span changes and scentbench/ is never touched.
#
# Note on variant `no_id_exemplar`: the prompt's answer example is {"id":<int>}, a type slot,
# not a literal integer. 0.6B fills it with the invented constant 1234567890 (see
# analysis/make_figures.py:885-892). The variant therefore rewrites the slot; there is no
# literal to delete.
# --------------------------------------------------------------------------
def _sys_parts():
    from scentbench.agent import TOOL_SYS, PROTOCOL, _compact_tools
    tools = _compact_tools()
    assert tools in TOOL_SYS and PROTOCOL in TOOL_SYS
    head = TOOL_SYS.split("TOOLS:\n")[0]
    return TOOL_SYS, head, tools, PROTOCOL


ID_EXEMPLAR = '  {"action":"final_answer","perfumes":[{"id":<int>}]}\n'
ID_EXEMPLAR_ALT = '  {"action":"final_answer","perfumes":[{"id":<a catalog id returned by a tool call>}]}\n'

MUST_CALL = ("You MUST call at least one tool before giving a final answer. "
             "You cannot see the catalog, so an answer given without a tool result is a guess. ")

WORKED = (
    "\nEXAMPLE EXCHANGE:\n"
    '  user: Find a perfume with vetiver.\n'
    '  you:  {"action":"call_tool","tool":"search_perfumes","args":{"required_notes":["vetiver"]}}\n'
    '  OBSERVATION: {"total": 812, "results": [{"id": 4471, "name": "..."}]}\n'
    '  you:  {"action":"final_answer","perfumes":[{"id":4471}]}\n')

SHORT_HEAD = ("You retrieve perfumes from a 131,930-record catalog you cannot see. "
              "Use tools to gather evidence. Use exact lowercase catalog tokens. Abstain if nothing qualifies.\n\n")

DESCRIPTIVE_HEAD = (
    "This is a fragrance-retrieval setting over a catalog of 131,930 perfumes. The catalog is not "
    "visible; evidence comes from tools, and an answer satisfies every requirement. Notes and accords "
    "are exact lowercase catalog tokens (e.g. 'vetiver', 'woody'). Ids come from tool results. "
    "When no perfume can satisfy all requirements, abstaining is correct.\n\n")


def prompt_variant(name: str) -> str:
    """Return the system prompt for one sweep arm. `control` is byte-identical to TOOL_SYS."""
    sys_, head, tools, protocol = _sys_parts()
    if name == "control":
        return sys_
    if name == "imperative":
        return sys_.replace(head, head[:-2] + " " + MUST_CALL.rstrip() + "\n\n", 1)
    if name == "worked_example":
        return sys_ + WORKED
    if name == "spec_first":
        return "TOOLS:\n" + tools + "\n\n" + head.rstrip() + "\n\n" + protocol
    if name == "short_spec":
        return SHORT_HEAD + "TOOLS:\n" + tools + "\n\n" + protocol
    if name == "descriptive":
        return sys_.replace(head, DESCRIPTIVE_HEAD, 1)
    if name == "no_id_exemplar":
        assert ID_EXEMPLAR in sys_
        return sys_.replace(ID_EXEMPLAR, ID_EXEMPLAR_ALT, 1)
    if name == "imperative_no_id":
        s = sys_.replace(head, head[:-2] + " " + MUST_CALL.rstrip() + "\n\n", 1)
        assert ID_EXEMPLAR in s
        return s.replace(ID_EXEMPLAR, ID_EXEMPLAR_ALT, 1)
    raise ValueError(f"unknown prompt variant: {name}")


PROMPT_VARIANT_NAMES = ["control", "imperative", "worked_example", "spec_first",
                        "short_spec", "descriptive", "no_id_exemplar", "imperative_no_id"]


# --------------------------------------------------------------------------
# forced_first: grammar builders (copied from modal_app/constrained_tool.py; that file is
# not an importable package inside the Modal image)
# --------------------------------------------------------------------------
def _strip_docs(node):
    if isinstance(node, dict):
        return {k: _strip_docs(v) for k, v in node.items() if k not in ("description", "title")}
    if isinstance(node, list):
        return [_strip_docs(v) for v in node]
    return node


def build_action_schema(schemas: list[dict]) -> dict:
    names = [t["function"]["name"] for t in schemas]
    final_answer = {"type": "object", "properties": {
        "action": {"type": "string", "enum": ["final_answer"]},
        "perfumes": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}}},
        "required": ["action", "perfumes"]}
    abstain = {"type": "object", "properties": {"action": {"type": "string", "enum": ["abstain"]},
                                                 "reason": {"type": "string"}}, "required": ["action", "reason"]}
    calls = []
    for t in schemas:
        f = t["function"]
        params = _strip_docs(copy.deepcopy(f["parameters"]))
        params.setdefault("type", "object")
        calls.append({"type": "object", "properties": {"action": {"type": "string", "enum": ["call_tool"]},
                                                       "tool": {"type": "string", "enum": [f["name"]]},
                                                       "args": params}, "required": ["action", "tool", "args"]})
    return {"anyOf": calls + [final_answer, abstain]}


def build_call_only_schema(schemas: list[dict]) -> dict:
    full = build_action_schema(schemas)
    return {"anyOf": [b for b in full["anyOf"] if b["properties"]["action"]["enum"] == ["call_tool"]]}


def make_sp(schema, max_tokens):
    from vllm import SamplingParams
    if schema is None:
        return SamplingParams(temperature=0.0, max_tokens=max_tokens)
    from vllm.sampling_params import GuidedDecodingParams
    return SamplingParams(temperature=0.0, max_tokens=max_tokens, guided_decoding=GuidedDecodingParams(json=schema))


# --------------------------------------------------------------------------
# thinking: strip reasoning before parsing; never feed it back
# --------------------------------------------------------------------------
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think(text: str) -> tuple[str, bool, int]:
    """(visible_text, think_truncated, think_chars)."""
    if "<think>" in text and "</think>" not in text:
        return "", True, len(text)
    m = _THINK.findall(text)
    return _THINK.sub("", text).strip(), False, sum(len(x) for x in m)


# --------------------------------------------------------------------------
# The multi-turn loop (mirror of run_tool_batch + diagnostics)
# --------------------------------------------------------------------------
PLACEHOLDER_ID = "1234567890"   # the constant 0.6B invents to fill the {"id":<int>} slot


def _turn1_intent(raw: str, parsed: str | None) -> str:
    """What the first assistant turn was *attempting*.

    Needed because a raw zero-call rate conflates two opposite failures: a model that
    chooses to answer (Qwen3-0.6B) and one that tries to call but cannot emit valid JSON
    (Gemma-3-1B, SmolLM2-360M). Only the first is a decision deficit.

    When the action parses, the parsed action IS the intent and is authoritative -- the
    text heuristic below is only for recovering intent from output the parser rejected.
    Applying the heuristic unconditionally misreads models that put a tool name in the
    `action` field, e.g. Llama-3.2-1B's {"action":"find_similar","tool":"search_perfumes"},
    which parse_action accepts as a call.
    """
    if parsed:
        return parsed
    if '"call_tool"' in raw or "'call_tool'" in raw:
        return "call_tool"
    if '"final_answer"' in raw or "'final_answer'" in raw:
        return "final_answer"
    if '"abstain"' in raw or "'abstain'" in raw:
        return "abstain"
    if re.search(r"[\"']action[\"']\s*:\s*[\"'](search_perfumes|find_similar|get_perfume|validate)[\"']", raw):
        return "call_tool"
    if re.search(r"\b(search_perfumes|find_similar|get_perfume|validate)\s*\(", raw):
        return "call_tool_nonjson"
    return "other"


def run_variant(llm, cat, tasks, *, sp, sp_first=None, env_cls, system_prompt, ctk, max_turns,
                thinking=False, n_raw=24, max_model_len=8192):
    from scentbench.agent import _truncate
    from scentbench.llm import parse_action
    from scentbench.validator import score

    # A 12-turn cap can grow a conversation past max_model_len; vLLM raises on the whole batch
    # if any prompt is too long. Retire such episodes (keeping their current, empty answer --
    # the honest outcome for a policy that filled its context without answering) instead of
    # losing the run. No effect on any episode that stays inside the window, i.e. none of the
    # published 8-turn behaviour changes.
    tok = llm.get_tokenizer()
    ctx_budget = max_model_len - 32

    def _too_long(msgs) -> bool:
        try:
            n = len(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                            **(ctk or {})))
        except Exception:
            return False
        return n > ctx_budget

    eps = []
    for t in tasks:
        eps.append({"task": t, "env": env_cls(cat), "done": False, "turns": 0, "malformed": 0,
                    "pt": 0, "ct": 0, "think_trunc": 0, "think_chars": 0, "log": [], "ctx_overflow": 0,
                    "answer": {"action": "final_answer", "perfumes": []},
                    "turn1_action": None, "turn1_intent": None, "turn1_placeholder": 0,
                    "messages": [{"role": "system", "content": system_prompt},
                                 {"role": "user", "content": t.prompt}]})
    for turn in range(max_turns):
        active = []
        for e in eps:
            if e["done"]:
                continue
            if turn and _too_long(e["messages"]):
                e["done"] = True; e["ctx_overflow"] = 1
                continue
            active.append(e)
        if not active:
            break
        sp_turn = sp_first if (turn == 0 and sp_first is not None) else sp
        outs = llm.chat([e["messages"] for e in active], sampling_params=sp_turn, use_tqdm=False,
                        **({"chat_template_kwargs": ctk} if ctk else {}))
        for e, o in zip(active, outs):
            raw = o.outputs[0].text or ""
            e["pt"] += len(o.prompt_token_ids); e["ct"] += len(o.outputs[0].token_ids); e["turns"] += 1
            text = raw
            if thinking:
                text, trunc, tchars = strip_think(raw)
                e["think_trunc"] += int(trunc); e["think_chars"] += tchars
            act = parse_action(text) if text else None
            rec = {"turn": turn + 1, "raw": raw[:1500], "finish": getattr(o.outputs[0], "finish_reason", None),
                   "parsed": (act or {}).get("action")}
            if turn == 0:
                e["turn1_action"] = (act or {}).get("action") or "unparsed"
                e["turn1_intent"] = _turn1_intent(raw, (act or {}).get("action"))
                e["turn1_placeholder"] = int(PLACEHOLDER_ID in raw)
            if act is None:
                e["malformed"] += 1
                e["messages"].append({"role": "assistant", "content": text or raw[-400:]})
                e["messages"].append({"role": "user", "content": "Invalid format. Reply with exactly one JSON action object."})
                e["log"].append(rec); continue
            if act["action"] == "call_tool":
                obs = e["env"].call(act.get("tool", ""), act.get("args", {}))
                rec["tool"] = act.get("tool"); rec["args"] = act.get("args"); rec["obs_head"] = json.dumps(obs)[:300]
                e["messages"].append({"role": "assistant", "content": text})
                e["messages"].append({"role": "user", "content": _truncate("OBSERVATION: " + json.dumps(obs))})
                e["log"].append(rec); continue
            e["answer"] = act; e["done"] = True; e["log"].append(rec)

    rows, raw_sample = [], []
    for i, e in enumerate(eps):
        m = score(cat, e["task"], e["answer"], condition="tool", model=None, env=e["env"],
                  n_turns=e["turns"], malformed=e["malformed"], prompt_tokens=e["pt"], completion_tokens=e["ct"])
        d = dict(m.as_row())
        calls = e["env"].calls
        ans = set(int(x) for x in m.answer_ids)
        ok_search = [c for c in calls if c.name == "search_perfumes" and c.ok]
        # diagnostics for the decision / construction / verification decomposition
        d["verified_answer"] = int(any(c.name in ("validate", "get_perfume") and c.ok
                                       and str(c.args.get("id", "")).lstrip("-").isdigit()
                                       and int(c.args["id"]) in ans for c in calls))
        d["n_verify_calls"] = sum(1 for c in calls if c.name in ("validate", "get_perfume"))
        d["withheld_arg_attempts"] = sum(1 for c in calls if c.error == "unknown_argument")
        d["n_search_ok"] = len(ok_search)
        d["think_truncated_turns"] = e["think_trunc"]
        d["think_chars"] = e["think_chars"]
        d["ctx_overflow"] = e["ctx_overflow"]
        d["turn1_action"] = e["turn1_action"]
        d["turn1_intent"] = e["turn1_intent"]
        d["turn1_placeholder"] = e["turn1_placeholder"]
        d["answered_first_search_hit"] = 0
        if ok_search and ans:
            obs = e["env"]._search(ok_search[0].args if isinstance(ok_search[0].args, dict) else {})
            first = [r["id"] for r in obs["results"]][:1]
            d["answered_first_search_hit"] = int(bool(first) and first[0] in ans)
        rows.append(d)
        if i % max(1, len(eps) // n_raw) == 0:
            raw_sample.append({"task_id": e["task"].id, "level": e["task"].level,
                               "tool_calls": e["env"].call_names(), "answer": e["answer"], "turns": e["log"]})
    return rows, raw_sample


def _summ(rows):
    n = max(len(rows), 1)
    f = lambda k: round(sum(r[k] for r in rows) / n, 4)
    return {"n": len(rows), "success": f("success"), "zero_call_pct": round(sum(1 for r in rows if r["n_tool_calls"] == 0) / n, 4),
            "mean_calls": f("n_tool_calls"), "malformed_per_ep": f("malformed_actions"), "verified_answer": f("verified_answer"),
            "withheld_arg_attempts": f("withheld_arg_attempts"), "answered_first_search_hit": f("answered_first_search_hit"),
            "abstained": f("abstained"), "completion_tokens": f("completion_tokens"), "prompt_tokens": f("prompt_tokens"),
            "think_truncated_turns": f("think_truncated_turns"), "ctx_overflow": f("ctx_overflow"),
            "used_validate": f("used_validate"), "n_turns": f("n_turns")}


@APP.function(image=image, volumes={"/data": data_vol, "/root/.cache/huggingface": cache_vol},
              secrets=[modal.Secret.from_name("huggingface")],  # HF_TOKEN, for gated Llama-3.2 / Gemma-3
              timeout=60 * 180)
def run_model(model_slug: str, exp: str, per_level: int, max_tokens: int, max_turns: int, task_filter: str,
              tasks_path: str = "/data/tasks.jsonl", variants: str = ""):
    from vllm import LLM
    from scentbench.catalog import Catalog
    from scentbench.tasks import load_tasks
    from scentbench.tools import ToolEnv, TOOL_SCHEMAS
    from scentbench.agent import TOOL_SYS

    hf, params_b = MODELS[model_slug]
    t0 = time.time()
    llm = LLM(model=hf, dtype="bfloat16", gpu_memory_utilization=0.90, max_model_len=MAX_MODEL_LEN,
              enforce_eager=True, disable_log_stats=True)
    load_s = time.time() - t0
    cat = Catalog.load()
    tasks = _subsample(load_tasks(tasks_path), per_level)
    if task_filter == "l4l8":
        tasks = [t for t in tasks if t.level in (4, 8)]
    elif task_filter.startswith("ids:"):  # e.g. the 54-task verify-only subset
        keep = set(Path(task_filter[4:]).read_text().split()) if task_filter[4:].startswith("/") else set(task_filter[4:].split(","))
        tasks = [t for t in tasks if t.id in keep]
    ctk = {"enable_thinking": False} if model_slug in QWEN3 else None

    arms = []  # (name, kwargs)
    base = dict(env_cls=ToolEnv, system_prompt=TOOL_SYS, ctk=ctk, max_turns=max_turns, thinking=False,
                max_model_len=MAX_MODEL_LEN)
    if exp == "verify_only":
        arms.append(("control", dict(base, sp=make_sp(None, max_tokens))))
        arms.append(("verify_only", dict(base, sp=make_sp(None, max_tokens), env_cls=make_verify_only_env_cls(),
                                         system_prompt=verify_only_system_prompt())))
    elif exp == "thinking":
        arms.append(("nothink", dict(base, sp=make_sp(None, 512))))
        arms.append(("think", dict(base, sp=make_sp(None, max_tokens), ctk={"enable_thinking": True}, thinking=True)))
    elif exp == "prompt_variants":
        import hashlib
        names = [v.strip() for v in (variants or ",".join(PROMPT_VARIANT_NAMES)).split(",") if v.strip()]
        for v in names:
            arms.append((v, dict(base, sp=make_sp(None, max_tokens), system_prompt=prompt_variant(v))))
        # provenance: the control arm must be byte-identical to the published prompt
        from scentbench.agent import TOOL_SYS
        print("[prompt fingerprints] " + json.dumps(
            {v: hashlib.sha256(prompt_variant(v).encode()).hexdigest()[:12] for v in names}
            | {"_TOOL_SYS": hashlib.sha256(TOOL_SYS.encode()).hexdigest()[:12]}), flush=True)
    elif exp == "forced_first":
        arms.append(("unconstrained", dict(base, sp=make_sp(None, max_tokens))))
        # grammar on every turn, turn 1 NOT forced. Separates the two things the
        # forced_first_call arm changes at once: a model with a high malformed rate can gain
        # from the grammar alone, which would otherwise be misread as restoring the decision.
        arms.append(("grammar_only", dict(base, sp=make_sp(build_action_schema(TOOL_SCHEMAS), max_tokens))))
        arms.append(("forced_first_call", dict(base, sp=make_sp(build_action_schema(TOOL_SCHEMAS), max_tokens),
                                               sp_first=make_sp(build_call_only_schema(TOOL_SCHEMAS), max_tokens))))
    else:
        raise ValueError(exp)

    out = {"model": model_slug, "hf": hf, "params_b": params_b, "load_s": load_s, "exp": exp,
           "max_tokens": max_tokens, "max_turns": max_turns, "n_tasks": len(tasks), "arms": {},
           "system_prompts": {name: kw["system_prompt"] for name, kw in arms}}
    for name, kw in arms:
        t1 = time.time()
        rows, raw = run_variant(llm, cat, tasks, **kw)
        for r in rows:
            r.update(model=model_slug, params_b=params_b, exp=exp, arm=name, max_turns=max_turns)
        s = _summ(rows); s["wall_s"] = round(time.time() - t1)
        print(f"[{model_slug}/{exp}/{name}] {json.dumps(s)}", flush=True)
        out["arms"][name] = {"rows": rows, "summary": s, "raw_sample": raw}
    return out


@APP.local_entrypoint()
def main(exp: str = "verify_only", models: str = "0.6B,1.7B,4B,8B,14B", per_level: int = 40,
         max_tokens: int = 512, max_turns: int = 8, task_filter: str = "", out_dir: str = "experiments/interventions/out",
         tasks_path: str = "/data/tasks.jsonl", tag: str = "", variants: str = ""):
    """verify_only default: --task-filter l4l8 --max-turns 12 (see research_agenda.md).
    thinking default: --max-tokens 2048."""
    import pandas as pd
    if exp == "verify_only" and not task_filter:
        task_filter = "l4l8"
        if max_turns == 8:
            max_turns = 12
    if exp == "thinking" and max_tokens == 512:
        max_tokens = 2048
    if exp == "prompt_variants" and not variants:
        variants = ",".join(PROMPT_VARIANT_NAMES)
    slugs = [m.strip() for m in models.split(",") if m.strip()]
    handles = {m: run_model.with_options(gpu=GPU_FOR.get(m, "A10G")).spawn(m, exp, per_level, max_tokens, max_turns, task_filter, tasks_path, variants)
               for m in slugs}
    od = Path(out_dir) / (exp + (f"_{tag}" if tag else "")); od.mkdir(parents=True, exist_ok=True)
    frames, summary = [], []
    for m, h in handles.items():
        res = h.get()
        for arm, v in res["arms"].items():
            df = pd.DataFrame(v["rows"]); df.to_csv(od / f"{m}_{arm}.csv", index=False); frames.append(df)
            summary.append(dict(model=m, arm=arm, **v["summary"]))
        (od / f"{m}_meta.json").write_text(json.dumps({k: v for k, v in res.items() if k != "arms"} |
                                                      {"arms": {a: {"summary": v["summary"], "raw_sample": v["raw_sample"]}
                                                                for a, v in res["arms"].items()}}, indent=2, default=str))
    if frames:
        full = pd.concat(frames, ignore_index=True)
        allp = od / "all.csv"
        if allp.exists():
            prev = pd.read_csv(allp)
            full = pd.concat([prev, full], ignore_index=True).drop_duplicates(subset=["task_id", "model", "arm"], keep="last")
        full.to_csv(allp, index=False)
        print("\n=== summary ===")
        print(pd.DataFrame(summary).to_string(index=False))
        print(f"saved {allp}")
