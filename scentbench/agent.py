"""Agent harness: parametric / RAG / tool conditions over ScentBench tasks.

A single JSON action protocol is shared across conditions so the only thing that
changes between conditions is *what evidence the model can access*:
  * parametric : nothing (answer from memory, name a perfume)
  * rag        : K catalog records injected into context (one shot)
  * tool       : deterministic tools, multi-turn
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass

from .catalog import Catalog
from .tools import ToolEnv, TOOL_SCHEMAS
from .llm import parse_action
from .normalize import normalize_token
from .validator import score, EpisodeMetrics

PROTOCOL = (
    "You must reply with EXACTLY ONE JSON object and nothing else. No prose, no markdown.\n"
    "Allowed actions:\n"
    '  {"action":"call_tool","tool":"<name>","args":{...}}\n'
    '  {"action":"final_answer","perfumes":[{"id":<int>}]}\n'
    '  {"action":"abstain","reason":"<why no perfume qualifies>"}\n'
)

# The one-shot conditions are single-turn: `run_oneshot_batch` never executes a
# tool call, so offering `call_tool` would let the model emit a legal-looking
# action that silently goes nowhere and is then scored as a failure. Each
# condition must be offered exactly the actions it can actually take (this is
# what PARAM_SYS already does inline), so RAG gets PROTOCOL minus `call_tool`.
ONESHOT_PROTOCOL = (
    "You must reply with EXACTLY ONE JSON object and nothing else. No prose, no markdown.\n"
    "Allowed actions:\n"
    '  {"action":"final_answer","perfumes":[{"id":<int>}]}\n'
    '  {"action":"abstain","reason":"<why no perfume qualifies>"}\n'
)


def _render_type(spec: dict) -> str:
    """Render a JSON-schema property as a compact, complete type string.

    Enum values are always spelled out: the prompt must be sufficient for a model
    to know every legal value without guessing.
    """
    enum = spec.get("enum")
    if enum:
        return "|".join(json.dumps(v) for v in enum)
    t = spec.get("type")
    if t == "array":
        return _render_type(spec.get("items", {})) + "[]"
    if t == "integer":
        return "int"
    if t == "number":
        return "number"
    if t == "string":
        return "string"
    if t == "object":
        return "object"
    return t or "any"


def _compact_tools() -> str:
    """Full API description of the tools: every argument, its type, its legal
    enum values, and whether it is required. Compact (it ships in every prompt)
    but lossless -- a model must be able to read off every legal value."""
    blocks = []
    for t in TOOL_SCHEMAS:
        f = t["function"]
        params = f["parameters"]
        props = params.get("properties", {})
        required = set(params.get("required", []))
        sig = ", ".join(props.keys())
        block = [f"{f['name']}({sig})", f"    {f['description']}"]
        for name, spec in props.items():
            bits = f"    - {name}: {_render_type(spec)}"
            if name in required:
                bits += " (required)"
            else:
                bits += " (optional)"
            desc = spec.get("description")
            if desc:
                bits += " — " + desc
            block.append(bits)
        blocks.append("\n".join(block))
    return (
        "\n\n".join(blocks)
        + "\n\nArgument rules: omit any optional argument you do not want to constrain — "
        "there is no wildcard value, and an omitted filter is simply not applied. "
        "For an argument with listed values, only those exact lowercase values are accepted; "
        "anything else is rejected as an invalid argument."
    )


TOOL_SYS = (
    "You are a precise fragrance-retrieval agent working over a catalog of 131,930 perfumes. "
    "You cannot see the catalog; you must gather evidence with tools and satisfy EVERY requirement. "
    "Use exact lowercase catalog tokens for notes/accords (e.g. 'vetiver', 'woody'). "
    "Only return ids you obtained from tool results. If no perfume can satisfy all requirements, abstain.\n\n"
    "TOOLS:\n" + _compact_tools() + "\n\n" + PROTOCOL
)

RAG_SYS = (
    "You are a precise fragrance-retrieval agent. You are given a list of CANDIDATE perfumes retrieved "
    "from the catalog. Choose one candidate that satisfies EVERY requirement in the request, using ONLY "
    "the information shown. If none of the candidates satisfies all requirements, abstain.\n\n" + ONESHOT_PROTOCOL
)

PARAM_SYS = (
    "You are a knowledgeable perfume expert. You do NOT have access to any catalog or tools. "
    "Name one real, existing perfume that you believe satisfies the request. If you believe no real "
    "perfume can satisfy all requirements, abstain. Give the perfume name in the answer.\n\n"
    'Reply with EXACTLY ONE JSON object: {"action":"final_answer","perfumes":[{"name":"<perfume>"}]} '
    'or {"action":"abstain","reason":"..."}.\n'
)


# --------------------------------------------------------------------------
# Retrieval for the RAG condition (lexical overlap via inverted index).
# --------------------------------------------------------------------------
def retrieve(cat: Catalog, task, k: int = 20) -> list[dict]:
    pos_notes = [normalize_token(n) for n in task.constraints.get("required_notes", [])]
    pos_accords = [normalize_token(a) for a in task.constraints.get("required_accords", [])]
    exclude = normalize_token(task.exclude_note) if task.exclude_note else None

    counts: Counter[int] = Counter()
    if not pos_notes and not pos_accords and task.reference_id in cat.by_id:
        pos_notes = list(cat.by_id[task.reference_id].note_set)

    for n in pos_notes:
        for pid in cat.note_index.get(n, set()):
            counts[pid] += 1
    for a in pos_accords:
        for pid in cat.accord_index.get(a, set()):
            counts[pid] += 1

    if not counts:  # fallback: popular perfumes
        ranked = sorted(cat.by_id.values(), key=lambda p: -p.people)[:k]
        ids = [p.id for p in ranked]
    else:
        ids = [pid for pid, _ in counts.most_common(k * 2)]
        if task.reference_id in ids:
            ids.remove(task.reference_id)
        ids = ids[:k]

    env = ToolEnv(cat)
    recs = []
    for pid in ids:
        r = env._get(pid)
        recs.append({
            "id": r["id"], "name": r["name"], "brand": r["brand"],
            "notes": r["notes"], "accords": r["accords"],
            "longevity": r["longevity"], "sillage": r["sillage"],
            "seasons_suitable": r["seasons_suitable"], "daypart_suitable": r["daypart_suitable"],
            "rating": r["rating"],
        })
    return recs


# --------------------------------------------------------------------------
# Episode runners
# --------------------------------------------------------------------------
def _truncate(s: str, n: int = 2400) -> str:
    return s if len(s) <= n else s[:n] + " …(truncated)"


def run_tool_episode(client, cat, task, max_turns=8):
    env = ToolEnv(cat)
    messages = [{"role": "system", "content": TOOL_SYS},
                {"role": "user", "content": task.prompt}]
    pt = ct = 0
    lat = 0.0
    malformed = 0
    answer = {"action": "final_answer", "perfumes": []}
    turns = 0
    for _ in range(max_turns):
        turns += 1
        resp = client.chat(messages)
        pt += resp.prompt_tokens; ct += resp.completion_tokens; lat += resp.latency_s
        act = parse_action(resp.text)
        if act is None:
            malformed += 1
            messages.append({"role": "assistant", "content": resp.text})
            messages.append({"role": "user", "content": "Invalid format. Reply with exactly one JSON action object."})
            continue
        if act["action"] == "call_tool":
            obs = env.call(act["tool"], act.get("args", {}))
            messages.append({"role": "assistant", "content": resp.text})
            messages.append({"role": "user", "content": _truncate("OBSERVATION: " + json.dumps(obs))})
            continue
        answer = act
        break
    return answer, env, dict(n_turns=turns, malformed=malformed, prompt_tokens=pt,
                             completion_tokens=ct, latency_s=lat)


def build_oneshot_messages(cat, task, condition, k=20):
    """Build the (single-turn) message list for parametric / rag conditions.

    Shared by the local OpenAI path and the offline vLLM batched runner.
    """
    if condition == "rag":
        recs = retrieve(cat, task, k)
        ctx = "CANDIDATES:\n" + "\n".join(json.dumps(r) for r in recs)
        return [{"role": "system", "content": RAG_SYS},
                {"role": "user", "content": ctx + "\n\nREQUEST: " + task.prompt}]
    return [{"role": "system", "content": PARAM_SYS},
            {"role": "user", "content": task.prompt}]


def build_tool_messages(task):
    return [{"role": "system", "content": TOOL_SYS},
            {"role": "user", "content": task.prompt}]


def run_oneshot_episode(client, cat, task, condition, k=20):
    messages = build_oneshot_messages(cat, task, condition, k)
    pt = ct = 0
    lat = 0.0
    malformed = 0
    answer = {"action": "final_answer", "perfumes": []}
    for _ in range(2):  # allow one reformat retry
        resp = client.chat(messages)
        pt += resp.prompt_tokens; ct += resp.completion_tokens; lat += resp.latency_s
        act = parse_action(resp.text)
        if act is not None:
            answer = act
            break
        malformed += 1
        messages.append({"role": "assistant", "content": resp.text})
        messages.append({"role": "user", "content": "Invalid format. Reply with exactly one JSON action object."})
    return answer, None, dict(n_turns=1, malformed=malformed, prompt_tokens=pt,
                              completion_tokens=ct, latency_s=lat)


def run_episode(client, cat, task, condition: str, model: str, k=20, max_turns=8) -> EpisodeMetrics:
    if condition == "tool":
        answer, env, st = run_tool_episode(client, cat, task, max_turns=max_turns)
    elif condition in ("rag", "parametric"):
        answer, env, st = run_oneshot_episode(client, cat, task, condition, k=k)
    else:
        raise ValueError(condition)
    return score(cat, task, answer, condition=condition, model=model, env=env, **st)
