"""LLM client (OpenAI-compatible) + robust JSON-action parsing.

The agent uses a model-agnostic JSON protocol rather than vendor tool-calling so
that (a) it works identically for 0.5B .. 14B models, and (b) we can measure
malformed-call rate and argument accuracy directly.
"""
from __future__ import annotations

import functools
import json
import re
import time
from dataclasses import dataclass


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0


# --------------------------------------------------------------------------
# Action parsing
# --------------------------------------------------------------------------
_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
# Qwen3 (and other chat models) emit native tool calls wrapped in these tags.
_TOOLCALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

# Keys a native tool call may use for its argument object.
_ARG_KEYS = ("args", "arguments", "parameters")


@functools.lru_cache(maxsize=1)
def _known_tool_names() -> tuple[str, ...]:
    from .tools import TOOL_NAMES  # local import: tools.py must not import llm.py
    return tuple(TOOL_NAMES)


def _iter_json_objects(text: str):
    """Yield candidate top-level {...} substrings, last-first (scan from end)."""
    stack = []
    starts = []
    spans = []
    for i, ch in enumerate(text):
        if ch == "{":
            stack.append(i)
        elif ch == "}" and stack:
            start = stack.pop()
            if not stack:
                spans.append((start, i + 1))
    for start, end in reversed(spans):
        yield text[start:end]


def parse_action(text: str) -> dict | None:
    """Extract the agent's intended action from raw model text. Lenient."""
    candidates = []
    candidates += _FENCE.findall(text)
    candidates += list(_iter_json_objects(text))
    # Native <tool_call>{...}</tool_call> payloads. Appended (never prepended) so
    # the existing candidate ordering -- and therefore every input that already
    # parses -- is unchanged; this only adds a fallback.
    for inner in _TOOLCALL.findall(text):
        candidates += list(_iter_json_objects(inner))
    for c in candidates:
        try:
            obj = json.loads(c)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(obj, dict):
            continue
        act = _normalize_action(obj)
        if act:
            return act
    return None


def _native_tool_name(obj: dict) -> str | None:
    """Detect the vendor-native tool-call shape {"name": <tool>, "arguments": {...}}.

    Deliberately strict: the name must be one of the *actual* tool names AND an
    argument object must be present. Nothing is guessed -- an object that only
    looks tool-ish falls through and is counted as malformed.
    """
    if obj.get("action") in ("final_answer", "abstain"):
        return None
    nm = obj.get("name") or obj.get("tool_name")
    if not isinstance(nm, str) or nm not in _known_tool_names():
        return None
    if not any(k in obj for k in _ARG_KEYS):
        return None
    return nm


def _normalize_action(obj: dict) -> dict | None:
    a = obj.get("action")
    native = _native_tool_name(obj)
    if a == "call_tool" or native or ("tool" in obj and "perfumes" not in obj and "answer" not in obj):
        tool = obj.get("tool") or native or obj.get("name")
        if not tool:
            return None
        args = obj.get("args", obj.get("arguments", obj.get("parameters", {})))
        return {"action": "call_tool", "tool": tool, "args": args or {}}
    if a == "abstain" or obj.get("abstain") is True:
        return {"action": "abstain", "reason": obj.get("reason", "")}
    if a == "final_answer" or "perfumes" in obj or "answer" in obj:
        perfumes = obj.get("perfumes", obj.get("answer", []))
        if isinstance(perfumes, (int, str, dict)):
            perfumes = [perfumes]
        norm = []
        for it in perfumes or []:
            if isinstance(it, (int, str)):
                norm.append({"id": it} if str(it).strip().lstrip("-").isdigit() else {"name": it})
            elif isinstance(it, dict):
                norm.append(it)
        return {"action": "final_answer", "perfumes": norm}

    # Lenient fallback: a bare record / id selection (common with small models
    # that echo a candidate instead of using the action wrapper) is read as
    # "final answer: this perfume". Applied uniformly across model sizes.
    for key in ("id", "perfume_id", "selected_id"):
        if key in obj and str(obj.get(key)).strip().lstrip("-").isdigit():
            return {"action": "final_answer", "perfumes": [{"id": obj[key]}]}
    if isinstance(obj.get("name"), str) and "parameters" not in obj:
        # ... but a bare tool NAME is not a perfume. Without an argument object we
        # cannot know what call was intended, so leave it unparsed (malformed)
        # rather than inventing a recommendation for a perfume that does not exist.
        if obj["name"] in _known_tool_names():
            return None
        return {"action": "final_answer", "perfumes": [{"name": obj["name"]}]}
    return None


# --------------------------------------------------------------------------
# OpenAI-compatible client (works with vLLM server)
# --------------------------------------------------------------------------
class OpenAIClient:
    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY",
                 temperature: float = 0.0, max_tokens: int = 512, timeout: float = 120):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def chat(self, messages: list[dict]) -> LLMResponse:
        last_err = None
        for attempt in range(3):
            t0 = time.time()
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=messages,
                    temperature=self.temperature, max_tokens=self.max_tokens,
                )
                dt = time.time() - t0
                u = r.usage
                return LLMResponse(
                    text=r.choices[0].message.content or "",
                    prompt_tokens=getattr(u, "prompt_tokens", 0),
                    completion_tokens=getattr(u, "completion_tokens", 0),
                    latency_s=dt,
                )
            except Exception as e:  # transient server/context errors
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        return LLMResponse(text=f'{{"action":"abstain","reason":"client_error:{last_err}"}}', latency_s=0.0)
