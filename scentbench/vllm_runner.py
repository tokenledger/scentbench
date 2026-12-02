"""Self-contained *offline batched* execution of ScentBench with vLLM.

No server, no HTTP: we hold one in-process `vllm.LLM` and batch generation.
  * one-shot conditions (parametric / rag): all tasks generated in one batch
    (plus one batched retry for malformed outputs).
  * tool condition: a batched multi-turn scheduler — every turn issues ONE
    batched `llm.chat` over all still-active episodes, executes the (CPU-side,
    deterministic) tool calls, appends observations, and repeats.

This keeps GPU utilization high and the container releases the GPU the moment
`run_all` returns. Reuses the exact prompt builders / parser / validator as the
local path so results are identical up to sampling (temperature 0 => greedy).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .agent import build_oneshot_messages, build_tool_messages, _truncate
from .llm import parse_action
from .tools import ToolEnv
from .validator import score, EpisodeMetrics


def _gen(llm, conversations, sp, chat_template_kwargs=None):
    """Batched chat generation -> list of (text, prompt_tokens, completion_tokens)."""
    kw = {}
    if chat_template_kwargs:
        kw["chat_template_kwargs"] = chat_template_kwargs
    outs = llm.chat(conversations, sampling_params=sp, use_tqdm=False, **kw)
    res = []
    for o in outs:
        res.append((o.outputs[0].text or "",
                    len(o.prompt_token_ids),
                    len(o.outputs[0].token_ids)))
    return res


def run_oneshot_batch(llm, cat, tasks, condition, sp, k=20, ctk=None):
    msgs = [build_oneshot_messages(cat, t, condition, k) for t in tasks]
    gen = _gen(llm, msgs, sp, ctk)
    answers = [None] * len(tasks)
    pt = [0] * len(tasks)
    ct = [0] * len(tasks)
    malformed = [0] * len(tasks)
    retry_idx = []
    for i, (text, p, c) in enumerate(gen):
        pt[i] += p; ct[i] += c
        act = parse_action(text)
        if act is None:
            malformed[i] += 1
            msgs[i].append({"role": "assistant", "content": text})
            msgs[i].append({"role": "user", "content": "Invalid format. Reply with exactly one JSON action object."})
            retry_idx.append(i)
        else:
            answers[i] = act
    if retry_idx:
        gen2 = _gen(llm, [msgs[i] for i in retry_idx], sp, ctk)
        for j, i in enumerate(retry_idx):
            text, p, c = gen2[j]
            pt[i] += p; ct[i] += c
            act = parse_action(text)
            answers[i] = act if act is not None else {"action": "final_answer", "perfumes": []}
    out = []
    for i, t in enumerate(tasks):
        out.append(score(cat, t, answers[i] or {"action": "final_answer", "perfumes": []},
                         condition=condition, model=None, env=None, n_turns=1,
                         malformed=malformed[i], prompt_tokens=pt[i], completion_tokens=ct[i]))
    return out


@dataclass
class _Ep:
    task: object
    env: ToolEnv
    messages: list
    done: bool = False
    answer: dict = field(default_factory=lambda: {"action": "final_answer", "perfumes": []})
    turns: int = 0
    malformed: int = 0
    pt: int = 0
    ct: int = 0


def run_tool_batch(llm, cat, tasks, sp, max_turns=8, ctk=None):
    eps = [_Ep(task=t, env=ToolEnv(cat), messages=build_tool_messages(t)) for t in tasks]
    for _turn in range(max_turns):
        active = [e for e in eps if not e.done]
        if not active:
            break
        gen = _gen(llm, [e.messages for e in active], sp, ctk)
        for e, (text, p, c) in zip(active, gen):
            e.pt += p; e.ct += c; e.turns += 1
            act = parse_action(text)
            if act is None:
                e.malformed += 1
                e.messages.append({"role": "assistant", "content": text})
                e.messages.append({"role": "user", "content": "Invalid format. Reply with exactly one JSON action object."})
                continue
            if act["action"] == "call_tool":
                obs = e.env.call(act.get("tool", ""), act.get("args", {}))
                e.messages.append({"role": "assistant", "content": text})
                e.messages.append({"role": "user", "content": _truncate("OBSERVATION: " + json.dumps(obs))})
                continue
            e.answer = act
            e.done = True
    out = []
    for e in eps:
        out.append(score(cat, e.task, e.answer, condition="tool", model=None, env=e.env,
                         n_turns=e.turns, malformed=e.malformed,
                         prompt_tokens=e.pt, completion_tokens=e.ct))
    return out


def run_all(llm, cat, tasks, conditions, model_slug, sp, k=20, max_turns=8,
            chat_template_kwargs=None):
    ctk = chat_template_kwargs
    rows: list[EpisodeMetrics] = []
    if "parametric" in conditions:
        print("  [parametric] batched ...", flush=True)
        rows += run_oneshot_batch(llm, cat, tasks, "parametric", sp, k, ctk)
    if "rag" in conditions:
        print("  [rag] batched ...", flush=True)
        rows += run_oneshot_batch(llm, cat, tasks, "rag", sp, k, ctk)
    if "tool" in conditions:
        print("  [tool] batched multi-turn ...", flush=True)
        rows += run_tool_batch(llm, cat, tasks, sp, max_turns, ctk)
    for m in rows:
        m.model = model_slug
    return rows
