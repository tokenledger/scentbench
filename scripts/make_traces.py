"""Deterministic ORACLE tool traces for LoRA SFT of Qwen3-0.6B.

Why this exists
---------------
Measured diagnostic: Qwen3-0.6B is 100% protocol-compliant on turn 1 of the tool
condition and then collapses from turn 2 onward (digit explosions to the 512-token
cap, broken JSON, repetition loops) *regardless of observation size*. The missing
skill is maintaining coherent structured generation across a multi-turn exchange,
so we supervise exactly that: full oracle episodes, several turns deep.

Format contract (violating any of these wastes the whole training run)
----------------------------------------------------------------------
* messages are built with `scentbench.agent.build_tool_messages` (so the system
  prompt is always the *live* TOOL_SYS, including the tool-spec enum values);
* observations are `_truncate("OBSERVATION: " + json.dumps(obs))` using the same
  `scentbench.tools.ToolEnv` that runs at eval time -- i.e. byte-identical to
  `scentbench.vllm_runner.run_tool_batch`;
* every emitted trace is re-scored with `scentbench.validator.score`; a trace is
  only kept if the oracle episode scores success == 1.

Nothing here duplicates a prompt string or a schema: all of it is imported.

Usage
-----
  python -m scripts.make_traces tasks   --seed 1234 --out results/finetune/train_tasks.jsonl
  python -m scripts.make_traces traces  --tasks results/finetune/train_tasks.jsonl --limit 50
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from scentbench.agent import build_tool_messages, _truncate
from scentbench.catalog import Catalog
from scentbench.llm import parse_action
from scentbench.tasks import Task, TaskGenerator, load_tasks
from scentbench.tools import ToolEnv, SIMILAR_TOPK
from scentbench.validator import score

ROOT = Path(__file__).resolve().parent.parent
EVAL_TASKS = ROOT / "results" / "tasks.jsonl"

# Per-level pool targets. L1 is capped by the usable-note vocabulary (~204 notes
# => ~204 distinct single-note lookups), so asking for more only burns retries.
POOL_TARGETS = {1: 200, 2: 800, 3: 800, 4: 800, 5: 300, 6: 300, 7: 250, 8: 800}
# Run (a) PRIMARY: all eight levels. Run (b) TRANSFER: L1-L4 only, sized to a
# comparable total so the two runs differ in level *coverage*, not data volume.
SPLIT_ALL = {1: 200, 2: 350, 3: 350, 4: 350, 5: 300, 6: 300, 7: 250, 8: 350}
SPLIT_L14 = {1: 200, 2: 800, 3: 800, 4: 800}


# ---------------------------------------------------------------- contamination
def content_key(t) -> str:
    """Identity of a task *instance* independent of its random id string."""
    d = t.constraints if isinstance(t.constraints, dict) else {}
    return json.dumps(
        {
            "level": t.level,
            "kind": t.kind,
            "constraints": d,
            "reference_id": t.reference_id,
            "exclude_note": t.exclude_note,
        },
        sort_keys=True,
    )


def contamination_report(train: list[Task], eval_tasks: list[Task]) -> dict:
    tr_ids = {t.id for t in train}
    ev_ids = {t.id for t in eval_tasks}
    tr_keys = Counter(content_key(t) for t in train)
    ev_keys = {content_key(t) for t in eval_tasks}
    return {
        "n_train": len(train),
        "n_eval": len(eval_tasks),
        "id_intersection": len(tr_ids & ev_ids),
        "content_intersection": len(set(tr_keys) & ev_keys),
        "train_internal_dupes": sum(c - 1 for c in tr_keys.values()),
    }


def drop_contaminated(train: list[Task], eval_tasks: list[Task]) -> list[Task]:
    """Remove any training task whose *content* (not just id) appears in eval."""
    ev_ids = {t.id for t in eval_tasks}
    ev_keys = {content_key(t) for t in eval_tasks}
    seen: set[str] = set()
    out = []
    for t in train:
        k = content_key(t)
        if t.id in ev_ids or k in ev_keys or k in seen:
            continue
        seen.add(k)
        out.append(t)
    return out


# ------------------------------------------------------------------ task pool
def generate_pool(cat: Catalog, seed: int, targets: dict[int, int],
                  try_factor: int = 25, stall_limit: int = 400) -> list[Task]:
    """Like TaskGenerator.generate but with a bounded stall budget.

    `TaskGenerator.generate` retries `per_level * 60` times; for L1 (whose unique
    space is ~204 tasks) that spins for tens of minutes. We stop a level as soon
    as it has produced `stall_limit` consecutive duplicates/failures.
    """
    gen = TaskGenerator(cat, seed=seed)
    makers = {1: gen.l1, 2: gen.l2, 3: gen.l3, 4: gen.l4,
              5: gen.l5, 6: gen.l6, 7: gen.l7, 8: gen.l8}
    tasks: list[Task] = []
    for level in sorted(targets):
        fn = makers[level]
        want = targets[level]
        got = tries = stall = 0
        seen: set[str] = set()
        t0 = time.time()
        while got < want and tries < want * try_factor and stall < stall_limit:
            tries += 1
            t = fn()
            if t is None:
                stall += 1
                continue
            k = content_key(t)
            if k in seen:
                stall += 1
                continue
            seen.add(k)
            tasks.append(t)
            got += 1
            stall = 0
        print(f"  L{level}: {got}/{want} ({tries} tries, {time.time() - t0:.0f}s)", flush=True)
    return tasks


def split_pool(pool: list[Task], targets: dict[int, int], seed: int) -> list[Task]:
    rng = random.Random(seed)
    by_level: dict[int, list[Task]] = {}
    for t in pool:
        by_level.setdefault(t.level, []).append(t)
    out = []
    for lvl in sorted(targets):
        got = by_level.get(lvl, [])[:]
        rng.shuffle(got)
        out += got[: targets[lvl]]
    return out


# ---------------------------------------------------------------------- traces
def _act(d: dict) -> str:
    """Serialize an action exactly in the style the protocol block advertises."""
    return json.dumps(d, separators=(",", ":"))


def _obs_msg(obs: dict) -> dict:
    # byte-identical to vllm_runner.run_tool_batch
    return {"role": "user", "content": _truncate("OBSERVATION: " + json.dumps(obs))}


def _search_args(task, rng) -> dict:
    a = {k: v for k, v in (task.constraints or {}).items() if v not in (None, [], "")}
    a["limit"] = rng.choice([5, 10])
    return a


ABSTAIN_REASON = "no perfume in the catalog satisfies all of the requirements"


def build_trace(cat: Catalog, task, rng: random.Random) -> dict | None:
    """One deterministic oracle episode -> chat messages, or None if not solvable.

    Trace shapes (all end in a verified-correct final_answer / abstain):
      L1-L4      search -> [validate | get_perfume] -> final_answer
      L8         search -> validate -> final_answer   (distractors: always check)
      L5         find_similar -> [validate] -> final_answer
      L6         get_perfume -> find_similar -> final_answer   (2 hops, 3 turns)
      L7         search (count 0) -> abstain
    """
    env = ToolEnv(cat)
    msgs = build_tool_messages(task)
    actions: list[str] = []

    def step(action: dict) -> dict:
        """Emit an assistant tool call + the resulting observation message."""
        text = _act(action)
        actions.append(text)
        msgs.append({"role": "assistant", "content": text})
        obs = env.call(action["tool"], action["args"])
        msgs.append(_obs_msg(obs))
        return obs

    def finish(action: dict):
        text = _act(action)
        actions.append(text)
        msgs.append({"role": "assistant", "content": text})

    kind = task.kind

    if kind == "abstention":
        obs = step({"action": "call_tool", "tool": "search_perfumes",
                    "args": _search_args(task, rng)})
        if obs.get("count") != 0:
            return None
        finish({"action": "abstain", "reason": ABSTAIN_REASON})

    elif kind == "multihop":
        obs = step({"action": "call_tool", "tool": "get_perfume",
                    "args": {"id": task.reference_id}})
        if task.exclude_note not in (obs.get("notes") or []):
            return None
        obs = step({"action": "call_tool", "tool": "find_similar",
                    "args": {"id": task.reference_id,
                             "exclude_notes": [task.exclude_note],
                             "limit": SIMILAR_TOPK}})
        res = obs.get("results") or []
        if not res:
            return None
        finish({"action": "final_answer", "perfumes": [{"id": res[0]["id"]}]})

    elif kind == "reference":
        obs = step({"action": "call_tool", "tool": "find_similar",
                    "args": {"id": task.reference_id,
                             "exclude_notes": [task.exclude_note],
                             "limit": SIMILAR_TOPK}})
        res = obs.get("results") or []
        if not res:
            return None
        pick = res[0]["id"]
        if rng.random() < 0.30:
            step({"action": "call_tool", "tool": "validate",
                  "args": {"id": pick, "constraints": task.constraints}})
        finish({"action": "final_answer", "perfumes": [{"id": pick}]})

    else:  # lookup / conjunction / pos_neg / hetero / distractor
        obs = step({"action": "call_tool", "tool": "search_perfumes",
                    "args": _search_args(task, rng)})
        res = obs.get("results") or []
        if not res:
            return None
        pick = res[0]["id"]
        r = 0.0 if kind == "distractor" else rng.random()   # distractors: always verify
        if r < 0.30:
            step({"action": "call_tool", "tool": "validate",
                  "args": {"id": pick, "constraints": task.constraints}})
        elif r < 0.45:
            step({"action": "call_tool", "tool": "get_perfume", "args": {"id": pick}})
        finish({"action": "final_answer", "perfumes": [{"id": pick}]})

    # ---- self-verification: the oracle must actually score as a success -----
    answer = parse_action(actions[-1])
    if answer is None:
        return None
    n_assistant = sum(1 for m in msgs if m["role"] == "assistant")
    m = score(cat, task, answer, condition="tool", model="oracle", env=env,
              n_turns=n_assistant, malformed=0)
    if not m.success:
        return None
    return {"task_id": task.id, "level": task.level, "kind": task.kind,
            "n_assistant_turns": n_assistant, "messages": msgs}


def build_traces(cat: Catalog, tasks, seed: int = 0, verbose: bool = True) -> list[dict]:
    rng = random.Random(seed)
    out, dropped = [], 0
    t0 = time.time()
    for i, t in enumerate(tasks):
        tr = build_trace(cat, t, rng)
        if tr is None:
            dropped += 1
            continue
        out.append(tr)
        if verbose and (i + 1) % 500 == 0:
            print(f"  traces {i + 1}/{len(tasks)} kept={len(out)} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    if verbose:
        print(f"  built {len(out)} traces, dropped {dropped}, {time.time() - t0:.0f}s",
              flush=True)
    return out


def trace_stats(traces: list[dict]) -> dict:
    return {
        "n": len(traces),
        "by_level": dict(sorted(Counter(t["level"] for t in traces).items())),
        "assistant_turns": dict(sorted(Counter(t["n_assistant_turns"] for t in traces).items())),
        "assistant_turns_total": sum(t["n_assistant_turns"] for t in traces),
    }


# ------------------------------------------------------------------------ CLI
def cmd_tasks(args):
    cat = Catalog.load()
    eval_tasks = load_tasks(EVAL_TASKS)
    print(f"eval set: {len(eval_tasks)} tasks from {EVAL_TASKS}")
    print(f"generating pool with seed={args.seed} (eval set uses seed 0) ...")
    pool = generate_pool(cat, args.seed, POOL_TARGETS)
    print(f"pool: {len(pool)} tasks")

    rep = contamination_report(pool, eval_tasks)
    print("contamination (raw pool):", json.dumps(rep))
    clean = drop_contaminated(pool, eval_tasks)
    print(f"after dropping eval-overlapping + internal dupes: {len(clean)}")
    print("contamination (clean pool):", json.dumps(contamination_report(clean, eval_tasks)))

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for name, targets in (("all", SPLIT_ALL), ("l14", SPLIT_L14)):
        sel = split_pool(clean, targets, seed=args.seed)
        rep = contamination_report(sel, eval_tasks)
        assert rep["id_intersection"] == 0 and rep["content_intersection"] == 0, rep
        p = outdir / f"train_tasks_{name}.jsonl"
        with open(p, "w") as f:
            for t in sel:
                f.write(json.dumps(asdict(t)) + "\n")
        print(f"wrote {p} : {len(sel)} tasks "
              f"levels={dict(sorted(Counter(t.level for t in sel).items()))} "
              f"contamination={json.dumps(rep)}")


def cmd_traces(args):
    cat = Catalog.load()
    tasks = load_tasks(Path(args.tasks))
    if args.limit:
        tasks = tasks[: args.limit]
    traces = build_traces(cat, tasks, seed=args.seed)
    print(json.dumps(trace_stats(traces), indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            for tr in traces:
                f.write(json.dumps(tr) + "\n")
        print(f"wrote {args.out}")
    if args.show:
        for tr in traces[: args.show]:
            print("=" * 70)
            print(tr["task_id"], tr["level"], tr["kind"])
            for m in tr["messages"][1:]:  # skip the (long) system prompt
                print(f"--- {m['role']}: {m['content'][:400]}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("tasks", help="generate + contamination-check training tasks")
    a.add_argument("--seed", type=int, default=1234)
    a.add_argument("--outdir", default=str(ROOT / "results" / "finetune"))
    a.set_defaults(fn=cmd_tasks)

    b = sub.add_parser("traces", help="build oracle traces from a task file")
    b.add_argument("--tasks", default=str(ROOT / "results" / "finetune" / "train_tasks_all.jsonl"))
    b.add_argument("--seed", type=int, default=7)
    b.add_argument("--limit", type=int, default=0)
    b.add_argument("--out", default="")
    b.add_argument("--show", type=int, default=0)
    b.set_defaults(fn=cmd_traces)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
