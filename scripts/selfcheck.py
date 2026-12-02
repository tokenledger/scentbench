"""Local, GPU-free self-check of the ScentBench pipeline.

Validates: parse_action robustness, tool environment correctness vs gold_ids,
and that the validator scores an ORACLE policy as (near) perfect and a RANDOM
policy as poor. Run: python -m scripts.selfcheck
"""
from __future__ import annotations

import json
import random

from scentbench.catalog import Catalog
from scentbench.constraints import gold_ids
from scentbench.tools import constraints_from_args
from scentbench.tasks import TaskGenerator
from scentbench.llm import parse_action, LLMResponse
from scentbench.agent import run_episode


class ScriptedClient:
    """Replays a fixed policy so we can test the harness without a GPU."""

    def __init__(self, cat, task, mode="oracle"):
        self.cat, self.task, self.mode = cat, task, mode
        self.step = 0

    def chat(self, messages):
        self.step += 1
        txt = self._policy()
        return LLMResponse(text=txt, prompt_tokens=100, completion_tokens=20, latency_s=0.001)

    def _valid_id(self):
        if self.task.kind in ("reference", "multihop"):
            return self.task.gold_ids_ref[0]
        g = gold_ids(self.cat, constraints_from_args(self.task.constraints), cap=1)
        return g[0] if g else None

    def _policy(self):
        t = self.task
        if self.mode == "random":
            return json.dumps({"action": "final_answer", "perfumes": [{"id": random.choice(list(self.cat.by_id))}]})
        # oracle
        if not t.solvable:  # abstention
            if self.step == 1:
                return json.dumps({"action": "call_tool", "tool": "search_perfumes", "args": t.constraints})
            return json.dumps({"action": "abstain", "reason": "no perfume satisfies all constraints"})
        if t.kind in ("reference", "multihop"):
            if self.step == 1:
                return json.dumps({"action": "call_tool", "tool": "find_similar",
                                   "args": {"id": t.reference_id, "exclude_notes": [t.exclude_note], "limit": 25}})
            return json.dumps({"action": "final_answer", "perfumes": [{"id": self._valid_id()}]})
        if self.step == 1:
            return json.dumps({"action": "call_tool", "tool": "search_perfumes", "args": t.constraints})
        return json.dumps({"action": "final_answer", "perfumes": [{"id": self._valid_id()}]})


def test_parse_action():
    cases = [
        ('{"action":"call_tool","tool":"search_perfumes","args":{"required_notes":["vetiver"]}}', "call_tool"),
        ('sure! ```json\n{"action":"final_answer","perfumes":[{"id":123}]}\n``` done', "final_answer"),
        ('I think {"abstain": true, "reason":"none"}', "abstain"),
        ('{"tool":"get_perfume","arguments":{"id":9}}', "call_tool"),
        ('final: {"answer":[42]}', "final_answer"),
        ('{"id": 32777, "name": "X", "notes": ["plum"]}', "final_answer"),  # echoed record
        ('{"name": "Aventus"}', "final_answer"),
        ('no json here', None),
    ]
    for txt, exp in cases:
        act = parse_action(txt)
        got = act["action"] if act else None
        assert got == exp, f"parse_action({txt!r}) -> {got}, expected {exp}"
    print("[ok] parse_action robustness")


def test_env_vs_gold(cat, gen):
    from scentbench.tools import ToolEnv
    env = ToolEnv(cat)
    ok = 0
    tasks = [gen.l1(), gen.l2(), gen.l3(), gen.l4()]
    for t in tasks:
        if t is None:
            continue
        obs = env.call("search_perfumes", {**t.constraints, "limit": 5})
        g = len(gold_ids(cat, constraints_from_args(t.constraints)))
        assert obs["count"] == g, f"search count {obs['count']} != gold {g} for {t.prompt}"
        ok += 1
    print(f"[ok] tool search count == gold_ids for {ok} tasks")


def test_oracle_vs_random(cat, gen):
    tasks = []
    for _ in range(6):
        for fn in (gen.l1, gen.l3, gen.l4, gen.l5, gen.l6, gen.l7):
            t = fn()
            if t:
                tasks.append(t)
    for mode, lo, hi in [("oracle", 0.9, 1.01), ("random", -0.01, 0.35)]:
        succ = 0
        for t in tasks:
            client = ScriptedClient(cat, t, mode=mode)
            m = run_episode(client, cat, t, "tool", model=f"scripted-{mode}")
            succ += m.success
        rate = succ / len(tasks)
        print(f"[{mode}] success={rate:.2f} over {len(tasks)} tasks")
        assert lo <= rate <= hi, f"{mode} success {rate} out of expected [{lo},{hi}]"
    print("[ok] oracle high / random low")


def main():
    print("Loading catalog ...")
    cat = Catalog.load()
    gen = TaskGenerator(cat, seed=7)
    test_parse_action()
    test_env_vs_gold(cat, gen)
    test_oracle_vs_random(cat, gen)
    print("\nALL SELF-CHECKS PASSED")


if __name__ == "__main__":
    main()
