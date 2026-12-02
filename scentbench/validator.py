"""Ground-truth validator: score one agent episode against a task.

All correctness signals are deterministic. Given a task, the agent's final
answer, and (optionally) the tool call log, we compute constraint satisfaction,
task success, violation, abstention correctness, hallucination, and tool-use
efficiency.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .catalog import Catalog
from .constraints import matches
from .tools import constraints_from_args


@dataclass
class EpisodeMetrics:
    task_id: str
    level: int
    condition: str
    model: str
    success: int = 0
    constraint_satisfied: int = 0
    constraint_violation: int = 0
    correct_abstention: int = 0
    wrong_abstention: int = 0
    hallucinated_answer: int = 0
    abstained: int = 0
    n_tool_calls: int = 0
    min_tool_calls: int = 0
    unnecessary_calls: int = 0
    n_turns: int = 0
    malformed_actions: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    n_constraints: int = 0
    has_negative: int = 0
    solvable: int = 0
    used_search: int = 0
    used_similar: int = 0
    used_validate: int = 0
    answer_ids: list[int] = field(default_factory=list)

    def as_row(self) -> dict:
        return self.__dict__


def _resolve(cat: Catalog, item) -> tuple[int | None, bool]:
    """Return (perfume_id, hallucinated). Accepts int id, {'id':..}, or {'name':..}."""
    if isinstance(item, dict):
        if item.get("id") is not None:
            try:
                pid = int(item["id"])
            except (ValueError, TypeError):
                return None, True
            return (pid, False) if pid in cat.by_id else (None, True)
        if item.get("name"):
            pid = cat.resolve_name(str(item["name"]))
            return (pid, pid is None)
        return None, True
    if isinstance(item, int):
        return (item, False) if item in cat.by_id else (None, True)
    if isinstance(item, str):
        # bare string: try id then name
        if item.strip().isdigit():
            pid = int(item)
            return (pid, False) if pid in cat.by_id else (None, True)
        pid = cat.resolve_name(item)
        return (pid, pid is None)
    return None, True


def _valid(cat: Catalog, task, pid: int | None) -> bool:
    if pid is None or pid not in cat.by_id:
        return False
    if task.kind in ("reference", "multihop"):
        return pid in set(task.gold_ids_ref)
    return matches(cat.by_id[pid], constraints_from_args(task.constraints))


def score(cat: Catalog, task, answer: dict, *, condition: str, model: str,
          env=None, n_turns: int = 1, malformed: int = 0,
          prompt_tokens: int = 0, completion_tokens: int = 0,
          latency_s: float = 0.0) -> EpisodeMetrics:
    m = EpisodeMetrics(
        task_id=task.id, level=task.level, condition=condition, model=model,
        min_tool_calls=task.min_tool_calls, n_turns=n_turns, malformed_actions=malformed,
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, latency_s=latency_s,
        n_constraints=task.n_constraints, has_negative=int(task.has_negative),
        solvable=int(task.solvable),
    )

    action = (answer or {}).get("action", "")
    items = (answer or {}).get("perfumes", []) or []
    abstained = action == "abstain" or (action == "final_answer" and len(items) == 0)
    m.abstained = int(abstained)

    resolved = [_resolve(cat, it) for it in items]
    ids = [pid for pid, _ in resolved if pid is not None]
    m.answer_ids = ids
    m.hallucinated_answer = int(any(h for _, h in resolved))

    all_valid = len(ids) >= 1 and all(_valid(cat, task, pid) for pid in ids) and not m.hallucinated_answer

    if task.solvable:
        if abstained:
            m.wrong_abstention = 1
        else:
            m.success = int(all_valid)
            m.constraint_satisfied = int(all_valid)
            m.constraint_violation = int(not all_valid)
    else:  # abstention task: gold set is empty
        if abstained:
            m.success = 1
            m.correct_abstention = 1
        else:
            m.constraint_violation = 1  # proposed something although none is valid

    # tool-use metrics
    if env is not None:
        names = env.call_names()
        m.n_tool_calls = len(names)
        m.used_search = int("search_perfumes" in names)
        m.used_similar = int("find_similar" in names)
        m.used_validate = int("validate" in names)
        if m.success:
            m.unnecessary_calls = max(0, m.n_tool_calls - task.min_tool_calls)
    return m
