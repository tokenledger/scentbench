"""Deterministic tool environment for ScentBench.

The environment is a pure function of the catalog: identical calls always return
identical observations. Every call is logged so the validator can compute
tool-selection accuracy, argument accuracy, unnecessary-call counts, etc.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Any

from .catalog import Catalog
from .constraints import Constraints, matches, per_constraint_report
from .normalize import normalize_token, SEASONS, DAYPARTS


# ---- Tool schemas advertised to the agent (OpenAI-style) ------------------
TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_perfumes",
            "description": (
                "Search the catalog of 131,930 perfumes with structured filters. "
                "Returns the total number of matches and up to `limit` of them. "
                "All note/accord names must be lowercase catalog tokens (e.g. 'vetiver', 'woody')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "required_notes": {"type": "array", "items": {"type": "string"}, "description": "Notes the perfume MUST contain."},
                    "excluded_notes": {"type": "array", "items": {"type": "string"}, "description": "Notes the perfume must NOT contain."},
                    "required_accords": {"type": "array", "items": {"type": "string"}, "description": "Accords the perfume MUST have (e.g. woody, citrus, sweet)."},
                    "excluded_accords": {"type": "array", "items": {"type": "string"}, "description": "Accords the perfume must NOT have."},
                    "gender": {"type": "string", "enum": ["male", "female", "unisex"]},
                    "seasons": {"type": "array", "items": {"type": "string", "enum": list(SEASONS)}, "description": "Seasons the perfume must suit."},
                    "daypart": {"type": "string", "enum": list(DAYPARTS)},
                    "longevity": {"type": "string", "enum": ["weak", "moderate", "long"]},
                    "sillage": {"type": "string", "enum": ["intimate", "moderate", "strong"]},
                    "min_rating": {"type": "number", "description": "Minimum community rating (1-5)."},
                    "limit": {"type": "integer", "description": "Max results to return (default 10)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_perfume",
            "description": "Return the full attributes (notes, accords, longevity, sillage, seasons, daypart, rating) of one perfume by id.",
            "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_similar",
            "description": "Return perfumes most similar to a reference perfume by note overlap (Jaccard). Optionally exclude perfumes containing given notes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "exclude_notes": {"type": "array", "items": {"type": "string"}},
                    "limit": {"type": "integer", "description": "Max results (default 10)."},
                },
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate",
            "description": "Check whether a perfume satisfies a set of constraints. Returns overall pass plus a per-constraint breakdown.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "constraints": {"type": "object", "description": "Same fields as search_perfumes filters."},
                },
                "required": ["id", "constraints"],
            },
        },
    },
]

TOOL_NAMES = [t["function"]["name"] for t in TOOL_SCHEMAS]

# Reference top-K used by both find_similar and the reference-task gold sets.
SIMILAR_TOPK = 25


# ---- Argument validation -------------------------------------------------
# An out-of-enum value used to be applied as a literal filter, which returned
# {"count": 0} -- indistinguishable from a legitimate "no matches" and a silent
# confound for the tool condition. We instead surface a structured error so the
# agent gets a chance to correct itself. Values are never coerced or dropped.
def _enum_specs(props: dict) -> dict[str, list]:
    """{arg_name: allowed_values} for every enum-typed property (scalar or array-of-enum)."""
    out: dict[str, list] = {}
    for name, spec in (props or {}).items():
        if not isinstance(spec, dict):
            continue
        if spec.get("enum"):
            out[name] = list(spec["enum"])
        elif spec.get("type") == "array" and isinstance(spec.get("items"), dict) and spec["items"].get("enum"):
            out[name] = list(spec["items"]["enum"])
    return out


_TOOL_PROPS: dict[str, dict] = {
    t["function"]["name"]: t["function"]["parameters"].get("properties", {}) for t in TOOL_SCHEMAS
}
_TOOL_ENUMS: dict[str, dict[str, list]] = {n: _enum_specs(p) for n, p in _TOOL_PROPS.items()}
# `validate` takes a nested `constraints` object with the same fields as search_perfumes.
_SEARCH_ENUMS = _TOOL_ENUMS["search_perfumes"]


def _invalid(arg: str, value, allowed: list) -> dict:
    return {"error": "invalid_argument", "argument": arg, "value": value, "allowed": list(allowed)}


def validate_enum_args(args: dict, enums: dict[str, list], prefix: str = "") -> dict | None:
    """Return a structured error for the first out-of-enum value, else None.

    Deterministic: arguments are checked in schema order, so the same bad call
    always produces the same error.
    """
    if not isinstance(args, dict):
        return None
    for name, allowed in enums.items():
        if name not in args:
            continue
        val = args.get(name)
        if val is None:
            continue
        for v in (val if isinstance(val, (list, tuple, set)) else [val]):
            if v not in allowed:
                return _invalid(prefix + name, v, allowed)
    return None


def _validate_call_args(name: str, args: dict) -> dict | None:
    err = validate_enum_args(args, _TOOL_ENUMS.get(name, {}))
    if err:
        return err
    if name == "validate":
        return validate_enum_args((args or {}).get("constraints") or {}, _SEARCH_ENUMS, prefix="constraints.")
    return None


def _drop_null_min_rating(a: dict) -> dict:
    """`min_rating: 0` means "no rating constraint", not "must have a rating".

    `matches()` (constraints.py) rejects unrated perfumes for ANY non-None
    min_rating, so a literal 0 silently excluded every unrated perfume. We do
    NOT touch that shared predicate (it also defines gold labels); we only stop
    a meaningless bound from entering the query on the tool path.
    """
    if not isinstance(a, dict) or a.get("min_rating") is None:
        return a
    try:
        if float(a["min_rating"]) <= 0:
            a = {k: v for k, v in a.items() if k != "min_rating"}
    except (TypeError, ValueError):
        pass
    return a


def _as_list(x) -> list[str]:
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    return list(x)


def constraints_from_args(a: dict) -> Constraints:
    return Constraints(
        required_notes=[normalize_token(n) for n in _as_list(a.get("required_notes"))],
        excluded_notes=[normalize_token(n) for n in _as_list(a.get("excluded_notes"))],
        required_accords=[normalize_token(n) for n in _as_list(a.get("required_accords"))],
        excluded_accords=[normalize_token(n) for n in _as_list(a.get("excluded_accords"))],
        gender=(a.get("gender") or None),
        seasons=[str(s).lower() for s in _as_list(a.get("seasons"))],
        daypart=(a.get("daypart") or None),
        longevity=(a.get("longevity") or None),
        sillage=(a.get("sillage") or None),
        min_rating=a.get("min_rating"),
    )


@dataclass
class ToolCall:
    name: str
    args: dict
    ok: bool
    error: str | None = None


class ToolEnv:
    def __init__(self, cat: Catalog):
        self.cat = cat
        self.calls: list[ToolCall] = []

    def reset(self):
        self.calls = []

    # -- similarity (deterministic, cached) --------------------------------
    @functools.lru_cache(maxsize=4096)
    def _note_set(self, pid: int) -> frozenset[str]:
        return frozenset(self.cat.by_id[pid].note_set)

    def _similar(self, pid: int, exclude_notes: tuple[str, ...], limit: int) -> list[tuple[int, float]]:
        ref = self._note_set(pid)
        if not ref:
            return []
        excl = {normalize_token(n) for n in exclude_notes}
        # Restrict comparison to perfumes sharing >=1 note (via note_index) for speed.
        cand: set[int] = set()
        for n in ref:
            cand |= self.cat.note_index.get(n, set())
        cand.discard(pid)
        scored = []
        for other in cand:
            os = self._note_set(other)
            if excl & os:
                continue
            inter = len(ref & os)
            if not inter:
                continue
            union = len(ref | os)
            scored.append((other, inter / union))
        # deterministic ordering: score desc, then id asc
        scored.sort(key=lambda t: (-t[1], t[0]))
        return scored[:limit]

    # -- dispatch ----------------------------------------------------------
    def call(self, name: str, args: dict) -> dict:
        try:
            bad = _validate_call_args(name, args if isinstance(args, dict) else {})
            if bad is not None:
                self.calls.append(ToolCall(name, args, False, "invalid_argument"))
                return bad
            if name == "search_perfumes":
                obs = self._search(args)
            elif name == "get_perfume":
                obs = self._get(int(args["id"]))
            elif name == "find_similar":
                obs = self._find_similar(args)
            elif name == "validate":
                obs = self._validate(args)
            else:
                self.calls.append(ToolCall(name, args, False, "unknown_tool"))
                return {"error": f"unknown tool '{name}'. Available: {TOOL_NAMES}"}
            self.calls.append(ToolCall(name, args, True))
            return obs
        except Exception as e:  # never crash the episode on a bad call
            self.calls.append(ToolCall(name, args, False, str(e)))
            return {"error": f"{type(e).__name__}: {e}"}

    # -- individual tools --------------------------------------------------
    def _search(self, a: dict) -> dict:
        c = constraints_from_args(_drop_null_min_rating(a))
        limit = int(a.get("limit", 10) or 10)
        # seed pool from selective index
        seeds = []
        for n in c.required_notes:
            seeds.append(self.cat.note_index.get(n, set()))
        for ac in c.required_accords:
            seeds.append(self.cat.accord_index.get(ac, set()))
        pool = set.intersection(*seeds) if len(seeds) > 1 else (set(seeds[0]) if seeds else set(self.cat.by_id))
        results = []
        count = 0
        for pid in pool:
            if matches(self.cat.by_id[pid], c):
                count += 1
                if len(results) < limit:
                    p = self.cat.by_id[pid]
                    results.append({"id": p.id, "name": p.name, "brand": p.brand})
        return {"count": count, "results": results, "truncated": count > len(results)}

    def _get(self, pid: int) -> dict:
        p = self.cat.by_id.get(pid)
        if p is None:
            return {"error": f"no perfume with id {pid}"}
        seasons_ok = [s for s in SEASONS if p.season_label(s) is True]
        daypart_ok = [d for d in DAYPARTS if p.daypart_label(d) is True]
        return {
            "id": p.id, "name": p.name, "brand": p.brand, "gender": p.gender,
            "notes": sorted(p.note_set),
            "accords": sorted(p.accord_set),
            "longevity": p.longevity_label(),
            "sillage": p.sillage_label(),
            "seasons_suitable": seasons_ok,
            "daypart_suitable": daypart_ok,
            "rating": round(p.rating_avg, 2) if p.rating_avg else None,
        }

    def _find_similar(self, a: dict) -> dict:
        pid = int(a["id"])
        if pid not in self.cat.by_id:
            return {"error": f"no perfume with id {pid}"}
        limit = int(a.get("limit", 10) or 10)
        excl = tuple(sorted(normalize_token(n) for n in _as_list(a.get("exclude_notes"))))
        sim = self._similar(pid, excl, limit)
        return {
            "results": [
                {"id": i, "name": self.cat.by_id[i].name, "brand": self.cat.by_id[i].brand, "similarity": round(s, 3)}
                for i, s in sim
            ]
        }

    def _validate(self, a: dict) -> dict:
        pid = int(a["id"])
        if pid not in self.cat.by_id:
            return {"error": f"no perfume with id {pid}"}
        c = constraints_from_args(_drop_null_min_rating(a.get("constraints", {}) or {}))
        p = self.cat.by_id[pid]
        rep = per_constraint_report(p, c)
        return {"id": pid, "overall": all(rep.values()) if rep else True, "per_constraint": rep}

    # -- metrics helpers ---------------------------------------------------
    def n_calls(self) -> int:
        return len(self.calls)

    def call_names(self) -> list[str]:
        return [c.name for c in self.calls]
