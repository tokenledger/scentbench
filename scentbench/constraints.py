"""Structured constraints + the single deterministic `matches` predicate.

This is the crux of ScentBench's verifiability: `matches()` is the *only* place
that decides whether a perfume satisfies a constraint set. The task generator
uses it to compute ground-truth answer sets; the validator uses it to score
agent outputs; the tools use it to answer queries. One predicate, no drift.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

from .catalog import Catalog
from .normalize import Perfume, SEASONS, DAYPARTS, normalize_token


@dataclass
class Constraints:
    required_notes: list[str] = field(default_factory=list)     # canonical tokens
    excluded_notes: list[str] = field(default_factory=list)
    required_accords: list[str] = field(default_factory=list)
    excluded_accords: list[str] = field(default_factory=list)
    gender: str | None = None                                   # male/female/unisex
    seasons: list[str] = field(default_factory=list)            # must suit ALL
    daypart: str | None = None                                  # day/night
    longevity: str | None = None                                # weak/moderate/long
    sillage: str | None = None                                  # intimate/moderate/strong
    min_rating: float | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v not in (None, [], "")}

    @property
    def n_constraints(self) -> int:
        return (
            len(self.required_notes) + len(self.excluded_notes)
            + len(self.required_accords) + len(self.excluded_accords)
            + (1 if self.gender else 0) + len(self.seasons)
            + (1 if self.daypart else 0) + (1 if self.longevity else 0)
            + (1 if self.sillage else 0) + (1 if self.min_rating else 0)
        )


def matches(p: Perfume, c: Constraints) -> bool:
    notes = p.note_set
    accords = p.accord_set

    for n in c.required_notes:
        if normalize_token(n) not in notes:
            return False
    for n in c.excluded_notes:
        if normalize_token(n) in notes:
            return False
    for a in c.required_accords:
        if normalize_token(a) not in accords:
            return False
    for a in c.excluded_accords:
        if normalize_token(a) in accords:
            return False

    if c.gender and (p.gender or "").lower() != c.gender.lower():
        return False

    # Vote-based labels: a required positive label must be *confidently* true.
    # If the label is None (untrusted), the perfume does NOT satisfy it.
    for s in c.seasons:
        if p.season_label(s) is not True:
            return False
    if c.daypart and p.daypart_label(c.daypart) is not True:
        return False
    if c.longevity and p.longevity_label() != c.longevity:
        return False
    if c.sillage and p.sillage_label() != c.sillage:
        return False
    if c.min_rating is not None and (p.rating_avg is None or p.rating_avg < c.min_rating):
        return False
    return True


def per_constraint_report(p: Perfume, c: Constraints) -> dict[str, bool]:
    """Which individual constraints a perfume passes (for validator diagnostics)."""
    notes, accords = p.note_set, p.accord_set
    r: dict[str, bool] = {}
    for n in c.required_notes:
        r[f"has:{n}"] = normalize_token(n) in notes
    for n in c.excluded_notes:
        r[f"no:{n}"] = normalize_token(n) not in notes
    for a in c.required_accords:
        r[f"accord:{a}"] = normalize_token(a) in accords
    for a in c.excluded_accords:
        r[f"no_accord:{a}"] = normalize_token(a) not in accords
    if c.gender:
        r[f"gender:{c.gender}"] = (p.gender or "").lower() == c.gender.lower()
    for s in c.seasons:
        r[f"season:{s}"] = p.season_label(s) is True
    if c.daypart:
        r[f"daypart:{c.daypart}"] = p.daypart_label(c.daypart) is True
    if c.longevity:
        r[f"longevity:{c.longevity}"] = p.longevity_label() == c.longevity
    if c.sillage:
        r[f"sillage:{c.sillage}"] = p.sillage_label() == c.sillage
    if c.min_rating is not None:
        r[f"min_rating:{c.min_rating}"] = (p.rating_avg or 0) >= c.min_rating
    return r


def gold_ids(cat: Catalog, c: Constraints, cap: int | None = None) -> list[int]:
    """All catalog ids satisfying `c`. Uses inverted indexes to stay fast."""
    # Seed candidate pool from the most selective positive index available.
    seeds: list[set[int]] = []
    for n in c.required_notes:
        seeds.append(cat.note_index.get(normalize_token(n), set()))
    for a in c.required_accords:
        seeds.append(cat.accord_index.get(normalize_token(a), set()))

    if seeds:
        candidate = set.intersection(*seeds) if len(seeds) > 1 else set(seeds[0])
    else:
        candidate = set(cat.by_id.keys())  # pure-exclusion / attribute-only task

    out = []
    for pid in candidate:
        if matches(cat.by_id[pid], c):
            out.append(pid)
            if cap and len(out) >= cap:
                break
    return out
