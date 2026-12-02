"""Canonical parsing + deterministic predicate layer for ScentBench.

Everything that turns raw Fragrantica fields into structured, verifiable
attributes lives here. The agent tools, the task generator, and the
ground-truth validator all import from this module so that the environment and
the ground truth are self-consistent *by construction*: a task is only ever
generated with an answer that the exact same predicate code can verify.

Design principles
-----------------
* Determinism: no randomness, no model calls. Pure functions of the catalog.
* Confidence gating: community vote aggregates (season, daypart, longevity,
  sillage) are only treated as ground-truth-bearing when the number of
  supporting votes clears an explicit threshold. This keeps the benchmark
  honest about label reliability (see handout "Dataset-specific opportunity").
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Confidence thresholds (documented, tunable in one place).
# ---------------------------------------------------------------------------

# Minimum number of raters (`people`) before we trust a perfume's vote-based
# aggregates (season / daypart / longevity / sillage) enough to derive a label.
MIN_PEOPLE_FOR_VOTES = 50

# A season/daypart category counts as "suitable" when its share of votes within
# its group is at least this high. 0.30 for seasons (>= parity across 4 seasons
# would be 0.25) and 0.55 for the binary day/night split.
SEASON_SHARE_THRESHOLD = 0.30
DAYPART_SHARE_THRESHOLD = 0.55

# Longevity (1..5) and sillage (1..4) category cut points on the community mean.
LONGEVITY_BINS = {"weak": (1.0, 2.5), "moderate": (2.5, 3.5), "long": (3.5, 5.0)}
SILLAGE_BINS = {"intimate": (1.0, 2.0), "moderate": (2.0, 3.0), "strong": (3.0, 4.0)}

SEASONS = ("winter", "spring", "summer", "autumn")
DAYPARTS = ("day", "night")


# ---------------------------------------------------------------------------
# Raw-field parsing.
# ---------------------------------------------------------------------------

def normalize_token(name: str) -> str:
    """Canonical key for a note or accord: lowercase, hyphen->space, squeezed."""
    if name is None:
        return ""
    s = str(name).strip().lower()
    s = s.replace("-", " ")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def parse_pipe_list(cell) -> list[str]:
    """Parse a `A|B|C` cell (notes_top/middle/base/flat) into display names."""
    if cell is None:
        return []
    s = str(cell).strip()
    if not s or s.lower() == "nan":
        return []
    return [p.strip() for p in s.split("|") if p.strip()]


def parse_accords(cell) -> dict[str, int]:
    """Parse `citrus:100|green:41` into {canonical_name: strength}."""
    out: dict[str, int] = {}
    if cell is None:
        return out
    s = str(cell).strip()
    if not s or s.lower() == "nan":
        return out
    for part in s.split("|"):
        if ":" not in part:
            continue
        name, _, strength = part.rpartition(":")
        key = normalize_token(name)
        try:
            out[key] = int(float(strength))
        except ValueError:
            continue
    return out


# ---------------------------------------------------------------------------
# Normalized record.
# ---------------------------------------------------------------------------

@dataclass
class Perfume:
    """A normalized, query-ready perfume record."""

    id: int
    name: str
    brand: str
    year: int | None
    gender: str | None

    # Raw display notes, tier-preserving. `notes.tiered` XOR `notes.flat`:
    # a perfume has either top/middle/base OR a single flat list, never both.
    notes_top: list[str] = field(default_factory=list)
    notes_middle: list[str] = field(default_factory=list)
    notes_base: list[str] = field(default_factory=list)
    notes_flat: list[str] = field(default_factory=list)

    accords: dict[str, int] = field(default_factory=dict)  # canonical -> strength

    rating_avg: float | None = None
    vote_count: int = 0
    people: int = 0

    longevity_avg: float | None = None
    sillage_avg: float | None = None

    season_votes: dict[str, int] = field(default_factory=dict)
    daypart_votes: dict[str, int] = field(default_factory=dict)

    # ---- derived note set (canonical, tier-agnostic) ---------------------
    @property
    def note_set(self) -> set[str]:
        return {
            normalize_token(n)
            for n in (self.notes_top + self.notes_middle + self.notes_base + self.notes_flat)
            if n
        }

    @property
    def accord_set(self) -> set[str]:
        return set(self.accords.keys())

    @property
    def has_notes(self) -> bool:
        return bool(self.note_set)

    @property
    def votes_trustworthy(self) -> bool:
        return self.people >= MIN_PEOPLE_FOR_VOTES

    # ---- derived, confidence-gated categorical labels --------------------
    def season_label(self, season: str) -> bool | None:
        """True/False if confidently (not) a `season` fragrance, else None."""
        if not self.votes_trustworthy:
            return None
        total = sum(self.season_votes.get(s, 0) for s in SEASONS)
        if total <= 0:
            return None
        share = self.season_votes.get(season, 0) / total
        return share >= SEASON_SHARE_THRESHOLD

    def daypart_label(self, part: str) -> bool | None:
        if not self.votes_trustworthy:
            return None
        total = sum(self.daypart_votes.get(p, 0) for p in DAYPARTS)
        if total <= 0:
            return None
        share = self.daypart_votes.get(part, 0) / total
        return share >= DAYPART_SHARE_THRESHOLD

    def longevity_label(self) -> str | None:
        return _bin_value(self.longevity_avg, LONGEVITY_BINS, self.votes_trustworthy)

    def sillage_label(self) -> str | None:
        return _bin_value(self.sillage_avg, SILLAGE_BINS, self.votes_trustworthy)


def _bin_value(value, bins, trustworthy) -> str | None:
    if not trustworthy or value is None:
        return None
    for label, (lo, hi) in bins.items():
        # inclusive low, exclusive high, except the top bin is inclusive.
        if lo <= value < hi or (hi == max(h for _, h in bins.values()) and value == hi):
            return label
    return None
