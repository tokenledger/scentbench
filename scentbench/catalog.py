"""Load and normalize the Fragrantica CSV into a query-ready catalog.

The catalog is the single source of truth for both the deterministic tool
environment and the ground-truth validator.
"""
from __future__ import annotations

import functools
import os
from pathlib import Path

import pandas as pd

from .normalize import (
    Perfume,
    normalize_token,
    parse_accords,
    parse_pipe_list,
)

ROOT = Path(__file__).resolve().parent.parent
# Allow overriding the catalog location (e.g. a mounted volume on Modal).
RAW_CSV = Path(os.environ.get("SCENTBENCH_CSV", ROOT / "data" / "raw" / "perfumes.csv"))
PROCESSED = ROOT / "data" / "processed" / "catalog.parquet"

# Columns we actually consume (keeps memory + load time down).
USE_COLS = [
    "id", "name", "brand", "year", "gender",
    "rating_avg", "vote_count", "people",
    "longevity_avg", "sillage_avg",
    "winter", "spring", "summer", "autumn", "day", "night",
    "accords", "notes_top", "notes_middle", "notes_base", "notes_flat",
]


def load_raw(path: Path = RAW_CSV, nrows: int | None = None) -> pd.DataFrame:
    return pd.read_csv(path, usecols=USE_COLS, nrows=nrows, low_memory=False)


def _row_to_perfume(row) -> Perfume:
    def _i(x):
        return int(x) if pd.notna(x) else 0

    def _f(x):
        return float(x) if pd.notna(x) else None

    return Perfume(
        id=int(row["id"]),
        name=str(row["name"]) if pd.notna(row["name"]) else "",
        brand=str(row["brand"]) if pd.notna(row["brand"]) else "",
        year=int(row["year"]) if pd.notna(row["year"]) else None,
        gender=str(row["gender"]) if pd.notna(row["gender"]) else None,
        notes_top=parse_pipe_list(row["notes_top"]),
        notes_middle=parse_pipe_list(row["notes_middle"]),
        notes_base=parse_pipe_list(row["notes_base"]),
        notes_flat=parse_pipe_list(row["notes_flat"]),
        accords=parse_accords(row["accords"]),
        rating_avg=_f(row["rating_avg"]),
        vote_count=_i(row["vote_count"]),
        people=_i(row["people"]),
        longevity_avg=_f(row["longevity_avg"]),
        sillage_avg=_f(row["sillage_avg"]),
        season_votes={s: _i(row[s]) for s in ("winter", "spring", "summer", "autumn")},
        daypart_votes={p: _i(row[p]) for p in ("day", "night")},
    )


class Catalog:
    """In-memory catalog with fast membership indexes for the tool layer."""

    def __init__(self, perfumes: list[Perfume]):
        self.perfumes = perfumes
        self.by_id: dict[int, Perfume] = {p.id: p for p in perfumes}
        # inverted indexes (canonical token -> set of ids)
        self.note_index: dict[str, set[int]] = {}
        self.accord_index: dict[str, set[int]] = {}
        for p in perfumes:
            for n in p.note_set:
                self.note_index.setdefault(n, set()).add(p.id)
            for a in p.accord_set:
                self.accord_index.setdefault(a, set()).add(p.id)

    def __len__(self) -> int:
        return len(self.perfumes)

    # -- name resolution (for scoring the parametric baseline fairly) ------
    @functools.cached_property
    def _name_index(self) -> dict[str, list[int]]:
        idx: dict[str, list[int]] = {}
        for p in self.perfumes:
            idx.setdefault(normalize_token(p.name), []).append(p.id)
            idx.setdefault(normalize_token(f"{p.brand} {p.name}"), []).append(p.id)
        return idx

    def resolve_name(self, name: str) -> int | None:
        """Map a free-text perfume name to the most popular matching catalog id."""
        if not name:
            return None
        key = normalize_token(name)
        cands = self._name_index.get(key)
        if not cands:
            # try stripping a leading brand token progressively
            toks = key.split()
            for i in range(1, len(toks)):
                cands = self._name_index.get(" ".join(toks[i:]))
                if cands:
                    break
        if not cands:
            return None
        # most popular referent = max raters
        return max(cands, key=lambda pid: self.by_id[pid].people)

    # -- vocabularies ------------------------------------------------------
    @functools.cached_property
    def note_vocab(self) -> dict[str, int]:
        return {n: len(ids) for n, ids in sorted(self.note_index.items(), key=lambda kv: -len(kv[1]))}

    @functools.cached_property
    def accord_vocab(self) -> dict[str, int]:
        return {a: len(ids) for a, ids in sorted(self.accord_index.items(), key=lambda kv: -len(kv[1]))}

    @functools.cached_property
    def brands(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for p in self.perfumes:
            if p.brand:
                out[p.brand] = out.get(p.brand, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    # -- construction ------------------------------------------------------
    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> "Catalog":
        return cls([_row_to_perfume(r) for _, r in df.iterrows()])

    @classmethod
    def load(cls, path: Path = RAW_CSV, nrows: int | None = None) -> "Catalog":
        return cls.from_dataframe(load_raw(path, nrows=nrows))


def build_high_confidence_subset(cat: Catalog, min_people: int = 50) -> list[int]:
    """IDs whose vote aggregates we trust *and* that have notes + accords.

    This is the pool from which multi-constraint / vote-based benchmark tasks
    are generated, so every generated task has a defensible ground truth.
    """
    ids = []
    for p in cat.perfumes:
        if p.people >= min_people and p.has_notes and p.accord_set:
            ids.append(p.id)
    return ids
