"""Deliverable #1: dataset audit.

Produces `results/data_audit.json` and `paper/data_audit.md` with exact row
count, schema, missingness, field coverage, vote reliability distribution, and a
statement of which benchmark task families can be deterministically generated.

Run:  python -m scentbench.data_audit
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .catalog import Catalog, RAW_CSV, build_high_confidence_subset
from .normalize import MIN_PEOPLE_FOR_VOTES, SEASONS, DAYPARTS

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "results" / "data_audit.json"
OUT_MD = ROOT / "paper" / "data_audit.md"

LICENSE = "CC-BY-NC-SA-4.0"
SOURCE = "Fragrantica community catalog, scraped by 'Le Decanteur' (Kaggle: ledecanteur/fragrantica-perfumes)"

ALL_COLS = [  # full raw schema (from SCHEMA.md / CSV header)
    "id", "slug", "name", "brand", "year", "collection", "gender", "url",
    "rating_avg", "vote_count", "rating_b1", "rating_b2", "rating_b3", "rating_b4", "rating_b5",
    "longevity_avg", "longevity_b1", "longevity_b2", "longevity_b3", "longevity_b4", "longevity_b5",
    "sillage_avg", "sillage_b1", "sillage_b2", "sillage_b3", "sillage_b4",
    "price_value_avg", "price_value_b1", "price_value_b2", "price_value_b3", "price_value_b4", "price_value_b5",
    "have", "had", "want",
    "perceived_female", "perceived_female_leaning", "perceived_unisex", "perceived_male_leaning", "perceived_male",
    "winter", "spring", "summer", "autumn", "day", "night", "people",
    "magnitude", "compound_magnitude", "recent_magnitude", "last_comment_at", "scraped_at",
    "accords", "notes_top", "notes_middle", "notes_base", "notes_flat", "perfumers", "description",
]


def audit() -> dict:
    print("Loading full raw CSV for missingness ...")
    raw = pd.read_csv(RAW_CSV, low_memory=False)
    n = len(raw)

    missing = {c: float(raw[c].isna().mean()) for c in raw.columns}

    # Coverage of structured pipe/accord fields (non-empty string, not just non-null).
    def nonempty(col):
        s = raw[col].astype("string")
        return int(((s.notna()) & (s.str.strip().str.len() > 0)).sum())

    coverage = {
        "any_notes_tiered": int(
            ((raw[["notes_top", "notes_middle", "notes_base"]].astype("string").fillna("").apply(lambda r: r.str.len().sum(), axis=1)) > 0).sum()
        ),
        "notes_top": nonempty("notes_top"),
        "notes_middle": nonempty("notes_middle"),
        "notes_base": nonempty("notes_base"),
        "notes_flat": nonempty("notes_flat"),
        "accords": nonempty("accords"),
        "description": nonempty("description"),
        "year_known": int(raw["year"].notna().sum()),
    }

    # Vote reliability distribution.
    people = raw["people"].fillna(0).astype(int)
    vote_thresholds = [1, 10, 20, 50, 100, 200, 500]
    people_at = {t: int((people >= t).sum()) for t in vote_thresholds}
    people_pct = {
        "p50": float(np.percentile(people, 50)),
        "p75": float(np.percentile(people, 75)),
        "p90": float(np.percentile(people, 90)),
        "p99": float(np.percentile(people, 99)),
        "max": int(people.max()),
        "mean": float(people.mean()),
    }

    # Numeric attribute availability.
    attr_available = {
        "rating_avg": int(raw["rating_avg"].notna().sum()),
        "longevity_avg": int(raw["longevity_avg"].notna().sum()),
        "sillage_avg": int(raw["sillage_avg"].notna().sum()),
        "price_value_avg": int(raw["price_value_avg"].notna().sum()),
        "season_votes_any": int((raw[list(SEASONS)].fillna(0).sum(axis=1) > 0).sum()),
        "daypart_votes_any": int((raw[list(DAYPARTS)].fillna(0).sum(axis=1) > 0).sum()),
    }

    print("Building normalized catalog + indexes (131k rows) ...")
    cat = Catalog.load()
    coverage["any_notes_incl_flat"] = sum(1 for p in cat.perfumes if p.has_notes)
    note_vocab = cat.note_vocab
    accord_vocab = cat.accord_vocab
    brands = cat.brands
    hi_conf = build_high_confidence_subset(cat, MIN_PEOPLE_FOR_VOTES)

    # How many high-confidence perfumes carry each derived label type.
    hc = [cat.by_id[i] for i in hi_conf]
    label_support = {
        "high_confidence_pool": len(hc),
        "with_longevity_label": sum(1 for p in hc if p.longevity_label() is not None),
        "with_sillage_label": sum(1 for p in hc if p.sillage_label() is not None),
        "with_any_season_label": sum(
            1 for p in hc if any(p.season_label(s) for s in SEASONS)
        ),
        "with_daypart_label": sum(
            1 for p in hc if any(p.daypart_label(d) for d in DAYPARTS)
        ),
    }

    notes_per_perfume = np.array([len(p.note_set) for p in cat.perfumes])
    accords_per_perfume = np.array([len(p.accord_set) for p in cat.perfumes])

    report = {
        "source": SOURCE,
        "license": LICENSE,
        "n_perfumes": n,
        "n_columns": len(raw.columns),
        "columns": list(raw.columns),
        "missingness": missing,
        "coverage_counts": coverage,
        "coverage_pct": {k: v / n for k, v in coverage.items()},
        "numeric_attr_available": attr_available,
        "vote_reliability": {
            "min_people_threshold": MIN_PEOPLE_FOR_VOTES,
            "people_at_least": people_at,
            "people_percentiles": people_pct,
        },
        "vocab": {
            "n_unique_notes": len(note_vocab),
            "n_unique_accords": len(accord_vocab),
            "n_brands": len(brands),
            "top_notes": list(note_vocab.items())[:30],
            "all_accords": list(accord_vocab.items()),
            "top_brands": list(brands.items())[:20],
        },
        "structure_stats": {
            "notes_per_perfume_mean": float(notes_per_perfume.mean()),
            "notes_per_perfume_median": float(np.median(notes_per_perfume)),
            "accords_per_perfume_mean": float(accords_per_perfume.mean()),
            "accords_per_perfume_median": float(np.median(accords_per_perfume)),
        },
        "label_support": label_support,
    }
    return report


def to_markdown(r: dict) -> str:
    L = []
    L.append("# ScentBench Dataset Audit\n")
    L.append(f"- **Source:** {r['source']}")
    L.append(f"- **License:** {r['license']} (non-commercial, share-alike — research use only; disclose in paper)")
    L.append(f"- **Perfumes (rows):** {r['n_perfumes']:,}")
    L.append(f"- **Raw columns:** {r['n_columns']}")
    L.append(f"- **Unique notes:** {r['vocab']['n_unique_notes']:,} | **Unique accords:** {r['vocab']['n_unique_accords']} | **Brands:** {r['vocab']['n_brands']:,}\n")

    L.append("## Field coverage (share of catalog)\n")
    L.append("| Field | Count | % |")
    L.append("|---|---:|---:|")
    for k, v in r["coverage_counts"].items():
        L.append(f"| {k} | {v:,} | {100*v/r['n_perfumes']:.1f}% |")
    for k, v in r["numeric_attr_available"].items():
        L.append(f"| {k} | {v:,} | {100*v/r['n_perfumes']:.1f}% |")

    L.append("\n## Vote reliability (`people` = number of raters)\n")
    L.append("| Threshold | # perfumes with >= | % |")
    L.append("|---|---:|---:|")
    for t, c in r["vote_reliability"]["people_at_least"].items():
        L.append(f"| people >= {t} | {c:,} | {100*c/r['n_perfumes']:.1f}% |")
    pp = r["vote_reliability"]["people_percentiles"]
    L.append(f"\nPercentiles of `people`: p50={pp['p50']:.0f}, p75={pp['p75']:.0f}, p90={pp['p90']:.0f}, p99={pp['p99']:.0f}, max={pp['max']:,}, mean={pp['mean']:.1f}\n")

    L.append("## High-confidence benchmark pool\n")
    ls = r["label_support"]
    L.append(f"Perfumes with >= {r['vote_reliability']['min_people_threshold']} raters AND >=1 note AND >=1 accord: **{ls['high_confidence_pool']:,}**\n")
    L.append("| Derived label available | Count (within pool) |")
    L.append("|---|---:|")
    L.append(f"| longevity (weak/moderate/long) | {ls['with_longevity_label']:,} |")
    L.append(f"| sillage (intimate/moderate/strong) | {ls['with_sillage_label']:,} |")
    L.append(f"| >=1 confident season | {ls['with_any_season_label']:,} |")
    L.append(f"| confident daypart | {ls['with_daypart_label']:,} |")

    L.append("\n## Structure\n")
    ss = r["structure_stats"]
    L.append(f"- Notes/perfume: mean={ss['notes_per_perfume_mean']:.1f}, median={ss['notes_per_perfume_median']:.0f}")
    L.append(f"- Accords/perfume: mean={ss['accords_per_perfume_mean']:.1f}, median={ss['accords_per_perfume_median']:.0f}")

    L.append("\n## All accords (name: #perfumes)\n")
    L.append(", ".join(f"{a} ({c:,})" for a, c in r["vocab"]["all_accords"]))

    L.append("\n\n## Top 30 notes (name: #perfumes)\n")
    L.append(", ".join(f"{a} ({c:,})" for a, c in r["vocab"]["top_notes"]))

    L.append("\n\n## Deterministically generatable task families\n")
    L.append("- **L1 note lookup / L2 conjunction / L3 pos+neg**: full catalog (notes present in {:.0f}% of rows).".format(100*r["coverage_counts"]["any_notes_tiered"]/r["n_perfumes"]))
    L.append("- **L3 accord constraints**: accords present in {:.0f}% of rows.".format(100*r["coverage_counts"]["accords"]/r["n_perfumes"]))
    L.append("- **L4 heterogeneous (season/daypart/longevity/sillage)**: restricted to the high-confidence pool so labels are defensible.")
    L.append("- **L5/L6 reference & multi-hop**: use `similar.reminds_me_of` (JSONL) or a deterministic note/accord Jaccard metric (specified in the paper).")
    L.append("- **L7 abstention**: constraint conjunctions with empty result sets, verified against the full index.")
    L.append("- **L8 distractor-heavy**: inject near-miss candidates that violate exactly one constraint.")

    L.append("\n## Provenance caveats to disclose\n")
    L.append("- Community-generated votes; season/daypart/longevity/sillage are crowd aggregates, not lab measurements. We gate on `people` >= threshold.")
    L.append("- Long-tail perfumes have few raters; vote-based labels there are unreliable (hence the high-confidence pool).")
    L.append("- License **CC-BY-NC-SA-4.0**: non-commercial, attribution, share-alike. Benchmark is released as task specs + IDs, not raw catalog redistribution where avoidable.")
    L.append("- `notes.tiered` XOR `notes.flat`; some perfumes only have flat notes. We union tiers into a note set for matching.")
    return "\n".join(L) + "\n"


def main():
    r = audit()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(r, indent=2))
    OUT_MD.write_text(to_markdown(r))
    print(f"\nWrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")
    # console summary
    print(f"\n=== SUMMARY ===")
    print(f"perfumes={r['n_perfumes']:,}  notes={r['vocab']['n_unique_notes']:,}  accords={r['vocab']['n_unique_accords']}  brands={r['vocab']['n_brands']:,}")
    print(f"high-confidence pool (people>={MIN_PEOPLE_FOR_VOTES}, notes+accords)={r['label_support']['high_confidence_pool']:,}")


if __name__ == "__main__":
    main()
