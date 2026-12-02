"""Numeric feasibility check for the *verify-only attribute* manipulation.

Question: if the vote-derived attributes (seasons / daypart / longevity) are
removed from `search_perfumes` filters but stay visible in `get_perfume` and
checkable in `validate`, do the existing L4/L8 tasks become genuinely two-hop?

For every L4/L8 task in results/tasks.jsonl we compute, using the *real* tool
ordering (ToolEnv._search iterates a Python set; we call it, not re-implement):
  - n_searchable : matches of the searchable part (notes/accords/excl only)
  - n_gold       : matches of the full constraint set (unchanged gold)
  - precision    : n_gold / n_searchable  == P(success | guess one unverified id)
  - first_is_gold: is the FIRST id the tool returns gold? (deterministic guess policy)
  - top10_all_gold: does echoing the whole top-10 succeed?
  - top10_any_gold: any gold in top-10 (=> a 2-call search->validate oracle succeeds)
  - k_first_pass : index of first gold in top-10 (validates needed), or None

Also a numeric check of idea B (reference + latent constraint + value filter):
  one-call find_similar(X, limit=10) leakage against gold = (top-25 Jaccard
  neighbour of X) AND (price_value >= 3.0 with >= 20 price votes).
Nothing under scentbench/ or results/ is modified.
"""
from __future__ import annotations
import json, os, random, statistics, sys, time
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scentbench.catalog import Catalog, build_high_confidence_subset, RAW_CSV
from scentbench.constraints import Constraints, matches, gold_ids
from scentbench.tools import ToolEnv, constraints_from_args, SIMILAR_TOPK

WITHHELD = ("seasons", "daypart", "longevity", "sillage")

def main():
    t0 = time.time()
    cat = Catalog.load()
    print(f"catalog loaded in {time.time()-t0:.0f}s", flush=True)
    env = ToolEnv(cat)
    tasks = [json.loads(l) for l in open(ROOT / "results" / "tasks.jsonl")]
    rows = []
    for t in tasks:
        if t["level"] not in (4, 8):
            continue
        c_full = t["constraints"]
        withheld = {k: v for k, v in c_full.items() if k in WITHHELD}
        if not withheld:
            continue
        c_search = {k: v for k, v in c_full.items() if k not in WITHHELD}
        full = constraints_from_args(c_full)
        obs10 = env._search(dict(c_search, limit=10))
        obs50 = env._search(dict(c_search, limit=50))
        ids10 = [r["id"] for r in obs10["results"]]
        ids50 = [r["id"] for r in obs50["results"]]
        g10 = [matches(cat.by_id[i], full) for i in ids10]
        g50 = [matches(cat.by_id[i], full) for i in ids50]
        n_search = obs10["count"]
        n_gold = t["gold_count"]
        rows.append(dict(
            task_id=t["id"], level=t["level"], withheld=",".join(sorted(withheld)),
            n_searchable=n_search, n_gold=n_gold, precision=n_gold / max(n_search, 1),
            first_is_gold=int(bool(g10 and g10[0])),
            top10_all_gold=int(bool(g10) and all(g10)),
            top10_any_gold=int(any(g10)), top50_any_gold=int(any(g50)),
            k_first_pass=(g10.index(True) + 1) if any(g10) else None,
            k_first_pass50=(g50.index(True) + 1) if any(g50) else None,
        ))
    df = pd.DataFrame(rows)
    print(f"\n=== verify-only manipulation over {len(df)} L4/L8 tasks with a withheld attribute ===")
    print(df.groupby("level")[["precision", "first_is_gold", "top10_all_gold", "top10_any_gold", "top50_any_gold"]].mean().round(3))
    print("precision quantiles:", df.precision.quantile([0, .1, .25, .5, .75, .9, 1]).round(3).to_dict())
    print("k_first_pass (validates needed, top-10) distribution:", df.k_first_pass.value_counts(dropna=False).sort_index().to_dict())
    print("k_first_pass50:", df.k_first_pass50.value_counts(dropna=False).sort_index().to_dict())
    print("tasks where guess-first-id fails AND 2-call oracle (top10) succeeds:",
          int(((df.first_is_gold == 0) & (df.top10_any_gold == 1)).sum()))
    print("tasks with precision <= 0.5:", int((df.precision <= 0.5).sum()), " <= 0.7:", int((df.precision <= 0.7).sum()))
    by_w = df.groupby("withheld")[["precision", "first_is_gold", "top10_any_gold"]].agg(["mean", "count"]).round(3)
    print(by_w)
    out = ROOT / "experiments" / "verify_only" / "withheld_stats.csv"
    df.to_csv(out, index=False)
    print("wrote", out)

    # ---------------- idea B numeric check ---------------------------------
    print("\n=== idea B: reference + verify-only price_value; one-call find_similar leakage ===")
    side = pd.read_csv(RAW_CSV, usecols=["id", "price_value_avg"] + [f"price_value_b{i}" for i in range(1, 6)])
    side["n_pv"] = side[[f"price_value_b{i}" for i in range(1, 6)]].fillna(0).sum(axis=1)
    pv = dict(zip(side.id, zip(side.price_value_avg, side.n_pv)))
    def good_value(pid, thr):
        a, n = pv.get(pid, (None, 0))
        return a is not None and pd.notna(a) and n >= 20 and a >= thr
    pool = build_high_confidence_subset(cat, 50)
    rng = random.Random(0)
    refs = rng.sample(pool, 300)
    for thr in (3.0, 3.5):
        stats = []
        for rid in refs:
            sim25 = [i for i, _ in env._similar(rid, (), SIMILAR_TOPK)]
            gold = [i for i in sim25 if good_value(i, thr)]
            if not gold:
                continue
            top10 = sim25[:10]
            g10 = [i in set(gold) for i in top10]
            stats.append(dict(n_gold=len(gold), first_is_gold=int(g10[0]), any10=int(any(g10)),
                              all10=int(all(g10)), k=(g10.index(True) + 1) if any(g10) else None))
        s = pd.DataFrame(stats)
        print(f"thr={thr}: solvable refs {len(s)}/{len(refs)}; gold/25 median {s.n_gold.median()}; "
              f"first_is_gold {s.first_is_gold.mean():.3f}; any-in-top10 {s.any10.mean():.3f}; all10 {s.all10.mean():.3f}; "
              f"validates-needed median {s.k.median()}")
    print("=> B's depth comes entirely from price_value being verify-only; the same structure as the withheld-filter manipulation, with a new predicate field, a glossary, and a similarity gold definition on top.")

if __name__ == "__main__":
    main()
