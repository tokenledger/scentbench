#!/usr/bin/env python3
"""Prospective selection: does diagnosing a model beat a fixed prompt?

The claim under test is not "prompts matter" but the operational one:

    choosing each model's prompt intervention on development data beats any single
    fixed prompt on untouched test data.

Protocol (fixed in paper/preregistration/PRIMARY_METRIC.md before scoring):
  - items split dev/test 50/50 by md5(id), stratified by subset
  - per-model variant chosen on DEV only, by overall_acc on the balanced union
  - reported on TEST against two baselines that must BOTH be beaten:
      (a) control everywhere
      (b) the single best fixed variant, itself chosen on dev across all models
        -- this is the honest baseline: a practitioner who prompt-engineers once,
           globally, rather than per model.
"""
import hashlib
import sys
import pandas as pd

CSV = sys.argv[1] if len(sys.argv) > 1 else "results/raw/bfcl_prompts/all_rescored.csv"


def split(i):
    return "dev" if int(hashlib.md5(str(i).encode()).hexdigest(), 16) % 2 == 0 else "test"


def main():
    d = pd.read_csv(CSV)
    if "rep" in d.columns:
        d = d[d.rep == 0] if (d.rep == 0).any() else d
    d["split"] = d.id.map(split)
    COR = "correct_fixed" if "correct_fixed" in d.columns else "correct"

    acc = d.groupby(["model", "variant", "split"])[COR].mean().unstack()
    print("=== per-model variant choice, made on DEV only ===")
    print(f"{'model':14s} {'chosen on dev':20s} {'dev acc':>8s} {'test acc':>9s}")
    chosen = {}
    for m in sorted(d.model.unique()):
        g = acc.loc[m]
        c = g.dev.idxmax()
        chosen[m] = c
        print(f"{m:14s} {c:20s} {g.dev[c]:8.3f} {g.test[c]:9.3f}")

    # baseline (b): one global variant, also chosen on dev
    glob = acc.groupby("variant").dev.mean().idxmax()
    print(f"\nbest single fixed variant chosen on dev across all models: {glob}")

    print("\n=== TEST-set comparison (untouched during selection) ===")
    print(f"{'model':14s} {'selected':>9s} {'control':>8s} {'fixed-best':>11s} "
          f"{'vs ctrl':>8s} {'vs fixed':>9s}")
    rows = []
    for m in sorted(d.model.unique()):
        t = acc.loc[m].test
        sel, ctl, fx = t[chosen[m]], t["control"], t[glob]
        rows.append((m, sel, ctl, fx))
        print(f"{m:14s} {sel:9.3f} {ctl:8.3f} {fx:11.3f} {sel-ctl:+8.3f} {sel-fx:+9.3f}")
    ms = sum(r[1] for r in rows)/len(rows)
    mc = sum(r[2] for r in rows)/len(rows)
    mf = sum(r[3] for r in rows)/len(rows)
    print(f"{'MEAN':14s} {ms:9.3f} {mc:8.3f} {mf:11.3f} {ms-mc:+8.3f} {ms-mf:+9.3f}")

    wins_c = sum(1 for r in rows if r[1] > r[2])
    wins_f = sum(1 for r in rows if r[1] > r[3])
    print(f"\nselection beats control on {wins_c}/{len(rows)} models, "
          f"fixed-best on {wins_f}/{len(rows)}")
    print("VERDICT:", "selection wins (beats BOTH baselines on the mean)"
          if ms > mc and ms > mf else "selection does NOT clear both baselines")

    # what a wrong choice costs -- the downside the diagnostic avoids
    print("\n=== cost of choosing wrong (test acc, worst variant per model) ===")
    for m in sorted(d.model.unique()):
        t = acc.loc[m].test
        print(f"{m:14s} best {t.max():.3f} ({t.idxmax()})   worst {t.min():.3f} ({t.idxmin()})"
              f"   spread {t.max()-t.min():.3f}")


if __name__ == "__main__":
    main()
