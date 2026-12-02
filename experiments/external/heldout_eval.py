#!/usr/bin/env python3
"""Evaluate the FROZEN selection rule on the held-out BFCL live suite.

The rule and both baselines were fixed in paper/preregistration/FROZEN_SELECTION_RULE.md
before this data existed. This script only applies them -- it makes no choices.
"""
import sys
import pandas as pd

LIVE = sys.argv[1] if len(sys.argv) > 1 else "results/raw/bfcl_live/all.csv"

# frozen in FROZEN_SELECTION_RULE.md, chosen on synthetic BFCL dev
FROZEN = {"0.6B": "imperative_no_slot", "1.7B": "imperative", "4B": "control",
          "gemma-3-1b": "worked_example", "llama-3.2-1b": "worked_example"}
FIXED_BEST = "worked_example"


def main():
    d = pd.read_csv(LIVE)
    d["correct_fixed"] = (((d.must_call == 1) & (d.correct == 1)) |
                          ((d.must_call == 0) & (d.parsed == 1) & (d.called == 0))).astype(int)
    # macro-average, not overall: the live suite is 76% negative, so overall_acc rewards
    # never calling (a never-call policy scores .762). See PRIMARY_METRIC.md Amendment 2.
    _rec = d[d.must_call == 1].groupby(["model", "variant"]).correct_fixed.mean()
    _spec = d[d.must_call == 0].groupby(["model", "variant"]).correct_fixed.mean()
    acc = (_rec + _spec) / 2
    mc = d[d.must_call == 1].groupby(["model", "variant"]).called.mean()
    fc = d[d.must_call == 0].groupby(["model", "variant"]).called.mean()

    print(f"held-out suite: {len(d)//d.variant.nunique()} items x {d.variant.nunique()} variants "
          f"x {d.model.nunique()} models = {len(d)} evaluations")
    print(f"  must-call {int((d.must_call==1).sum()/d.variant.nunique()/d.model.nunique())}, "
          f"must-not-call {int((d.must_call==0).sum()/d.variant.nunique()/d.model.nunique())}\n")

    print(f"{'model':14s} {'frozen choice':20s} {'selected':>9s} {'control':>8s} "
          f"{'fixed-best':>11s} {'vs ctrl':>8s} {'vs fixed':>9s}")
    rows = []
    for m in sorted(d.model.unique()):
        if m not in FROZEN:
            continue
        sel, ctl, fx = acc[m, FROZEN[m]], acc[m, "control"], acc[m, FIXED_BEST]
        rows.append((m, sel, ctl, fx))
        print(f"{m:14s} {FROZEN[m]:20s} {sel:9.3f} {ctl:8.3f} {fx:11.3f} "
              f"{sel-ctl:+8.3f} {sel-fx:+9.3f}")
    ms = sum(r[1] for r in rows)/len(rows); mc_ = sum(r[2] for r in rows)/len(rows)
    mf = sum(r[3] for r in rows)/len(rows)
    print(f"{'MEAN':14s} {'':20s} {ms:9.3f} {mc_:8.3f} {mf:11.3f} {ms-mc_:+8.3f} {ms-mf:+9.3f}")

    print("\n=== pre-committed predictions (FROZEN_SELECTION_RULE.md) ===")
    p1 = ms > mc_
    print(f"  1. selection beats control ........................ {'HIT' if p1 else 'MISS'} ({ms-mc_:+.3f})")
    p2 = abs(ms-mf) <= .03
    print(f"  2. selection does NOT clearly beat fixed-best ..... {'HIT' if p2 else 'MISS'} "
          f"({ms-mf:+.3f}, predicted within +/-.030)")
    print("  3. false-call rate rises vs synthetic irrelevance:")
    SYN_FCR = {"0.6B": .279, "1.7B": .200, "4B": .175, "gemma-3-1b": .729, "llama-3.2-1b": .871}
    hits = 0
    for m in sorted(d.model.unique()):
        if m not in SYN_FCR:
            continue
        live = fc[m, "control"]
        up = live > SYN_FCR[m]
        hits += up
        print(f"       {m:14s} synthetic {SYN_FCR[m]:.3f} -> live {live:.3f}  {'up' if up else 'DOWN'}")
    print(f"     -> {'HIT' if hits >= 4 else 'MISS'} ({hits}/5 rose)")
    worst = max(SYN_FCR, key=lambda m: fc[m, "control"] if (m, "control") in fc.index else -1)
    print(f"  4. Llama has worst false-call rate ................ "
          f"{'HIT' if worst == 'llama-3.2-1b' else 'MISS'} (worst = {worst})")

    print("\n=== full grid, overall accuracy on held-out live ===")
    print(acc.unstack().round(3).to_string())


if __name__ == "__main__":
    main()
