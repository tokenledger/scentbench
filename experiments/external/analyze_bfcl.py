#!/usr/bin/env python3
"""Discrimination analysis for the BFCL prompt sweep.

BFCL has both directions, so a prompt's effect on invocation splits into two components that
ScentBench cannot distinguish:

  threshold      P(call) moves the same way on both subsets -- more calling everywhere,
                 trading under-calling for over-calling at no net gain
  discrimination P(call | tool applies) rises while P(call | none applies) falls -- the model
                 is actually better at telling the two apart

Youden's J = P(call | should) - P(call | should not) isolates the second. A prompt that only
shifts the threshold leaves J flat.
"""
import sys
import pandas as pd

# NOT all.csv: the entrypoint writes that only after every model handle resolves, so a
# partial or smoke run leaves a stale file there. Default to the re-scored per-model union.
CSV = sys.argv[1] if len(sys.argv) > 1 else "results/raw/bfcl_prompts/all_rescored.csv"
ORDER = ["control", "imperative", "worked_example", "spec_first", "short_spec",
         "descriptive", "no_slot_exemplar", "imperative_no_slot"]


def main():
    d = pd.read_csv(CSV)
    COR = "correct_fixed" if "correct_fixed" in d.columns else "correct"
    globals()["COR"] = COR
    print(f"scoring column: {COR}   (unparsed output is NOT a valid abstention)")
    rows = []
    for (m, v), g in d.groupby(["model", "variant"]):
        mc, ir = g[g.must_call == 1], g[g.must_call == 0]
        tpr = mc.called.mean()
        fpr = ir.called.mean()
        rows.append({"model": m, "variant": v, "n": len(g),
                     "P_call_should": tpr, "acc_should": mc[COR].mean(),
                     "P_call_shouldnt": fpr, "acc_shouldnt": ir[COR].mean(),
                     "J": tpr - fpr,
                     "overall_acc": g[COR].mean(),
                     "unparsed": 1 - g.parsed.mean()})
    r = pd.DataFrame(rows)
    r["_o"] = r.variant.map({v: i for i, v in enumerate(ORDER)}).fillna(99)
    r = r.sort_values(["model", "_o"]).drop(columns="_o")
    for m, g in r.groupby("model"):
        base = g[g.variant == "control"]
        bj = float(base.J.iloc[0]) if len(base) else float("nan")
        ba = float(base.overall_acc.iloc[0]) if len(base) else float("nan")
        print(f"\n===== {m} =====")
        print(f"{'variant':19s} {'P(call|should)':>14s} {'P(call|not)':>11s} {'J':>6s} {'dJ':>7s} "
              f"{'acc|should':>10s} {'acc|not':>8s} {'overall':>8s} {'d_overall':>9s}")
        for _, x in g.iterrows():
            print(f"{x.variant:19s} {x.P_call_should:14.3f} {x.P_call_shouldnt:11.3f} {x.J:6.3f} "
                  f"{x.J-bj:+7.3f} {x.acc_should:10.3f} {x.acc_shouldnt:8.3f} "
                  f"{x.overall_acc:8.3f} {x.overall_acc-ba:+9.3f}")
    print("\n\n=== Threshold vs discrimination (delta from control) ===")
    print(f"{'model':14s} {'variant':19s} {'dP(should)':>11s} {'dP(not)':>9s} {'dJ':>7s}  kind")
    for m, g in r.groupby("model"):
        base = g[g.variant == "control"]
        if not len(base):
            continue
        b = base.iloc[0]
        for _, x in g.iterrows():
            if x.variant == "control":
                continue
            ds, dn, dj = x.P_call_should-b.P_call_should, x.P_call_shouldnt-b.P_call_shouldnt, x.J-b.J
            kind = ("discrimination" if dj > 0.05 else
                    "threshold up" if ds > 0.02 and dn > 0.02 else
                    "threshold down" if ds < -0.02 and dn < -0.02 else
                    "degrades" if dj < -0.05 else "~flat")
            print(f"{m:14s} {x.variant:19s} {ds:+11.3f} {dn:+9.3f} {dj:+7.3f}  {kind}")
    r.to_csv("results/raw/bfcl_prompts/discrimination.csv", index=False)
    print("\nsaved results/raw/bfcl_prompts/discrimination.csv")


if __name__ == "__main__":
    main()
