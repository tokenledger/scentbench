#!/usr/bin/env python3
"""Cross-environment prospective selection.

The within-BFCL split is retrospective (the aggregate was inspected before splitting), and
BFCL repeats are bit-identical so they carry no fresh information. The one genuinely
prospective test available is transfer ACROSS environments:

    choose each model's prompt-transformation CLASS on BFCL dev,
    then apply that class on ScentBench, which was never used for selection.

The variants are not the same strings in both environments -- BFCL's are domain-neutral ports
of the same transformation classes (imperative voice, worked example, spec ordering, spec
length, descriptive voice, answer-exemplar slot). Selecting a class in one environment and
applying it in the other is exactly the claim: that a diagnosis transfers.

Baselines that must both be beaten, both also chosen on BFCL dev:
  (a) control everywhere
  (b) the single best fixed class across models
"""
import hashlib
import pandas as pd

BFCL = "results/raw/bfcl_prompts/all_rescored.csv"
SB = "results/raw/prompt_variants/all.csv"
# BFCL name -> ScentBench name for the same transformation class
CLASS_MAP = {"control": "control", "imperative": "imperative",
             "worked_example": "worked_example", "spec_first": "spec_first",
             "short_spec": "short_spec", "descriptive": "descriptive",
             "no_slot_exemplar": "no_id_exemplar",
             "imperative_no_slot": "imperative_no_id"}
MODELS = ["0.6B", "1.7B"]          # the models present in BOTH environments


def dev(i):
    return int(hashlib.md5(str(i).encode()).hexdigest(), 16) % 2 == 0


def main():
    b = pd.read_csv(BFCL)
    b = b[(b.rep == 0) if "rep" in b.columns else slice(None)]
    b = b[b.model.isin(MODELS)]
    b = b[b.id.map(dev)]                                   # DEV half only
    bacc = b.groupby(["model", "variant"]).correct_fixed.mean()

    s = pd.read_csv(SB)
    s = s[s.model.isin(MODELS)]
    sacc = s.groupby(["model", "arm"]).success.mean()

    print("=== selection made on BFCL dev, applied to ScentBench ===")
    glob = bacc.groupby("variant").mean().idxmax()
    print(f"best single fixed class on BFCL dev (all models): {glob}\n")
    print(f"{'model':8s} {'chosen on BFCL dev':20s} {'-> ScentBench':>13s} {'control':>8s} "
          f"{'fixed-best':>11s} {'vs ctrl':>8s} {'vs fixed':>9s}")
    rows = []
    for m in MODELS:
        pick = bacc.loc[m].idxmax()
        sel = sacc.loc[m, CLASS_MAP[pick]]
        ctl = sacc.loc[m, "control"]
        fx = sacc.loc[m, CLASS_MAP[glob]]
        rows.append((m, pick, sel, ctl, fx))
        print(f"{m:8s} {pick:20s} {sel:13.3f} {ctl:8.3f} {fx:11.3f} {sel-ctl:+8.3f} {sel-fx:+9.3f}")
    ms = sum(r[2] for r in rows)/len(rows); mc = sum(r[3] for r in rows)/len(rows)
    mf = sum(r[4] for r in rows)/len(rows)
    print(f"{'MEAN':8s} {'':20s} {ms:13.3f} {mc:8.3f} {mf:11.3f} {ms-mc:+8.3f} {ms-mf:+9.3f}")
    print("\nVERDICT:", "transfers (beats both)" if ms > mc and ms > mf
          else "beats control but NOT the fixed-best class" if ms > mc
          else "does not transfer")

    print("\n=== why: ScentBench success by class, both models ===")
    piv = s.groupby(["model", "arm"]).success.mean().unstack().round(3)
    print(piv.to_string())
    print("\nScentBench-optimal class per model:",
          {m: sacc.loc[m].idxmax() for m in MODELS})
    print("BFCL-dev-optimal class per model:   ",
          {m: CLASS_MAP[bacc.loc[m].idxmax()] for m in MODELS})


if __name__ == "__main__":
    main()
