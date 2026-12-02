"""Summarise an intervention run: per-model/arm success, per-level success, decomposition
metrics, depth diagnostics, and paired exact McNemar (a) verify_only vs the matched control arm
run in the same process at the same turn cap and (b) verify_only vs the PUBLISHED 8-turn
standard-interface run on the same 320 tasks.

  .venv/bin/python experiments/interventions/analyze.py verify_only
  .venv/bin/python experiments/interventions/analyze.py thinking
"""
from __future__ import annotations

import sys
from math import comb
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ORDER = ["0.6B", "1.7B", "4B", "8B", "14B", "ft-all", "ft-l14"]


def _exact_mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _key(m):
    return (ORDER.index(m) if m in ORDER else 99, m)


def _find(exp: str) -> Path:
    for p in (ROOT / "results" / "raw" / exp / "all.csv",
              ROOT / "experiments" / "interventions" / "out" / exp / "all.csv"):
        if p.exists():
            return p
    raise SystemExit(f"no all.csv for {exp}")


def published() -> pd.DataFrame:
    """Standard-interface (published, 8-turn) tool-condition rows, one per (model, task)."""
    frames = []
    a = ROOT / "results" / "raw" / "all.csv"
    if a.exists():
        d = pd.read_csv(a)
        frames.append(d[d.condition == "tool"])
    f = ROOT / "results" / "raw" / "finetune" / "tool_ft-all.csv"
    if f.exists():
        frames.append(pd.read_csv(f))
    g = ROOT / "results" / "raw" / "finetune" / "tool_ft-l14.csv"
    if g.exists():
        frames.append(pd.read_csv(g))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def mcnemar_table(a_df, b_df, label_a, label_b, tag=""):
    """a_df/b_df: [task_id, model, success]."""
    print(f"\npaired exact McNemar  {label_a} -> {label_b}{tag}")
    print(f"{'model':>8} {'n':>4} {label_a[:11]:>11} {label_b[:11]:>11} {'delta':>7} "
          f"{'gained':>6} {'lost':>5} {'p':>9}")
    for m in sorted(set(b_df.model) & set(a_df.model), key=_key):
        p = (pd.merge(a_df[a_df.model == m][["task_id", "success"]],
                      b_df[b_df.model == m][["task_id", "success"]],
                      on="task_id", suffixes=("_a", "_b")))
        if p.empty:
            continue
        gained = int(((p.success_a == 0) & (p.success_b == 1)).sum())
        lost = int(((p.success_a == 1) & (p.success_b == 0)).sum())
        pv = _exact_mcnemar(gained, lost)
        print(f"{m:>8} {len(p):>4} {p.success_a.mean():>11.3f} {p.success_b.mean():>11.3f} "
              f"{p.success_b.mean() - p.success_a.mean():>+7.3f} {gained:>6} {lost:>5} {pv:>9.3g}")


def main():
    exp = sys.argv[1] if len(sys.argv) > 1 else "verify_only"
    src = _find(exp)
    df = pd.read_csv(src)
    print(f"source: {src}   rows={len(df)}   models={sorted(set(df.model), key=_key)}   "
          f"arms={sorted(set(df.arm))}   tasks={df.task_id.nunique()}   "
          f"max_turns={sorted(set(df.max_turns))}")

    pub = published()
    if len(pub):
        pub = pub[["task_id", "model", "success", "level", "n_tool_calls", "n_turns",
                   "used_validate", "malformed_actions", "completion_tokens"]].copy()

    subset = None
    st_path = ROOT / "experiments" / "verify_only" / "withheld_stats.csv"
    if exp == "verify_only" and st_path.exists():
        st = pd.read_csv(st_path)
        subset = set(st[st.top10_any_gold == 1].task_id)
        g = st[st.task_id.isin(subset)].first_is_gold.mean()
        print(f"\nprototype baselines on the {len(subset)}-task L4/L8 oracle-solvable subset: "
              f"guess-first-id {g:.3f} | echo-top10 0.000 | search->validate oracle 1.000")

    cols = ["success", "n_tool_calls", "n_turns", "used_validate", "malformed_actions",
            "completion_tokens", "verified_answer", "n_verify_calls", "withheld_arg_attempts",
            "answered_first_search_hit", "abstained"]
    cols = [c for c in cols if c in df.columns]

    views = {"ALL LEVELS": df}
    if "level" in df.columns:
        l48 = df[df.level.isin([4, 8])]
        if len(l48):
            views["L4+L8 (dimensions withheld)"] = l48
        other = df[~df.level.isin([4, 8])]
        if len(other):
            views["L1-L3,L5-L7 (no withheld dimension in task)"] = other
        if subset:
            s = df[df.task_id.isin(subset)]
            if len(s):
                views[f"subset{len(subset)} (oracle-solvable <=9 validates)"] = s

    for name, v in views.items():
        print(f"\n=== {name}  (n={v.task_id.nunique()} tasks) ===")
        g = v.groupby(["model", "arm"])[cols].mean().round(3)
        extra = v.groupby(["model", "arm"]).apply(
            lambda x: pd.Series({
                "zero_call": (x.n_tool_calls == 0).mean(),
                "p_call": (x.n_tool_calls > 0).mean(),
                "p_succ_given_call": (x[x.n_tool_calls > 0].success.mean()
                                      if (x.n_tool_calls > 0).any() else float("nan")),
                "malformed_eps": (x.malformed_actions > 0).mean(),
                "malformed_total": x.malformed_actions.sum(),
                "succ_ge2_calls": (x[x.success == 1].n_tool_calls >= 2).mean() if x.success.sum() else float("nan"),
                "succ_mean_calls": x[x.success == 1].n_tool_calls.mean() if x.success.sum() else float("nan"),
            }), include_groups=False).round(3)
        g = g.join(extra)
        g = g.reindex(sorted(g.index, key=lambda ix: (_key(ix[0]), ix[1])))
        print(g.to_string())

    # per-level success matrix
    if "level" in df.columns:
        for arm in sorted(set(df.arm)):
            print(f"\n=== per-level success | arm={arm} ===")
            t = df[df.arm == arm].pivot_table(index="model", columns="level", values="success", aggfunc="mean")
            t["ALL"] = df[df.arm == arm].groupby("model").success.mean()
            print(t.reindex(sorted(t.index, key=_key)).round(3).to_string())
        if len(pub):
            print("\n=== per-level success | PUBLISHED standard interface (8 turns) ===")
            t = pub.pivot_table(index="model", columns="level", values="success", aggfunc="mean")
            t["ALL"] = pub.groupby("model").success.mean()
            t = t.reindex([m for m in ORDER if m in t.index])
            print(t.round(3).to_string())

    arms = sorted(set(df.arm))
    # The control arm is whichever this exp calls its baseline; every other arm is paired
    # against it. Sweeps with many arms (prompt_variants) need all of them, not just one.
    a = next((c for c in ("control", "unconstrained", "nothink") if c in arms), None)
    if a and len(arms) >= 2:
        for b in [x for x in arms if x != a]:
            mcnemar_table(df[df.arm == a], df[df.arm == b], a, b, "  (same process, same turn cap)")
            if subset:
                mcnemar_table(df[(df.arm == a) & df.task_id.isin(subset)],
                              df[(df.arm == b) & df.task_id.isin(subset)], a, b, f"  [subset{len(subset)}]")
        if len(pub):
            for b in [x for x in arms if x != a]:
                mcnemar_table(pub, df[df.arm == b], "published8", b, "  (published 8-turn baseline)")
            mcnemar_table(pub, df[df.arm == a], "published8", a, "  (control-arm reproduction check)")


if __name__ == "__main__":
    main()
