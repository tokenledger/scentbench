#!/usr/bin/env python3
"""Diagnostic triple from per-episode result CSVs. CPU only, standard library only.

For every (file, model, arm) group this prints
    invocation rate   P(call)       = share of episodes with n_tool_calls > 0
    success | call    P(ok | call)  = share of called episodes with success == 1
    malformed rate                  = share of episodes with malformed_actions > 0
    overall success                 = share of episodes with success == 1
and, per task level L1..L8, "called/successful" counts (successful counts episodes that
called AND succeeded, so the level cells sum to the called/successful-among-called totals).

It needs no model, no GPU and no catalog; it reads the CSVs shipped under results/raw/.

Usage (from the package root or anywhere):
    python score_triple.py                       # all default files, every model and arm
    python score_triple.py --model 0.6B          # one model
    python score_triple.py --arm control worked_example
    python score_triple.py --csv path/to/other.csv [more.csv ...]
    python score_triple.py --check-published     # also assert the four published Qwen3-0.6B cells

Column handling: rows are filtered to condition == "tool" when that column exists. The arm is
taken from the first column present among `arm`, `decoding`, `variant`; if none exists the arm
is reported as "(tool)". Definitions follow the paper (the diagnostic-triple subsection of the protocol section).
"""
import argparse
import csv
import sys
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "results" / "raw"
DEFAULT_FILES = [
    "prompt_variants/all.csv",   # 8 prompt arms x {0.6B, 1.7B}; tab:levels, tab:sweep
    "constrained/all.csv",       # unconstrained / loose / full grammar / forced first call; tab:decision
    "forced_first/all.csv",      # cross-family arms; tab:families
    "thinking/all.csv",          # thinking on/off; tab:think
    "all_v2.csv",                # main matrix (tool rows only); tab:main
]
ARM_COLUMNS = ("arm", "decoding", "variant")
LEVELS = list(range(1, 9))

# Published Qwen3-0.6B cells: (file, arm) -> (n, successes, called, successful_among_called)
PUBLISHED = OrderedDict([
    (("prompt_variants/all.csv", "control"), (320, 47, 67, 46)),
    (("prompt_variants/all.csv", "worked_example"), (320, 251, 285, 219)),
    (("prompt_variants/all.csv", "imperative"), (320, 214, 318, 212)),
    (("constrained/all.csv", "forced_first_call"), (320, 182, 320, 182)),
])


def read_rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def arm_of(row, cols):
    for c in ARM_COLUMNS:
        if c in cols:
            return row[c]
    return "(tool)"


def tally(rows):
    n = len(rows)
    called = [r for r in rows if int(r["n_tool_calls"]) > 0]
    t = {
        "n": n,
        "success": sum(int(r["success"]) for r in rows),
        "called": len(called),
        "ok_called": sum(int(r["success"]) for r in called),
        "malformed": sum(int(r["malformed_actions"]) > 0 for r in rows),
        "levels": {},
    }
    for lv in LEVELS:
        lr = [r for r in called if int(r["level"]) == lv]
        t["levels"][lv] = (len(lr), sum(int(r["success"]) for r in lr))
    return t


def groups(path, models=None, arms=None):
    rows = read_rows(path)
    if not rows:
        return OrderedDict()
    cols = set(rows[0])
    need = {"model", "level", "success", "n_tool_calls", "malformed_actions"}
    if not need <= cols:
        raise SystemExit(f"{path}: missing columns {sorted(need - cols)}")
    out = OrderedDict()
    for r in rows:
        if "condition" in cols and r["condition"] != "tool":
            continue
        if models and r["model"] not in models:
            continue
        arm = arm_of(r, cols)
        if arms and arm not in arms:
            continue
        out.setdefault((r["model"], arm), []).append(r)
    return out


def rate(a, b):
    return f"{a / b:.3f}" if b else "  -  "


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", help="CSV file(s) to score instead of the default set")
    ap.add_argument("--model", nargs="+", help="keep only these model names (e.g. 0.6B llama-3.2-1b)")
    ap.add_argument("--arm", nargs="+", help="keep only these arm names")
    ap.add_argument("--no-levels", action="store_true", help="omit the per-level called/successful table")
    ap.add_argument("--check-published", action="store_true",
                    help="compare four published Qwen3-0.6B cells; exit 1 on any mismatch")
    args = ap.parse_args()

    files = args.csv or [str(RAW / f) for f in DEFAULT_FILES]
    results = OrderedDict()
    for f in files:
        p = Path(f)
        if not p.exists():
            print(f"skip (not found): {f}", file=sys.stderr)
            continue
        try:
            label = str(p.resolve().relative_to(RAW))
        except ValueError:
            label = str(p)
        g = groups(p, args.model and set(args.model), args.arm and set(args.arm))
        for key, rows in g.items():
            results[(label,) + key] = tally(rows)

    cur = None
    head = (f"{'model':<14}{'arm':<20}{'n':>5}{'P(call)':>9}{'P(ok|call)':>12}{'malformed':>11}"
            f"{'success':>9}{'  succ/n':>10}{'called/ok':>11}")
    for (label, model, arm), t in results.items():
        if label != cur:
            cur = label
            print(f"\n== {label}")
            print(head)
            if not args.no_levels:
                print("   " + "".join(f"{'L' + str(lv):>8}" for lv in LEVELS) + "   (called/ok by level)")
        print(f"{model:<14}{arm:<20}{t['n']:>5}{rate(t['called'], t['n']):>9}{rate(t['ok_called'], t['called']):>12}"
              f"{rate(t['malformed'], t['n']):>11}{rate(t['success'], t['n']):>9}"
              f"{str(t['success']) + '/' + str(t['n']):>10}{str(t['called']) + '/' + str(t['ok_called']):>11}")
        if not args.no_levels:
            print("   " + "".join(f"{str(c) + '/' + str(s):>8}" for c, s in t["levels"].values()))

    status = 0
    if args.check_published:
        print("\n== published Qwen3-0.6B cells (success/n, called, successful among called)")
        for (f, arm), (n, s, c, ok) in PUBLISHED.items():
            t = results.get((f, "0.6B", arm))
            if t is None:
                print(f"  {f} {arm}: NOT FOUND in the scored files (run without --csv/--model/--arm filters)")
                status = 1
                continue
            got = (t["n"], t["success"], t["called"], t["ok_called"])
            exp = (n, s, c, ok)
            flag = "OK  " if got == exp else "DIFF"
            if got != exp:
                status = 1
            print(f"  {flag} {arm:<18} expected {s}/{n} success, {c} called, {ok} ok among called; "
                  f"got {t['success']}/{t['n']}, {t['called']}, {t['ok_called']}")
    return status


if __name__ == "__main__":
    sys.exit(main())
