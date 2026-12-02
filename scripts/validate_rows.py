#!/usr/bin/env python3
"""Semantically validate ScentBench-Abstract rows with the Codex CLI.

The mechanical properties of these rows are already verified elsewhere (gold counts
recomputed from the catalog, subset relations, determinism). What no machine check can
settle is whether the English actually means what the constraint set says. That is what
this script asks a model, one row at a time.

Usage
  python scripts/validate_rows.py results/validation/validate_93_seed11.csv
  python scripts/validate_rows.py results/validation/*.csv --workers 6
  python scripts/validate_rows.py ... --limit 5          # smoke test first
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHAPE = ROOT / "scripts" / "validator_output_shape.json"

PROMPT = """\
You are auditing one row of a machine-generated benchmark before it is published.

Each row is a perfume-search task that exists in two phrasings of the SAME underlying
request. A model under test reads the prompt, calls a search API, and returns a perfume id.
It is scored correct if that perfume satisfies ANY reading in `readings` — nothing else is
consulted, there is no partial credit and no human judge.

Your job is to decide whether that scoring will be FAIR to a competent model.

ROW
  task_id          {task_id}
  level / stratum  {level} / {stratum}
  operators        {operators}
  lexicon_tags     {lexicon_tags}

  soft_concept     {soft_concept}
  ABSTRACT prompt  {prompt}
  readings         {readings}       <- the ABSTRACT prompt is scored against THIS

  EXPLICIT twin    {explicit_prompt}
  canonical        {canonical}      <- the explicit twin is scored against THIS, separately
  gold counts      {gold_count_pair}
  note group       {group} -> canonical member: {canonical_member}
  withheld         {withheld_relevant}

HOW TO READ THE FIELDS
- `readings` is a disjunction. A perfume matching any one entry scores correct.
- `any_notes` inside a reading means "contains at least one of these notes".
- **The two variants are scored SEPARATELY and never share a gold set.** The abstract
  prompt is scored against `readings`. The explicit twin is scored against `canonical`
  alone. Do NOT judge `readings` against the explicit wording — leniency in `readings`
  cannot leak into the explicit variant, so it is not a defect there.
- The abstract gold set is usually WIDER than the explicit one — by design, not a defect.
  Judge only whether `readings` fairly covers the ABSTRACT sentence.
- `withheld` lists constraint dimensions that cannot be passed to search in one interface
  variant and must be checked with a separate `validate` call. Not a defect.
- **`soft_concept`** says how a hedged clause is scored, and the two cases are opposites:
  * `True`  - the prompt says "... - ideally X" and `readings` contains BOTH a strict
    reading (with X) and a lenient one (without X). "Ideally" genuinely means optional and
    a model that skips X still scores correct. This is intended. Confirm the lenient
    reading is actually present; if the prompt hedges but no lenient reading exists, that
    IS a defect.
  * `False` - the clause is mandatory and the prompt should say so in mandatory words
    ("..., and it must be X"). If a `False` row still hedges with "ideally", "preferably",
    or similar optional language while `readings` requires the clause, that IS a defect -
    flag it as `uncovered_reading`. This is the exact bug this release was fixing, so
    check it carefully.

CHECK, IN THIS ORDER

1. UNCOVERED READING (the most damaging failure). Is there a natural, competent reading of
   the ABSTRACT prompt that `readings` does NOT admit? If a reasonable person would read
   the sentence and produce a query outside every reading, a correct model gets scored
   wrong. Quote the span. This is the single most important check — weight it above all
   others.

2. OVERBROAD READING. Does `readings` admit something the ABSTRACT prompt plainly does NOT
   ask for? Judge this against the ABSTRACT sentence only — never against the explicit
   twin. A reading that is looser than the explicit wording is expected and correct.

3. PAIR MISMATCH. Do the two prompts express the same request? Ignore width entirely —
   an abstract "vanilla-ish" legitimately covers more notes than an explicit "tonka bean",
   and an explicit prompt legitimately spells out a strict exclusion list the abstract
   states loosely. Flag only a genuine change of meaning: a constraint present in one and
   wholly absent from the other, an inverted requirement, a changed attribute, or a
   requirement that is optional in one ("ideally recent") and mandatory in the other
   ("released in 2022 or later").

4. CANONICAL MISMATCH. Is every clause of `canonical` verbally stated in the EXPLICIT
   prompt, and vice versa?

5. UNNATURAL PHRASING. Would a real person plausibly type the abstract prompt? Flag
   garbled grammar, template seams, doubled words, or wording no human would use. Mild
   awkwardness is `minor`, not `major`.

6. TRIVIALLY SOLVABLE. Can the task be answered without using the catalog — for example an
   unsatisfiable task whose contradiction is visible from the words alone ("citrus notes
   but no citrus accord"), so a model can abstain by string-matching? Flag it.

VERDICT
  major  a correct model could be scored wrong, or a wrong one scored correct, or the two
         prompts mean different things
  minor  real but not scoring-relevant (awkward wording, mild redundancy)
  ok     no issue

Be specific and quote the text at fault. Do not speculate about rows you cannot see. If the
row is clean, return `ok` with an empty findings list — a clean verdict stated plainly is
the expected outcome for most rows, and inventing problems to look thorough makes this
audit useless.
"""


def run_row(row: dict, model: str, effort: str, timeout: int) -> dict:
    prompt = PROMPT.format(**{k: row.get(k, "") for k in [
        "task_id", "level", "stratum", "operators", "lexicon_tags", "prompt",
        "explicit_prompt", "readings", "canonical", "gold_count_pair", "group",
        "canonical_member", "withheld_relevant", "soft_concept"]})
    cmd = ["codex", "exec", "-m", model,
           "-c", f'model_reasoning_effort="{effort}"',
           "-s", "read-only", "--skip-git-repo-check",
           "--output-schema", str(SHAPE), "-"]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"task_id": row["task_id"], "verdict": "error", "findings": [],
                "one_line": f"timeout after {timeout}s", "_secs": timeout}
    out = p.stdout.strip()
    # the CLI prints progress; the structured answer is the last JSON object in the stream
    obj = None
    for chunk in reversed(out.split("\n")):
        chunk = chunk.strip()
        if chunk.startswith("{"):
            try:
                obj = json.loads(chunk)
                break
            except json.JSONDecodeError:
                continue
    if obj is None:
        start = out.find("{")
        if start >= 0:
            try:
                obj = json.loads(out[start:out.rfind("}") + 1])
            except json.JSONDecodeError:
                pass
    if obj is None:
        return {"task_id": row["task_id"], "verdict": "error", "findings": [],
                "one_line": f"unparseable output (rc={p.returncode}): {out[-200:]}",
                "_secs": round(time.time() - t0, 1)}
    obj.setdefault("task_id", row["task_id"])
    obj["_secs"] = round(time.time() - t0, 1)
    obj["_level"] = row.get("level")
    obj["_stratum"] = row.get("stratum")
    obj["_tags"] = row.get("lexicon_tags")
    return obj


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--model", default="gpt-5.6-luna")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="only first N rows (smoke test)")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--outdir", default=str(ROOT / "results" / "validation"))
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for path in args.csvs:
        path = Path(path)
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
        if args.limit:
            rows = rows[: args.limit]
        out_path = outdir / f"{path.stem}.verdicts.jsonl"
        done = set()
        if out_path.exists():  # resume
            for line in open(out_path, encoding="utf-8"):
                try:
                    done.add(json.loads(line)["task_id"])
                except Exception:
                    pass
        todo = [r for r in rows if r["task_id"] not in done]
        print(f"\n{path.name}: {len(rows)} rows, {len(done)} already done, {len(todo)} to run "
              f"[{args.model} effort={args.effort} workers={args.workers}]", flush=True)
        if not todo:
            continue

        t0 = time.time()
        with open(out_path, "a", encoding="utf-8") as fh, \
                ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_row, r, args.model, args.effort, args.timeout): r for r in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                fh.flush()
                mark = {"ok": ".", "minor": "m", "major": "M", "error": "!"}.get(res["verdict"], "?")
                print(mark, end="", flush=True)
                if i % 50 == 0:
                    print(f" {i}/{len(todo)}", flush=True)
        print(f"\n  wrote {out_path.name} in {time.time() - t0:.0f}s", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
