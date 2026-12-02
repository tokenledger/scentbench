"""Cross-validate the MLX cost instrument against the vLLM accuracy instrument,
and build the on-device cost table.

  xval : per-task agreement between MLX bf16 (sequential, Apple M-series) and
         vLLM bf16 (batched, cloud GPU) on the SAME task_ids, same greedy
         decode. This gates everything else: if the two engines disagree, the
         cost numbers cannot be placed beside the accuracy numbers.

  cost : model x precision -> latency / tokens-per-sec / peak GB / subset success.

Usage:
  python scripts/mlx_analyze.py xval
  python scripts/mlx_analyze.py cost
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MLX_DIR = ROOT / "results" / "raw" / "mlx"
ALL_CSV = ROOT / "results" / "raw" / "all.csv"


def load_mlx(tag: str = "") -> pd.DataFrame:
    suf = f"_{tag}" if tag else ""
    rows = []
    for p in sorted(MLX_DIR.glob(f"episodes_*{suf}.jsonl")):
        stem = p.stem[len("episodes_"):]
        if tag:
            if not stem.endswith(f"_{tag}"):
                continue
        else:
            # untagged files only: <model>_<precision>
            if len(stem.split("_")) != 2:
                continue
        for line in p.open():
            r = json.loads(line)
            r["_file"] = p.name
            rows.append(r)
    if not rows:
        raise SystemExit(f"no MLX episode files matching tag={tag!r} in {MLX_DIR}")
    return pd.DataFrame(rows)


def xval(tag: str = "xval"):
    mlx = load_mlx(tag)
    mlx = mlx[mlx.precision == "bf16"]
    v = pd.read_csv(ALL_CSV)
    v = v[v.condition == "tool"]

    print(f"MLX bf16 episodes: {len(mlx)}  models: {sorted(mlx.model.unique())}")
    print(f"vLLM tool rows   : {len(v)}\n")

    overall = []
    for model in sorted(mlx.model.unique(), key=lambda s: float(s.rstrip("B"))):
        a = mlx[mlx.model == model].set_index("task_id").sort_index()
        b = v[v.model == model].set_index("task_id").sort_index()
        b = b.loc[b.index.intersection(a.index)]
        a = a.loc[b.index]
        n = len(a)
        if n == 0:
            print(f"{model}: no matched task_ids"); continue

        dis_success = (a.success.values != b.success.values)
        dis_abst = (a.abstained.values != b.abstained.values)
        dis_turns = (a.n_turns.values != b.n_turns.values)
        dis_pt = (a.prompt_tokens.values != b.prompt_tokens.values)
        dis_ct = (a.completion_tokens.values != b.completion_tokens.values)
        dis_ids = [str(x) != str(y) for x, y in zip(a.answer_ids.map(str), b.answer_ids.map(str))]

        print(f"--- {model} (n={n} matched task_ids) ---")
        print(f"  success   MLX {a.success.mean():.3f}  vLLM {b.success.mean():.3f}   "
              f"per-task disagreement {dis_success.sum()}/{n} = {dis_success.mean():.1%}")
        print(f"  abstained MLX {a.abstained.mean():.3f}  vLLM {b.abstained.mean():.3f}   "
              f"disagreement {dis_abst.sum()}/{n}")
        print(f"  n_turns          identical on {n-dis_turns.sum()}/{n}")
        print(f"  prompt_tokens    identical on {n-dis_pt.sum()}/{n}")
        print(f"  completion_tokens identical on {n-dis_ct.sum()}/{n}")
        print(f"  answer_ids       identical on {n-sum(dis_ids)}/{n}")
        if dis_success.any():
            print("  disagreeing task_ids (success):")
            for tid in a.index[dis_success]:
                print(f"    {tid}: MLX success={int(a.loc[tid,'success'])} "
                      f"turns={int(a.loc[tid,'n_turns'])} ct={int(a.loc[tid,'completion_tokens'])} "
                      f"ids={a.loc[tid,'answer_ids']}  |  vLLM success={int(b.loc[tid,'success'])} "
                      f"turns={int(b.loc[tid,'n_turns'])} ct={int(b.loc[tid,'completion_tokens'])} "
                      f"ids={b.loc[tid,'answer_ids']}")
        print()
        overall.append(dict(model=model, n=n,
                            mlx_success=round(a.success.mean(), 4),
                            vllm_success=round(b.success.mean(), 4),
                            success_disagree=int(dis_success.sum()),
                            trace_identical=int(n - (dis_turns | dis_pt | dis_ct).sum())))
    df = pd.DataFrame(overall)
    print("=== cross-validation summary ===")
    print(df.to_string(index=False))
    tot_n = df.n.sum(); tot_d = df.success_disagree.sum()
    print(f"\nOVERALL per-task success disagreement: {tot_d}/{tot_n} = {tot_d/max(tot_n,1):.2%}")
    print(f"Byte-identical traces (turns+prompt+completion tokens): "
          f"{df.trace_identical.sum()}/{tot_n} = {df.trace_identical.sum()/max(tot_n,1):.1%}")
    (MLX_DIR / "xval_summary.json").write_text(json.dumps(
        {"per_model": overall,
         "overall_success_disagreement": tot_d / max(tot_n, 1),
         "n": int(tot_n)}, indent=2))


def cost():
    rows = []
    for p in sorted(MLX_DIR.glob("summary_*.json")):
        s = json.loads(p.read_text())
        rows.append(s)
    if not rows:
        raise SystemExit("no summary_*.json in " + str(MLX_DIR))
    keep = ["model", "precision", "n_tasks", "success", "latency_mean_s", "latency_median_s",
            "latency_p90_s", "ttft_first_turn_median_s", "prefill_tps_mean", "decode_tps_mean",
            "decode_tps_aggregate", "completion_tokens_mean", "prompt_tokens_mean", "turns_mean",
            "peak_gb", "weights_gb", "on_disk_gb", "load_s", "prompt_cache"]
    df = pd.DataFrame(rows)
    tagged = df.get("tag")
    df["order"] = df.model.map(lambda s: float(s.rstrip("B")))
    df = df.sort_values(["order", "precision"])
    out = df[[c for c in keep if c in df.columns]]
    print(out.to_string(index=False))
    out.to_csv(MLX_DIR / "cost_table.csv", index=False)
    print(f"\n-> {MLX_DIR/'cost_table.csv'}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "xval"
    tag = sys.argv[2] if len(sys.argv) > 2 else ("xval" if cmd == "xval" else "")
    if cmd == "xval":
        xval(tag)
    elif cmd == "cost":
        cost()
    else:
        raise SystemExit("usage: mlx_analyze.py [xval|cost] [tag]")
