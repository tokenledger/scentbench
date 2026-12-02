"""On-device cost instrument: run the ScentBench *tool* condition with Apple MLX.

Why this file exists
--------------------
The accuracy matrix (`results/raw/all.csv`) comes from *batched offline vLLM* on
cloud GPUs. Batched generation makes per-episode wall-clock meaningless, so
`latency_s == 0.0` in every one of those 4,800 rows. This script is the
complementary *cost* instrument: sequential, one-episode-at-a-time generation on
Apple Silicon, where wall-clock latency, tokens/sec and peak memory are real
numbers on hardware a person actually owns.

It is a NEW file. It does not modify anything under `scentbench/`; it *imports*
the exact same prompt builder, parser, tool environment and validator that
`scentbench/vllm_runner.py::run_tool_batch` uses, so the only difference between
the two instruments is the inference engine.

Semantics mirrored from `run_tool_batch` (verified line-by-line):
  * messages          = scentbench.agent.build_tool_messages(task)
  * max 8 turns, one generation per turn
  * unparseable output -> malformed++ , append assistant text + the exact
    "Invalid format. Reply with exactly one JSON action object." user turn
  * call_tool -> ToolEnv.call(...), append assistant text +
    _truncate("OBSERVATION: " + json.dumps(obs))
  * anything else terminates the episode with that action as the answer
  * scored by scentbench.validator.score(..., condition="tool")
  * greedy (temperature 0.0), max_tokens 512, enable_thinking=False

Deliberate measurement choice: the KV cache is NOT reused across turns by
default, so each turn re-prefills the whole conversation. That matches the
token accounting of the vLLM instrument (which also sums prompt tokens over
turns) and yields a conservative (upper-bound) latency. `--prompt-cache` turns
on cross-turn KV reuse for a separate, clearly-labelled measurement.

Usage
-----
  .venv-mlx/bin/python scripts/run_mlx.py --model 0.6B --precision bf16
  .venv-mlx/bin/python scripts/run_mlx.py --model 14B --precision 4bit --per-level 5
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mlx.core as mx  # noqa: E402
import mlx.utils as mu  # noqa: E402
from mlx_lm import load as mlx_load  # noqa: E402
from mlx_lm.generate import stream_generate  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

# --- the shared harness: imported, never copied ---------------------------
from scentbench.agent import build_tool_messages, _truncate  # noqa: E402
from scentbench.catalog import Catalog  # noqa: E402
from scentbench.llm import parse_action  # noqa: E402
from scentbench.tasks import load_tasks  # noqa: E402
from scentbench.tools import ToolEnv  # noqa: E402
from scentbench.validator import score  # noqa: E402

# Same size ladder as modal_app/scentbench_modal.py::MODELS.
# bf16 repos are the *identical* HF repos vLLM loaded, so bf16 MLX is a true
# cross-validation of the accuracy instrument (same weights, same dtype, greedy).
# 4-bit repos are mlx-community prequantized (group_size 64, 4 bits) -- a
# DIFFERENT system, and reported as such.
MODELS = {
    "0.6B": {"params_b": 0.60, "bf16": "Qwen/Qwen3-0.6B", "4bit": "mlx-community/Qwen3-0.6B-4bit"},
    "1.7B": {"params_b": 1.72, "bf16": "Qwen/Qwen3-1.7B", "4bit": "mlx-community/Qwen3-1.7B-4bit"},
    "4B":   {"params_b": 4.02, "bf16": "Qwen/Qwen3-4B",   "4bit": "mlx-community/Qwen3-4B-4bit"},
    "8B":   {"params_b": 8.19, "bf16": "Qwen/Qwen3-8B",   "4bit": "mlx-community/Qwen3-8B-4bit"},
    "14B":  {"params_b": 14.77, "bf16": "Qwen/Qwen3-14B", "4bit": "mlx-community/Qwen3-14B-4bit"},
}

MAX_TOKENS = 512
MAX_TURNS = 8
CONTEXT = 8192  # matches vLLM max_model_len; enforced as a prompt-length guard


# --------------------------------------------------------------------------
# subset selection  (deterministic: first `per_level` tasks per level, file order)
# --------------------------------------------------------------------------
def subsample(tasks, per_level: int):
    """Identical semantics to modal_app.scentbench_modal._subsample."""
    if not per_level:
        return tasks
    byl = defaultdict(list)
    for t in tasks:
        byl[t.level].append(t)
    return [t for lvl in sorted(byl) for t in byl[lvl][:per_level]]


# --------------------------------------------------------------------------
# generation
# --------------------------------------------------------------------------
@dataclass
class TurnStat:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_s: float = 0.0
    wall_s: float = 0.0
    prompt_tps: float = 0.0
    generation_tps: float = 0.0
    finish_reason: str = ""
    cache_hit_tokens: int = 0


def _render(tokenizer, messages) -> list[int]:
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False
    )


class MetalOOM(RuntimeError):
    pass


def _generate(model, tokenizer, sampler, token_ids, prompt_cache=None,
              n_cached: int = 0) -> tuple[str, TurnStat]:
    """One greedy generation. Returns (text, per-turn stats)."""
    st = TurnStat(cache_hit_tokens=n_cached)
    feed = token_ids[n_cached:] if n_cached else token_ids
    kw = {}
    if prompt_cache is not None:
        kw["prompt_cache"] = prompt_cache
    t0 = time.perf_counter()
    chunks: list[str] = []
    last = None
    try:
        for r in stream_generate(model, tokenizer, feed, max_tokens=MAX_TOKENS,
                                 sampler=sampler, **kw):
            if last is None:
                st.ttft_s = time.perf_counter() - t0
            chunks.append(r.text)
            last = r
    except RuntimeError as e:
        if "Insufficient Memory" in str(e) or "OutOfMemory" in str(e):
            raise MetalOOM(str(e)) from e
        raise
    st.wall_s = time.perf_counter() - t0
    if last is not None:
        # mlx_lm counts only the tokens it actually prefilled; we report the
        # full conversation length so the accounting matches vllm_runner.
        st.prompt_tokens = len(token_ids)
        st.completion_tokens = last.generation_tokens
        st.prompt_tps = float(last.prompt_tps)
        st.generation_tps = float(last.generation_tps)
        st.finish_reason = last.finish_reason or ""
    return "".join(chunks), st


# --------------------------------------------------------------------------
# one episode -- mirrors vllm_runner.run_tool_batch's per-episode logic
# --------------------------------------------------------------------------
def run_tool_episode(model, tokenizer, sampler, cat, task, max_turns=MAX_TURNS,
                     use_prompt_cache=False, verbose=False):
    from mlx_lm.models.cache import make_prompt_cache

    env = ToolEnv(cat)
    messages = build_tool_messages(task)
    answer = {"action": "final_answer", "perfumes": []}
    turns = 0
    malformed = 0
    pt = ct = 0
    turn_stats: list[TurnStat] = []
    tool_s = 0.0
    truncated_prompt = False
    ctx_overflow = False

    cache = make_prompt_cache(model) if use_prompt_cache else None
    cached_ids: list[int] = []

    ep_t0 = time.perf_counter()
    for _turn in range(max_turns):
        ids = _render(tokenizer, messages)
        if len(ids) >= CONTEXT:
            # vLLM would refuse the request; we stop the episode and keep the
            # default (empty) answer, recording that it happened.
            ctx_overflow = True
            break

        n_cached = 0
        if cache is not None:
            # KV reuse is only valid on an exact token prefix.
            k = 0
            for a, b in zip(cached_ids, ids):
                if a != b:
                    break
                k += 1
            if k == len(cached_ids) and k > 0:
                n_cached = k
            else:
                cache = make_prompt_cache(model)
                cached_ids = []

        text, st = _generate(model, tokenizer, sampler, ids,
                             prompt_cache=cache, n_cached=n_cached)
        if cache is not None:
            cached_ids = list(ids) + tokenizer.encode(text, add_special_tokens=False)

        turn_stats.append(st)
        pt += st.prompt_tokens
        ct += st.completion_tokens
        turns += 1

        act = parse_action(text)
        if act is None:
            malformed += 1
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user",
                             "content": "Invalid format. Reply with exactly one JSON action object."})
            continue
        if act["action"] == "call_tool":
            t_tool = time.perf_counter()
            obs = env.call(act.get("tool", ""), act.get("args", {}))
            tool_s += time.perf_counter() - t_tool
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user",
                             "content": _truncate("OBSERVATION: " + json.dumps(obs))})
            continue
        answer = act
        break
    ep_wall = time.perf_counter() - ep_t0

    m = score(cat, task, answer, condition="tool", model=None, env=env,
              n_turns=turns, malformed=malformed,
              prompt_tokens=pt, completion_tokens=ct, latency_s=ep_wall)

    gen_s = sum(s.wall_s for s in turn_stats)
    row = m.as_row()
    row.update({
        "wall_s": round(ep_wall, 4),
        "gen_s": round(gen_s, 4),
        "tool_s": round(tool_s, 4),
        "overhead_s": round(ep_wall - gen_s - tool_s, 4),
        "ttft_first_turn_s": round(turn_stats[0].ttft_s, 4) if turn_stats else None,
        "ttft_mean_s": round(sum(s.ttft_s for s in turn_stats) / len(turn_stats), 4) if turn_stats else None,
        # throughput as measured by mlx_lm's own prefill/decode timers,
        # token-weighted across the turns of this episode
        "prefill_tps": round(sum(s.prompt_tokens - s.cache_hit_tokens for s in turn_stats)
                             / max(sum((s.prompt_tokens - s.cache_hit_tokens) / s.prompt_tps
                                       for s in turn_stats if s.prompt_tps > 0), 1e-9), 2) if turn_stats else None,
        "decode_tps": round(sum(s.completion_tokens for s in turn_stats)
                            / max(sum(s.completion_tokens / s.generation_tps
                                      for s in turn_stats if s.generation_tps > 0), 1e-9), 2) if turn_stats else None,
        "episode_decode_tps": round(ct / gen_s, 2) if gen_s > 0 else None,
        "hit_max_tokens": int(any(s.finish_reason == "length" for s in turn_stats)),
        "ctx_overflow": int(ctx_overflow),
        "answer_action": answer.get("action", ""),
        "peak_gb_after": round(mx.get_peak_memory() / 1e9, 4),
        "turn_wall_s": [round(s.wall_s, 4) for s in turn_stats],
        "turn_completion_tokens": [s.completion_tokens for s in turn_stats],
    })
    if verbose:
        print(f"    {task.id} L{task.level} success={m.success} turns={turns} "
              f"{ep_wall:.1f}s ct={ct}", flush=True)
    return row


# --------------------------------------------------------------------------
# environment / conditions bookkeeping
# --------------------------------------------------------------------------
def _sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def run_conditions() -> dict:
    la = os.getloadavg()
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "loadavg_1m": round(la[0], 2),
        "loadavg_5m": round(la[1], 2),
        "thermal_pressure": _sh(["pmset", "-g", "therm"]).replace("\n", " | ")[:400],
        "on_ac_power": "AC Power" in _sh(["pmset", "-g", "batt"]),
    }


def dir_size_gb(path: str | None) -> float | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    tot = 0
    for f in p.rglob("*"):
        try:
            if f.is_file():
                tot += f.stat().st_size
        except OSError:
            pass
    return round(tot / 1e9, 3)


def sys_free_gb() -> float:
    """Reclaimable system memory (free + inactive + speculative + purgeable), GB.

    This Mac is a shared laptop; other jobs can leave it with no headroom, which
    makes Metal command buffers fail with kIOGPUCommandBufferCallbackErrorOutOfMemory.
    """
    try:
        import psutil
        vm = psutil.virtual_memory()
        return round(vm.available / 1e9, 2)
    except Exception:
        return float("nan")


def wait_for_memory(min_free_gb: float, timeout_s: float = 3600, label: str = "") -> bool:
    """Block until the machine has `min_free_gb` available. Returns True if it did."""
    if min_free_gb <= 0:
        return True
    t0 = time.perf_counter()
    warned = False
    while time.perf_counter() - t0 < timeout_s:
        f = sys_free_gb()
        if not (f < min_free_gb):
            if warned:
                print(f"    [mem] {label} resumed with {f}GB available "
                      f"after {time.perf_counter()-t0:.0f}s", flush=True)
            return True
        if not warned:
            print(f"    [mem] {label} waiting for {min_free_gb}GB free "
                  f"(now {f}GB, other jobs on this machine) ...", flush=True)
            warned = True
        time.sleep(15)
    print(f"    [mem] {label} timed out waiting for memory; proceeding anyway", flush=True)
    return False


def rss_gb() -> float:
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 1e9, 4)
    except Exception:
        return float("nan")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--precision", required=True, choices=["bf16", "4bit"])
    ap.add_argument("--per-level", type=int, default=10)
    ap.add_argument("--max-turns", type=int, default=MAX_TURNS)
    ap.add_argument("--tasks", default=str(ROOT / "results" / "tasks.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results" / "raw" / "mlx"))
    ap.add_argument("--prompt-cache", action="store_true",
                    help="reuse KV across turns (separate, labelled measurement)")
    ap.add_argument("--tag", default="", help="suffix for the output filenames (e.g. rerun2)")
    ap.add_argument("--limit", type=int, default=0, help="debug: cap number of tasks")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--min-free-gb", type=float, default=0.0,
                    help="wait until this much system memory is available before "
                         "loading and before each episode (shared-laptop guard)")
    ap.add_argument("--oom-retries", type=int, default=3,
                    help="re-run an episode from scratch after a Metal OOM "
                         "(greedy decode => identical trace, fresh timing)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Hard guard: never write into the top-level results/raw/ (the main matrix).
    assert out_dir.resolve() != (ROOT / "results" / "raw").resolve(), \
        "refusing to write into results/raw/ (main matrix)"

    spec = MODELS[args.model]
    repo = spec[args.precision]
    stem = f"{args.model}_{args.precision}" + (f"_{args.tag}" if args.tag else "")

    cond_before = run_conditions()
    print(f"=== MLX {args.model} / {args.precision} :: {repo}", flush=True)
    print(f"    conditions: {cond_before}", flush=True)

    cat = Catalog.load()
    tasks = subsample(load_tasks(args.tasks), args.per_level)
    if args.limit:
        tasks = tasks[:args.limit]
    print(f"    catalog={len(cat):,}  tasks={len(tasks)}", flush=True)

    wait_for_memory(args.min_free_gb + spec["params_b"] * (2.2 if args.precision == "bf16" else 0.7),
                    label="pre-load")
    mx.reset_peak_memory()
    rss0 = rss_gb()
    t_load = time.perf_counter()
    model, tokenizer = mlx_load(repo)
    mx.eval(model.parameters())
    load_s = time.perf_counter() - t_load

    flat = mu.tree_flatten(model.parameters())
    weight_bytes = sum(v.nbytes for _, v in flat)
    n_params = sum(v.size for _, v in flat)
    dtypes = sorted({str(v.dtype) for _, v in flat})
    try:
        from mlx_lm.utils import get_model_path
        mp = get_model_path(repo)
        local_path = str(mp[0] if isinstance(mp, tuple) else mp)
    except Exception:
        local_path = None

    weights_resident_gb = round(mx.get_active_memory() / 1e9, 4)
    rss_after_load = rss_gb()
    print(f"    loaded in {load_s:.1f}s  weights={weight_bytes/1e9:.2f}GB "
          f"({n_params/1e9:.2f}B params, dtypes={dtypes})  "
          f"mx_active={weights_resident_gb}GB  rss={rss_after_load}GB", flush=True)

    sampler = make_sampler(temp=0.0)  # greedy, matches vLLM temperature=0.0

    # Warmup: the first Metal kernel launch pays JIT compilation. Run one full
    # episode and DISCARD it so compilation is not billed to task 1.
    t_w = time.perf_counter()
    run_tool_episode(model, tokenizer, sampler, cat, tasks[0],
                     max_turns=args.max_turns, use_prompt_cache=args.prompt_cache)
    print(f"    warmup episode (discarded): {time.perf_counter()-t_w:.1f}s", flush=True)

    mx.reset_peak_memory()
    peak_after_reset = mx.get_peak_memory() / 1e9

    rows = []
    n_oom_retries = 0
    ep_path = out_dir / f"episodes_{stem}.jsonl"
    t_all = time.perf_counter()
    with open(ep_path, "w") as fh:
        for i, t in enumerate(tasks):
            if args.min_free_gb:
                wait_for_memory(args.min_free_gb, label=f"ep{i}")
            for attempt in range(args.oom_retries + 1):
                try:
                    r = run_tool_episode(model, tokenizer, sampler, cat, t,
                                         max_turns=args.max_turns,
                                         use_prompt_cache=args.prompt_cache,
                                         verbose=not args.quiet)
                    break
                except MetalOOM as e:
                    n_oom_retries += 1
                    if attempt == args.oom_retries:
                        raise
                    print(f"    [oom] {t.id} attempt {attempt+1}: {str(e)[:80]} "
                          f"-- clearing cache, waiting", flush=True)
                    mx.clear_cache()
                    time.sleep(30)
                    wait_for_memory(max(args.min_free_gb, 4.0), timeout_s=1800, label="oom")
            r["oom_retries"] = attempt
            r["model"] = args.model
            r["precision"] = args.precision
            r["hf_repo"] = repo
            r["params_b"] = spec["params_b"]
            r["idx"] = i
            rows.append(r)
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if (i + 1) % 10 == 0:
                el = time.perf_counter() - t_all
                print(f"  [{i+1}/{len(tasks)}] {el:.0f}s elapsed "
                      f"({el/(i+1):.1f}s/ep), success so far "
                      f"{sum(x['success'] for x in rows)}/{len(rows)}", flush=True)
    wall_all = time.perf_counter() - t_all

    peak_gb = mx.get_peak_memory() / 1e9
    rss_peak = rss_gb()

    def _mean(key):
        v = [r[key] for r in rows if r.get(key) is not None]
        return round(sum(v) / len(v), 4) if v else None

    def _median(key):
        v = sorted(r[key] for r in rows if r.get(key) is not None)
        if not v:
            return None
        n = len(v)
        return round(v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2, 4)

    tot_ct = sum(r["completion_tokens"] for r in rows)
    tot_pt = sum(r["prompt_tokens"] for r in rows)
    summary = {
        "model": args.model,
        "precision": args.precision,
        "hf_repo": repo,
        "params_b": spec["params_b"],
        "n_tasks": len(rows),
        "per_level": args.per_level,
        "task_ids": [r["task_id"] for r in rows],
        "prompt_cache": bool(args.prompt_cache),
        "max_turns": args.max_turns,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "enable_thinking": False,
        # --- cost ---
        "load_s": round(load_s, 2),
        "wall_total_s": round(wall_all, 2),
        "latency_mean_s": _mean("wall_s"),
        "latency_median_s": _median("wall_s"),
        "latency_p90_s": round(sorted(r["wall_s"] for r in rows)[int(0.9 * (len(rows) - 1))], 4) if rows else None,
        "ttft_first_turn_mean_s": _mean("ttft_first_turn_s"),
        "ttft_first_turn_median_s": _median("ttft_first_turn_s"),
        "prefill_tps_mean": _mean("prefill_tps"),
        "decode_tps_mean": _mean("decode_tps"),
        "decode_tps_aggregate": round(tot_ct / sum(r["gen_s"] for r in rows), 2) if rows else None,
        "prompt_tokens_total": tot_pt,
        "completion_tokens_total": tot_ct,
        "prompt_tokens_mean": _mean("prompt_tokens"),
        "completion_tokens_mean": _mean("completion_tokens"),
        "turns_mean": _mean("n_turns"),
        "peak_gb": round(peak_gb, 4),
        "peak_gb_incl_load": round(peak_after_reset, 4),
        "weights_gb": round(weight_bytes / 1e9, 4),
        "weights_resident_gb": weights_resident_gb,
        "n_params": n_params,
        "param_dtypes": dtypes,
        "on_disk_gb": dir_size_gb(local_path),
        "rss_gb_before_load": rss0,
        "rss_gb_after_load": rss_after_load,
        "rss_gb_peak_end": rss_peak,
        # --- accuracy on the subset ---
        "success": round(sum(r["success"] for r in rows) / len(rows), 4) if rows else None,
        "n_success": sum(r["success"] for r in rows),
        "abstained": sum(r["abstained"] for r in rows),
        "malformed_total": sum(r["malformed_actions"] for r in rows),
        "hit_max_tokens": sum(r["hit_max_tokens"] for r in rows),
        "ctx_overflow": sum(r["ctx_overflow"] for r in rows),
        "oom_retries": n_oom_retries,
        "success_by_level": {str(l): round(sum(r["success"] for r in rows if r["level"] == l)
                                           / max(sum(1 for r in rows if r["level"] == l), 1), 4)
                             for l in sorted({r["level"] for r in rows})},
        # --- run conditions ---
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "chip": _sh(["sysctl", "-n", "machdep.cpu.brand_string"]),
            "mem_gb": round(int(_sh(["sysctl", "-n", "hw.memsize"]) or 0) / 1e9, 1),
            "mlx": mx.__version__,
        },
        "conditions_before": cond_before,
        "conditions_after": run_conditions(),
        "episodes_file": str(ep_path),
    }
    sum_path = out_dir / f"summary_{stem}.json"
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"\n  wall {wall_all:.0f}s  mean {summary['latency_mean_s']}s/ep  "
          f"median {summary['latency_median_s']}s  decode {summary['decode_tps_aggregate']} tok/s  "
          f"peak {summary['peak_gb']}GB  success {summary['success']}", flush=True)
    print(f"  -> {ep_path}\n  -> {sum_path}", flush=True)


if __name__ == "__main__":
    main()
