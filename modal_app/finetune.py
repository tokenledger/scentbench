"""LoRA SFT of Qwen3-0.6B on deterministic oracle tool traces, then merged-model eval.

Motivation (measured, not assumed): Qwen3-0.6B is 100% protocol-compliant on turn 1
of the tool condition and collapses from turn 2 on (39 malformed turns / 24 episodes,
2/24 success) *independently of observation size*, while Qwen3-1.7B has zero malformed
turns. The deficit is multi-turn structured generation, so we supervise exactly that.

Two runs:
  (a) PRIMARY  `--run all` : traces spanning L1-L8   -> in-distribution recovery
  (b) TRANSFER `--run l14` : traces from L1-L4 only  -> L5-L8 is pure transfer

Pipeline per run (ONE `modal run` invocation each):
  train (A10G, training image) -> merge LoRA into base weights -> save to the
  `scentbench-data` volume -> eval (A10G, the *pinned vLLM eval image*) on the fixed
  320-task set, tool condition, plus a matched base-model control.

Everything about the prompt/observation format is imported from `scentbench`, never
copied, so the concurrent tool-spec fixes propagate automatically.

Usage (repo root):
  modal run modal_app/finetune.py::main --run all
  modal run modal_app/finetune.py::main --run l14
  modal run modal_app/finetune.py::main --run all --smoke        # tiny end-to-end
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import modal

APP = modal.App("scentbench-finetune")

BASE_MODEL = "Qwen/Qwen3-0.6B"
GPU = "A10G"                      # 0.6B trains and evals comfortably in 24GB
FT_ROOT = "/data/ft"

# --------------------------------------------------------------------------
# Images. EVERY dependency is hard-pinned. Two prior runs were lost to floating
# pins (`transformers>=4.51` -> 5.16.1 broke vLLM's get_cached_tokenizer;
# `vllm>=0.8.5` -> 0.28.0 shells out to nvcc at import). The training image must
# also produce an artifact the eval image can load: transformers 4.55.x writes a
# config/tokenizer that vLLM 0.10.1.1 (which itself requires transformers>=4.55,<5)
# reads, and torch 2.7.1 is exactly the torch vLLM 0.10.1.1 pins.
# --------------------------------------------------------------------------
train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.7.1",
        "transformers==4.55.4",
        "peft==0.17.1",
        "accelerate==1.10.1",
        "numpy==2.2.6",
        "pandas==2.3.1",
        "safetensors==0.6.2",
        "huggingface_hub==0.34.4",
        "tqdm==4.67.1",
    )
    .env({"SCENTBENCH_CSV": "/data/perfumes.csv",
          "TOKENIZERS_PARALLELISM": "false",
          "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("scentbench", "scripts")
)

# Byte-identical to modal_app/scentbench_modal.py's image so the eval half of this
# pipeline is the *same* environment the base-model numbers were produced in.
eval_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm==0.10.1.1",
        "pandas>=2.2",
        "numpy>=1.26",
        "transformers>=4.55,<5",
        "tqdm>=4.66",
        "huggingface_hub>=0.26",
        "hf_transfer>=0.1.6",
    )
    .env({"SCENTBENCH_CSV": "/data/perfumes.csv", "VLLM_LOGGING_LEVEL": "WARNING",
          "TOKENIZERS_PARALLELISM": "false",
          "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("scentbench")
)

data_vol = modal.Volume.from_name("scentbench-data", create_if_missing=True)
cache_vol = modal.Volume.from_name("scentbench-hf-cache", create_if_missing=True)

VOLS = {"/data": data_vol, "/root/.cache/huggingface": cache_vol}


def _subsample(tasks, per_level):
    """Identical to scentbench_modal._subsample (same eval subset ordering)."""
    if not per_level:
        return tasks
    from collections import defaultdict
    byl = defaultdict(list)
    for t in tasks:
        byl[t.level].append(t)
    return [t for lvl in sorted(byl) for t in byl[lvl][:per_level]]


# ==========================================================================
# Training
# ==========================================================================
@APP.function(image=train_image, gpu=GPU, volumes=VOLS, timeout=60 * 120)
def train_and_merge(run_name: str, tasks_path: str, epochs: float = 2.0,
                    lr: float = 1.5e-4, lora_r: int = 32, lora_alpha: int = 64,
                    lora_dropout: float = 0.05, max_len: int = 2560,
                    token_budget: int = 4096, grad_accum: int = 4,
                    trace_seed: int = 7, seed: int = 0, max_traces: int = 0):
    import hashlib
    import math
    import os
    import random

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    from scentbench.agent import TOOL_SYS
    from scentbench.catalog import Catalog
    from scentbench.tasks import load_tasks
    from scripts.make_traces import build_traces, contamination_report, trace_stats

    torch.manual_seed(seed); random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    # ---- 0. tool-spec fingerprint -----------------------------------------
    spec_sha = hashlib.sha256(TOOL_SYS.encode()).hexdigest()
    print(f"[spec] TOOL_SYS sha256={spec_sha} len={len(TOOL_SYS)}", flush=True)
    assert '"unisex"' in TOOL_SYS and '"intimate"' in TOOL_SYS, \
        "tool spec is missing enum values -- traces would teach a prompt that never appears at eval"

    # ---- 1. contamination control -----------------------------------------
    data_vol.reload()
    eval_tasks = load_tasks("/data/tasks.jsonl")
    tasks = load_tasks(tasks_path)
    if max_traces:  # smoke: stride-sample so every level is still represented
        tasks = tasks[:: max(1, len(tasks) // max_traces)][:max_traces]
    rep = contamination_report(tasks, eval_tasks)
    print(f"[contam] {json.dumps(rep)}", flush=True)
    assert rep["id_intersection"] == 0, rep
    assert rep["content_intersection"] == 0, rep

    # ---- 2. oracle traces --------------------------------------------------
    cat = Catalog.load()
    t0 = time.time()
    traces = build_traces(cat, tasks, seed=trace_seed)
    tstats = trace_stats(traces)
    print(f"[traces] {json.dumps(tstats)} in {time.time() - t0:.0f}s", flush=True)

    # ---- 3. tokenize: one training example per ASSISTANT turn --------------
    # Loss is masked to assistant tokens only. We build one example per assistant
    # turn (prompt = the exact `add_generation_prompt=True, enable_thinking=False`
    # rendering vLLM produces at that turn; target = the action + <|im_end|>).
    # This is *exact*: rendering a whole conversation in one pass would attach the
    # empty <think></think> block to history turns, which inference never does.
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else im_end

    examples: list[tuple[list[int], list[int], int]] = []
    too_long = 0
    for tr in traces:
        msgs = tr["messages"]
        for i, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            prompt = tok.apply_chat_template(msgs[:i], tokenize=False,
                                             add_generation_prompt=True,
                                             enable_thinking=False)
            assert prompt.endswith("<think>\n\n</think>\n\n"), repr(prompt[-60:])
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            t_ids = tok(m["content"], add_special_tokens=False)["input_ids"] + [im_end]
            if len(p_ids) + len(t_ids) > max_len:
                too_long += 1
                continue
            examples.append((p_ids, t_ids, tr["level"]))
    print(f"[data] {len(examples)} assistant-turn examples "
          f"(dropped {too_long} over max_len={max_len})", flush=True)
    print("[data] EXAMPLE prompt tail + target:\n"
          + repr(tok.decode(examples[0][0][-120:])) + "\n  -> "
          + repr(tok.decode(examples[0][1])), flush=True)
    lens = sorted(len(a) + len(b) for a, b, _ in examples)
    print(f"[data] seq len p50={lens[len(lens)//2]} p95={lens[int(len(lens)*.95)]} max={lens[-1]}",
          flush=True)

    # ---- 4. LoRA training --------------------------------------------------
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    peft_cfg = LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    # peft's autocast_adapter_dtype (default True) keeps the LoRA params in fp32
    # on top of the frozen bf16 base -- fp32 master weights where it matters,
    # bf16 compute everywhere else.
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()
    model.cuda().train()
    adapter_dtypes = {str(p.dtype) for p in model.parameters() if p.requires_grad}
    print(f"[train] trainable param dtypes={adapter_dtypes}", flush=True)

    # length-grouped micro-batches under a fixed token budget (keeps the logits
    # tensor -- B*T*151936 -- bounded, which is the only real memory pressure here)
    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]) + len(examples[i][1]))
    micro: list[list[int]] = []
    cur: list[int] = []
    cur_max = 0
    for i in order:
        L = len(examples[i][0]) + len(examples[i][1])
        if cur and (len(cur) + 1) * max(cur_max, L) > token_budget:
            micro.append(cur); cur = []; cur_max = 0
        cur.append(i); cur_max = max(cur_max, L)
    if cur:
        micro.append(cur)
    rng = random.Random(seed)
    steps_per_epoch = math.ceil(len(micro) / grad_accum)
    total_steps = max(1, int(steps_per_epoch * epochs))
    warmup = min(max(10, int(0.03 * total_steps)), max(1, total_steps - 1))
    print(f"[train] {len(micro)} micro-batches/epoch, grad_accum={grad_accum}, "
          f"{total_steps} optimizer steps (warmup {warmup}) over {epochs} epochs", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, warmup, total_steps)

    def collate(idxs):
        chunk = [examples[i] for i in idxs]
        L = max(len(a) + len(b) for a, b, _ in chunk)
        ids = torch.full((len(chunk), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        lab = torch.full((len(chunk), L), -100, dtype=torch.long)
        for r, (p, t, _) in enumerate(chunk):
            n = len(p) + len(t)
            ids[r, :n] = torch.tensor(p + t)
            att[r, :n] = 1
            lab[r, len(p):n] = torch.tensor(t)
        return ids.cuda(), att.cuda(), lab.cuda()

    hist = []
    step = 0
    t_start = time.time()
    n_micro_total = int(len(micro) * epochs)
    done = 0
    opt.zero_grad(set_to_none=True)
    running, nrun = 0.0, 0
    while done < n_micro_total:
        epoch_order = list(range(len(micro)))
        rng.shuffle(epoch_order)
        for bi in epoch_order:
            if done >= n_micro_total:
                break
            ids, att, lab = collate(micro[bi])
            out = model(input_ids=ids, attention_mask=att)
            logits = out.logits[:, :-1, :]
            labels = lab[:, 1:]
            sel = labels != -100
            loss = F.cross_entropy(logits[sel].float(), labels[sel])
            (loss / grad_accum).backward()
            running += loss.item(); nrun += 1
            done += 1
            if done % grad_accum == 0 or done == n_micro_total:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 25 == 0 or step == 1:
                    msg = (f"[train] step {step}/{total_steps} loss={running / max(nrun, 1):.4f} "
                           f"lr={sched.get_last_lr()[0]:.2e} {time.time() - t_start:.0f}s")
                    print(msg, flush=True)
                    hist.append({"step": step, "loss": round(running / max(nrun, 1), 4)})
                    running, nrun = 0.0, 0
    train_s = time.time() - t_start
    print(f"[train] done in {train_s:.0f}s", flush=True)

    # ---- 5. merge the adapter into the base weights and save ---------------
    out_dir = f"{FT_ROOT}/{run_name}"
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(f"{out_dir}_adapter")            # LoRA weights (small, for the record)
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    merged = merged.to(torch.bfloat16)
    merged.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    meta = {
        "run_name": run_name, "base_model": BASE_MODEL, "tasks_path": tasks_path,
        "tool_spec_sha256": spec_sha, "contamination": rep, "trace_stats": tstats,
        "n_examples": len(examples), "dropped_over_max_len": too_long,
        "hparams": {"epochs": epochs, "lr": lr, "lora_r": lora_r, "lora_alpha": lora_alpha,
                    "lora_dropout": lora_dropout, "max_len": max_len,
                    "token_budget": token_budget, "grad_accum": grad_accum,
                    "optimizer": "adamw(0.9,0.95) wd=0 clip=1.0", "schedule": "cosine+3% warmup",
                    "dtype": "bfloat16", "target_modules": sorted(peft_cfg.target_modules),
                    "optimizer_steps": total_steps, "seed": seed, "trace_seed": trace_seed},
        "pins": {"torch": "2.7.1", "transformers": "4.55.4", "peft": "0.17.1",
                 "accelerate": "1.10.1"},
        "train_seconds": round(train_s), "loss_history": hist,
    }
    Path(f"{out_dir}/train_meta.json").write_text(json.dumps(meta, indent=2))
    data_vol.commit()
    print(f"[save] merged model -> {out_dir}", flush=True)
    print("[save] files:", sorted(os.listdir(out_dir)), flush=True)

    # The saved tokenizer MUST reproduce the base model's chat template byte for
    # byte (transformers 4.55 externalises it to chat_template.jinja). If it did
    # not, the merged model would be evaluated under a different prompt than it
    # was trained on -- a silent, total confound.
    probe = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    tok2 = AutoTokenizer.from_pretrained(out_dir)
    a = tok.apply_chat_template(probe, tokenize=False, add_generation_prompt=True,
                                enable_thinking=False)
    b = tok2.apply_chat_template(probe, tokenize=False, add_generation_prompt=True,
                                 enable_thinking=False)
    assert a == b, f"chat template did not round-trip:\n{a!r}\n{b!r}"
    assert any(f.endswith(".safetensors") for f in os.listdir(out_dir)), "no weights saved"
    print("[save] chat-template round-trip OK", flush=True)
    return meta


# ==========================================================================
# Evaluation (pinned vLLM image, exactly the runner used for the base matrix)
# ==========================================================================
class _RecordingLLM:
    """Transparent proxy around `vllm.LLM` that records a per-TURN breakdown.

    `run_tool_batch` issues exactly one batched `llm.chat()` per turn over the
    still-active episodes, so the k-th call *is* turn k. The runner is untouched
    and the scored metrics are exactly the ones it computes; this only observes.
    Needed because the headline base-model failure is turn-indexed (turn 1 was
    100% valid; malformed-by-turn {2:10, 3:9, 4:4, ...}).
    """

    def __init__(self, llm):
        self._llm = llm
        self.turns: list[dict] = []

    def chat(self, conversations, **kw):
        from scentbench.llm import parse_action
        outs = self._llm.chat(conversations, **kw)
        texts = [o.outputs[0].text or "" for o in outs]
        bad = [t for t in texts if parse_action(t) is None]
        at_cap = sum(1 for o in outs
                     if getattr(o.outputs[0], "finish_reason", None) == "length")
        self.turns.append({
            "turn": len(self.turns) + 1, "n_active": len(texts),
            "malformed": len(bad), "hit_token_cap": at_cap,
            "sample_malformed": [t[:300] for t in bad[:2]],
            "sample_ok": next((t[:300] for t in texts if parse_action(t) is not None), ""),
        })
        return outs

    def __getattr__(self, k):
        return getattr(self._llm, k)


@APP.function(image=eval_image, gpu=GPU, volumes=VOLS, timeout=60 * 90)
def evaluate(model_path: str, label: str, per_level: int = 40, max_turns: int = 8):
    from vllm import LLM, SamplingParams
    from scentbench.catalog import Catalog
    from scentbench.tasks import load_tasks
    from scentbench.vllm_runner import run_tool_batch

    data_vol.reload()
    print(f"[{label}] loading {model_path} ...", flush=True)
    t_load = time.time()
    llm = LLM(model=model_path, dtype="bfloat16", gpu_memory_utilization=0.90,
              max_model_len=8192, enforce_eager=True, disable_log_stats=True)
    sp = SamplingParams(temperature=0.0, max_tokens=512)
    load_s = time.time() - t_load

    cat = Catalog.load()
    tasks = _subsample(load_tasks("/data/tasks.jsonl"), per_level)
    print(f"[{label}] loaded in {load_s:.0f}s. {len(tasks)} tasks, tool condition", flush=True)

    t0 = time.time()
    rec = _RecordingLLM(llm)
    rows = run_tool_batch(rec, cat, tasks, sp, max_turns, {"enable_thinking": False})
    wall = time.time() - t0
    out = []
    for m in rows:
        m.model = label
        d = m.as_row()
        d["model_path"] = model_path
        out.append(d)
    succ = sum(r["success"] for r in out) / max(len(out), 1)
    print(f"[{label}] eval {wall:.0f}s success={succ:.3f} "
          f"malformed={sum(r['malformed_actions'] for r in out)}", flush=True)
    print(f"[{label}] malformed-by-turn: "
          + json.dumps({t['turn']: t['malformed'] for t in rec.turns})
          + " | active-by-turn: "
          + json.dumps({t['turn']: t['n_active'] for t in rec.turns})
          + " | hit-512-token-cap-by-turn: "
          + json.dumps({t['turn']: t['hit_token_cap'] for t in rec.turns}), flush=True)
    return {"label": label, "model_path": model_path, "load_s": load_s,
            "wall_s": wall, "rows": out, "by_turn": rec.turns}


# ==========================================================================
# Driver
# ==========================================================================
RUNS = {
    "all": ("qwen3-0.6b-tool-all", "/data/train_tasks_all.jsonl"),
    "l14": ("qwen3-0.6b-tool-l14", "/data/train_tasks_l14.jsonl"),
}


def _summarize(df, label):
    import pandas as pd
    g = df.groupby("level").agg(success=("success", "mean"),
                                malformed=("malformed_actions", "mean"),
                                turns=("n_turns", "mean"),
                                tool_calls=("n_tool_calls", "mean")).round(3)
    print(f"\n--- {label}: per level ---")
    print(g.to_string())
    print(f"{label}: overall success={df['success'].mean():.3f} "
          f"malformed_turn_rate={df['malformed_actions'].sum() / max(df['n_turns'].sum(), 1):.3f} "
          f"episodes_with_tool_call={(df['n_tool_calls'] > 0).mean():.3f} "
          f"mean_turns={df['n_turns'].mean():.2f} "
          f"mean_completion_tokens={df['completion_tokens'].mean():.0f}")


@APP.local_entrypoint()
def main(run: str = "all", per_level: int = 40, epochs: float = 3.0, lr: float = 1.5e-4,
         lora_r: int = 32, lora_alpha: int = 64, grad_accum: int = 4,
         do_train: bool = True, do_eval: bool = True, eval_base: bool = True,
         smoke: bool = False):
    import pandas as pd

    run_name, tasks_path = RUNS[run]
    max_traces = 0
    if smoke:
        run_name, epochs, per_level, max_traces, eval_base = run_name + "-smoke", 0.05, 3, 120, False

    outdir = Path("results/raw/finetune")
    outdir.mkdir(parents=True, exist_ok=True)
    meta = None
    if do_train:
        print(f"=== TRAIN {run_name} on {tasks_path} ===")
        meta = train_and_merge.remote(run_name, tasks_path, epochs=epochs, lr=lr,
                                      lora_r=lora_r, lora_alpha=lora_alpha,
                                      grad_accum=grad_accum, max_traces=max_traces)
        Path(f"results/finetune/train_meta_{run_name}.json").write_text(json.dumps(meta, indent=2))
        print(f"contamination: {json.dumps(meta['contamination'])}")
        print(f"traces: {json.dumps(meta['trace_stats'])}")

    if not do_eval:
        return

    jobs = {f"ft-{run}": evaluate.spawn(f"{FT_ROOT}/{run_name}", f"ft-{run}", per_level)}
    if eval_base:
        jobs["base-0.6B"] = evaluate.spawn(BASE_MODEL, "base-0.6B", per_level)

    frames, by_turn = {}, {}
    for label, h in jobs.items():
        res = h.get()
        df = pd.DataFrame(res["rows"])
        p = outdir / f"tool_{label}.csv"
        df.to_csv(p, index=False)
        frames[label] = df
        by_turn[label] = res["by_turn"]
        print(f"saved {p} ({len(df)} rows)")
    (outdir / f"by_turn_{run}.json").write_text(json.dumps(by_turn, indent=2))

    for label, df in frames.items():
        _summarize(df, label)
        bt = by_turn[label]
        print(f"{label}: malformed-by-turn "
              + json.dumps({t["turn"]: t["malformed"] for t in bt})
              + "  active-by-turn " + json.dumps({t["turn"]: t["n_active"] for t in bt})
              + "  hit-512-cap-by-turn " + json.dumps({t["turn"]: t["hit_token_cap"] for t in bt}))

    full = pd.concat(frames.values(), ignore_index=True)
    full.to_csv(outdir / f"tool_compare_{run}.csv", index=False)
    print("\n=== success by model x level ===")
    print(full.pivot_table(index="level", columns="model", values="success").round(3).to_string())
    print("\nsaved", outdir / f"tool_compare_{run}.csv")
