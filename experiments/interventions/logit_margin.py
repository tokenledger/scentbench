"""Logit margin at the invocation decision token (Qwen3-0.6B).

The behavioural result says 0.6B "decides" not to call. That decision is a single
next-token choice at a known position: having emitted `{"action":"`, the model picks the
continuation `call_tool` or `final_answer`. This measures the logit margin between those
two at exactly that position, teacher-forced, one forward pass per (variant, task).

Run against the eight prompt variants, which span P(call) .000-1.000 on this one model
(results/raw/prompt_variants/SUMMARY.md). If the margin tracks P(call) across variants,
the behavioural threshold is a soft, prompt-movable logit gap rather than a capability
boundary -- which is what the sweep already implies and this would confirm mechanistically.

  modal run experiments/interventions/logit_margin.py::main
  modal run experiments/interventions/logit_margin.py::main --per-level 3   # smoke

Outputs results/raw/logit_margin/{margins.csv,summary.json}.
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

APP = modal.App("scentbench-logit-margin")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", "transformers>=4.55,<5", "pandas>=2.2", "numpy>=1.26",
                 "huggingface_hub>=0.26", "hf_transfer>=0.1.6", "accelerate>=1.0")
    .env({"SCENTBENCH_CSV": "/data/perfumes.csv", "TOKENIZERS_PARALLELISM": "false",
          "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("scentbench", "experiments")
)
data_vol = modal.Volume.from_name("scentbench-data")
cache_vol = modal.Volume.from_name("scentbench-hf-cache", create_if_missing=True)

PREFIX = '{"action":"'
HF = "Qwen/Qwen3-0.6B"


@APP.function(image=image, gpu="A10G",
              volumes={"/data": data_vol, "/root/.cache/huggingface": cache_vol},
              secrets=[modal.Secret.from_name("huggingface")], timeout=60 * 120)
def run(per_level: int = 40, batch: int = 16, variants: str = ""):
    import torch, pandas as pd
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scentbench.tasks import load_tasks
    from experiments.interventions.modal_interventions import prompt_variant, PROMPT_VARIANT_NAMES

    names = [v.strip() for v in (variants or ",".join(PROMPT_VARIANT_NAMES)).split(",") if v.strip()]
    tok = AutoTokenizer.from_pretrained(HF)
    model = AutoModelForCausalLM.from_pretrained(HF, dtype=torch.bfloat16, device_map="cuda").eval()

    # Find the first token at which the two continuations diverge, given the shared prefix.
    a = tok.encode(PREFIX + "call_tool", add_special_tokens=False)
    b = tok.encode(PREFIX + "final_answer", add_special_tokens=False)
    i = next(k for k in range(min(len(a), len(b))) if a[k] != b[k])
    shared, tok_call, tok_ans = a[:i], a[i], b[i]
    print(f"[divergence] at index {i}; shared={tok.decode(shared)!r} "
          f"call={tok.decode([tok_call])!r} answer={tok.decode([tok_ans])!r}", flush=True)

    tasks = load_tasks("/data/tasks.jsonl")
    if per_level:
        seen, keep = {}, []
        for t in tasks:
            seen[t.level] = seen.get(t.level, 0)
            if seen[t.level] < per_level:
                keep.append(t); seen[t.level] += 1
        tasks = keep

    rows = []
    for v in names:
        sys_prompt = prompt_variant(v)
        prompts = []
        for t in tasks:
            ids = tok.apply_chat_template(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": t.prompt}],
                add_generation_prompt=True, tokenize=True, enable_thinking=False)
            prompts.append(list(ids) + shared)
        for s in range(0, len(prompts), batch):
            chunk = prompts[s:s + batch]
            width = max(len(x) for x in chunk)
            pad = tok.pad_token_id or tok.eos_token_id
            # left-pad so the decision token is last in every row
            inp = torch.tensor([[pad] * (width - len(x)) + x for x in chunk], device="cuda")
            att = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in chunk], device="cuda")
            with torch.no_grad():
                lg = model(input_ids=inp, attention_mask=att).logits[:, -1, :].float()
            lp = torch.log_softmax(lg, dim=-1)
            for j, t in enumerate(tasks[s:s + batch]):
                rows.append({"variant": v, "task_id": t.id, "level": t.level,
                             "logit_call": lg[j, tok_call].item(),
                             "logit_answer": lg[j, tok_ans].item(),
                             "margin": (lg[j, tok_call] - lg[j, tok_ans]).item(),
                             "logprob_call": lp[j, tok_call].item(),
                             "logprob_answer": lp[j, tok_ans].item(),
                             "argmax_is_call": int(lg[j, tok_call] > lg[j, tok_ans])})
        df = pd.DataFrame([r for r in rows if r["variant"] == v])
        print(f"[{v}] n={len(df)} mean_margin={df.margin.mean():+.3f} "
              f"argmax_call={df.argmax_is_call.mean():.3f}", flush=True)
    return rows


@APP.local_entrypoint()
def main(per_level: int = 40, batch: int = 16, variants: str = "",
         out_dir: str = "results/raw/logit_margin"):
    import pandas as pd
    rows = run.remote(per_level, batch, variants)
    od = Path(out_dir); od.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(od / "margins.csv", index=False)
    g = df.groupby("variant").agg(n=("margin", "size"), mean_margin=("margin", "mean"),
                                  median_margin=("margin", "median"),
                                  argmax_call=("argmax_is_call", "mean")).round(4)
    (od / "summary.json").write_text(g.to_json(orient="index", indent=2))
    print("\n=== logit margin (call_tool - final_answer) at the decision token ===")
    print(g.to_string())
    print(f"saved {od/'margins.csv'}")
