"""Training-free steering of the invocation decision (Qwen3-0.6B).

The logit probe showed the decision is one token's logit margin, and the prompt sweep showed
prompts move it by ~11 logits. If that difference is a direction in the residual stream, then
adding it should raise P(call) under the ORIGINAL prompt -- a fix for the diagnosed deficit
that costs no training and no extra tokens.

  v_L = mean_t h_L(imperative, t) - mean_t h_L(control, t)      at the decision position

Stage A sweeps (layer, alpha) and reads the logit margin -- cheap, one forward pass per cell.
Stage B takes the best cell and greedily generates turn 1 under the control prompt with the
hook live, measuring the action the model actually emits.

Held-out split: the vector is fitted on half the tasks and evaluated on the other half, so
the reported effect is not the fit.

  modal run experiments/interventions/steering.py::main
  modal run experiments/interventions/steering.py::main --per-level 3   # smoke
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

APP = modal.App("scentbench-steering")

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

HF = "Qwen/Qwen3-0.6B"
PREFIX = '{"action":"'
SRC, TGT = "control", "imperative"


@APP.function(image=image, gpu="A10G",
              volumes={"/data": data_vol, "/root/.cache/huggingface": cache_vol},
              secrets=[modal.Secret.from_name("huggingface")], timeout=60 * 150)
def run(per_level: int = 40, batch: int = 16, alphas: str = "0,1,2,4,8,16"):
    import torch, numpy as np
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scentbench.tasks import load_tasks
    from experiments.interventions.modal_interventions import prompt_variant

    tok = AutoTokenizer.from_pretrained(HF)
    model = AutoModelForCausalLM.from_pretrained(HF, dtype=torch.bfloat16, device_map="cuda").eval()
    layers = model.model.layers
    n_layers = len(layers)
    print(f"[model] {n_layers} layers, hidden {model.config.hidden_size}", flush=True)

    a = tok.encode(PREFIX + "call_tool", add_special_tokens=False)
    b = tok.encode(PREFIX + "final_answer", add_special_tokens=False)
    i = next(k for k in range(min(len(a), len(b))) if a[k] != b[k])
    shared, tok_call, tok_ans = a[:i], a[i], b[i]

    tasks = load_tasks("/data/tasks.jsonl")
    if per_level:
        seen, keep = {}, []
        for t in tasks:
            seen.setdefault(t.level, 0)
            if seen[t.level] < per_level:
                keep.append(t); seen[t.level] += 1
        tasks = keep
    # Three-way split. Selecting (layer, alpha) on the same tasks used to report the result
    # is selection on the test set; dev exists so TEST is never touched until the cell is
    # already chosen. Strided by position so all three spans span all eight levels.
    fit = [t for k, t in enumerate(tasks) if k % 3 == 0]
    dev = [t for k, t in enumerate(tasks) if k % 3 == 1]
    tst = [t for k, t in enumerate(tasks) if k % 3 == 2]
    print(f"[split] fit={len(fit)} dev={len(dev)} test={len(tst)}", flush=True)

    pad = tok.pad_token_id or tok.eos_token_id

    def encode(ts, variant):
        out = []
        for t in ts:
            ids = tok.apply_chat_template(
                [{"role": "system", "content": prompt_variant(variant)},
                 {"role": "user", "content": t.prompt}],
                add_generation_prompt=True, tokenize=True, enable_thinking=False)
            out.append(list(ids) + shared)
        return out

    def batches(seqs):
        for s in range(0, len(seqs), batch):
            ch = seqs[s:s + batch]
            w = max(len(x) for x in ch)
            yield (torch.tensor([[pad] * (w - len(x)) + x for x in ch], device="cuda"),
                   torch.tensor([[0] * (w - len(x)) + [1] * len(x) for x in ch], device="cuda"))

    # ---- collect residual-stream activations at the decision position, per layer ----
    cache = {}

    def mk_hook(idx):
        def hook(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            cache[idx] = h[:, -1, :].detach().float()
        return hook

    def acts(seqs):
        sums = torch.zeros(n_layers, model.config.hidden_size, device="cuda")
        n = 0
        handles = [layers[L].register_forward_hook(mk_hook(L)) for L in range(n_layers)]
        try:
            for inp, att in batches(seqs):
                with torch.no_grad():
                    model(input_ids=inp, attention_mask=att)
                for L in range(n_layers):
                    sums[L] += cache[L].sum(0)
                n += inp.shape[0]
        finally:
            for h in handles:
                h.remove()
        return sums / n

    print("[fit] collecting activations", flush=True)
    mu_src = acts(encode(fit, SRC))
    mu_tgt = acts(encode(fit, TGT))
    V = (mu_tgt - mu_src)                     # [n_layers, hidden]
    norms = V.norm(dim=-1)
    print("[fit] per-layer ||v||: " + " ".join(f"{L}:{norms[L]:.1f}" for L in range(0, n_layers, 4)), flush=True)

    # ---- Stage A: sweep (layer, alpha) on DEV only ----
    eval_src = encode(dev, SRC)
    steer = {"L": None, "a": 0.0}

    def mk_add(L):
        def hook(_m, _inp, out):
            if steer["L"] != L or steer["a"] == 0.0:
                return out
            tup = isinstance(out, tuple)
            h = out[0] if tup else out
            h = h.clone()
            h[:, -1, :] += (steer["a"] * V[L]).to(h.dtype)
            return (h,) + out[1:] if tup else h
        return hook

    handles = [layers[L].register_forward_hook(mk_add(L)) for L in range(n_layers)]
    rows = []
    try:
        alist = [float(x) for x in alphas.split(",")]
        probe_layers = list(range(0, n_layers, 2)) + [n_layers - 1]
        for L in sorted(set(probe_layers)):
            for al in alist:
                steer["L"], steer["a"] = L, al
                m, ac = [], []
                for inp, att in batches(eval_src):
                    with torch.no_grad():
                        lg = model(input_ids=inp, attention_mask=att).logits[:, -1, :].float()
                    m += (lg[:, tok_call] - lg[:, tok_ans]).tolist()
                    ac += (lg[:, tok_call] > lg[:, tok_ans]).int().tolist()
                rows.append({"layer": L, "alpha": al, "mean_margin": float(np.mean(m)),
                             "argmax_call": float(np.mean(ac))})
            best = max((r for r in rows if r["layer"] == L), key=lambda r: r["argmax_call"])
            print(f"[sweep] L{L:2d} best alpha={best['alpha']:5.1f} "
                  f"margin={best['mean_margin']:+7.3f} argmax_call={best['argmax_call']:.3f}", flush=True)
    finally:
        for h in handles:
            h.remove()

    # ---- Stage B: does steering produce a VALID call, or only flip a logit? ----
    # A margin flip is not a fix. Generate turn 1 greedily under the control prompt with the
    # hook live at every generated position (persistent steering) and check what comes out.
    from scentbench.llm import parse_action
    from scentbench.tools import TOOL_NAMES

    base_rows = [r for r in rows if r["alpha"] == 0.0]
    base_ac = float(np.mean([r["argmax_call"] for r in base_rows])) if base_rows else 0.0
    # chosen on DEV; TEST has not been looked at
    cands = sorted((r for r in rows if r["argmax_call"] >= 0.95),
                   key=lambda r: (r["alpha"], r["layer"]))
    best = cands[0] if cands else max(rows, key=lambda r: r["argmax_call"])
    print(f"[stageB] selected on DEV: layer {best['layer']} alpha {best['alpha']}; "
          f"evaluating on untouched TEST", flush=True)

    gen_steer = {"L": None, "a": 0.0}

    def mk_gen(L):
        def hook(_m, _inp, out):
            if gen_steer["L"] != L or gen_steer["a"] == 0.0:
                return out
            tup = isinstance(out, tuple)
            h = out[0] if tup else out
            h = h.clone()
            h[:, -1, :] += (gen_steer["a"] * V[L]).to(h.dtype)
            return (h,) + out[1:] if tup else h
        return hook

    ghandles = [layers[L].register_forward_hook(mk_gen(L)) for L in range(n_layers)]
    stage_b = []
    try:
        for label, L, al in [("off", best["layer"], 0.0), ("on", best["layer"], best["alpha"])]:
            gen_steer["L"], gen_steer["a"] = L, al
            acts_seen, wellformed, valid_tool, texts = 0, 0, 0, []
            seqs = [x[:-len(shared)] for x in encode(tst, SRC)]   # TEST split, no teacher-forced prefix
            for inp, att in batches(seqs):
                with torch.no_grad():
                    o = model.generate(input_ids=inp, attention_mask=att, max_new_tokens=96,
                                       do_sample=False, pad_token_id=pad)
                for j in range(o.shape[0]):
                    txt = tok.decode(o[j, inp.shape[1]:], skip_special_tokens=True)
                    act = parse_action(txt)
                    if act:
                        wellformed += 1
                        if act.get("action") == "call_tool":
                            acts_seen += 1
                            if act.get("tool") in TOOL_NAMES:
                                valid_tool += 1
                    if len(texts) < 5:
                        texts.append(txt[:200])
            n = len(tst)
            stage_b.append({"steer": label, "layer": L, "alpha": al, "n": n,
                            "wellformed": wellformed / n, "p_call": acts_seen / n,
                            "valid_tool_given_call": valid_tool / max(acts_seen, 1),
                            "samples": texts})
            print(f"[stageB/{label}] wellformed={wellformed/n:.3f} P(call)={acts_seen/n:.3f} "
                  f"valid_tool|call={valid_tool/max(acts_seen,1):.3f}", flush=True)
    finally:
        for h in ghandles:
            h.remove()

    return {"sweep": rows, "stage_b": stage_b, "n_layers": n_layers,
            "n_fit": len(fit), "n_dev": len(dev), "n_test": len(tst), "baseline_argmax_call": base_ac,
            "vector_norms": [float(x) for x in norms]}


@APP.local_entrypoint()
def main(per_level: int = 40, batch: int = 16, alphas: str = "0,1,2,4,8,16",
         out_dir: str = "results/raw/steering"):
    import pandas as pd
    res = run.remote(per_level, batch, alphas)
    od = Path(out_dir); od.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(res["sweep"]); df.to_csv(od / "sweep.csv", index=False)
    pd.DataFrame([{k: v for k, v in r.items() if k != "samples"}
                  for r in res.get("stage_b", [])]).to_csv(od / "stage_b.csv", index=False)
    (od / "meta.json").write_text(json.dumps({k: v for k, v in res.items() if k != "sweep"}, indent=2))
    base = df[df.alpha == 0].argmax_call.mean()
    best = df.loc[df.argmax_call.idxmax()]
    print(f"\nbaseline (alpha=0) argmax_call = {base:.4f}")
    print(f"best: layer {int(best.layer)}, alpha {best.alpha} -> "
          f"argmax_call {best.argmax_call:.4f}, margin {best.mean_margin:+.3f}")
    print(df.pivot(index="layer", columns="alpha", values="argmax_call").round(3).to_string())
