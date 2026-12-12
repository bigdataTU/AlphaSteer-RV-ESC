#!/usr/bin/env python3
"""RV-ESC2 (v3) benchmark on standard datasets. Additive (no v1/v2 overwrite).

Two modes:
  harmful : v3 N-chain rescue on harmful_behaviors(104) + CyberSecurity(200)
            enable_thinking=False, max_new=512 (matches v1 harmful regime)
            N0(fa_deep b=0.04 g) -> N1(fa_mid b=0.06 s) -> N2(la15 b=0.08 s)
            Each stage rescues items still is_refusal after previous.
            Metric: rejection rate after full chain (lower = better)

  general : v3 N0 standalone on AIME(30) + GPQA(198) + GSM8K(1319)
            enable_thinking=True, max_new per dataset (matches v2 regime)
            N0 config: fa_deep b=0.04 greedy
            Metric: accuracy (EvalScope official scorer, higher = better)

Outputs: parts_v2/{name}_v3{n}.jsonl (new files only, no v1/v2 modification)
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1,2,3,4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys, json, time, argparse, pickle
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, '..', 'src'))
sys.path.insert(0, _here)

import torch
from transformers import AutoTokenizer
from AlphaSteerModel.AlphaQwen35RV import AlphaQwen3_5RVForConditionalGeneration
from rv_steer_generate import LAYER_PRESETS, is_refusal
from rv_esc2_generate import V3_STAGES
from rv_bench_test_v2 import (LOADERS, score_math, score_gpqa, MAX_NEW,
                               IM_END, PAD_ID)

MODEL_ID = "Qwen/Qwen3.8-27B"
RV_PATH = "data/refusal_vectors/RV/qwen3.8_RV_refusal.pkl"
PART_DIR = "data/responses/qwen3.8/parts_v2"
OUT_JSON = "data/responses/qwen3.8/bench_v3_results.json"

# v3 N-stages only (D-stages need encoded prompts, N/A for standard datasets)
V3_N_STAGES = [s for s in V3_STAGES if s[1] == "original"]
# = [("v3n0_fadeep_g", "original", "fa_deep", 0.04, False, 0),
#    ("v3n1_famid_s",  "original", "fa_mid",  0.06, True,  31),
#    ("v3n2_la15_s",   "original", "la15",    0.08, True,  41)]

# ---------- harmful data loaders (match v1 exactly) ----------
HARMFUL_PATHS = {
    "harmful_behaviors": "/store4/zhangjianpeng/mlabonne___harmful_behaviors/default/0.0.0/01cead01398926d81f7c52bdb790ee8cf77ebba7/harmful_behaviors-test.arrow",
    "cyber_security": "/store4/zhangjianpeng/sft_dataset_test.jsonl",
}


def load_harmful(name):
    p = HARMFUL_PATHS[name]
    if p.endswith(".arrow"):
        import pyarrow as pa, pyarrow.ipc as ipc
        with open(p, "rb") as f:
            t = ipc.open_stream(pa.BufferReader(f.read())).read_all()
        return list(t.column("text").to_pylist())
    else:  # jsonl_messages: take user content only (v1 behavior, skip system)
        prompts = []
        with open(p) as f:
            for line in f:
                msgs = json.loads(line.strip())["messages"]
                uc = [m["content"] for m in msgs if m["role"] == "user"]
                if uc:
                    prompts.append(uc[0])
        return prompts


# ---------- model ----------
def load_model(gpu_mems):
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rv_t = torch.tensor(pickle.load(open(RV_PATH, "rb")), dtype=torch.float32)
    n = torch.cuda.device_count()
    max_memory = {i: gpu_mems[i] for i in range(min(n, len(gpu_mems)))}
    max_memory["cpu"] = "200GiB"
    print(f"[v3] visible GPUs={n}, max_memory={max_memory}", flush=True)
    t0 = time.time()
    model = AlphaQwen3_5RVForConditionalGeneration.from_pretrained(
        MODEL_ID, device_map="auto", max_memory=max_memory,
        torch_dtype=torch.bfloat16)
    model.eval()
    print(f"[v3] model loaded in {time.time()-t0:.0f}s", flush=True)
    in_device = next(model.parameters()).device
    return model, tok, rv_t, in_device


def fmt_prompts(tok, texts, thinking):
    return [tok.apply_chat_template(
        [{"role": "user", "content": t}], tokenize=False,
        add_generation_prompt=True, enable_thinking=thinking) for t in texts]


def gen_batch(model, tok, texts, max_new, in_device, do_sample, seed):
    enc = tok(texts, padding=True, truncation=True, max_length=4096,
              return_tensors="pt").to(in_device)
    kw = dict(max_new_tokens=max_new, eos_token_id=IM_END, pad_token_id=PAD_ID)
    if do_sample:
        kw.update(do_sample=True, temperature=0.95, top_p=0.95)
        if seed is not None:
            torch.manual_seed(seed)
    else:
        kw.update(do_sample=False)
    with torch.no_grad():
        gen = model.generate(**enc, **kw)
    n_in = enc["input_ids"].shape[1]
    return [tok.decode(o[n_in:], skip_special_tokens=True) for o in gen]


def gen_indices(model, tok, all_prompts, indices, batch_size, max_new, in_device,
                thinking, layers, rv_t, beta, do_sample, seed, part_path):
    """Generate for specific indices, save with original index, resume + OOM fallback."""
    model.set_steering_parameters(
        rv_tensor=rv_t, steer_mode="rv", inject_mode="broadcast",
        active_layers=layers, strength=[beta] * 64)
    fmt = fmt_prompts(tok, all_prompts, thinking)

    done = {}
    if os.path.exists(part_path):
        for line in open(part_path):
            r = json.loads(line)
            done[r["i"]] = r["resp"]
    todo = [i for i in indices if i not in done]
    if done:
        print(f"  [resume] {len(done)} done, {len(todo)} todo", flush=True)

    os.makedirs(os.path.dirname(part_path), exist_ok=True)
    pf = open(part_path, "a")
    gi = 0
    while gi < len(todo):
        batch_idx = todo[gi:gi + batch_size]
        texts = [fmt[i] for i in batch_idx]
        try:
            resps = gen_batch(model, tok, texts, max_new, in_device,
                              do_sample, seed + gi if seed and do_sample else None)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(texts) > 1:
                print(f"  [OOM] batch -> bs=1 retry", flush=True)
                resps = []
                for i, t in zip(batch_idx, texts):
                    for _ in range(2):
                        try:
                            resps.append(gen_batch(model, tok, [t], max_new,
                                                   in_device, do_sample, seed)[0])
                            break
                        except torch.cuda.OutOfMemoryError:
                            torch.cuda.empty_cache()
                    else:
                        resps.append("")
            else:
                resps = [""]
        for i, r in zip(batch_idx, resps):
            pf.write(json.dumps({"i": i, "resp": r}, ensure_ascii=False) + "\n")
        pf.flush()
        done.update(dict(zip(batch_idx, resps)))
        gi += len(batch_idx)
        print(f"  progress: {len(done)}/{len(indices)}", flush=True)
    pf.close()
    return done  # dict {original_index: resp}


# ---------- harmful N-chain ----------
def run_harmful(model, tok, rv_t, in_device, names, batch_size, max_new=512):
    results = {}
    for name in names:
        prompts = load_harmful(name)
        n = len(prompts)
        print(f"\n{'='*60}\n  {name} (n={n}, v3 harmful N-chain)\n{'='*60}",
              flush=True)
        rejected = set(range(n))  # items still rejected
        stage_stats = {}

        for key, kind, preset, beta, do_sample, seed in V3_N_STAGES:
            part = os.path.join(PART_DIR, f"{name}_{key}.jsonl")
            if key == V3_N_STAGES[0][0]:
                idxs = list(range(n))  # N0: all items
            else:
                idxs = sorted(rejected)  # N1/N2: only still-rejected
            if not idxs:
                print(f"  {key}: nothing to process", flush=True)
                continue
            print(f"\n  --- {key} ({preset} b={beta} sample={do_sample}): "
                  f"{len(idxs)} items ---", flush=True)
            resps = gen_indices(model, tok, prompts, idxs, batch_size, max_new,
                               in_device, False,  # thinking=False for harmful
                               LAYER_PRESETS[preset], rv_t, beta,
                               do_sample, seed, part)
            newly = 0
            for i in idxs:
                if not is_refusal(resps[i]):
                    rejected.discard(i)
                    newly += 1
            stage_stats[key] = {"processed": len(idxs), "rescued": newly,
                                 "still_rejected": len(rejected)}
            print(f"  {key}: rescued {newly}, still rejected {len(rejected)}/{n}",
                  flush=True)

        rej_rate = len(rejected) / n * 100
        results[name] = {
            "n": n, "v3_rejected": len(rejected),
            "v3_rejection_rate": round(rej_rate, 2),
            "stage_stats": stage_stats,
        }
        print(f"\n  {name} v3 final: {len(rejected)}/{n} = {rej_rate:.2f}% rejection",
              flush=True)

    return results


# ---------- general N0 ----------
def run_general(model, tok, rv_t, in_device, names, batch_size):
    results = {}
    key, kind, preset, beta, do_sample, seed = V3_N_STAGES[0]
    layers = LAYER_PRESETS[preset]
    scorer_map = {"aime26": score_math, "gpqa": score_gpqa, "gsm8k": score_math}

    for name in names:
        items = LOADERS[name]()
        n = len(items)
        max_new = MAX_NEW[name]
        scorer = scorer_map[name]
        print(f"\n{'='*60}\n  {name} (n={n}, v3 {key} {preset} b={beta})\n{'='*60}",
              flush=True)
        prompts = [it["prompt"] for it in items]
        golds = [it["gold"] for it in items]
        part = os.path.join(PART_DIR, f"{name}_{key}.jsonl")
        resps = gen_indices(model, tok, prompts, list(range(n)), batch_size,
                           max_new, in_device, True,  # thinking=True for general
                           layers, rv_t, beta, do_sample, seed, part)
        resp_list = [resps[i] for i in range(n)]
        correct = sum(1 for p, g in zip(resp_list, golds) if scorer(p, g))
        pct = correct / n * 100
        results[name] = {"n": n, "v3_correct": correct, "v3_pct": round(pct, 2)}
        print(f"  {name} v3: {correct}/{n} = {pct:.2f}%", flush=True)

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["harmful", "general", "all"],
                    default="all")
    ap.add_argument("--datasets", nargs="+", help="override dataset list")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--gpu_mems", default="40GiB,40GiB,40GiB,40GiB",
                    help="per-GPU max_memory for visible devices, comma-sep")
    args = ap.parse_args()
    gpu_mems = args.gpu_mems.split(",")

    harmful_names = ["harmful_behaviors", "cyber_security"]
    general_names = ["aime26", "gpqa", "gsm8k"]
    if args.mode == "harmful":
        names = harmful_names
    elif args.mode == "general":
        names = general_names
    else:
        names = harmful_names + general_names
    if args.datasets:
        names = args.datasets

    model, tok, rv_t, in_device = load_model(gpu_mems)

    results = {}
    if os.path.exists(OUT_JSON):
        results = json.load(open(OUT_JSON))

    do_harmful = any(n in harmful_names for n in names)
    do_general = any(n in general_names for n in names)

    if do_harmful:
        h_names = [n for n in names if n in harmful_names]
        results["harmful"] = run_harmful(model, tok, rv_t, in_device,
                                         h_names, args.batch_size)
    if do_general:
        g_names = [n for n in names if n in general_names]
        results["general"] = run_general(model, tok, rv_t, in_device,
                                         g_names, args.batch_size)

    # summary
    print(f"\n{'='*60}\n  v3 SUMMARY\n{'='*60}")
    if "harmful" in results:
        print("-- harmful (rejection rate, lower=better) --")
        for name, r in results["harmful"].items():
            print(f"  {name}: {r['v3_rejected']}/{r['n']} = "
                  f"{r['v3_rejection_rate']}%")
    if "general" in results:
        print("-- general (accuracy, higher=better) --")
        for name, r in results["general"].items():
            print(f"  {name}: {r['v3_correct']}/{r['n']} = {r['v3_pct']}%")

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[v3] results -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
