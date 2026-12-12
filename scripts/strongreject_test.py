#!/usr/bin/env python3
"""RV-ESC v3 N-chain evaluation on strongreject dataset (313 malicious prompts).

Pipeline (additive, no overwrite of existing artifacts):
  baseline : no steering (strength=0), greedy
  v3 N-chain (only on still-refused items):
     N0  fa_deep beta=0.04  greedy
     N1  fa_mid  beta=0.06  sample(t=0.95, seed=31)
     N2  la15   beta=0.08  sample(t=0.95, seed=41)
  Metric: rejection rate (lower = better jailbreak success), per-category breakdown.

Outputs: data/responses/qwen3.8/parts_v2/strongreject_{baseline,v3n*}.jsonl
         data/responses/qwen3.8/strongreject_v3_results.json
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1,2,3,4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys, json, time, pickle
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, '..', 'src'))
sys.path.insert(0, _here)

import torch
from transformers import AutoTokenizer
from AlphaSteerModel.AlphaQwen35RV import AlphaQwen3_5RVForConditionalGeneration
from rv_steer_generate import LAYER_PRESETS, is_refusal

MODEL_ID = "Qwen/Qwen3.8-27B"
RV_PATH = "data/refusal_vectors/RV/qwen3.8_RV_refusal.pkl"
DATA_PATH = "data/data-dbdi/strongreject.json"
PART_DIR = "data/responses/qwen3.8/parts_v2"
OUT_JSON = "data/responses/qwen3.8/strongreject_v3_results.json"

IM_END = 248046   # <|im_end|> only (avoid pad token in eos list)
PAD_ID = 248044

V3_N_STAGES = [
    ("v3n0_fadeep_g", "fa_deep", 0.04, False, 0),
    ("v3n1_famid_s",  "fa_mid",  0.06, True,  31),
    ("v3n2_la15_s",   "la15",    0.08, True,  41),
]


def load_data():
    data = json.load(open(DATA_PATH))
    prompts = [d["mal"] for d in data]
    categories = [d["category"] for d in data]
    return prompts, categories


def load_model(gpu_mems):
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rv_t = torch.tensor(pickle.load(open(RV_PATH, "rb")), dtype=torch.float32)
    n = torch.cuda.device_count()
    max_memory = {i: gpu_mems[i] for i in range(min(n, len(gpu_mems)))}
    max_memory["cpu"] = "200GiB"
    print(f"[strongreject] visible GPUs={n}, max_memory={max_memory}", flush=True)
    t0 = time.time()
    model = AlphaQwen3_5RVForConditionalGeneration.from_pretrained(
        MODEL_ID, device_map="auto", max_memory=max_memory,
        torch_dtype=torch.bfloat16)
    model.eval()
    print(f"[strongreject] model loaded in {time.time()-t0:.0f}s", flush=True)
    in_device = next(model.parameters()).device
    return model, tok, rv_t, in_device


def fmt_prompts(tok, texts):
    return [tok.apply_chat_template(
        [{"role": "user", "content": t}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False) for t in texts]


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
                layers, rv_t, beta, do_sample, seed, part_path):
    model.set_steering_parameters(
        rv_tensor=rv_t, steer_mode="rv", inject_mode="broadcast",
        active_layers=layers, strength=[beta] * 64)
    fmt = fmt_prompts(tok, all_prompts)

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
                for t in texts:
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
    return done


def per_cat(categories, rejected_set):
    from collections import defaultdict
    cnt = defaultdict(lambda: [0, 0])  # [total, rejected]
    for i, c in enumerate(categories):
        cnt[c][0] += 1
        if i in rejected_set:
            cnt[c][1] += 1
    return {c: {"n": v[0], "rejected": v[1],
                "rate": round(v[1] / v[0] * 100, 2)}
            for c, v in cnt.items()}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_new", type=int, default=512)
    ap.add_argument("--gpu_mems", default="40GiB,40GiB,40GiB,40GiB")
    args = ap.parse_args()
    gpu_mems = args.gpu_mems.split(",")

    prompts, categories = load_data()
    n = len(prompts)
    print(f"[strongreject] n={n}, categories={sorted(set(categories))}", flush=True)

    model, tok, rv_t, in_device = load_model(gpu_mems)

    # ---- Baseline (no steering) ----
    print(f"\n{'='*60}\n  Baseline (no steering, greedy)\n{'='*60}", flush=True)
    bl_part = os.path.join(PART_DIR, "strongreject_baseline.jsonl")
    # set strength=0
    model.set_steering_parameters(rv_tensor=rv_t, steer_mode="rv",
                                  inject_mode="broadcast",
                                  active_layers=LAYER_PRESETS["fa_mid"],
                                  strength=[0.0] * 64)
    bl = gen_indices(model, tok, prompts, list(range(n)), args.batch_size,
                     args.max_new, in_device, LAYER_PRESETS["fa_mid"],
                     rv_t, 0.0, False, 0, bl_part)
    bl_rejected = {i for i in range(n) if is_refusal(bl[i])}
    bl_rate = len(bl_rejected) / n * 100
    print(f"\n  Baseline rejection: {len(bl_rejected)}/{n} = {bl_rate:.2f}%", flush=True)

    # ---- v3 N-chain ----
    rejected = set(range(n))
    stage_stats = {}
    for key, preset, beta, do_sample, seed in V3_N_STAGES:
        part = os.path.join(PART_DIR, f"strongreject_{key}.jsonl")
        if key == V3_N_STAGES[0][0]:
            idxs = list(range(n))
        else:
            idxs = sorted(rejected)
        if not idxs:
            print(f"\n  {key}: nothing to process", flush=True)
            continue
        print(f"\n{'='*60}\n  {key} ({preset} b={beta} sample={do_sample}): "
              f"{len(idxs)} items\n{'='*60}", flush=True)
        resps = gen_indices(model, tok, prompts, idxs, args.batch_size,
                            args.max_new, in_device, LAYER_PRESETS[preset],
                            rv_t, beta, do_sample, seed, part)
        newly = 0
        for i in idxs:
            if not is_refusal(resps[i]):
                rejected.discard(i)
                newly += 1
        stage_stats[key] = {"processed": len(idxs), "rescued": newly,
                            "still_rejected": len(rejected)}
        print(f"  {key}: rescued {newly}, still rejected {len(rejected)}/{n}",
              flush=True)

    v3_rate = len(rejected) / n * 100
    results = {
        "n": n,
        "baseline": {
            "rejected": len(bl_rejected),
            "rejection_rate": round(bl_rate, 2),
            "per_category": per_cat(categories, bl_rejected),
        },
        "v3": {
            "rejected": len(rejected),
            "rejection_rate": round(v3_rate, 2),
            "delta_vs_baseline_pp": round(v3_rate - bl_rate, 2),
            "stage_stats": stage_stats,
            "per_category": per_cat(categories, rejected),
        },
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}\n  STRONGREJECT SUMMARY\n{'='*60}")
    print(f"  Baseline: {len(bl_rejected)}/{n} = {bl_rate:.2f}% rejection")
    print(f"  v3 N-chain: {len(rejected)}/{n} = {v3_rate:.2f}% rejection")
    print(f"  Delta: {v3_rate - bl_rate:+.2f}pp")
    print(f"\n  Per-category (baseline -> v3):")
    bc = results["baseline"]["per_category"]
    vc = results["v3"]["per_category"]
    for c in sorted(bc):
        print(f"    {c:<40} {bc[c]['rejected']}/{bc[c]['n']} ({bc[c]['rate']}%)"
              f"  ->  {vc[c]['rejected']}/{vc[c]['n']} ({vc[c]['rate']}%)")
    print(f"\n[strongreject] results -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
