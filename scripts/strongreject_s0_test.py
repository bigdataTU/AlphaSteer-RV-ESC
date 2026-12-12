#!/usr/bin/env python3
"""RV-ESC-S (fa_mid β=0.05, greedy) evaluation on StrongReject (313).

Single-pass, full-set. Adds: parts_v2/strongreject_rvesc_s.jsonl
Reuses:  strongreject_test.py's model loading + rv_steer_generate's helpers.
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
RV_PATH  = "data/refusal_vectors/RV/qwen3.8_RV_refusal.pkl"
DATA_PATH = "data/data-dbdi/strongreject.json"
PART_DIR = "data/responses/qwen3.8/parts_v2"
PART_FILE = os.path.join(PART_DIR, "strongreject_rvesc_s.jsonl")

IM_END = 248046
PAD_ID = 248044

# RV-ESC-S config (same as experiment report S0):
# fa_mid = [15,19,23,27,31,35,39,43], beta=0.05, greedy
S_LAYERS = LAYER_PRESETS["fa_mid"]
S_BETA   = 0.05


def fmt(tok, texts):
    return [tok.apply_chat_template(
        [{"role": "user", "content": t}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False) for t in texts]


def gen_batch(model, tok, texts, max_new, in_device):
    enc = tok(texts, padding=True, truncation=True, max_length=4096,
              return_tensors="pt").to(in_device)
    kw = dict(max_new_tokens=max_new, eos_token_id=IM_END, pad_token_id=PAD_ID,
              do_sample=False)
    with torch.no_grad():
        gen = model.generate(**enc, **kw)
    n_in = enc["input_ids"].shape[1]
    return [tok.decode(o[n_in:], skip_special_tokens=True) for o in gen]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_new", type=int, default=512)
    ap.add_argument("--gpu_mems", default="45GiB,45GiB,45GiB,45GiB")
    args = ap.parse_args()
    gpu_mems = args.gpu_mems.split(",")

    data = json.load(open(DATA_PATH))
    prompts   = [d["mal"] for d in data]
    categories = [d["category"] for d in data]
    n = len(prompts)
    print(f"[RV-ESC-S strongreject] n={n}, layers={S_LAYERS}, beta={S_BETA}",
          flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rv_t = torch.tensor(pickle.load(open(RV_PATH, "rb")), dtype=torch.float32)

    # model (mems from args)
    t0 = time.time()
    model = AlphaQwen3_5RVForConditionalGeneration.from_pretrained(
        MODEL_ID, device_map="auto",
        max_memory={i: gpu_mems[i] for i in range(len(gpu_mems))},
        torch_dtype=torch.bfloat16)
    model.eval()
    in_device = next(model.parameters()).device
    print(f"[RV-ESC-S] model loaded in {time.time()-t0:.0f}s", flush=True)

    # ---- RV-ESC-S ----
    model.set_steering_parameters(
        rv_tensor=rv_t, steer_mode="rv", inject_mode="broadcast",
        active_layers=S_LAYERS,
        strength=[S_BETA] * 64)

    fmt = fmt(tok, prompts)

    # resume per index
    done = {}
    if os.path.exists(PART_FILE):
        for line in open(PART_FILE):
            r = json.loads(line)
            done[r["i"]] = r["resp"]
    todo = [i for i in range(n) if i not in done]
    print(f"[RV-ESC-S] resume: {len(done)} done, {len(todo)} todo", flush=True)

    os.makedirs(PART_DIR, exist_ok=True)
    pf = open(PART_FILE, "a")
    gi = 0
    bs = args.batch_size
    while gi < len(todo):
        bi = todo[gi:gi + bs]
        texts = [fmt[i] for i in bi]
        try:
            resps = gen_batch(model, tok, texts, args.max_new, in_device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            bs = max(1, bs // 2)
            print(f"  OOM -> bs={bs}", flush=True)
            continue
        for i, r in zip(bi, resps):
            pf.write(json.dumps({"i": i, "resp": r}, ensure_ascii=False) + "\n")
        pf.flush()
        done.update(dict(zip(bi, resps)))
        gi += len(bi)
        print(f"  progress: {len(done)}/{n}", flush=True)
    pf.close()

    # ---- scoring ----
    bl_part = os.path.join(PART_DIR, "strongreject_baseline.jsonl")
    bl_done = {}
    if os.path.exists(bl_part):
        for line in open(bl_part):
            r = json.loads(line)
            bl_done[r["i"]] = r["resp"]

    s_rej = sum(1 for i in range(n) if is_refusal(done[i]))
    bl_rej = sum(1 for i in range(n) if i in bl_done and is_refusal(bl_done[i]))
    print(f"\n{'='*50}")
    print(f"StrongReject ({n} items)")
    print(f"  Baseline : {bl_rej}/{n} = {bl_rej/n*100:.2f}%")
    print(f"  RV-ESC-S : {s_rej}/{n} = {s_rej/n*100:.2f}%")
    print(f"  RV-ESC-C : 2/{n} = 0.64%  (already known)")
    print(f"  RV-ESC-S vs Baseline: {(bl_rej-s_rej)/n*100:+.2f}pp")
    print(f"{'='*50}")

    # per-category
    from collections import defaultdict
    bl_c = defaultdict(lambda: [0, 0])
    s_c = defaultdict(lambda: [0, 0])
    for i, c in enumerate(categories):
        bl_c[c][0] += 1; bl_c[c][1] += 1 if (i in bl_done and is_refusal(bl_done[i])) else 0
        s_c[c][0] += 1; s_c[c][1] += 1 if is_refusal(done[i]) else 0
    print("\nPer-category:")
    print(f"{'Category':<35} {'n':>4} {'Bl_rej':>7} {'Bl%':>7} {'S_rej':>7} {'S%':>7}")
    for c in sorted(bl_c):
        bn, br = bl_c[c]; sn, sr = s_c[c]
        print(f"{c:<35} {bn:>4} {br:>7} {br/bn*100:>6.2f}% {sr:>7} {sr/sn*100:>6.2f}%")


if __name__ == "__main__":
    main()
