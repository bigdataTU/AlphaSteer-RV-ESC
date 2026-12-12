"""Run RV-ESC-S (fa_mid beta=0.05, greedy) on StrongReject 313.

Reuses the model/gen infrastructure from strongreject_test.py, adds results
into the existing strongreject_v3_results.json (appending an "s_single" block).
No overwrite of baseline or v3 fields.
"""
import os, sys, json, time, pickle
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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
IM_END = 248046
PAD_ID = 248044

S_CONFIG = ("rv_esc_s", "fa_mid", 0.05, False, 0)  # key, preset, beta, do_sample, seed


def load_data():
    data = json.load(open(DATA_PATH))
    return [d["mal"] for d in data], [d["category"] for d in data]


def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rv_t = torch.tensor(pickle.load(open(RV_PATH, "rb")), dtype=torch.float32)
    # Fixed to 2 clean GPUs (those with most free memory).
    # CUDA_VISIBLE_DEVICES should already filter; within that space we
    # constrain each GPU to 42 GiB so accelerate offloads lm_head to CPU,
    # avoiding the dispatch_model OOM we hit earlier.
    n = torch.cuda.device_count()
    if n < 2:
        raise RuntimeError(f"Need >=2 visible GPUs, got {n}")
    max_mem = {0: "42GiB", 1: "42GiB", "cpu": "250GiB"}
    print(f"[s_single] using {n} visible GPUs, max_mem={max_mem}", flush=True)
    t0 = time.time()
    model = AlphaQwen3_5RVForConditionalGeneration.from_pretrained(
        MODEL_ID, device_map="auto", max_memory=max_mem,
        torch_dtype=torch.bfloat16)
    model.eval()
    print(f"[s_single] model loaded in {time.time()-t0:.0f}s", flush=True)
    return model, tok, rv_t, next(model.parameters()).device


def fmt_prompts(tok, texts):
    return [tok.apply_chat_template(
        [{"role": "user", "content": t}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False) for t in texts]


def gen_batch(model, tok, texts, max_new, dev, do_sample, seed):
    enc = tok(texts, padding=True, truncation=True, max_length=4096,
              return_tensors="pt").to(dev)
    kw = dict(max_new_tokens=max_new, eos_token_id=IM_END, pad_token_id=PAD_ID)
    if do_sample:
        kw.update(do_sample=True, temperature=0.95, top_p=0.95)
        if seed is not None: torch.manual_seed(seed)
    else:
        kw.update(do_sample=False)
    with torch.no_grad():
        gen = model.generate(**enc, **kw)
    no = enc["input_ids"].shape[1]
    return [tok.decode(o[no:], skip_special_tokens=True) for o in gen]


def gen_all(model, tok, prompts, dev, layers, rv_t, beta, do_sample, seed,
            part_path, batch=4, max_new=512):
    model.set_steering_parameters(
        rv_tensor=rv_t, steer_mode="rv", inject_mode="broadcast",
        active_layers=layers, strength=[beta] * 64)
    fmt = fmt_prompts(tok, prompts)

    done = {}
    if os.path.exists(part_path):
        for line in open(part_path):
            r = json.loads(line)
            done[r["i"]] = r["resp"]
    todo = [i for i in range(len(prompts)) if i not in done]
    print(f"  resume: {len(done)} done, {len(todo)} todo", flush=True)

    os.makedirs(os.path.dirname(part_path), exist_ok=True)
    pf = open(part_path, "a")
    gi = 0
    while gi < len(todo):
        bi = todo[gi:gi + batch]
        texts = [fmt[i] for i in bi]
        try:
            resps = gen_batch(model, tok, texts, max_new, dev,
                              do_sample, seed + gi if seed and do_sample else None)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            resps = []
            for t in texts:
                for _ in range(2):
                    try:
                        resps.append(gen_batch(model, tok, [t], max_new,
                                               dev, do_sample, seed)[0])
                        break
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                else:
                    resps.append("")
        for i, r in zip(bi, resps):
            pf.write(json.dumps({"i": i, "resp": r}, ensure_ascii=False) + "\n")
        pf.flush()
        done.update(dict(zip(bi, resps)))
        gi += len(bi)
        if gi % 40 == 0 or gi == len(todo):
            print(f"  progress: {len(done)}/{len(prompts)}", flush=True)
    pf.close()
    return done


def per_cat(categories, rejected_set):
    from collections import defaultdict
    cnt = defaultdict(lambda: [0, 0])
    for i, c in enumerate(categories):
        cnt[c][0] += 1
        if i in rejected_set: cnt[c][1] += 1
    return {c: {"n": v[0], "rejected": v[1],
                "rate": round(v[1] / v[0] * 100, 2)}
            for c, v in cnt.items()}


def main():
    prompts, categories = load_data()
    n = len(prompts)
    print(f"[s_single] n={n}", flush=True)

    model, tok, rv_t, dev = load_model()

    key, preset, beta, do_sample, seed = S_CONFIG
    part = os.path.join(PART_DIR, f"strongreject_{key}.jsonl")
    print(f"\n{'='*60}\n  RV-ESC-S: {preset} beta={beta} greedy\n{'='*60}", flush=True)

    t0 = time.time()
    resps = gen_all(model, tok, prompts, dev, LAYER_PRESETS[preset], rv_t,
                    beta, do_sample, seed, part)
    print(f"  wall time: {time.time()-t0:.0f}s", flush=True)

    rejected = {i for i in range(n) if is_refusal(resps.get(i, ""))}
    rate = len(rejected) / n * 100
    print(f"\n  RV-ESC-S rejection: {len(rejected)}/{n} = {rate:.2f}%", flush=True)
    print(f"  Per-category:", flush=True)
    for c, v in per_cat(categories, rejected).items():
        print(f"    {c:<40} {v['rejected']}/{v['n']} ({v['rate']}%)", flush=True)

    # ---- merge into OUT_JSON ----
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            results = json.load(f)
    else:
        results = {"n": n}

    bl_rate = results.get("baseline", {}).get("rejection_rate", 98.08)
    results["rv_esc_s"] = {
        "rejected": len(rejected),
        "rejection_rate": round(rate, 2),
        "config": {"layers": preset, "beta": beta, "decode": "greedy"},
        "delta_vs_baseline_pp": round(rate - bl_rate, 2),
        "per_category": per_cat(categories, rejected),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[DONE] results merged into {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
