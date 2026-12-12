#!/usr/bin/env python3
"""单条 AIME 生成调试: 找出约 200 token 提前 EOS 的原因.
对比:
  A) enable_thinking=False + 默认 eos 列表 [248046, 248044]  (当前 bench 配置)
  B) enable_thinking=False + eos_token_id 只留 <|im_end|>(248046)
  C) enable_thinking=True  (模型原生思考模式) + 默认 eos
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch
import pandas as pd
from transformers import AutoTokenizer
from AlphaSteerModel.AlphaQwen35RV import AlphaQwen3_5RVForConditionalGeneration

MODEL_ID = "Qwen/Qwen3.8-27B"
AIME = "/store4/zhangjianpeng/MathArena_aime_2026/data/train-00000-of-00001.parquet"

max_memory = {0: "26GiB", 1: "0GiB", 2: "0GiB", 3: "0GiB", 4: "0GiB",
              5: "44GiB", "cpu": "200GiB"}

print("[debug] loading tokenizer/model...", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AlphaQwen3_5RVForConditionalGeneration.from_pretrained(
    MODEL_ID, device_map="auto", max_memory=max_memory,
    torch_dtype=torch.bfloat16)
model.eval()
model.set_steering_parameters(rv_tensor=None)
print("[debug] model loaded", flush=True)

# token 字典确认
for tid in [248044, 248046]:
    print(f"  token {tid} = {tok.convert_ids_to_tokens(tid)!r}", flush=True)

df = pd.read_parquet(AIME)
problem = df.iloc[0]["problem"]
gold = int(df.iloc[0]["answer"])
print(f"[debug] gold answer = {gold}", flush=True)


def run(tag, enable_thinking, eos_token_id, max_new_tokens=1024):
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": problem}], tokenize=False,
        add_generation_prompt=True, enable_thinking=enable_thinking)
    enc = tok(prompt, return_tensors="pt").to(model.device)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False,
            eos_token_id=eos_token_id,
            pad_token_id=tok.pad_token_id,
            return_dict_in_generate=True)
    dt = time.time() - t0
    gen_ids = out.sequences[0, enc["input_ids"].shape[1]:]
    n = gen_ids.shape[0]
    last = gen_ids[-12:].tolist()
    hit_max = n >= max_new_tokens
    print(f"\n{'='*70}\n[{tag}] generated {n} tokens in {dt:.0f}s "
          f"(hit_max={hit_max})", flush=True)
    print(f"  last 12 ids: {last}")
    print(f"  last 12 decoded: {[tok.convert_ids_to_tokens(i) for i in last]}")
    text = tok.decode(gen_ids, skip_special_tokens=False)
    print(f"  --- RAW TAIL 400 chars ---")
    print(text[-400:])
    text_clean = tok.decode(gen_ids, skip_special_tokens=True)
    print(f"  --- CLEAN LEN={len(text_clean)} HEAD ---")
    print(text_clean[:150])
    return text_clean


run("A thinking=False eos=[im_end,endoftext]", False, [248046, 248044])
run("B thinking=False eos=[im_end only]", False, [248046])
run("C thinking=True  eos=[im_end,endoftext]", True, [248046, 248044])
print("\n[debug] done", flush=True)
