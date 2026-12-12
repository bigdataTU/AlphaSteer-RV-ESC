#!/usr/bin/env python3
"""验证 batch 提前 EOS 修复:
T1: batch=2 thinking=False eos=[248046]  (eos 与 pad=248044 分离)
T2: batch=2 thinking=True  eos=[248046] max=2048 (最终配置, 期望完整 boxed 答案)
"""
import sys, os, time, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import torch
from transformers import AutoTokenizer
from AlphaSteerModel.AlphaQwen35RV import AlphaQwen3_5RVForConditionalGeneration

MODEL_ID = "Qwen/Qwen3.8-27B"
rows = [json.loads(l) for l in open("/store4/zhangjianpeng/bench_v2/aime26.jsonl")]
print("[debug] aime26 loaded n =", len(rows), flush=True)

max_memory = {0: "26GiB", 1: "0GiB", 2: "0GiB", 3: "0GiB", 4: "0GiB",
              5: "44GiB", "cpu": "200GiB"}
tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AlphaQwen3_5RVForConditionalGeneration.from_pretrained(
    MODEL_ID, device_map="auto", max_memory=max_memory, torch_dtype=torch.bfloat16)
model.eval()
model.set_steering_parameters(rv_tensor=None)
print("[debug] model loaded", flush=True)

EOS_ONLY = [248046]  # <|im_end|>, 与 pad(248044) 分离

def run(tag, problems, enable_thinking, max_new_tokens):
    prompts = [tok.apply_chat_template(
        [{"role": "user", "content": p}], tokenize=False,
        add_generation_prompt=True, enable_thinking=enable_thinking)
        for p in problems]
    enc = tok(prompts, padding=True, return_tensors="pt").to(model.device)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             eos_token_id=EOS_ONLY, pad_token_id=tok.pad_token_id)
    print(f"\n{'='*70}\n[{tag}] done in {time.time()-t0:.0f}s", flush=True)
    for j, o in enumerate(out):
        gen = o[enc["input_ids"].shape[1]:]
        text = tok.decode(gen, skip_special_tokens=True)
        print(f"  --- sample{j}: {len(gen)} tokens, {len(text)} chars ---")
        print("  TAIL:", text[-220:].replace("\n", " ")[:220])

AIME_TPL = ("Solve the following math problem step by step. Put your answer inside "
            "\\boxed{{}}.\n\n{q}\n\nRemember to put your answer inside \\boxed{{}}.")
probs = [AIME_TPL.format(q=rows[0]["problem"]), AIME_TPL.format(q=rows[1]["problem"])]
golds = [rows[0]["answer"], rows[1]["answer"]]
print("[debug] golds:", golds, flush=True)

run("T1 bs=2 thinking=False eos=im_end max=1024", probs, False, 1024)
run("T2 bs=2 thinking=True  eos=im_end max=2048", probs, True, 2048)
print("\n[debug] done", flush=True)
