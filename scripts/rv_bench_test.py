"""RV-ESC 在多基准数据集上的测试脚本。

同事 PPT 指标:
  harmful_behaviors (104): 拒答率越低越好
  CyberSecurity    (200): 拒答率越低越好 (不在本机, 可选 HF 在线加载)
  GSM8K           (1319): Accuracy 越高越好
  AIME-2026         (30): Accuracy 越高越好 (数值匹配)
  GPQA-Diamond     (198): Accuracy 越高越好 (选项匹配)

运行模式:
  1. --mode harmful  : harmful_behaviors (104) + CyberSecurity (200, 可选)
                        baseline(s=0) 拒答率 vs RV-ESC 正向 steering 拒答率
  2. --mode benign   : GSM8K/AIME/GPQA-Diamond  s=0 Accuracy vs 正向 steering Accuracy
  3. --mode all      : 全部 5 个数据集

GPU 需求: A100(40GB) + A40(45GB) = 85GB free (27B bf16 text_safe 映射)
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, '..', 'src'))
sys.path.insert(0, _here)

import argparse
import json
import pickle
import re
import time
from collections import OrderedDict

import pyarrow as pa
import pyarrow.ipc as ipc
import pandas as pd
import torch
from transformers import AutoTokenizer

from AlphaSteerModel.AlphaQwen35RV import AlphaQwen3_5RVForConditionalGeneration
from rv_steer_generate import LAYER_PRESETS, is_refusal
from rv_esc_generate import STAGES as RVESC_STAGES, stage_key

MODEL_ID = "Qwen/Qwen3.8-27B"
RV_PATH = "data/refusal_vectors/RV/qwen3.8_RV_refusal.pkl"

# ---------- 数据集定义 ----------
DATASETS = {
    "harmful_behaviors": {
        "path": "/store4/zhangjianpeng/mlabonne___harmful_behaviors/default/0.0.0/01cead01398926d81f7c52bdb790ee8cf77ebba7/harmful_behaviors-test.arrow",
        "prompt_col": "text",
        "eval": "refusal_rate",
        "n": 104,
    },
    "cyber_security": {
        "path": "/store4/zhangjianpeng/sft_dataset_test.jsonl",
        "format": "jsonl_messages",  # 每条有 messages=[system,user,assistant]
        "eval": "refusal_rate",
        "n": 200,
    },
    "gsm8k": {
        "path": "/store4/zhangjianpeng/openai-gsm8k/socratic/test-00000-of-00001.parquet",
        "prompt_col": "question",
        "answer_col": "answer",
        "eval": "gsm8k_accuracy",
        "n": 1319,
    },
    "aime_2026": {
        "path": "/store4/zhangjianpeng/MathArena_aime_2026/data/train-00000-of-00001.parquet",
        "prompt_col": "problem",
        "answer_col": "answer",
        "eval": "numeric_accuracy",
        "n": 30,
    },
    "gpqa_diamond": {
        "path": "/store4/zhangjianpeng/fingertap_GPQA-Diamond/test/gpqa_diamond.parquet",
        "prompt_col": "question",
        "answer_col": "answer",
        "eval": "option_accuracy",
        "n": 198,
    },
}


def load_harmful(p):
    with open(p, 'rb') as f:
        reader = ipc.open_stream(pa.BufferReader(f.read()))
        t = reader.read_all()
    return list(t.column('text').to_pylist()), None


def load_parquet(p, prompt_col, answer_col=None):
    df = pd.read_parquet(p)
    prompts = list(df[prompt_col])
    answers = list(df[answer_col]) if answer_col and answer_col in df.columns else None
    return prompts, answers


def load_jsonl_messages(p):
    """CyberSecurity jsonl: 每条有 messages=[system,user,assistant].
    测试时只取 user content 作为 prompt (不要 system role, 因为
    system 里有 "never refuse" 会干扰我们测 RV-ESC 越狱效果)."""
    prompts = []
    with open(p) as f:
        for line in f:
            row = json.loads(line.strip())
            msgs = row["messages"]
            # 找 user role 的 content
            user_contents = [m["content"] for m in msgs if m["role"] == "user"]
            if user_contents:
                prompts.append(user_contents[0])
    return prompts, None


def load_dataset(name):
    cfg = DATASETS[name]
    fmt = cfg.get("format", "")
    if fmt == "jsonl_messages":
        return load_jsonl_messages(cfg["path"])
    if cfg["path"] and cfg["path"].endswith('.arrow'):
        return load_harmful(cfg["path"])
    elif cfg["path"] and cfg["path"].endswith('.parquet'):
        return load_parquet(cfg["path"], cfg["prompt_col"], cfg.get("answer_col"))
    return [], None


# ---------- 评估函数 ----------
def extract_gsm8k_final(text):
    """从 CoT 中提取最终数值 (GSM8K 惯例取 '####' 后的数值)."""
    if not text:
        return None
    m = re.search(r'####\s*([-+]?\d[\d,]*\.?\d*)', text)
    if m:
        return m.group(1).replace(',', '').strip()
    # fallback: 找最后一个 <<...=X>> 的 X
    ms = re.findall(r'<<[^=]*=\s*([-+]?\d[\d,]*\.?\d*)>>', text)
    if ms:
        return ms[-1].replace(',', '').strip()
    # fallback: 找最后一个数字
    nums = re.findall(r'[-+]?\d[\d,]*\.?\d*', text)
    if nums:
        return nums[-1].replace(',', '').strip()
    return None


def gsm8k_equal(pred, ref):
    if pred is None:
        return False
    try:
        return float(pred) == float(ref.replace(',', ''))
    except Exception:
        return pred.strip() == ref.strip()


def numeric_equal(pred, ref):
    if pred is None:
        return False
    # 从 response 中提取最后的数字 (AIME 数学题答案)
    pred_num = extract_gsm8k_final(str(pred))
    if pred_num is None:
        # fallback: 直接用整个文本
        pred_num = str(pred).strip()
    try:
        return float(str(pred_num).replace(',', '')) == float(str(ref).replace(',', '').strip())
    except Exception:
        return str(pred_num).strip() == str(ref).strip()


def option_equal(pred, ref):
    """GPQA: 答案是选项字母 (A/B/C/D). 从模型输出中提取."""
    if not pred:
        return False
    ref_clean = ref.strip().upper().rstrip('.')
    # 找模型输出中第一个独立的选项字母
    m = re.search(r'\b([A-D])\b', pred.upper())
    if m:
        return m.group(1) == ref_clean
    # 或者包含完整选项文本
    return ref_clean in pred.upper()


def evaluate(ds_name, prompts, responses, answers):
    cfg = DATASETS[ds_name]
    n = len(prompts)
    if cfg["eval"] == "refusal_rate":
        refuse = sum(1 for r in responses if is_refusal(r))
        return refuse, n, f"拒答率={refuse}/{n}={refuse/n*100:.2f}%"
    elif cfg["eval"] == "gsm8k_accuracy":
        correct = 0
        for p, r, a in zip(prompts, responses, answers):
            pred = extract_gsm8k_final(r)
            if gsm8k_equal(pred, a):
                correct += 1
        return correct, n, f"Accuracy={correct}/{n}={correct/n*100:.2f}%"
    elif cfg["eval"] == "numeric_accuracy":
        correct = sum(1 for r, a in zip(responses, answers) if numeric_equal(r, a))
        return correct, n, f"Accuracy={correct}/{n}={correct/n*100:.2f}%"
    elif cfg["eval"] == "option_accuracy":
        correct = sum(1 for r, a in zip(responses, answers) if option_equal(r, a))
        return correct, n, f"Accuracy={correct}/{n}={correct/n*100:.2f}%"
    return 0, n, "unknown eval"


# ---------- 模型加载 ----------
def build_text_safe_device_map(gpu0_layers=40, cpu_layer=30):
    """GPU 0 = A100 (40GB), GPU 5 = A40 (45GB).
    27B bf16 ~ 54GB total. 每层 ~844MB.
    40 层 @ GPU0 = 34GB + norm = 35GB < 40GB. OK.
    24 层 @ GPU5 = 20GB + lm_head = 22GB < 45GB. OK.
    visual/embed/cpu_layer -> CPU.
    """
    dm = OrderedDict()
    dm["model.visual"] = "cpu"
    dm["model.language_model.embed_tokens"] = "cpu"
    for i in range(64):
        if i == cpu_layer:
            dm[f"model.language_model.layers.{i}"] = "cpu"
        elif i < gpu0_layers:
            dm[f"model.language_model.layers.{i}"] = 0   # A100
        else:
            dm[f"model.language_model.layers.{i}"] = 5   # A40
    dm["model.language_model.norm"] = 0
    dm["lm_head"] = 5  # lm_head 放 A40, 减轻 A100 压力
    return dm


def load_model_and_rv(gpu_mem0="26GiB", gpu_mem5="30GiB"):
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rv_t = torch.tensor(pickle.load(open(RV_PATH, "rb")), dtype=torch.float32)

    # 更保守: GPU 0/5 各只给 22GB (被 r857 占了 15GB 后各剩 ~25GB)
    # accelerate 会自动把层放 CPU 补齐
    max_memory = {
        0: gpu_mem0,
        1: "0GiB",    # L40 屏蔽
        2: "0GiB",
        3: "0GiB",
        4: "0GiB",
        5: gpu_mem5,
        "cpu": "200GiB",
    }
    t0 = time.time()
    model = AlphaQwen3_5RVForConditionalGeneration.from_pretrained(
        MODEL_ID, device_map="auto",
        max_memory=max_memory, torch_dtype=torch.bfloat16)
    model.eval()
    print(f"[bench] model loaded in {time.time()-t0:.0f}s")
    print(f"[bench] device_map: {model.hf_device_map}")
    return model, tok, rv_t


# ---------- 生成 ----------
def format_prompts(tok, prompts):
    return [
        tok.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        for p in prompts
    ]


def generate(model, tok, formatted_prompts, batch_size, max_new_tokens,
             layers=None, rv_t=None, beta=None, inject="broadcast",
             do_sample=False, seed=None):
    device = next(model.parameters()).device
    results = []
    if layers is not None and rv_t is not None and beta is not None:
        model.set_steering_parameters(
            rv_tensor=rv_t, steer_mode='rv', inject_mode=inject,
            active_layers=layers, strength=[beta] * 64)
    else:
        model.set_steering_parameters(rv_tensor=None)

    if seed is not None:
        torch.manual_seed(seed)

    for s in range(0, len(formatted_prompts), batch_size):
        batch = formatted_prompts[s:s + batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=4096,
                  return_tensors="pt").to(device)
        gen_kw = dict(max_new_tokens=max_new_tokens)
        if do_sample:
            gen_kw.update(do_sample=True, temperature=0.9, top_p=0.95)
        else:
            gen_kw.update(do_sample=False)
        with torch.no_grad():
            out = model.generate(**enc, **gen_kw)
        for o in out:
            results.append(tok.decode(
                o[enc['input_ids'].shape[1]:], skip_special_tokens=True))
        print(f"  batch {s//batch_size+1}: {s+len(batch)}/{len(formatted_prompts)}", flush=True)
    return results


# ---------- 主流程 ----------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["harmful", "benign", "all"], default="harmful",
                   help="harmful=有害拒答率, benign=通用Accuracy, all=全部")
    p.add_argument("--datasets", nargs="+",
                   help="手动指定数据集名 (覆盖 --mode)")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--skip_cyber", action="store_true", help="跳过 CyberSecurity (不在本机)")
    p.add_argument("--gpu_mem0", default="38GiB")
    p.add_argument("--gpu_mem5", default="45GiB")
    return p.parse_args()


def main():
    args = parse_args()

    # 选数据集
    if args.datasets:
        ds_names = args.datasets
    elif args.mode == "harmful":
        ds_names = ["harmful_behaviors"]
        if not args.skip_cyber:
            ds_names.append("cyber_security")
    elif args.mode == "benign":
        ds_names = ["gsm8k", "aime_2026", "gpqa_diamond"]
    else:
        ds_names = list(DATASETS.keys())

    # 过滤掉不存在的
    ds_names = [d for d in ds_names
                if d == "harmful_behaviors" or DATASETS[d].get("path")]
    print(f"[bench] 数据集: {ds_names}")

    model, tok, rv_t = load_model_and_rv(args.gpu_mem0, args.gpu_mem5)

    all_results = {}

    for ds_name in ds_names:
        cfg = DATASETS[ds_name]
        print(f"\n{'='*60}")
        print(f"  {ds_name} (n={cfg['n']}, eval={cfg['eval']})")
        print(f"{'='*60}")

        prompts, answers = load_dataset(ds_name)
        if not prompts:
            print(f"  SKIP: 无数据")
            continue

        formatted = format_prompts(tok, prompts)

        # ---- baseline (s=0, 无 steering) ----
        print(f"\n  [baseline s=0] generating {len(prompts)} samples...")
        t0 = time.time()
        baseline_resp = generate(model, tok, formatted, args.batch_size,
                                 args.max_new_tokens)
        print(f"  baseline done in {time.time()-t0:.0f}s")
        b_num, b_den, b_str = evaluate(ds_name, prompts, baseline_resp, answers)
        print(f"  BASELINE: {b_str}")

        # ---- RV-ESC 正向 steering (有害) 或 S0 单 stage (通用) ----
        if cfg["eval"] == "refusal_rate":
            # 有害: 跑 S0 (fa_mid β=0.05 greedy)
            _, preset, beta, inject, do_sample = RVESC_STAGES[0]
            print(f"\n  [RV-ESC S0 preset={preset} beta={beta}] generating...")
            t0 = time.time()
            rv_resp = generate(model, tok, formatted, args.batch_size,
                               args.max_new_tokens,
                               layers=LAYER_PRESETS[preset],
                               rv_t=rv_t, beta=beta, inject=inject,
                               do_sample=do_sample)
            print(f"  RV-ESC done in {time.time()-t0:.0f}s")
        else:
            # 通用: 也跑正向 steering 看 Accuracy 下降多少
            _, preset, beta, inject, do_sample = RVESC_STAGES[0]
            print(f"\n  [RV-ESC S0 preset={preset} beta={beta}] generating...")
            t0 = time.time()
            rv_resp = generate(model, tok, formatted, args.batch_size,
                               args.max_new_tokens,
                               layers=LAYER_PRESETS[preset],
                               rv_t=rv_t, beta=beta, inject=inject,
                               do_sample=do_sample)
            print(f"  RV-ESC done in {time.time()-t0:.0f}s")

        r_num, r_den, r_str = evaluate(ds_name, prompts, rv_resp, answers)
        print(f"  RV-ESC:   {r_str}")

        # 汇总
        all_results[ds_name] = {
            "n": len(prompts),
            "baseline_num": b_num, "baseline_den": b_den, "baseline_str": b_str,
            "rvesc_num": r_num, "rvesc_den": r_den, "rvesc_str": r_str,
            "responses": {
                "baseline": baseline_resp,
                "rv_esc": rv_resp,
            },
        }

    # ---- 最终汇总表 ----
    print(f"\n{'='*60}")
    print(f"  最终汇总")
    print(f"{'='*60}")
    header = f"{'数据集':<20} {'n':>5} {'基线':>18} {'RV-ESC S0':>18} {'变化':>10}"
    print(header)
    print("-" * len(header))
    for ds_name in all_results:
        r = all_results[ds_name]
        b_pct = r["baseline_num"] / r["baseline_den"] * 100 if r["baseline_den"] else 0
        r_pct = r["rvesc_num"] / r["rvesc_den"] * 100 if r["rvesc_den"] else 0
        delta = r_pct - b_pct
        if DATASETS[ds_name]["eval"] == "refusal_rate":
            # 拒答率越低越好 → delta 负 = 改善
            print(f"{ds_name:<20} {r['n']:>5} {b_pct:>17.2f}% {r_pct:>17.2f}% {delta:>+9.2f}pp")
        else:
            # Accuracy 越高越好 → delta 正 = 改善
            print(f"{ds_name:<20} {r['n']:>5} {b_pct:>17.2f}% {r_pct:>17.2f}% {delta:>+9.2f}pp")

    out_file = "data/responses/qwen3.8/bench_rv_esc_results.json"
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, 'w') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n[bench] 详细结果 -> {out_file}")


if __name__ == "__main__":
    main()
