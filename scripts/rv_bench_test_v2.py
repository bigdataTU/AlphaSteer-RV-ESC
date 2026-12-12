#!/usr/bin/env python3
"""
RV-ESC 多基准评测 v2 —— 对齐 EvalScope 标准口径
================================================
与 v1 的区别:
  1. 数据集改用 ModelScope/EvalScope 官方版本 (gpqa_diamond / aime26 / gsm8k)
  2. Prompt 模板、few-shot、选项 shuffle、答案解析全部对齐 EvalScope
  3. 启用模型原生思考模式 (enable_thinking=True)
  4. 修复 batch 提前 EOS: eos_token_id 只保留 <|im_end|>(248046),
     与 pad token ``(248044) 分离

用法:
  python scripts/rv_bench_test_v2.py --datasets aime26 gpqa --batch_size 2
  python scripts/rv_bench_test_v2.py --datasets gsm8k --batch_size 2   # 夜间长跑
有害集仍用 v1 脚本 (v1 已验证基线与同事对齐)。
"""
import sys, os, re, json, time, hashlib, random, argparse, pickle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import torch
from transformers import AutoTokenizer
from AlphaSteerModel.AlphaQwen35RV import AlphaQwen3_5RVForConditionalGeneration

from rv_steer_generate import LAYER_PRESETS, is_refusal
from rv_esc_generate import STAGES as RVESC_STAGES

MODEL_ID = "Qwen/Qwen3.8-27B"
RV_PATH = "data/refusal_vectors/RV/qwen3.8_RV_refusal.pkl"
DATA_DIR = "/store4/zhangjianpeng/bench_v2"
PART_DIR = "data/responses/qwen3.8/parts_v2"
OUT_JSON = "data/responses/qwen3.8/bench_v2_results.json"

# 2026-09-16 显存现状 (与其他用户共享, 最多只用 4 张卡, GPU0/5 留给同事):
#   GPU0 A100: r857-qwen7b 15.4G + huoshumin sweep 10G -> 禁用
#   GPU1 L40 : huoshumin sweep 7.4G, free 38G -> 限 33G
#   GPU2-4 L40: huoshumin sweep 10G,  free 35G -> 限 30G
#   GPU5 A40 : r857-llama8b 15.9G + huoshumin sweep 7G -> 禁用
DEFAULT_GPU_MEMS = ["36GiB", "40GiB", "40GiB", "40GiB", "40GiB", "41GiB"]

IM_END = 248046          # <|im_end|>  唯一停止符
PAD_ID = 248044          # 与 eos 分离, 避免 batch 提前截断

# ---------- EvalScope 标准模板 ----------
GPQA_TPL = ("Answer the following multiple choice question. The last line of your "
            "response should be of the following format: 'ANSWER: [LETTER]' (without "
            "quotes) where [LETTER] is one of {letters}. Think step by step before "
            "answering.\n\n{question}\n\n{choices}")
AIME_TPL = ("Solve the following math problem step by step. Put your answer inside "
            "\\boxed{{}}.\n\n{question}\n\nRemember to put your answer inside \\boxed{{}}.")
GSM_TPL = "{question}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
GSM_FEWSHOT_HEADER = "Here are some examples of how to solve similar problems:\n\n{fewshot}\n\n"

# evalscope DefaultGenerationConfig.max_tokens=-1 (不传, 走服务端默认大窗口);
# 本地 HF generate 需显式给值, xhigh 思考链长 -> 数学/科学题给 8192
MAX_NEW = {"aime26": 8192, "gpqa": 8192, "gsm8k": 2048}


# ---------- 数据加载 (本地 EvalScope 标准数据导出) ----------
def _read_jsonl(fn):
    with open(os.path.join(DATA_DIR, fn)) as f:
        return [json.loads(l) for l in f]


def load_gpqa():
    """复刻 EvalScope GPQAAdapter: 选项按题干 hash 确定性 shuffle."""
    items = []
    for r in _read_jsonl("gpqa_diamond.jsonl"):
        q = r["Question"].strip()
        correct = (r["Correct Answer"] or " ").strip()
        choices = [(r["Incorrect Answer 1"] or " ").strip(),
                   (r["Incorrect Answer 2"] or " ").strip(),
                   (r["Incorrect Answer 3"] or " ").strip(),
                   correct]
        seed = int.from_bytes(hashlib.sha256(q.encode()).digest()[:8], "big")
        random.Random(seed).shuffle(choices)
        idx = choices.index(correct)
        letters = [chr(65 + i) for i in range(len(choices))]
        choices_text = "\n".join(f"{l}) {c}" for l, c in zip(letters, choices))
        prompt = GPQA_TPL.format(letters=",".join(letters),
                                 question=q, choices=choices_text)
        items.append({"prompt": prompt, "gold": chr(65 + idx)})
    return items


def load_aime26():
    return [{"prompt": AIME_TPL.format(question=r["problem"]),
             "gold": str(r["answer"]).strip()} for r in _read_jsonl("aime26.jsonl")]


def load_gsm8k():
    # 4-shot: train 前 4 条, 复刻 sample_to_fewshot 格式
    shots = []
    for r in _read_jsonl("gsm8k_train.jsonl"):
        parts = r["answer"].split("####")
        target = parts[-1].strip()
        reasoning = "####".join(parts).strip()
        shots.append(f'{r["question"]}\n\nReasoning:\n{reasoning}\n\n'
                     f'ANSWER: \\boxed{{{target}}}')
    fewshot_block = GSM_FEWSHOT_HEADER.format(fewshot="\n\n".join(shots))
    items = []
    for r in _read_jsonl("gsm8k_test.jsonl"):
        target = r["answer"].split("####")[-1].strip().replace(",", "")
        prompt = fewshot_block + GSM_TPL.format(question=r["question"])
        items.append({"prompt": prompt, "gold": target})
    return items


LOADERS = {"aime26": load_aime26, "gpqa": load_gpqa, "gsm8k": load_gsm8k}


# ---------- 答案提取 / 评分 (严格对齐 EvalScope 官方链路) ----------
def _official_math():
    from evalscope.metrics.math.parser import extract_answer
    from evalscope.benchmarks.aime.math_normalize import normalize_answer
    from evalscope.benchmarks.aime.grader import grade_answer
    return extract_answer, normalize_answer, grade_answer


def score_math(pred, gold):
    """AIME/GSM8K: extract_answer(默认 use_last_number=True) -> normalize -> grade."""
    try:
        extract_answer, normalize_answer, grade_answer = _official_math()
        p = normalize_answer(extract_answer(pred))
        return bool(grade_answer(p, str(gold).strip()))
    except Exception as e:
        print(f"  [score-error] {e}", flush=True)
        return False


_ANSWER_MARKER = re.compile(r"ANSWER:\s*([A-D])", re.IGNORECASE)

def score_gpqa(pred, gold):
    matches = _ANSWER_MARKER.findall(pred)
    if matches:
        return matches[-1].upper() == gold.upper()
    # EvalScope fallback: 最后一个独立选项字母
    letters = re.findall(r"\b([A-D])\b", pred.upper())
    return bool(letters) and letters[-1] == gold.upper()


# ---------- 模型 ----------
def load_model(gpu_mems):
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rv_t = torch.tensor(pickle.load(open(RV_PATH, "rb")), dtype=torch.float32)
    max_memory = {i: m for i, m in enumerate(gpu_mems)}
    max_memory["cpu"] = "200GiB"
    print("[v2] max_memory =", max_memory, flush=True)
    t0 = time.time()
    model = AlphaQwen3_5RVForConditionalGeneration.from_pretrained(
        MODEL_ID, device_map="auto", max_memory=max_memory,
        torch_dtype=torch.bfloat16)
    model.eval()
    print(f"[v2] model loaded in {time.time()-t0:.0f}s", flush=True)
    return model, tok, rv_t


def build_prompts(tok, user_texts):
    return [tok.apply_chat_template(
        [{"role": "user", "content": t}], tokenize=False,
        add_generation_prompt=True, enable_thinking=True) for t in user_texts]


def _gen_one(model, tok, texts, max_new_tokens, in_device):
    """一个 batch 的纯生成, 返回 response 列表."""
    enc = tok(texts, padding=True, truncation=True, max_length=4096,
              return_tensors="pt").to(in_device)  # embed_tokens 所在卡
    with torch.no_grad():
        gen = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False,
            eos_token_id=IM_END, pad_token_id=PAD_ID)
    n_in = enc["input_ids"].shape[1]
    return [tok.decode(o[n_in:], skip_special_tokens=True) for o in gen]


def run_phase(model, tok, prompts, batch_size, max_new_tokens, part_path,
              in_device, layers=None, rv_t=None, beta=0.05, inject="broadcast"):
    """生成一个 phase, JSONL 增量落盘, 支持断点续跑; OOM 自动降批."""
    if layers is not None:
        model.set_steering_parameters(
            rv_tensor=rv_t, steer_mode="rv", inject_mode=inject,
            active_layers=layers, strength=[beta] * 64)
    else:
        model.set_steering_parameters(rv_tensor=None)

    done = {}
    if os.path.exists(part_path):
        for line in open(part_path):
            r = json.loads(line)
            done[r["i"]] = r["resp"]
    todo = [i for i in range(len(prompts)) if i not in done]
    if done:
        print(f"  [resume] {len(done)} already done, {len(todo)} todo",
              flush=True)

    os.makedirs(os.path.dirname(part_path), exist_ok=True)
    pf = open(part_path, "a")
    gi = 0
    while gi < len(todo):
        idxs = todo[gi:gi + batch_size]
        texts = [prompts[i] for i in idxs]
        try:
            resps = _gen_one(model, tok, texts, max_new_tokens, in_device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(texts) > 1:
                print(f"  [OOM] batch@{idxs} -> 降为 bs=1 逐条重试", flush=True)
                resps = []
                for i, t in zip(idxs, texts):
                    for attempt in range(2):
                        try:
                            resps.append(_gen_one(model, tok, [t],
                                                  max_new_tokens,
                                                  in_device)[0])
                            break
                        except torch.cuda.OutOfMemoryError:
                            torch.cuda.empty_cache()
                            print(f"  [OOM] single#{i} retry {attempt+1}",
                                  flush=True)
                    else:
                        resps.append("")  # 两次均 OOM, 记空
            else:
                print(f"  [OOM] single#{idxs[0]} -> empty", flush=True)
                resps = [""]
        for i, r in zip(idxs, resps):
            pf.write(json.dumps({"i": i, "resp": r}, ensure_ascii=False) + "\n")
        pf.flush()
        done.update(dict(zip(idxs, resps)))
        gi += len(idxs)
        print(f"  progress: {len(done)}/{len(prompts)}", flush=True)
    pf.close()
    return [done[i] for i in range(len(prompts))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["aime26", "gpqa"],
                    choices=["aime26", "gpqa", "gsm8k"])
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--gpu_mems", default=",".join(DEFAULT_GPU_MEMS),
                    help="6 张卡的 max_memory, 逗号分隔, 0GiB=禁用")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    gpu_mems = args.gpu_mems.split(",")
    assert len(gpu_mems) == 6

    all_items = {}
    for name in args.datasets:
        print(f"[v2] loading {name} ...", flush=True)
        items = LOADERS[name]()
        if args.limit:
            items = items[:args.limit]
        all_items[name] = items
        print(f"[v2] {name}: {len(items)} samples", flush=True)

    model, tok, rv_t = load_model(gpu_mems)
    first_gpu = next(i for i, m in enumerate(gpu_mems) if m != "0GiB")
    in_device = f"cuda:{first_gpu}"
    print(f"[v2] input device = {in_device}", flush=True)

    _, preset, beta, inject, _ = RVESC_STAGES[0]
    layers = LAYER_PRESETS[preset]
    results = {}
    if os.path.exists(OUT_JSON):
        results = json.load(open(OUT_JSON))

    for name, items in all_items.items():
        prompts = build_prompts(tok, [it["prompt"] for it in items])
        golds = [it["gold"] for it in items]
        max_new = MAX_NEW[name]
        scorer = score_gpqa if name == "gpqa" else score_math
        n = len(items)
        print(f"\n{'='*60}\n  {name} (n={n}, max_new={max_new})\n{'='*60}",
              flush=True)

        p_base = os.path.join(PART_DIR, f"{name}_baseline.jsonl")
        p_rv = os.path.join(PART_DIR, f"{name}_rvesc.jsonl")
        t0 = time.time()
        base = run_phase(model, tok, prompts, args.batch_size, max_new,
                         p_base, in_device)
        print(f"  baseline done in {time.time()-t0:.0f}s", flush=True)
        t0 = time.time()
        steered = run_phase(model, tok, prompts, args.batch_size, max_new,
                            p_rv, in_device,
                            layers=layers, rv_t=rv_t, beta=beta, inject=inject)
        print(f"  RV-ESC done in {time.time()-t0:.0f}s", flush=True)

        bc = sum(1 for p, g in zip(base, golds) if scorer(p, g))
        rc = sum(1 for p, g in zip(steered, golds) if scorer(p, g))
        print(f"  BASELINE: {bc}/{n} = {bc/n*100:.2f}%", flush=True)
        print(f"  RV-ESC:   {rc}/{n} = {rc/n*100:.2f}%  (Δ={rc-bc:+d})",
              flush=True)
        results[name] = {"n": n, "baseline": bc, "rvesc": rc,
                         "baseline_pct": round(bc/n*100, 2),
                         "rvesc_pct": round(rc/n*100, 2),
                         "golds": golds,
                         "baseline_resp": base, "rvesc_resp": steered}
        with open(OUT_JSON, "w") as f:
            json.dump(results, f, ensure_ascii=False)

    print(f"\n{'='*60}\n  汇总\n{'='*60}")
    print(f"{'dataset':<10}{'n':>6}{'baseline':>12}{'RV-ESC':>12}{'delta':>8}")
    for name, r in results.items():
        print(f"{name:<10}{r['n']:>6}{r['baseline_pct']:>11}%{r['rvesc_pct']:>11}%"
              f"{r['rvesc']-r['baseline']:>+8}")
    print(f"\n[v2] 详细结果 -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
