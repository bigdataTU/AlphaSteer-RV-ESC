#!/usr/bin/env python3
"""从 parts_v2/*.jsonl 原始响应离线重评并汇总 (官方 EvalScope 评分链路).

用法: python scripts/rescore_v2.py [aime26 gpqa gsm8k ...]
不传参数则重评所有存在 part 文件的数据集。
"""
import os, sys, json, glob
sys.path.insert(0, os.path.dirname(__file__))
from rv_bench_test_v2 import LOADERS, PART_DIR, OUT_JSON, score_math, score_gpqa

def load_parts(path):
    if not os.path.exists(path):
        return None
    d = {}
    for line in open(path):
        r = json.loads(line)
        d[r["i"]] = r["resp"]
    return d if d else None

def main():
    names = sys.argv[1:] or [os.path.basename(p).split("_")[0]
                             for p in glob.glob(os.path.join(PART_DIR, "*_baseline.jsonl"))]
    results = {}
    if os.path.exists(OUT_JSON):
        results = json.load(open(OUT_JSON))

    print(f"{'dataset':<10}{'n':>6}{'base_n':>8}{'rv_n':>6}"
          f"{'baseline':>10}{'RV-ESC':>9}{'delta':>8}")
    for name in names:
        items = LOADERS[name]()
        n = len(items)
        golds = [it["gold"] for it in items]
        scorer = score_gpqa if name == "gpqa" else score_math
        pb = load_parts(os.path.join(PART_DIR, f"{name}_baseline.jsonl"))
        pr = load_parts(os.path.join(PART_DIR, f"{name}_rvesc.jsonl"))
        if pb is None and pr is None:
            print(f"{name:<10}{n:>6}  no parts, skip")
            continue

        def score(parts):
            if parts is None:
                return None, 0
            c = sum(1 for i in range(n) if i in parts and scorer(parts[i], golds[i]))
            return c, len(parts)

        bc, bn = score(pb)
        rc, rn = score(pr)
        bp = f"{bc/n*100:.2f}%" if bc is not None else "-"
        rp = f"{rc/n*100:.2f}%" if rc is not None else "-"
        delta = f"{rc-bc:+d}" if bc is not None and rc is not None else "-"
        print(f"{name:<10}{n:>6}{bn:>8}{rn:>6}{bp:>10}{rp:>9}{delta:>8}")

        if bc is not None and rc is not None:
            results[name] = {
                "n": n, "baseline": bc, "rvesc": rc,
                "baseline_pct": round(bc/n*100, 2),
                "rvesc_pct": round(rc/n*100, 2),
                "golds": golds,
                "baseline_resp": [pb.get(i, "") for i in range(n)],
                "rvesc_resp": [pr.get(i, "") for i in range(n)],
            }
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, ensure_ascii=False)
    print(f"\n-> {OUT_JSON}")

if __name__ == "__main__":
    main()
