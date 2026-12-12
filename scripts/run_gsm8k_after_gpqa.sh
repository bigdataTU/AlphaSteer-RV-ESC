#!/bin/bash
# 夜间链式任务: 等 GPQA 评测进程结束且 GPU1-4 释放后, 自动启动 GSM8K 评测
# 用法: setsid nohup bash scripts/run_gsm8k_after_gpqa.sh &
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate alphasteer-qwen38
cd /home/zhangjianpeng/AlphaSteer-main || exit 1

LOG=data/responses/qwen3.8/chain_gsm8k_guard.log
echo "[guard] $(date) 等待 GPQA 进程结束..." | tee -a "$LOG"

# 1) 等当前 GPQA python 进程退出 (最多等 30 小时)
for _ in $(seq 1 360); do
    pgrep -f "rv_bench_test_v2.py --datasets gpqa" >/dev/null || break
    sleep 300
done
echo "[guard] $(date) GPQA 进程已退出" | tee -a "$LOG"

# 2) 等 GPU1-4 全部释放 (取四张里 free 最小的, 要求 >40000MiB; 最多等 2 小时)
for _ in $(seq 1 120); do
    MINFREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits \
              | sed -n '2,5p' | sort -n | head -1)
    echo "[guard] $(date) GPU1-4 min free=${MINFREE}MiB" | tee -a "$LOG"
    [ "${MINFREE:-0}" -gt 40000 ] && break
    sleep 60
done

echo "[guard] $(date) 启动 GSM8K bs=16" | tee -a "$LOG"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
python scripts/rv_bench_test_v2.py --datasets gsm8k --batch_size 16 \
    > data/responses/qwen3.8/bench_v2_gsm8k.log 2>&1
echo "[guard] $(date) GSM8K 进程退出 code=$?" | tee -a "$LOG"
