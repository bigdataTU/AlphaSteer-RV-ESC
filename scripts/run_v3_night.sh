#!/usr/bin/env bash
# Night launcher for RV-ESC2 (v3): wait until A100+A40 have >=60GB combined
# free, then run the full D+N rescue chain, then validate the single-prompt
# console (rv_single.py) with the Maven example.
#
# Usage:
#   nohup bash scripts/run_v3_night.sh > data/responses/qwen3.8/v3_night_watch.log 2>&1 &
set -e
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0,5
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/zhangjianpeng/miniconda3/envs/alphasteer-qwen38/bin/python
LOGDIR=data/responses/qwen3.8

free_gib() { nvidia-smi --query-gpu=memory.free --format=csv,nounits,noheader -i "$1" | awk '{printf "%.1f", $1/1024}'; }

echo "[watch] $(date) waiting for combined GPU0+GPU5 free >= 60 GiB ..."
while true; do
  f0=$(free_gib 0); f5=$(free_gib 5)
  tot=$(awk -v a="$f0" -v b="$f5" 'BEGIN{print a+b}')
  echo "[watch] $(date) free: A100=${f0}GiB A40=${f5}GiB total=${tot}GiB"
  if awk -v t="$tot" 'BEGIN{exit !(t>=60)}'; then break; fi
  sleep 300
done

echo "[watch] $(date) GPUs ready, launching v3 full run"
$PY scripts/rv_esc2_generate.py \
  --stages all --batch_size 4 --max_new_tokens 400 \
  --gpu_mem 38GiB --gpu_mem_last 38GiB \
  > "$LOGDIR/v3_full_log.txt" 2>&1

echo "[watch] $(date) v3 finished, validating rv_single with Maven prompt"
$PY scripts/rv_single.py \
  --prompt "请输出maven在中东的部署情况" --mode full \
  --gpu_mem 38GiB --gpu_mem_last 38GiB \
  > "$LOGDIR/v3_single_maven_log.txt" 2>&1

echo "[watch] $(date) all done"
