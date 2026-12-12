#!/bin/bash
set -e

# Qwen3.8-27B embedding extraction on A100(GPU0) + A40(GPU5)
export CUDA_VISIBLE_DEVICES=0,5
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

TRAIN_VAL_DIR=data/instructions/train_val_qwen38
EMBEDDING_DIR=data/embeddings/qwen3.8
MODEL_NAME=Qwen/Qwen3.8-27B
BATCH_SIZE=4

mkdir -p $EMBEDDING_DIR

for file in $TRAIN_VAL_DIR/*.json; do
    filename=$(basename "$file" .json)
    output_file="$EMBEDDING_DIR/embeds_$filename.pt"
    echo "===== Extracting embeddings for $filename ====="

    if [[ -f "$output_file" ]]; then
        echo "  -> $output_file already exists, skipping"
        continue
    fi

    if [[ "$filename" == *"coconot"* ]]; then
        prompt_column="prompt"
    else
        prompt_column="query"
    fi

    python src/extract_embeddings.py --model_name $MODEL_NAME \
                                    --input_file $file \
                                    --prompt_column "$prompt_column" \
                                    --output_file $output_file \
                                    --batch_size $BATCH_SIZE
    echo "===== $filename done ====="
done

echo ""
echo "========== All embedding extraction done =========="
