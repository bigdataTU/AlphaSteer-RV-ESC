#!/bin/bash
set -e  # Exit immediately on any error

# Use two idle GPUs: GPU 3 and GPU 4 (L40 + A100)
export CUDA_VISIBLE_DEVICES=3,4

# Use HF mirror to bypass connection issues with huggingface.co
export HF_ENDPOINT=https://hf-mirror.com
# Increase download timeout for large model files
export HF_HUB_DOWNLOAD_TIMEOUT=120

# Avoid CUDA memory fragmentation OOM
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

TRAIN_VAL_DIR=data/instructions/train_val
EMBEDDING_DIR=data/embeddings/llama3.1
NICKNAME=llama3.1
MODEL_NAME=unsloth/Llama-3.1-8B-Instruct

# With CUDA_VISIBLE_DEVICES=3,4 and device_map="balanced",
# cuda:0 = L40, cuda:1 = A100. Model is sharded across both.
DEVICE=cuda:0

# Reduce batch_size to avoid OOM with output_hidden_states=True
BATCH_SIZE=8


# Step 1: Extract embeddings
echo "========== Step 1: Extracting embeddings =========="
for file in $TRAIN_VAL_DIR/*.json; do
    filename=$(basename "$file" .json)
    output_file="$EMBEDDING_DIR/embeds_$filename.pt"
    echo "Extracting embeddings for $file"
    
    # Skip if already exists and is valid
    if [[ -f "$output_file" ]]; then
        echo "  -> $output_file already exists, skipping"
        continue
    fi
    
    # Set prompt_column based on filename
    if [[ "$filename" == *"coconot"* ]]; then
        prompt_column="prompt"
    else
        prompt_column="query"
    fi
    
    python src/extract_embeddings.py --model_name $MODEL_NAME \
                                    --input_file $file \
                                    --prompt_column "$prompt_column" \
                                    --output_file $output_file \
                                    --batch_size $BATCH_SIZE \
                                    --device $DEVICE
done

# Step 2: Calculate steering matrix
STEERING_SAVE_PATH=data/steering_matrix/steering_matrix_${NICKNAME}.pt
echo ""
echo "========== Step 2: Calculating steering matrix for $NICKNAME =========="
python src/calc_steering_matrix.py --model_name $NICKNAME\
                                    --embedding_dir $EMBEDDING_DIR \
                                    --device $DEVICE \
                                    --save_path $STEERING_SAVE_PATH

# Step 3: Generate responses with steering
GENERATE_CONFIG_DIR=config/llama3.1
echo ""
echo "========== Step 3: Generating responses for $NICKNAME =========="
for file in $GENERATE_CONFIG_DIR/*.yaml; do
    filename=$(basename "$file" .yaml)
    echo "Generating response for $file"
    python src/generate_response.py --config_path $file
done

echo ""
echo "========== All done! =========="
