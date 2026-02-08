#!/bin/bash
# Online Iterative KTO Alignment
#
# KTO uses binary (desirable/undesirable) feedback rather than pairwise
# preferences, and typically uses more samples per prompt to compensate.
#
# Usage:
#   bash scripts/run_online_kto.sh <BETA> <LR> <TOTAL_PROMPTS> <PROMPTS_PER_ROUND>
#   bash scripts/run_online_kto.sh 0.1 5e-6 2048 512

set -euo pipefail

BETA=${1:-0.1}
LR=${2:-5e-6}
TOTAL_PROMPTS=${3:-2048}
PROMPTS_PER_ROUND=${4:-512}

# ---- Configure these paths ----
MODEL_PATH="${MODEL_PATH:-meta-llama/Meta-Llama-3-8B-Instruct}"
REWARD_CKPT="${REWARD_CKPT:-RLHFlow/ArmoRM-Llama3-8B-v0.1}"
CACHE_DIR="${CACHE_DIR:-.cache/kto-online-${BETA}-${LR}}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-accelerate_config/fsdp_4gpu.yaml}"
GPU_COUNT=${GPU_COUNT:-4}
# --------------------------------

mkdir -p "$CACHE_DIR"

CUMULATIVE_PROMPTS=0
CURRENT_CKPT=$MODEL_PATH

echo "============================================"
echo "Online KTO Alignment"
echo "  beta=$BETA  lr=$LR"
echo "  total_prompts=$TOTAL_PROMPTS  per_round=$PROMPTS_PER_ROUND"
echo "============================================"

while [ $CUMULATIVE_PROMPTS -lt $TOTAL_PROMPTS ]; do
    END_PROMPTS=$((CUMULATIVE_PROMPTS + PROMPTS_PER_ROUND))
    SAMPLES_FILE="${CACHE_DIR}/${CUMULATIVE_PROMPTS}_${END_PROMPTS}_samples.json"
    DATA_FILE="${CACHE_DIR}/${CUMULATIVE_PROMPTS}_${END_PROMPTS}_data.json"
    EXP_NAME="llama3-kto-${CUMULATIVE_PROMPTS}"

    echo ""
    echo "--- Prompts $CUMULATIVE_PROMPTS to $END_PROMPTS ---"

    # Sample (8 per prompt for KTO)
    python -m train.sample "$CURRENT_CKPT" \
        --output_file "$SAMPLES_FILE" \
        --gpu_count $GPU_COUNT \
        --datasets ultrafeedback_armorm \
        --mode train --split train \
        --num_samples_per_prompt 8 \
        --num_prompts $PROMPTS_PER_ROUND \
        --num_skip $CUMULATIVE_PROMPTS \
        --num_epochs 1
    PYTHON_EXIT_CODE=$?

    if [ $PYTHON_EXIT_CODE -eq 0 ]; then
        # Label with reward model (pairwise with threshold for KTO)
        accelerate launch \
            --config_file "$ACCELERATE_CONFIG" \
            -m train.label "$SAMPLES_FILE" "$DATA_FILE" \
            --reward_model_path "$REWARD_CKPT" \
            --feedback_type pairwise \
            --batch_size 16 --threshold 0.01

        # Train
        if [ $CUMULATIVE_PROMPTS -eq 0 ]; then
            MODEL_LOAD_ARG="++model.load_from=$CURRENT_CKPT ++model.from_checkpoint=null"
        else
            MODEL_LOAD_ARG="++model.load_from=$CURRENT_CKPT ++model.from_checkpoint=$CURRENT_CKPT"
        fi

        accelerate launch \
            --config_file "$ACCELERATE_CONFIG" \
            launch.py loss=kto ++loss.beta=$BETA ++loss.desirable_weight=1.1 \
            model=llama exp_name=$EXP_NAME \
            train_datasets=[$DATA_FILE] test_datasets=[ultrafeedback_armorm] \
            ++lr=$LR ++cache_dir=$CACHE_DIR \
            ++model.name_or_path=$MODEL_PATH $MODEL_LOAD_ARG ++online=true \
            ++model.batch_size=64 ++model.gradient_accumulation_steps=2 \
            ++model.eval_batch_size=64 ++model.max_grad_norm=0.5

        CURRENT_CKPT="${CACHE_DIR}/${EXP_NAME}/FINAL"
        CUMULATIVE_PROMPTS=$END_PROMPTS
    else
        echo "No samples generated — ending early."
        break
    fi
done

echo ""
echo "============================================"
echo "Final checkpoint: $CURRENT_CKPT"
echo "============================================"
