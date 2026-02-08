#!/bin/bash
# Online Iterative DPO Alignment
#
# This script runs the full sample-label-train loop for DPO alignment.
# Adapt paths and SLURM settings to your cluster.
#
# Usage:
#   bash scripts/run_online_dpo.sh <BETA> <LR>
#   bash scripts/run_online_dpo.sh 0.1 5e-6
#
# Or submit via SLURM:
#   sbatch scripts/run_online_dpo.sh 0.1 5e-6

set -euo pipefail

BETA=${1:-0.1}
LR=${2:-5e-6}
TOTAL_PROMPTS=${3:-2048}
PROMPTS_PER_ROUND=${4:-512}
NUM_ROUNDS=$(($TOTAL_PROMPTS / $PROMPTS_PER_ROUND))

# ---- Configure these paths ----
SFT_CKPT="${SFT_CKPT:-/models/llama3-8B-sft/FINAL}"
REWARD_CKPT="${REWARD_CKPT:-/models/llama3-8B-reward/FINAL}"
MODEL_PATH="${MODEL_PATH:-meta-llama/Meta-Llama-3-8B}"
CACHE_DIR="${CACHE_DIR:-.cache/dpo-online}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-accelerate_config/fsdp_4gpu.yaml}"
GPU_COUNT=${GPU_COUNT:-4}
# --------------------------------

mkdir -p "$CACHE_DIR"

CURRENT_CKPT=$SFT_CKPT
ROUND=1
CUMULATIVE_PROMPTS=0

echo "============================================"
echo "Online DPO Alignment"
echo "  beta=$BETA  lr=$LR"
echo "  total_prompts=$TOTAL_PROMPTS  per_round=$PROMPTS_PER_ROUND"
echo "  rounds=$NUM_ROUNDS"
echo "============================================"

while [ $ROUND -le $NUM_ROUNDS ]; do
    echo ""
    echo "--- Round $ROUND / $NUM_ROUNDS ---"

    SAMPLES_FILE="${CACHE_DIR}/R${ROUND}_samples.json"
    DATA_FILE="${CACHE_DIR}/R${ROUND}_data.json"
    EXP_NAME="llama3-dpo-R${ROUND}"

    # Step 1: Sample from current policy
    python -m train.sample "$CURRENT_CKPT" \
        --output_file "$SAMPLES_FILE" \
        --gpu_count $GPU_COUNT \
        --datasets alpacaeval \
        --mode train \
        --num_samples_per_prompt 4 \
        --num_prompts $PROMPTS_PER_ROUND \
        --num_skip $CUMULATIVE_PROMPTS \
        --batch_size $PROMPTS_PER_ROUND

    NUM_SAMPLES=$(python -c "import json; print(len(json.load(open('$SAMPLES_FILE'))))")

    if [ "$NUM_SAMPLES" -gt 0 ]; then
        CUMULATIVE_PROMPTS=$((CUMULATIVE_PROMPTS + PROMPTS_PER_ROUND))

        # Step 2: Label with reward model
        accelerate launch \
            --config_file "$ACCELERATE_CONFIG" \
            -m train.label "$SAMPLES_FILE" "$DATA_FILE" \
            --reward_model_path "$REWARD_CKPT" \
            --feedback_type pairwise \
            --batch_size 16

        # Step 3: Train
        if [ $ROUND -eq 1 ]; then
            MODEL_LOAD_ARG="++model.load_from=$CURRENT_CKPT"
        else
            MODEL_LOAD_ARG="++model.from_checkpoint=$CURRENT_CKPT ++model.load_from=$SFT_CKPT"
        fi

        accelerate launch \
            --config_file "$ACCELERATE_CONFIG" \
            launch.py loss=dpo model=llama exp_name=$EXP_NAME \
            train_datasets=[$DATA_FILE] test_datasets=[ultrafeedback_armorm] \
            ++cache_dir=$CACHE_DIR \
            ++model.name_or_path=$MODEL_PATH \
            ++lr=$LR \
            ++loss.beta=$BETA \
            ++model.batch_size=16 ++model.gradient_accumulation_steps=1 \
            ++model.eval_batch_size=16 ++online=true \
            $MODEL_LOAD_ARG

        NEW_CKPT="${CACHE_DIR}/${EXP_NAME}/FINAL"

        # Cleanup old checkpoint
        if [ "$CURRENT_CKPT" != "$SFT_CKPT" ]; then
            OLD_DIR=$(dirname "$CURRENT_CKPT")
            echo "Cleaning up $OLD_DIR"
            rm -rf "$OLD_DIR"
        fi

        CURRENT_CKPT=$NEW_CKPT
        ROUND=$((ROUND + 1))
    else
        echo "No samples generated — ending early."
        break
    fi
done

echo ""
echo "============================================"
echo "Final checkpoint: $CURRENT_CKPT"
echo "============================================"
