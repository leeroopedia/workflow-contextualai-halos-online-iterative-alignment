# Online Iterative Alignment

> Iteratively align language models by sampling from the current policy, scoring with a reward model, and retraining — producing progressively better models through on-policy self-play.

## Overview

### What is this?

Online iterative alignment is a technique for improving language models through multiple rounds of self-improvement. Instead of training once on a fixed dataset (offline alignment), the model generates its own responses, gets feedback on them from a reward model or LLM judge, and then learns from that feedback. This cycle repeats across several rounds, so the model continuously trains on data that reflects its current capabilities.

### Why use this?

Standard (offline) alignment trains a model on a static preference dataset collected from other models or humans. The problem is that the training data may not reflect what the model actually generates — the model learns from someone else's mistakes instead of its own. Online alignment fixes this distribution mismatch: each round produces fresh on-policy data, so the model learns to correct its actual failure modes. This typically yields stronger alignment with fewer total training examples.

### When to use this?

Use this workflow when:

- You have a supervised fine-tuned (SFT) model checkpoint and want to further align it
- You have access to a reward model or LLM-as-judge API for scoring outputs
- You have sufficient compute for multiple sampling and training rounds
- Offline alignment on a static dataset has plateaued or is underperforming

**Example use cases:**

- Aligning a Llama-3-8B model after SFT, using a Bradley-Terry reward model for scoring
- Iteratively improving instruction-following with KTO using binary feedback from an ArmoRM model
- Running GRPO online alignment with pairwise preference feedback

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA 12.1+ with 4+ GPUs (A100 or H100 recommended)
- An SFT model checkpoint (see the [HALOs](https://github.com/ContextualAI/HALOs) repo for SFT training)
- A reward model checkpoint (or an OpenAI API key for LLM-as-judge labeling)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-contextualai-halos-online-iterative-alignment.git
cd workflow-contextualai-halos-online-iterative-alignment
pip install -r requirements.txt
```

This workflow also requires the [HALOs](https://github.com/ContextualAI/HALOs) repository on your `PYTHONPATH` for the training step (`launch.py`, trainer classes, and dataloaders):

```bash
git clone https://github.com/ContextualAI/HALOs.git
export PYTHONPATH="${PYTHONPATH}:$(pwd)/HALOs"
```

### Basic Usage

**Option A: Shell script (recommended for cluster environments)**

```bash
# DPO alignment with 4 rounds of 512 prompts each
export SFT_CKPT=/path/to/sft/checkpoint/FINAL
export REWARD_CKPT=/path/to/reward/model/FINAL
export MODEL_PATH=meta-llama/Meta-Llama-3-8B

bash scripts/run_online_dpo.sh 0.1 5e-6
```

**Option B: Python orchestrator**

```bash
python scripts/run_online_alignment.py \
    --sft_checkpoint /path/to/sft/FINAL \
    --reward_model_path /path/to/reward/FINAL \
    --model_name meta-llama/Meta-Llama-3-8B \
    --method dpo \
    --total_prompts 2048 \
    --prompts_per_round 512 \
    --beta 0.1 --lr 5e-6
```

**Option C: Run each step individually**

```bash
# Step 1: Sample from the policy
python -m train.sample /path/to/checkpoint \
    --output_file samples.json --gpu_count 4 \
    --datasets alpacaeval --num_samples_per_prompt 4

# Step 2: Label with reward model
accelerate launch -m train.label samples.json feedback.json \
    --reward_model_path /path/to/reward --feedback_type pairwise

# Step 3: Train on feedback
accelerate launch launch.py loss=dpo model=llama \
    exp_name=my-dpo-round1 \
    train_datasets=[feedback.json] test_datasets=[ultrafeedback_armorm] \
    ++model.load_from=/path/to/sft/FINAL ++online=true
```

---

## Project Structure

```
workflow-contextualai-halos-online-iterative-alignment/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml              # Default hyperparameters for the full loop
│   ├── template.jinja            # Chat template for tokenization
│   ├── loss/
│   │   ├── dpo.yaml              # DPO loss config
│   │   ├── kto.yaml              # KTO loss config
│   │   └── grpo.yaml             # GRPO loss config
│   └── model/
│       └── llama.yaml            # Llama model architecture config
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py            # Example and Dataset data structures
│   │   └── loaders.py            # Load samples, feedback, and eval datasets
│   ├── sampling/
│   │   ├── __init__.py
│   │   └── sampler.py            # vLLM-based response generation
│   ├── labeling/
│   │   ├── __init__.py
│   │   ├── reward_model.py       # Score with a local reward model
│   │   ├── api_labeler.py        # Score with an LLM-as-judge API
│   │   └── feedback.py           # Convert scores to pairwise/binary feedback
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py            # Training round command builder
│   └── utils/
│       ├── __init__.py
│       └── io.py                 # Streaming JSON writer, API completion helper
└── scripts/
    ├── run_online_alignment.py   # Full loop orchestrator (Python)
    ├── run_online_dpo.sh         # DPO loop (shell script)
    ├── run_online_kto.sh         # KTO loop (shell script)
    ├── sample.py                 # Standalone sampling entry point
    └── label.py                  # Standalone labeling entry point
```

**Why this structure?** This is an ML training workflow with three distinct phases (sampling, labeling, training) that are repeated iteratively. The `src/` directory separates these concerns into modules (`sampling/`, `labeling/`, `training/`), while `scripts/` provides both fine-grained entry points (run one step) and full-loop orchestrators (run everything). Configuration is isolated in `config/` with loss-specific and model-specific YAML files matching the Hydra convention used by HALOs.

---

## Configuration

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--method` | Alignment loss: `dpo`, `kto`, or `grpo` | `dpo` |
| `--total_prompts` | Total prompts across all rounds | `2048` |
| `--prompts_per_round` | Prompts sampled per round | `512` |
| `--beta` | KL penalty weight (lower = less regularization) | `0.1` |
| `--lr` | Learning rate | `5e-6` |
| `--num_samples_per_prompt` | Responses generated per prompt | `4` (DPO), `8` (KTO) |
| `--feedback_type` | `pairwise` (DPO/GRPO) or `binary` (KTO) | `pairwise` |
| `--feedback_mode` | Pair selection: `max`, `min`, or `random` | `max` |
| `--threshold` | Minimum reward gap for pair inclusion | `0` |

### Method-Specific Defaults

**DPO** (Direct Preference Optimization): Uses pairwise feedback with 4 samples per prompt and `max` pairing mode (highest vs. lowest scored response).

**KTO** (Kahneman-Tversky Optimization): Can use either binary or pairwise feedback with 8 samples per prompt. Supports `desirable_weight` for imbalanced datasets.

**GRPO** (Group Relative Policy Optimization): Uses pairwise feedback with an additional `epsilon` clipping parameter and sequence-level rewards.

---

## Detailed Usage

### Step-by-Step Guide

The online iterative alignment loop consists of five steps:

#### 1. Prerequisite Setup

You need two pre-trained checkpoints:
- **SFT checkpoint**: A supervised fine-tuned model (your starting policy and frozen reference)
- **Reward model**: A Bradley-Terry model for scoring, or API access for LLM-as-judge

Train these using the [HALOs](https://github.com/ContextualAI/HALOs) repository:
```bash
# SFT training
accelerate launch launch.py loss=sft model=llama datasets=[ultrachat] exp_name=llama3-sft

# Reward model training
accelerate launch launch.py loss=bradley-terry model=llama datasets=[ultrabin] exp_name=llama3-reward
```

#### 2. Sample from Policy

Each round generates responses from the current policy using vLLM for fast batch inference:

```bash
python -m train.sample /path/to/checkpoint \
    --output_file R1_samples.json \
    --gpu_count 4 \
    --datasets alpacaeval \
    --mode train \
    --num_samples_per_prompt 4 \
    --num_prompts 512 \
    --num_skip 0
```

The `--num_skip` parameter advances the prompt window each round so that different prompts are used.

#### 3. Label Samples

Score every generated response and convert to feedback:

```bash
# With a local reward model (distributed with Accelerate)
accelerate launch -m train.label R1_samples.json R1_feedback.json \
    --reward_model_path /path/to/reward/FINAL \
    --feedback_type pairwise --batch_size 16

# Or with an OpenAI API judge
python -m train.label R1_samples.json R1_feedback.json \
    --api_type openai --api_key $OPENAI_API_KEY \
    --feedback_type binary --threshold median
```

#### 4. Train on Feedback

Run a single round of alignment training. The key distinction: the reference model stays at the original SFT checkpoint, while the policy resumes from the previous round.

```bash
# Round 1: load_from = SFT checkpoint
accelerate launch launch.py loss=dpo model=llama \
    exp_name=dpo-R1 \
    train_datasets=[R1_feedback.json] test_datasets=[ultrafeedback_armorm] \
    ++model.load_from=/path/to/sft/FINAL ++online=true

# Round 2+: from_checkpoint = previous round, load_from = SFT (reference)
accelerate launch launch.py loss=dpo model=llama \
    exp_name=dpo-R2 \
    train_datasets=[R2_feedback.json] test_datasets=[ultrafeedback_armorm] \
    ++model.from_checkpoint=/path/to/dpo-R1/FINAL \
    ++model.load_from=/path/to/sft/FINAL ++online=true
```

#### 5. Iterate or Complete

The loop repeats Steps 2-4 until all prompts are exhausted or no new samples are generated. Old checkpoints can be cleaned up to save disk space.

### Advanced Options

**Using SLURM**: The shell scripts support multi-node training via SLURM. Set environment variables for node communication:

```bash
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
```

**Custom Accelerate config**: Point `--accelerate_config` to your FSDP YAML for different GPU topologies.

**Cleanup**: Pass `--cleanup_old_checkpoints` to `run_online_alignment.py` to automatically delete intermediate checkpoints.

---

## Development

### Code Style

The project follows standard Python conventions with type hints on all function signatures. Code is formatted with consistent docstrings (Google style).

### Syntax Check

```bash
python -m py_compile src/data/dataset.py
python -m py_compile src/labeling/feedback.py
python -m py_compile scripts/run_online_alignment.py
```

---

## References

- [HALOs Repository (ContextualAI)](https://github.com/ContextualAI/HALOs) — Source implementation
- [KTO: Model Alignment as Prospect Theoretic Optimization](https://arxiv.org/abs/2402.01306) — KTO paper
- [DPO: Direct Preference Optimization](https://arxiv.org/abs/2305.18290) — DPO paper
- [vLLM Documentation](https://docs.vllm.ai/en/latest/) — Fast LLM inference engine

---

## License

This project is based on the [HALOs](https://github.com/ContextualAI/HALOs) repository by Contextual AI. Refer to the original repository for license terms.
