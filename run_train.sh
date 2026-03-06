#!/bin/bash
# ScoutSampler Training Script
# Full dataset training without validation - Optimized for production use

cd /jiangwenjia/LongVideo/TrainSampler1

# Environment variables
export CUDA_VISIBLE_DEVICES=0,1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export TOKENIZERS_PARALLELISM=false

# NCCL configuration for DDP stability
export NCCL_TIMEOUT=1800  # Increase NCCL timeout to 30 minutes (default 10min)
export NCCL_DEBUG=WARN    # Enable NCCL warnings for debugging

# Training configuration - Optimized for dual H800 (80GB)
NPROC_PER_NODE=2   # Number of GPUs (set to 1 for single GPU)
BATCH_SIZE=24      # Per-GPU batch size (increased from 16)
GRAD_ACCUM=2       # Gradient accumulation steps
NUM_EPOCHS=20      # Total training epochs
LEARNING_RATE=3e-5 # Learning rate
NUM_WORKERS=4      # Data loader workers (reduced from 8 to avoid NCCL timeout)
TASKS="ego plotQA"  # Training tasks (space-separated, from TASK_REGISTRY in config.py)

# Checkpoint configuration
LOG_INTERVAL=10    # Log every N steps
SAVE_INTERVAL=500  # Save checkpoint every N steps

# Experiment name
EXPERIMENT_NAME="full_train_$(date +%Y%m%d_%H%M%S)"

# Effective batch size = BATCH_SIZE * GRAD_ACCUM * NPROC_PER_NODE
EFFECTIVE_BATCH=$((BATCH_SIZE * GRAD_ACCUM * NPROC_PER_NODE))

echo "========================================="
echo "ScoutSampler Full Dataset Training"
echo "========================================="
echo "GPUs: $NPROC_PER_NODE (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"
echo "Per-GPU batch size: $BATCH_SIZE"
echo "Gradient accumulation: $GRAD_ACCUM"
echo "Effective batch size: $EFFECTIVE_BATCH"
echo "Epochs: $NUM_EPOCHS"
echo "Learning rate: $LEARNING_RATE"
echo "Workers: $NUM_WORKERS"
echo "Tasks: $TASKS"
echo "Experiment: $EXPERIMENT_NAME"
echo "Save interval: every $SAVE_INTERVAL steps"
echo "Validation: DISABLED (using 100% data for training)"
echo "========================================="
echo ""

# Launch GPU monitoring in background
echo "Starting GPU monitoring..."
nvidia-smi dmon -s um -d 5 -o TD > "outputs/${EXPERIMENT_NAME}_gpu_monitor.log" 2>&1 &
GPU_MONITOR_PID=$!
echo "GPU monitor PID: $GPU_MONITOR_PID"
echo ""

# Launch distributed training
python -m torch.distributed.run \
    --nproc_per_node=$NPROC_PER_NODE \
    --master_port=29500 \
    train.py \
    --experiment_name $EXPERIMENT_NAME \
    --batch_size $BATCH_SIZE \
    --gradient_accumulation_steps $GRAD_ACCUM \
    --num_epochs $NUM_EPOCHS \
    --learning_rate $LEARNING_RATE \
    --num_workers $NUM_WORKERS \
    --target_fps 1.0 \
    --max_frames 16 \
    --log_interval $LOG_INTERVAL \
    --save_interval $SAVE_INTERVAL \
    --tasks $TASKS \
    --use_preprocessed_frames \
    --no_e2e_eval \
    --no_mixed_precision \
    --use_wandb

TRAIN_EXIT_CODE=$?

# Stop GPU monitoring
kill $GPU_MONITOR_PID 2>/dev/null

echo ""
echo "========================================="
echo "Training completed with exit code: $TRAIN_EXIT_CODE"
echo "========================================="

# Show saved checkpoints
echo ""
echo "Saved checkpoints:"
ls -lh "outputs/${EXPERIMENT_NAME}/"*.pt 2>/dev/null || echo "No checkpoints found!"

# Show GPU monitoring summary
echo ""
echo "GPU monitoring log: outputs/${EXPERIMENT_NAME}_gpu_monitor.log"

echo ""
echo "========================================="
echo "Done!"
echo "========================================="

# Usage:
# bash run_train.sh
#
# Key features:
# - Uses 100% of data for training (no validation split)
# - Saves checkpoints every 500 steps + end of each epoch
# - Monitors GPU usage automatically
# - Disabled E2E evaluation for faster training
# - Mixed precision disabled (required for BCE loss)
#
# To adjust batch size:
# - Edit BATCH_SIZE for per-GPU batch
# - Current GPU memory usage: ~43GB/80GB (can increase to 24-32)
#
# For single GPU training:
# - Set NPROC_PER_NODE=1
