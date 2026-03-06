#!/bin/bash
# Launch script for overfitting test with multi-GPU setup
# Using ScoutSampler architecture + preprocessed frames mode for faster training!

# Set visible GPUs (2 GPUs for training and E2E evaluation)
# GPU 0: ScoutSampler training + E2E ScoutSampler inference
# GPU 1: E2E Qwen2.5-VL inference
export CUDA_VISIBLE_DEVICES=0,1

# Disable tokenizers parallelism warning (needed when using DataLoader with num_workers > 0)
export TOKENIZERS_PARALLELISM=false

# Run overfitting test with dual-GPU setup
# GPU 0: ScoutSampler training (batch_size=8, 16 frames)
# GPU 1: Qwen2.5-VL for E2E evaluation
# ScoutSampler architecture: Direct SigLIP image-text matching (no fusion module)
# Training 3 layers of SigLIP (108M params, 9.5%)
# Loss: Top-k MIL + BCE + Intra-bag Variance Loss
#   - lambda_rank=0.8 (Inter-bag: Top-k MIL, top 15% frames)
#   - lambda_bce=0.1 (Direct supervision)
#   - lambda_intra=0.5 (Intra-bag: force diversity within winner bags)
# num_samples=1000 means use all available training samples (~317 samples)
python overfit_test.py \
    --num_samples 20 \
    --num_epochs 50 \
    --e2e_eval_interval 5 \
    --batch_size 8 \
    --learning_rate 5e-5 \
    --use_wandb \
    --tasks ego plotQA

# Usage:
# bash run_overfit_test.sh
#
# Notes:
# - This tests if the model can overfit on a small dataset
# - ScoutSampler architecture:
#   - SigLIP vision/text encoders → Cosine similarity → Sigmoid → Scores
#   - Trainable: Last 3 layers (108M params, 9.5%)
#   - Max frames: 16 (reduced from 64 to fit in GPU memory)
#   - Gradient checkpointing: enabled
#   - Memory: ~8-10GB on GPU 0
# - E2E evaluation uses dual-GPU setup:
#   - GPU 0: ScoutSampler training + inference (~6-8GB)
#   - GPU 1: Qwen2.5-VL inference (~14GB)
#   - Config: scout_device="cuda:0", qwen_device="cuda:1"
# - Expected results:
#   - Loss should decrease significantly with BCE + Ranking loss
#   - E2E accuracy should improve over training
# - Preprocessed frames mode: 5.8x faster data loading
