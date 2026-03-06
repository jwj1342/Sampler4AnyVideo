# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**ScoutSampler** is a long video frame selection model based on SigLIP2 that scores frame relevance for video question answering tasks. The model learns to identify important frames by training on winner/loser frame groups from Best-of-N mining results.

## ⚠️ Recent Updates

### v1.5 (2026-03-06): 20-Epoch Training + Parallel Evaluation + Bug Fixes

**20-Epoch Full Training**:
- `run_train.sh`: `NUM_EPOCHS` changed from 5 → 20
- `trainer.py`: checkpoint interval changed from every 2 epochs → every 4 epochs (saves epoch_4, 8, 12, 16, 20)
- Completed training: 891 samples (ego + plotQA), loss 0.5787 → **0.18737** (−68% total reduction)
- Checkpoints: `outputs/full_train_20260306_131611/epoch_{4,8,12,16,20}.pt` (4.5GB each)

**Frame Extraction Speedup (ffmpeg-CPU Pipe)**:
- `end_to_end_eval.py`: `extract_frames_at_fps` rewritten from PyAV seek-per-frame (~7fps) to ffmpeg-CPU subprocess pipe (~44fps)
- For a 600s video at 1fps: ~13s (ffmpeg-CPU) vs ~81s (PyAV seek) — **6x speedup**
- Approach: `ffmpeg -vf fps=1 -f rawvideo -pix_fmt rgb24` piped to subprocess stdout, read as numpy array
- Metadata (fps, width, height) still read via PyAV header (no decoding); only sequential decode uses ffmpeg

**Parallel Dual-GPU Evaluation**:
- `run_eval_mlvu.sh`: completely rewritten — now runs **two independent parallel shards**
  - GPU 0: ScoutSampler + Qwen both on `cuda:0`, evaluates first half of dataset
  - GPU 1: ScoutSampler + Qwen both on `cuda:1`, evaluates second half of dataset
  - Results merged inline via Python after both shards complete
  - Memory: ~8.7GB (Scout) + ~15.5GB (Qwen) + activations ≈ 30–35GB peak, fits in 80GB H800
- `eval_mlvu.py`: added `--start-idx` argument for dataset sharding (slices `dataset.data_list`)
- **Speedup**: ~2x vs old serial single-process setup

**Bug Fix — Ground Truth Option Extraction**:
- `end_to_end_eval.py`: fixed `gt_option` extraction in `evaluate_single_sample`
- **Bug**: `extract_answer_option(ground_truth)` was called on text like "Yellow" → returned `None` → all samples marked wrong
- **Fix**: match ground truth text against `candidates` list by index to get letter (A/B/C/D); fall back to `extract_answer_option` only if no match
- **Impact**: evaluation was reporting 0% accuracy for all samples; now reports correct accuracy (60% on quick test)

### v1.4 (2026-03-06): Multi-Task Training & PyAV Migration

**Multi-Task Training**:
- Added `TASK_REGISTRY` in `config.py` for centralized task management (ego, plotQA)
- New `--tasks` CLI argument for `train.py` and `overfit_test.py` (e.g. `--tasks ego plotQA`)
- `tasks=None` (default) trains on all registered tasks
- `BestOfNDataset` and `PreprocessedFramesDataset` support `jsonl_paths` for multi-JSONL loading
- `PreprocessedFramesDataset` auto-filters samples without preprocessed frames
- Verified: 891 samples (ego + plotQA), 5 epochs, loss 0.5787 → 0.3644

**Video Decoding Migration (decord/cv2 → PyAV)**:
- All video decoding now uses PyAV (CPU-based, thread-safe, zero GPU memory)
- Removed decord and cv2 dependencies for video loading
- `num_workers > 0` now works in both video decoding and preprocessed frames modes
- `use_preprocessed_frames` default changed to `False` (video decoding mode)
- New `--use_preprocessed_frames` CLI flag in `train.py`

**Cleanup**:
- Deleted temporary files: `data_ego_plotqa.jsonl`, `test_pyav_train.py`, `bench_workers.py`
- Deleted one-off evaluation scripts: `eval_ego_progression.sh`, `eval_topic_reasoning_progression.sh`
- Fixed `from pathlib import Path` local import bug in `overfit_test.py`

### v1.3 (2026-01-29): MLVU Evaluation & DDP Training

**MLVU Benchmark Evaluation**:
- Added complete MLVU/MLVU_test evaluation pipeline
- `eval_mlvu.py`: Evaluation script with ScoutSampler + Qwen2.5-VL
- `run_eval_mlvu.sh`: Convenient evaluation wrapper
- GPU configuration: ScoutSampler on cuda:0, Qwen on cuda:1
- Batch processing: 64 frames/batch for scoring, 1 sample/batch for LLM inference
- Output: results.json, summary.txt, score curve visualizations

**DDP Training Fixes**:
- Fixed NCCL timeout issue caused by checkpoint save synchronization
- Critical fix: Moved `dist.barrier()` outside main process check in `save_checkpoint()`
- Added extra synchronization barriers at epoch boundaries
- Reduced num_workers from 8 to 4 to avoid multiprocessing competition
- Increased NCCL timeout to 30 minutes
- **Training now stable**: Successfully completed 2 epochs (352 samples, loss 0.6226 → 0.5589)

### v1.2 (2026-01-28): Simplified Loss Function

**Change**: Removed TV (Temporal Variation) loss to simplify the training pipeline.

**Rationale**:
- Temporal smoothness is not required for frame selection tasks
- Allows model to capture rapid changes in video content
- Reduces complexity and training overhead
- Three-loss system (Ranking + BCE + Intra-bag) is sufficient for effective learning

### Intra-Bag Variance Loss

Solves "双盲噪声" problem where all frames in positive bags get similar scores. Forces model to distinguish high-relevance from low-relevance frames **within** winner groups (complements inter-bag ranking).

## Core Architecture

### Model Pipeline (model.py)
```
Video Frames [B,T,C,H,W] + Query Text [B,L]
    ↓
SigLIP2 (Vision + Text Encoders)
  - Extract last_hidden_state separately
  - Average pool over patches/tokens
  - Normalize features
    ↓
Cosine Similarity + Logit Scale
  - logit_scale * (vision_features · text_features)
    ↓
Sigmoid → Scores [B,T] ∈ [0,1]
```

**Key design**: Direct use of SigLIP's image-text matching scores. No fusion module, no score head. Simple and efficient.

### Loss Functions (losses.py)

The training uses **three complementary losses**:

1. **Top-k MIL Ranking Loss** (L_rank) - **Inter-bag constraint**
   - L = max(0, γ - (topk_avg_winner - topk_avg_loser))
   - Only uses top 15% highest-scoring frames in each group
   - Margin: γ = 0.5
   - **Key improvement**: Reduces noise from irrelevant frames in long segments
   - Forces model to focus on finding key frames, not raising all frame scores
   - Separates **winner vs loser** groups

2. **Soft Label BCE Loss** (L_bce)
   - Winner frames → target = 0.9
   - Loser frames → target = 0.1
   - Provides direct supervision signal to the model
   - Main loss for score calibration

3. **Intra-Bag Variance Loss** (L_intra) - **Intra-bag constraint**
   - L = max(0, margin - (top_k_avg - bottom_k_avg))
   - **Purpose**: Solve "双盲噪声" (dual-blind noise) problem
   - Forces **diversity within winner bags**: high-relevance vs low-relevance frames
   - Only applied to winner/positive groups
   - Top 20% frames must score >> Bottom 20% frames (margin=0.3)
   - Creates "贫富差距" (wealth gap) to distinguish key frames from noise
   - Complements L_rank which only handles **inter-bag** (winner vs loser)

**Total Loss**: L_total = 0.8 × L_rank + 0.1 × L_bce + 0.5 × L_intra

**Loss Strategy**:
- **Inter-bag** (L_rank): Winner groups > Loser groups
- **Intra-bag** (L_intra): Within winners, relevant frames >> noise frames
- **Calibration** (L_bce): Direct score supervision

### Data Format (dataset.py)

**Bucket Format** (current, from DataCreate1):
```json
{
  "sample_id": "3_ego_0",
  "video_path": "...",
  "question": "...",
  "mining_result": {
    "pos_bucket": [{"frame_indices": [...], ...}],
    "neg_bucket": [{"frame_indices": [...], ...}]
  }
}
```

**Video Loading**: Two modes:
1. **Video Decoding** (default): Uses PyAV (CPU-based, thread-safe), supports `num_workers > 0`
2. **Preprocessed Frames** (optional, `--use_preprocessed_frames`): Loads pre-extracted JPG frames, faster but requires pre-extraction. Auto-filters samples without frames.

### End-to-End Evaluation (end_to_end_eval.py)

Validates model on actual downstream task (LLM QA accuracy):
1. Score all frames with ScoutSampler
2. Detect high-score regions as "buckets" using peak detection
3. Select top-K buckets with min_bucket_distance constraint
4. Feed to Qwen2.5-VL for answer generation

**Multi-GPU Setup (parallel shards)**:
- GPU 0: ScoutSampler + Qwen2.5-VL both on `cuda:0`, evaluates first half
- GPU 1: ScoutSampler + Qwen2.5-VL both on `cuda:1`, evaluates second half

## Common Commands

### Testing and Validation

**Comprehensive validation** (recommended first step):
```bash
bash run_overfit_test.sh
```
This validates: dataset loading, model architecture, loss convergence, and E2E accuracy improvement.

### Training

**Multi-GPU distributed training** (recommended):
```bash
bash run_train.sh
# Edit NPROC_PER_NODE in script to control GPU count
```

**Single-GPU training**:
```bash
python train.py --experiment_name my_experiment
```

**Key training parameters**:
- `--tasks`: Tasks to train on (e.g. `--tasks ego plotQA`). Default: all registered tasks.
- `--use_preprocessed_frames`: Use pre-extracted JPG frames instead of video decoding
- `--batch_size`: Per-GPU batch size (default: 16)
- `--gradient_accumulation_steps`: Effective batch = batch_size × grad_accum × num_gpus (default: 2)
- `--num_trainable_layers`: SigLIP2 layers to fine-tune (default: 3)
- `--learning_rate`: Learning rate (default: 3e-5)
- `--num_epochs`: Total training epochs (default: 20)
- `--no_e2e_eval`: Disable end-to-end evaluation
- `--use_wandb`: Enable Wandb logging

### Evaluation

**MLVU benchmark evaluation** (recommended for model validation):
```bash
# Evaluate on MLVU dev set
bash run_eval_mlvu.sh --dataset mlvu

# Evaluate on MLVU test set
bash run_eval_mlvu.sh --dataset mlvu_test

# Quick test with limited samples
bash run_eval_mlvu.sh --dataset mlvu --max-samples 10

# Specify checkpoint
bash run_eval_mlvu.sh \
    --checkpoint outputs/full_train_20260129_033717/epoch_2.pt \
    --dataset mlvu
```

**Manual evaluation**:
```bash
python eval_mlvu.py \
    --checkpoint outputs/best_e2e.pt \
    --dataset mlvu \
    --scout-device cuda:0 \
    --qwen-device cuda:1 \
    --top-k 16 \
    --output-dir eval_results/my_eval
```

### Inference

**Score frames in a video**:
```bash
python inference.py \
    --video_path /path/to/video.mp4 \
    --query "What happened in the video?" \
    --top_k 16 \
    --model_path outputs/my_exp/best_e2e.pt
```

## Important Configuration Notes

### Training Config (config.py)

**Model settings**:
- `num_trainable_layers: 3` - Fine-tune last 3 layers of SigLIP2 (108M params, 9.5%)
- `siglip_path: "/jiangwenjia/model/SigLIP2/siglip2-so400m-patch16-512"`
- `max_frames: 16` - Maximum frames per video (reduced from 64 for GPU memory)

**Loss weights**:
- `lambda_rank: 0.8` - Top-k MIL ranking weight (inter-bag: winner vs loser)
- `lambda_bce: 0.1` - BCE weight (direct supervision, reduced to avoid overfitting)
- `lambda_intra: 0.5` - Intra-bag variance weight (force diversity within winner bags)
- `mil_gamma: 0.5` - Ranking margin
- `mil_topk_ratio: 0.15` - Top-k ratio (use top 15% frames in ranking)
- `bce_winner_label: 0.9` - Winner soft label
- `bce_loser_label: 0.1` - Loser soft label

**Intra-bag variance parameters** (解决双盲噪声):
- `intra_margin: 0.3` - Minimum gap required between top-k and bottom-k within winner bags
- `intra_topk_ratio: 0.2` - Ratio of frames to consider as "high-relevance" (top 20%)
- `intra_bottomk_ratio: 0.2` - Ratio of frames to consider as "low-relevance" (bottom 20%)

**Task selection**:
- `tasks: None` - Tasks to train on (None = all registered tasks in TASK_REGISTRY)
- Available tasks: `ego`, `plotQA` (add new tasks in `TASK_REGISTRY` in config.py)

**Data loading optimization**:
- `use_preprocessed_frames: False` - Default: video decoding via PyAV. Set True or use `--use_preprocessed_frames` for pre-extracted JPG frames.
- `preprocessed_frames_root: "/jiangwenjia/LongVideo/DatasetCreate1/output/video_frames"`
- `num_workers: 8` - Multi-threaded loading (works in both modes, PyAV is thread-safe)
- `target_fps: 1.0` - Frame sampling rate (1 frame per second)

**Training optimization**:
- `batch_size: 16` - Per-GPU batch size (optimized for H800 80GB)
- `gradient_accumulation_steps: 2` - Effective batch = 16 × 2 = 32
- `learning_rate: 3e-5` - Scaled with batch size
- `num_epochs: 20` - Default training epochs

**E2E evaluation**:
- `enable_e2e_eval: True` - Run LLM-based evaluation during training
- `e2e_eval_interval_epochs: 2` - Evaluate every N epochs
- `e2e_top_k: 16` - Number of buckets to select
- `e2e_min_bucket_distance: 10` - Minimum frames between buckets

### Checkpoint Management

Two "best" checkpoints are saved:
- `best.pt` - Based on validation loss
- `best_e2e.pt` - Based on E2E accuracy **← Recommended for deployment**

## Architecture Patterns

### ScoutSamplerTrainer (trainer.py)

Handles:
- DDP setup and synchronization
- Gradient accumulation
- Learning rate warmup + cosine annealing
- Validation metrics (correlation, ROC-AUC, precision/recall)
- Periodic E2E evaluation
- Checkpoint saving (best loss and best E2E accuracy)
- Wandb logging

**Key methods**:
- `train_epoch()`: Training loop with gradient accumulation
- `validate()`: Compute validation metrics
- `run_end_to_end_evaluation()`: Trigger LLM-based accuracy measurement
- `save_checkpoint()`: Save model state with metadata

## Distributed Training (DDP)

### DDP Configuration

ScoutSampler supports PyTorch DDP for multi-GPU training:

```bash
bash run_train.sh
# Uses torch.distributed.run with NPROC_PER_NODE=2
```

**Key settings** (`run_train.sh`):
```bash
export NCCL_TIMEOUT=1800               # 30-minute timeout (critical for checkpoint saves)
export NCCL_DEBUG=WARN                 # Enable NCCL warnings

NPROC_PER_NODE=2                       # Number of GPUs
BATCH_SIZE=24                          # Per-GPU batch size
GRAD_ACCUM=2                           # Gradient accumulation steps
NUM_WORKERS=4                          # DataLoader workers (reduced from 8 to avoid NCCL timeout)
TASKS="ego plotQA"                     # Training tasks (from TASK_REGISTRY)

# Effective batch size = 24 × 2 × 2 = 96
```

### Critical DDP Synchronization Fixes

**Problem**: NCCL timeout during training
```
[Rank 0] Watchdog caught collective operation timeout: WorkNCCL ran for 600099 milliseconds
```

**Root cause**:
- In `save_checkpoint()`, rank 1 process returned early without waiting for rank 0 to finish saving
- Rank 0 was saving 4.5GB checkpoint while rank 1 started next epoch
- This caused DDP communication mismatch

**Solution** (implemented in `trainer.py`):

1. **Fixed barrier placement** in `save_checkpoint()`:
```python
def save_checkpoint(self, name: str):
    # Save checkpoint on main process
    if self.is_main_process:
        checkpoint_path = os.path.join(self.output_dir, f'{name}.pt')
        torch.save({...}, checkpoint_path)
        print(f"Saved checkpoint: {checkpoint_path}")

    # CRITICAL: Synchronize ALL processes after checkpoint save
    # This ensures rank 1 waits for rank 0 to finish saving before proceeding
    if self.is_distributed:
        dist.barrier()  # ✅ All processes wait here!
```

**BEFORE (BROKEN)**:
```python
def save_checkpoint(self, name: str):
    if not self.is_main_process:
        return  # ❌ Rank 1 exits early, doesn't wait!

    # Save checkpoint...

    if self.is_distributed:
        dist.barrier()  # ❌ Never reached by rank 1!
```

2. **Added epoch boundary synchronization**:
```python
for epoch in range(1, self.config.num_epochs + 1):
    # Synchronize before starting new epoch
    if self.is_distributed:
        dist.barrier()

    # Set epoch for DistributedSampler
    if self.is_distributed and hasattr(self.train_loader.sampler, 'set_epoch'):
        self.train_loader.sampler.set_epoch(epoch)

    # Synchronize after setting epoch
    if self.is_distributed:
        dist.barrier()

    # Train epoch
    train_loss = self.train_epoch(epoch)

    # Synchronize after epoch training
    if self.is_distributed:
        dist.barrier()

    # Save epoch checkpoint (with barrier inside save_checkpoint)
    self.save_checkpoint(f'epoch_{epoch}')
```

3. **Increased NCCL timeout**: From default 10 minutes to 30 minutes
4. **Reduced DataLoader workers**: From 8 to 4 to minimize multiprocessing competition

**Result**: Training now stable and completes successfully:
```
Epoch 1/2: Loss 0.6226, Time 1m45s
Epoch 2/2: Loss 0.5589, Time 1m39s (10.2% improvement)
✅ Both checkpoints saved successfully
```

## MLVU Benchmark Evaluation

### Evaluation Architecture

ScoutSampler evaluation uses a **parallel data-sharding** setup (both models on same GPU):

```
GPU 0 (cuda:0): ScoutSampler (~9GB) + Qwen2.5-VL (~15GB)
    ↓ evaluates samples 0 ~ N/2-1

GPU 1 (cuda:1): ScoutSampler (~9GB) + Qwen2.5-VL (~15GB)
    ↓ evaluates samples N/2 ~ N-1

→ Results merged after both finish
```

**Key characteristics**:
- **Parallel shards**: Two independent processes, one per GPU, ~2x speedup
- **Batch scoring**: ScoutSampler processes frames in batches (max_batch_frames=512)
- **Single-sample inference**: Qwen2.5-VL processes 1 sample at a time per shard
- **Peak GPU memory per card**: ~30–35GB (fits in 80GB H800)
- **Frame extraction**: ffmpeg-CPU subprocess pipe @ 1 FPS (~44fps throughput, ~6x faster than PyAV seek)

### Evaluation Pipeline

```python
# 1. Frame extraction @ 1 FPS
frames, offsets, video_fps = extract_frames_at_fps(video_path)

# 2. ScoutSampler scoring (batch=64 frames)
scores = score_frames_with_scout(frames, query, max_batch_frames=64)

# 3. Bucket detection and selection
selected_offsets, selected_indices, selected_scores = select_frames_by_buckets(
    scores=scores,
    offsets=offsets,
    top_k_buckets=16,
    min_bucket_distance=10,
)

# 4. Extract selected frames
selected_frames = extract_frames_by_indices(video_path, selected_offsets)

# 5. Qwen2.5-VL inference
prediction = run_qwen_inference(selected_frames, question, candidates)

# 6. Accuracy calculation
correct = (extract_answer_option(prediction) == extract_answer_option(ground_truth))
```

### Performance Optimization

**Current configuration**:
- ScoutSampler batch size: 64 frames (can increase to 128 if GPU memory allows)
- Qwen2.5-VL batch size: 1 sample (serial processing)
- Processing mode: Serial (one sample at a time)

**Potential optimizations**:
1. Increase ScoutSampler batch size: 64 → 128 frames
2. Multi-process evaluation: Run multiple evaluation processes on different GPU pairs
3. Qwen batch inference: Group multiple samples (requires padding for variable-length videos)

### Evaluation Output

```
eval_results/mlvu_20260129_120000/
├── results.json           # Full results with per-sample details
│   ├─ overall_accuracy    # Overall accuracy percentage
│   ├─ correct_samples     # Number of correct predictions
│   ├─ error_samples       # Number of errors
│   ├─ per_task_accuracy   # Accuracy by task type
│   ├─ per_sample_results  # Detailed results for each sample
│   └─ config              # Evaluation configuration
├── summary.txt            # Human-readable summary
└── visualizations/        # Score curve plots
    ├── sample_0_score_curve.png
    ├── sample_1_score_curve.png
    └── ...
```

### Expected Performance

| Dataset | ScoutSampler | Baseline (Uniform) | Improvement |
|---------|--------------|-------------------|-------------|
| MLVU Dev | 35-50% | 28-35% | +7-15% |
| MLVU Test | 30-45% | 25-32% | +5-13% |

See `EVAL_README.md` for detailed evaluation documentation.

## Expected Training Behavior

### Loss Convergence
- **Initial loss**: ~1.5-2.0 (with three-loss combination)
  - Rank: ~0.3-0.4 (Inter-bag: Top-k MIL)
  - BCE: ~3.0-4.0 (dominant initially)
  - Intra: ~0.1-0.3 (Intra-bag variance)
- **After 20 epochs**: ~0.3-0.5
- **Healthy training**: >60% total loss reduction
- **Intra-bag diversity**: Intra loss should decrease as model learns to separate relevant/noise frames

### E2E Accuracy (with Qwen2.5-VL)
- **Baseline (epoch 0)**: 20-28% (random guess level)
- **Early (1-10)**: 25-35% (model learning key patterns)
- **Mid (11-30)**: 35-50% (significant improvement)
- **Late (31-50)**: 45-60% (convergence)

**Success criteria**:
- Final accuracy > Baseline + 15-20%
- Smooth score curves (visual inspection)
- Stable E2E performance (no overfitting drop)

## File Dependencies

- `config.py` → All modules (contains TrainConfig and OverfitConfig)
- `model.py` → trainer.py, inference.py, end_to_end_eval.py, eval_mlvu.py
- `dataset.py` → trainer.py, overfit_test.py
- `losses.py` → trainer.py, overfit_test.py
- `end_to_end_eval.py` → trainer.py (optional), train.py (optional), eval_mlvu.py
- `eval_mlvu.py` → Uses BaselineDesign datasets (MLVUDataset, MLVUTestDataset)
- `run_train.sh` → Launches train.py with DDP
- `run_eval_mlvu.sh` → Launches eval_mlvu.py with proper environment

## Debugging Tips

**DDP NCCL Timeout**:
1. Check NCCL environment variables:
   ```bash
   export NCCL_TIMEOUT=1800  # 30 minutes
   export NCCL_DEBUG=WARN
   ```
2. Verify `dist.barrier()` placement in `save_checkpoint()` (should be outside main process check)
3. Add synchronization barriers at epoch boundaries
4. Reduce `num_workers` to minimize DataLoader multiprocessing competition (8 → 4)
5. Check if checkpoint saving is blocking (4.5GB files take time)

**DDP Process Hangs**:
- Ensure all processes reach `dist.barrier()` calls at the same time
- Check for early returns in distributed code paths
- Verify DistributedSampler is set to correct epoch before each epoch starts
- Use `NCCL_DEBUG=INFO` for detailed NCCL logs

**MLVU Evaluation Errors**:
1. **JSON serialization error** (`Object of type float32 is not JSON serializable`):
   - Fixed in `eval_mlvu.py` with `convert_to_serializable()` function
   - Converts numpy types to Python native types before saving

2. **Video loading failures**:
   - Check video paths in dataset
   - Some videos may be corrupted - evaluation continues and reports errors
   - Check `error_samples` count in results

3. **Qwen2.5-VL OOM**:
   - Reduce `--top-k` (16 → 8) to use fewer frames per sample
   - Ensure Qwen is on cuda:1 (separate from ScoutSampler)

4. **Low accuracy (<30%)**:
   - Check if model is loaded correctly
   - Verify score distributions (mean, max, std)
   - Inspect score curve visualizations
   - Compare with baseline uniform sampling

**CUDA OOM**:
1. Reduce `max_frames` in config (default: 16 → try 8)
2. Reduce `batch_size` (default: 16 → try 8 or 4)
3. Reduce `gradient_accumulation_steps` (default: 2 → try 1)
4. Reduce `e2e_max_eval_samples` for E2E eval
5. Disable E2E evaluation during training with `--no_e2e_eval`

**Loss not decreasing**:
1. Verify data loading: `python dataset.py`
2. Check overfit capability: `python overfit_test.py`
3. Increase learning rate (5e-5 → 1e-4)
4. Check individual loss components (rank, bce, intra) - one may dominate

**E2E accuracy stuck at baseline**:
- Check if validation metrics (correlation, ROC-AUC) are improving
- If metrics improve but E2E doesn't, issue may be with bucket selection
- Try adjusting `e2e_top_k` or `e2e_min_bucket_distance`
- Check if Top-k ratio is too aggressive (increase `mil_topk_ratio` from 0.15 to 0.25)
- Check if intra-bag diversity is learned (intra loss should decrease)

**Overfitting (E2E accuracy drops after initial improvement)**:
- Reduce BCE weight (0.1 → 0.05)
- Increase Top-k MIL weight (0.8 → 1.0)
- Top-k MIL is more robust to noisy labels than BCE

**All frames in winner bags get similar scores (双盲噪声)**:
- Increase `lambda_intra` (0.5 → 0.8 or 1.0)
- Increase `intra_margin` (0.3 → 0.4 or 0.5)
- This forces model to distinguish relevant frames from noise within positive groups

## Development Workflow

1. **First time**: Run `bash run_overfit_test.sh` to validate entire pipeline
2. **Modify model**: Edit `model.py`, re-run overfit test
3. **Modify loss**: Edit `losses.py`, re-run overfit test
4. **Full training**: Use `bash run_train.sh` for distributed training
5. **Monitor**: Check Wandb dashboard or local logs in `outputs/`
6. **Quick evaluation**: Run `bash run_eval_mlvu.sh --dataset mlvu --max-samples 10` to test checkpoint
7. **Full evaluation**: Run `bash run_eval_mlvu.sh --dataset mlvu` for complete MLVU benchmark
8. **Compare**: Evaluate both `best.pt` and `best_e2e.pt` on MLVU to determine best checkpoint

**Recommended evaluation workflow**:
```bash
# After training completes
CHECKPOINT="outputs/full_train_*/epoch_2.pt"

# Quick test (10 samples)
bash run_eval_mlvu.sh --checkpoint $CHECKPOINT --dataset mlvu --max-samples 10

# If results look good, run full evaluation
bash run_eval_mlvu.sh --checkpoint $CHECKPOINT --dataset mlvu

# Evaluate on test set
bash run_eval_mlvu.sh --checkpoint $CHECKPOINT --dataset mlvu_test
```

## Data Paths

**Training data** (configured via TASK_REGISTRY in config.py):
- ego JSONL: `/jiangwenjia/LongVideo/DatasetCreate1/output/ego_full_dev/results.jsonl`
- plotQA JSONL: `/jiangwenjia/LongVideo/DatasetCreate1/output/plotQA_full_dev/results_full.jsonl`
- Videos: `/jiangwenjia/data/MLVU/MLVU` (absolute paths in JSONL)
- Preprocessed Frames: `/jiangwenjia/LongVideo/DatasetCreate1/output/video_frames` (ego only, plotQA not yet extracted)

**MLVU evaluation data** (configured in eval_mlvu.py):
- MLVU JSON: `/jiangwenjia/data/MLVU/MLVU/json`
- MLVU Videos: `/jiangwenjia/data/MLVU/MLVU/video`
- MLVU Test: Loaded via `MLVUTestDataset` from BaselineDesign

**Models**:
- SigLIP2: `/jiangwenjia/model/SigLIP2/siglip2-so400m-patch16-512`
- Qwen2.5-VL: `/jiangwenjia/model/Qwen/Qwen2.5-VL-7B-Instruct`

**Outputs**:
- Training checkpoints: `/jiangwenjia/LongVideo/TrainSampler1/outputs`
- Evaluation results: `/jiangwenjia/LongVideo/TrainSampler1/eval_results`

**Key checkpoint locations**:
- Latest training: `outputs/full_train_20260129_033717/epoch_2.pt` (4.5GB)
- Best validation loss: `outputs/<experiment>/best.pt`
- Best E2E accuracy: `outputs/<experiment>/best_e2e.pt` ← Recommended for evaluation
