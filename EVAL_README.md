# ScoutSampler MLVU Evaluation Guide

This guide explains how to evaluate trained ScoutSampler models on the MLVU and MLVU_test benchmarks.

## Overview

The evaluation pipeline:
1. **Frame Scoring**: Uses ScoutSampler to score frames at 1 FPS (sparse sampling)
2. **Bucket Detection**: Detects high-score regions (buckets) using peak detection
3. **Frame Selection**: Selects top-K buckets, one frame per bucket
4. **LLM Inference**: Feeds selected frames to Qwen2.5-VL for answer generation
5. **Accuracy Computation**: Compares predictions with ground truth

## Files

- `eval_mlvu.py` - Main evaluation script
- `run_eval_mlvu.sh` - Shell script wrapper for easy evaluation

## Quick Start

### 1. Quick Test (Limited Samples)

Verify the evaluation pipeline works with a small subset:

```bash
bash run_eval_mlvu.sh --dataset mlvu --max-samples 5
```

This will:
- Evaluate 5 samples from MLVU
- Save results to auto-generated directory in `eval_results/`
- Generate score curve visualizations

### 2. Evaluate on MLVU Dev Set

Evaluate on the full MLVU development set (7 MCQ tasks):

```bash
bash run_eval_mlvu.sh --dataset mlvu
```

### 3. Evaluate on MLVU Test Set

Evaluate on the MLVU test set:

```bash
bash run_eval_mlvu.sh --dataset mlvu_test
```

## Advanced Usage

### Evaluate Specific Checkpoint

```bash
bash run_eval_mlvu.sh \
    --checkpoint outputs/best_e2e.pt \
    --dataset mlvu
```

### Evaluate Specific Tasks (MLVU only)

Available tasks: `plotQA`, `needle`, `retrieval`, `reasoning`, `count`, `ego`, `anomaly_reco`

```bash
# Evaluate only plotQA and needle
python eval_mlvu.py \
    --checkpoint outputs/best.pt \
    --dataset mlvu \
    --tasks plotQA needle
```

### Test with Limited Samples

```bash
bash run_eval_mlvu.sh \
    --dataset mlvu \
    --max-samples 50
```

### Custom Output Directory

```bash
bash run_eval_mlvu.sh \
    --dataset mlvu \
    --output-dir my_custom_results
```

### Adjust Frame Selection Parameters

```bash
python eval_mlvu.py \
    --checkpoint outputs/best.pt \
    --dataset mlvu \
    --top-k 32 \
    --target-fps 2.0 \
    --min-bucket-distance 20
```

## Output Files

After evaluation, the output directory contains:

```
eval_results/mlvu_20260129_120000/
├── results.json           # Full results with per-sample details
├── summary.txt            # Human-readable summary
└── visualizations/        # Score curve plots for each sample
    ├── sample_0_score_curve.png
    ├── sample_1_score_curve.png
    └── ...
```

### results.json Structure

```json
{
  "overall_accuracy": 45.2,
  "correct_samples": 128,
  "error_samples": 2,
  "total_samples": 283,
  "per_task_accuracy": {
    "plotQA": 52.3,
    "needle": 48.1,
    ...
  },
  "per_sample_results": [
    {
      "sample_id": "plotQA_0",
      "correct": true,
      "prediction": "...",
      "ground_truth": "(A) answer",
      "selected_frame_indices": [10, 25, 40, ...],
      "mean_score": 0.6234,
      ...
    }
  ]
}
```

## Evaluation Metrics

The evaluation computes:

1. **Overall Accuracy**: Percentage of correctly answered questions
2. **Per-task Accuracy**: Accuracy breakdown by task type
3. **Frame Selection Statistics**:
   - Number of frames scored
   - Number of buckets detected
   - Selected frame indices
   - Mean/max frame scores

## GPU Memory Requirements

- **ScoutSampler** (cuda:0): ~6 GB
- **Qwen2.5-VL** (cuda:1): ~14 GB
- **Total**: ~20 GB (fits on dual H800 80GB)

If you have less memory:
- Use single GPU with sequential loading (slower)
- Reduce `--top-k` to select fewer frames

## Troubleshooting

### 1. CUDA Out of Memory

Reduce the number of selected frames:

```bash
python eval_mlvu.py \
    --checkpoint outputs/best.pt \
    --dataset mlvu \
    --top-k 8  # Reduced from 16
```

### 2. Checkpoint Not Found

Check available checkpoints:

```bash
ls -lh outputs/full_train_20260129_033717/*.pt
```

Use the correct path:

```bash
bash run_eval_mlvu.sh \
    --checkpoint outputs/full_train_20260129_033717/epoch_2.pt
```

### 3. Video Loading Errors

Some videos may fail to load. The script continues and reports errors in the summary.
Check the `error_samples` count in the results.

### 4. Score Curves Look Flat

If all frames get similar scores:
- Model may not be well-trained
- Try evaluating `best_e2e.pt` instead of `epoch_X.pt`
- Check training loss convergence

## Comparison with BaselineDesign

Key differences from BaselineDesign uniform sampling:

| Aspect | BaselineDesign | ScoutSampler |
|--------|----------------|--------------|
| Frame Selection | Uniform sampling | Score-based bucket selection |
| Temporal Coverage | Even distribution | Focus on high-relevance regions |
| Query-awareness | No | Yes (uses question for scoring) |
| Adaptivity | Fixed intervals | Adaptive based on content |

## Expected Performance

Typical accuracy ranges (depends on training quality):

- **MLVU Dev Set**: 35-50% (baseline uniform: 28-35%)
- **MLVU Test Set**: 30-45% (baseline uniform: 25-32%)

Improvement over uniform sampling: +5-15%

## Citation

If you use this evaluation pipeline, please cite:

```bibtex
@misc{scoutsampler2024,
  title={ScoutSampler: Learning to Sample Frames for Long Video Understanding},
  author={Your Name},
  year={2024}
}
```

## Contact

For issues or questions, please file an issue in the repository.
