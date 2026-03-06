#!/usr/bin/env python3
"""
MLVU Benchmark Evaluation for ScoutSampler

Evaluates trained ScoutSampler models on MLVU and MLVU_test benchmarks.
Uses the same evaluation protocol as BaselineDesign but with ScoutSampler
for frame selection instead of uniform sampling.

Usage:
    # Evaluate on MLVU dev set
    python eval_mlvu.py \
        --checkpoint outputs/full_train_20260129_033717/epoch_2.pt \
        --dataset mlvu \
        --output-dir eval_results/mlvu

    # Evaluate on MLVU test set
    python eval_mlvu.py \
        --checkpoint outputs/full_train_20260129_033717/epoch_2.pt \
        --dataset mlvu_test \
        --output-dir eval_results/mlvu_test

    # Evaluate with specific tasks
    python eval_mlvu.py \
        --checkpoint outputs/best.pt \
        --dataset mlvu \
        --tasks plotQA needle \
        --max-samples 50
"""

import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import sys
import argparse
import json
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from typing import Dict, List, Optional, Any
import warnings
warnings.filterwarnings("ignore")


def convert_to_serializable(obj):
    """
    Recursively convert numpy types to Python native types for JSON serialization.

    Args:
        obj: Object to convert (can be dict, list, numpy types, etc.)

    Returns:
        JSON-serializable version of obj
    """
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_to_serializable(item) for item in obj)
    else:
        return obj

# Add BaselineDesign to path for dataset loaders
baseline_dir = "/jiangwenjia/LongVideo/BaselineDesign"
if baseline_dir not in sys.path:
    sys.path.insert(0, baseline_dir)

from mlvu_dataset import MLVUDataset
from mlvu_test_dataset import MLVUTestDataset
from experiment_config import MLVU_MCQ_TASKS

# Local imports
from config import TrainConfig
from model import create_model
from end_to_end_eval import (
    EndToEndEvaluator,
    extract_answer_option,
    build_mcq_conversation,
)


class ScoutSamplerEvaluator:
    """
    Evaluator for ScoutSampler on MLVU benchmarks.

    Uses ScoutSampler to score and select frames, then evaluates with Qwen2.5-VL.
    """

    def __init__(
        self,
        checkpoint_path: str,
        config: Optional[TrainConfig] = None,
        scout_device: str = "cuda:0",
        qwen_device: str = "cuda:1",
        top_k_buckets: int = 16,
        target_fps: float = 1.0,
        min_bucket_distance: int = 10,
    ):
        """
        Args:
            checkpoint_path: Path to trained ScoutSampler checkpoint
            config: TrainConfig (uses default if not provided)
            scout_device: Device for ScoutSampler
            qwen_device: Device for Qwen2.5-VL
            top_k_buckets: Number of buckets to select
            target_fps: FPS for frame extraction
            min_bucket_distance: Minimum frames between buckets
        """
        self.config = config or TrainConfig()
        self.scout_device = torch.device(scout_device if torch.cuda.is_available() else "cpu")
        self.qwen_device = torch.device(qwen_device if torch.cuda.is_available() else "cpu")

        print(f"{'='*70}")
        print(f"ScoutSampler MLVU Evaluator")
        print(f"{'='*70}")
        print(f"Checkpoint: {checkpoint_path}")
        print(f"Scout device: {self.scout_device}")
        print(f"Qwen device: {self.qwen_device}")
        print(f"Top-k buckets: {top_k_buckets}")
        print(f"Target FPS: {target_fps}")
        print(f"{'='*70}\n")

        # Load ScoutSampler model
        print("Loading ScoutSampler model...")
        self.model = create_model(self.config)

        checkpoint = torch.load(checkpoint_path, map_location=self.scout_device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"  Loaded from epoch {checkpoint.get('epoch', 'unknown')}")
        else:
            self.model.load_state_dict(checkpoint)

        self.model = self.model.to(self.scout_device)
        self.model.eval()
        print(f"  ScoutSampler loaded on {self.scout_device}")

        # Get processor from model
        self.processor = self.model.processor

        # Initialize E2E evaluator
        print("\nInitializing end-to-end evaluator...")
        self.evaluator = EndToEndEvaluator(
            scout_sampler_model=self.model,
            scout_processor=self.processor,
            qwen_model_path=self.config.qwen_model_path,
            scout_device=str(self.scout_device),
            qwen_device=str(self.qwen_device),
            top_k_buckets=top_k_buckets,
            target_fps=target_fps,
            min_bucket_distance=min_bucket_distance,
            query_template=self.config.query_template,
        )

        print("\nInitialization complete!")

    def evaluate_sample(
        self,
        sample: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Evaluate a single MLVU sample.

        Args:
            sample: Sample dict with keys:
                - video_path: Path to video
                - question: Question text
                - candidates: List of answer options
                - answer: Ground truth answer
                - formatted_question: Question with options
                - formatted_answer: Answer with letter

        Returns:
            result: Dict with evaluation results
        """
        video_path = sample['video_path']
        question = sample['question']
        candidates = sample['candidates']
        ground_truth = sample['answer']

        # Use E2E evaluator (handles frame extraction, scoring, selection, inference)
        result = self.evaluator.evaluate_single_sample(
            video_path=video_path,
            question=question,
            candidates=candidates,
            ground_truth=ground_truth,
            winner_frames=None,  # No winner frames for MLVU
        )

        # Add sample metadata
        result['sample_id'] = sample.get('sample_id', 'unknown')
        result['task_type'] = sample.get('task_type', 'unknown')
        result['video_filename'] = sample.get('video_filename', '')

        return result

    def evaluate_dataset(
        self,
        dataset,
        output_dir: str,
        max_samples: Optional[int] = None,
        save_visualizations: bool = True,
    ) -> Dict[str, Any]:
        """
        Evaluate entire dataset.

        Args:
            dataset: MLVUDataset or MLVUTestDataset
            output_dir: Directory to save results
            max_samples: Limit number of samples (for testing)
            save_visualizations: Whether to save score curve plots

        Returns:
            results: Dict with aggregated metrics
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Limit samples if specified
        num_samples = len(dataset) if max_samples is None else min(max_samples, len(dataset))

        print(f"\n{'='*70}")
        print(f"Evaluating {num_samples} samples from dataset")
        print(f"Output directory: {output_dir}")
        print(f"{'='*70}\n")

        # Results collection
        per_sample_results = []
        per_task_results = {}
        correct_count = 0
        error_count = 0

        # Create visualization directory
        if save_visualizations:
            vis_dir = output_dir / "visualizations"
            vis_dir.mkdir(exist_ok=True)

        # Evaluate each sample
        for idx in tqdm(range(num_samples), desc="Evaluating"):
            sample = dataset[idx]

            # Evaluate
            result = self.evaluate_sample(sample)

            # Count results
            if result.get('error'):
                error_count += 1
            elif result.get('correct'):
                correct_count += 1

            # Per-task tracking
            task_type = result.get('task_type', 'unknown')
            if task_type not in per_task_results:
                per_task_results[task_type] = {
                    'correct': 0,
                    'total': 0,
                }
            per_task_results[task_type]['total'] += 1
            if result.get('correct'):
                per_task_results[task_type]['correct'] += 1

            # Save visualization
            if save_visualizations and 'score_curve_fig' in result and result['score_curve_fig'] is not None:
                fig = result['score_curve_fig']
                fig_path = vis_dir / f"{result['sample_id']}_score_curve.png"
                fig.savefig(fig_path, dpi=150, bbox_inches='tight')
                import matplotlib.pyplot as plt
                plt.close(fig)

            # Remove figure from result before saving (too large)
            if 'score_curve_fig' in result:
                del result['score_curve_fig']

            per_sample_results.append(result)

        # Compute overall accuracy
        overall_accuracy = correct_count / num_samples * 100 if num_samples > 0 else 0.0

        # Compute per-task accuracy
        per_task_accuracy = {}
        for task, counts in per_task_results.items():
            per_task_accuracy[task] = counts['correct'] / counts['total'] * 100 if counts['total'] > 0 else 0.0

        # Save results
        results = {
            'overall_accuracy': overall_accuracy,
            'correct_samples': correct_count,
            'error_samples': error_count,
            'total_samples': num_samples,
            'per_task_accuracy': per_task_accuracy,
            'per_task_counts': per_task_results,
            'per_sample_results': per_sample_results,
            'config': {
                'top_k_buckets': self.evaluator.top_k_buckets,
                'target_fps': self.evaluator.target_fps,
                'min_bucket_distance': self.evaluator.min_bucket_distance,
                'scout_device': str(self.scout_device),
                'qwen_device': str(self.qwen_device),
            }
        }

        # Convert numpy types to Python native types for JSON serialization
        results_serializable = convert_to_serializable(results)

        # Save results to JSON
        results_path = output_dir / "results.json"
        with open(results_path, 'w') as f:
            json.dump(results_serializable, f, indent=2)
        print(f"\nSaved results to: {results_path}")

        # Save summary
        summary_path = output_dir / "summary.txt"
        with open(summary_path, 'w') as f:
            f.write("="*70 + "\n")
            f.write("MLVU Evaluation Summary\n")
            f.write("="*70 + "\n\n")
            f.write(f"Overall Accuracy: {overall_accuracy:.2f}% ({correct_count}/{num_samples})\n")
            if error_count > 0:
                f.write(f"Errors: {error_count}\n")
            f.write("\nPer-task Accuracy:\n")
            for task, acc in sorted(per_task_accuracy.items()):
                counts = per_task_results[task]
                f.write(f"  {task}: {acc:.2f}% ({counts['correct']}/{counts['total']})\n")
            f.write("\n" + "="*70 + "\n")
        print(f"Saved summary to: {summary_path}")

        return results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate ScoutSampler on MLVU benchmarks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Required arguments
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained ScoutSampler checkpoint"
    )

    # Dataset selection
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["mlvu", "mlvu_test"],
        default="mlvu",
        help="Dataset to evaluate on (default: mlvu)"
    )

    parser.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        choices=list(MLVU_MCQ_TASKS.keys()),
        help="Specific tasks to evaluate (default: all tasks). Only for MLVU dataset."
    )

    # GPU settings
    parser.add_argument(
        "--scout-device",
        type=str,
        default="cuda:0",
        help="Device for ScoutSampler (default: cuda:0)"
    )

    parser.add_argument(
        "--qwen-device",
        type=str,
        default="cuda:1",
        help="Device for Qwen2.5-VL (default: cuda:1)"
    )

    # Frame selection settings
    parser.add_argument(
        "--top-k",
        type=int,
        default=16,
        help="Number of buckets to select (default: 16)"
    )

    parser.add_argument(
        "--target-fps",
        type=float,
        default=1.0,
        help="Target FPS for frame extraction (default: 1.0)"
    )

    parser.add_argument(
        "--min-bucket-distance",
        type=int,
        default=10,
        help="Minimum frames between buckets (default: 10)"
    )

    # Output settings
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for results (default: eval_results/<dataset>_<timestamp>)"
    )

    parser.add_argument(
        "--no-visualizations",
        action="store_true",
        help="Disable saving score curve visualizations"
    )

    # Debugging options
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limit number of samples for testing"
    )
    parser.add_argument(
        "--start-idx",
        type=int,
        default=0,
        help="Start index into dataset (for parallel evaluation across GPUs)"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Create output directory
    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = f"eval_results/{args.dataset}_{timestamp}"

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    print(f"\nLoading {args.dataset.upper()} dataset...")
    if args.dataset == "mlvu":
        dataset = MLVUDataset(
            json_dir="/jiangwenjia/data/MLVU/MLVU/json",
            video_dir="/jiangwenjia/data/MLVU/MLVU/video",
            tasks=args.tasks,
        )
    elif args.dataset == "mlvu_test":
        dataset = MLVUTestDataset(
            max_samples=args.max_samples,
        )
        # Filter by tasks if specified
        if args.tasks is not None:
            original_size = len(dataset.data_list)
            dataset.data_list = [s for s in dataset.data_list if s['task_type'] in args.tasks]
            print(f"Filtered dataset: {len(dataset.data_list)}/{original_size} samples (tasks: {args.tasks})")
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    print(dataset)

    # Slice dataset for parallel evaluation
    if args.start_idx > 0:
        if hasattr(dataset, 'data_list'):
            dataset.data_list = dataset.data_list[args.start_idx:]
            print(f"Parallel shard: starting from index {args.start_idx}, {len(dataset.data_list)} samples remaining")

    # Initialize evaluator
    evaluator = ScoutSamplerEvaluator(
        checkpoint_path=args.checkpoint,
        scout_device=args.scout_device,
        qwen_device=args.qwen_device,
        top_k_buckets=args.top_k,
        target_fps=args.target_fps,
        min_bucket_distance=args.min_bucket_distance,
    )

    # Run evaluation
    results = evaluator.evaluate_dataset(
        dataset=dataset,
        output_dir=str(output_dir),
        max_samples=args.max_samples,
        save_visualizations=not args.no_visualizations,
    )

    # Print summary
    print(f"\n{'='*70}")
    print(f"Evaluation Complete")
    print(f"{'='*70}")
    print(f"Overall Accuracy: {results['overall_accuracy']:.2f}% "
          f"({results['correct_samples']}/{results['total_samples']})")
    if results['error_samples'] > 0:
        print(f"Errors: {results['error_samples']}")
    print(f"\nPer-task Accuracy:")
    for task, acc in sorted(results['per_task_accuracy'].items()):
        counts = results['per_task_counts'][task]
        print(f"  {task}: {acc:.2f}% ({counts['correct']}/{counts['total']})")
    print(f"\nResults saved to: {output_dir}")
    print(f"{'='*70}\n")

    return results


if __name__ == "__main__":
    main()
