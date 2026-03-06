"""
Main training script for ScoutSampler.

Usage:
    python train.py --experiment_name my_experiment
    python train.py --batch_size 2 --num_epochs 20 --learning_rate 1e-5
"""

import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import warnings
warnings.filterwarnings("ignore", message=".*torch_dtype.*is deprecated.*")
warnings.filterwarnings("ignore", message=".*device_map keys do not match.*")
warnings.filterwarnings("ignore", message=".*slow image processor.*")

import argparse
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import random
import numpy as np

from config import TrainConfig
from trainer import ScoutSamplerTrainer
from torch.utils.data import DataLoader
from dataset import collate_fn


def set_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_distributed():
    """
    Initialize distributed environment for DDP training.
    Environment variables are set by torchrun:
    - RANK: Global rank across all processes
    - LOCAL_RANK: Rank on current node
    - WORLD_SIZE: Total number of processes
    """
    rank = int(os.environ.get('RANK', 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))

    if world_size > 1:
        dist.init_process_group(backend='nccl', init_method='env://')
        torch.cuda.set_device(local_rank)
        print(f"[Rank {rank}] Initialized DDP: local_rank={local_rank}, world_size={world_size}")
    else:
        print("Single GPU training (no DDP)")

    return rank, local_rank, world_size


def cleanup_distributed():
    """Cleanup distributed environment."""
    if dist.is_initialized():
        dist.destroy_process_group()
        print("Distributed process group destroyed")


def main():
    parser = argparse.ArgumentParser(description="Train ScoutSampler")

    # Model configuration
    parser.add_argument(
        "--num_trainable_layers",
        type=int,
        default=1,
        help="Number of layers to fine-tune (default: 1)"
    )
    parser.add_argument(
        "--fusion_method",
        type=str,
        default="cross_attention",
        choices=["cross_attention", "concat", "hadamard"],
        help="Feature fusion method"
    )

    # Data configuration
    parser.add_argument(
        "--target_fps",
        type=float,
        default=1.0,
        help="Target FPS for frame sampling"
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=64,
        help="Maximum frames per video"
    )
    parser.add_argument(
        "--gaussian_sigma",
        type=float,
        default=2.0,
        help="Sigma for Gaussian smoothing of soft labels"
    )

    # Training configuration
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="Batch size"
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=20,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-5,
        help="Learning rate"
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=8,
        help="Gradient accumulation steps"
    )

    # Loss weights
    parser.add_argument(
        "--lambda_rank",
        type=float,
        default=0.8,
        help="Weight for Top-k MIL ranking loss"
    )
    parser.add_argument(
        "--lambda_bce",
        type=float,
        default=0.1,
        help="Weight for soft label BCE loss"
    )
    parser.add_argument(
        "--lambda_intra",
        type=float,
        default=0.5,
        help="Weight for intra-bag variance loss"
    )

    # Logging and output
    parser.add_argument(
        "--experiment_name",
        type=str,
        default="scout_sampler_v1",
        help="Experiment name for output directory"
    )
    parser.add_argument(
        "--log_interval",
        type=int,
        default=10,
        help="Log every N steps"
    )
    parser.add_argument(
        "--eval_interval",
        type=int,
        default=100,
        help="Evaluate every N steps"
    )
    parser.add_argument(
        "--save_interval",
        type=int,
        default=500,
        help="Save checkpoint every N steps"
    )

    # Hardware
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of data loader workers"
    )
    parser.add_argument(
        "--no_mixed_precision",
        action="store_true",
        help="Disable mixed precision training"
    )

    # Data loading mode
    parser.add_argument(
        "--use_preprocessed_frames",
        action="store_true",
        help="Use preprocessed JPG frames instead of video decoding (faster but requires pre-extracted frames)"
    )

    # Evaluation
    parser.add_argument(
        "--no_e2e_eval",
        action="store_true",
        help="Disable end-to-end evaluation during training"
    )
    parser.add_argument(
        "--skip_initial_e2e_eval",
        action="store_true",
        help="Skip end-to-end evaluation at epoch 0 (before training)"
    )

    # Logging
    parser.add_argument(
        "--use_wandb",
        action="store_true",
        help="Enable Wandb logging"
    )

    # Task selection
    parser.add_argument(
        "--tasks", nargs="+", default=None,
        help="Tasks to train on (e.g. ego plotQA). Default: all registered tasks."
    )

    # Resume training
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )

    # Seed
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )

    args = parser.parse_args()

    # Set seed
    set_seed(args.seed)

    # Initialize distributed training
    rank, local_rank, world_size = setup_distributed()
    is_main_process = (rank == 0)

    # Create config
    config = TrainConfig(
        num_trainable_layers=args.num_trainable_layers,
        fusion_method=args.fusion_method,
        target_fps=args.target_fps,
        max_frames=args.max_frames,
        gaussian_sigma=args.gaussian_sigma,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        lambda_rank=args.lambda_rank,
        lambda_bce=args.lambda_bce,
        lambda_intra=args.lambda_intra,
        experiment_name=args.experiment_name,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        device=args.device,
        num_workers=args.num_workers,
        mixed_precision=not args.no_mixed_precision,
        use_preprocessed_frames=args.use_preprocessed_frames,
        enable_e2e_eval=not args.no_e2e_eval,
        skip_initial_e2e_eval=args.skip_initial_e2e_eval,
        use_wandb=args.use_wandb,
        tasks=args.tasks,
    )

    # Print configuration (only on main process)
    if is_main_process:
        print("="*60)
        print("ScoutSampler Training")
        print("="*60)
        print(f"Experiment: {config.experiment_name}")
        print(f"Device: {config.device}")
        print(f"Mixed precision: {config.mixed_precision}")
        print(f"Distributed: {'Yes' if world_size > 1 else 'No'}")
        if world_size > 1:
            print(f"  World size: {world_size}")
            print(f"  Per-GPU batch size: {config.batch_size}")
            print(f"  Global batch size: {config.batch_size * world_size}")
        print("-"*60)
        print("Tasks:")
        if config.tasks:
            print(f"  Selected: {config.tasks}")
        else:
            from config import TASK_REGISTRY
            print(f"  All registered: {list(TASK_REGISTRY.keys())}")
        for p in config.get_task_jsonl_paths():
            print(f"  - {p}")
        print("-"*60)
        print("Model:")
        print(f"  Trainable layers: {config.num_trainable_layers}")
        print(f"  Fusion method: {config.fusion_method}")
        print("-"*60)
        print("Training:")
        print(f"  Batch size: {config.batch_size}")
        print(f"  Gradient accumulation: {config.gradient_accumulation_steps}")
        print(f"  Effective batch size: {config.batch_size * config.gradient_accumulation_steps * world_size}")
        print(f"  Learning rate: {config.learning_rate}")
        print(f"  Epochs: {config.num_epochs}")
        print("-"*60)
        print("Loss weights:")
        print(f"  Top-k MIL Ranking: {config.lambda_rank}")
        print(f"  Soft label BCE: {config.lambda_bce}")
        print(f"  Intra-bag variance: {config.lambda_intra}")
        print("="*60)

    # Initialize trainer with distributed parameters
    trainer = ScoutSamplerTrainer(
        config,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
    )

    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Start training
    try:
        trainer.train()

        if is_main_process:
            print("\nTraining completed!")
            print(f"Best model saved to: {trainer.output_dir}/best.pt")
    finally:
        # Cleanup distributed environment
        cleanup_distributed()


if __name__ == "__main__":
    main()
