"""
Training configuration for ScoutSampler.
"""

from dataclasses import dataclass, field
from typing import List, Optional


# Task registry: maps task name to JSONL path
TASK_REGISTRY = {
    "ego": "/jiangwenjia/LongVideo/DatasetCreate1/output/ego_full_dev/results.jsonl",
    "plotQA": "/jiangwenjia/LongVideo/DatasetCreate1/output/plotQA_full_dev/results_full.jsonl",
}


@dataclass
class TrainConfig:
    """Training configuration for ScoutSampler model."""

    # Model configuration
    siglip_path: str = "/jiangwenjia/model/SigLIP2/siglip2-so400m-patch16-512"
    num_trainable_layers: int = 3  # Unfreeze last 3 layers of SigLIP for better task adaptation
    hidden_dim: int = 1152  # SigLIP2-so400m hidden size
    fusion_method: str = "cross_attention"  # "cross_attention", "concat", or "hadamard"
    dropout: float = 0.1

    # Data configuration
    jsonl_path: str = "/jiangwenjia/LongVideo/DatasetCreate1/output/ego_full_dev/results.jsonl"
    video_root: str = "/jiangwenjia/data/MLVU/MLVU"
    target_fps: float = 1.0  # Frame sampling rate
    max_frames: int = 16  # Maximum frames per video (reduced to 16 to fit in GPU memory with gradient checkpointing)
    gaussian_sigma: float = 2.0  # Sigma for Gaussian smoothing of soft labels
    neighbor_range: int = 5  # Include +-N frames around BoN offsets
    train_ratio: float = 1.0  # Use all data for training (no validation split)

    # Training configuration - Optimized for H800 (80GB)
    batch_size: int = 16  # Increased 8x for better GPU utilization
    num_epochs: int = 20
    learning_rate: float = 3e-5  # Scaled up with batch size
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    gradient_accumulation_steps: int = 2  # Effective batch = 16*2 = 32
    max_grad_norm: float = 1.0

    # Loss weights
    lambda_rank: float = 0.8  # Weight for Top-k MIL ranking loss (inter-bag: winner/loser separation)
    lambda_bce: float = 0.1  # Weight for soft label BCE loss (REDUCED to avoid overfitting hard labels)
    lambda_intra: float = 0.5  # Weight for intra-bag variance loss (force diversity within winner bags)
    lambda_infonce: float = 0.0  # Weight for InfoNCE contrastive loss (DISABLED)
    mil_gamma: float = 0.5  # Margin for MIL ranking loss
    mil_topk_ratio: float = 0.15  # Top-k ratio for MIL ranking (0.15 = use top 15% frames)
    mil_temperature: float = 0.1  # Temperature for MIL similarity computation
    infonce_temperature: float = 0.1  # Temperature for InfoNCE loss
    bce_winner_label: float = 0.9  # Target label for winner frames in BCE loss (soft label)
    bce_loser_label: float = 0.1  # Target label for loser frames in BCE loss (soft label)

    # Intra-bag variance loss parameters (解决双盲噪声问题)
    intra_margin: float = 0.3  # Minimum gap required between top-k and bottom-k within winner bags
    intra_topk_ratio: float = 0.2  # Ratio of frames to consider as "high-relevance" (top 20%)
    intra_bottomk_ratio: float = 0.2  # Ratio of frames to consider as "low-relevance" (bottom 20%)

    # Hardware configuration - Optimized for performance
    device: str = "cuda"
    mixed_precision: bool = False  # IMPORTANT: Must be False! BCE loss is unsafe with autocast
    num_workers: int = 8  # Multi-worker loading (PyAV is CPU-based, safe for both video decode and preprocessed modes)

    # Preprocessed frames configuration (10-20x faster than video decoding)
    use_preprocessed_frames: bool = False  # Use preprocessed JPG frames instead of video decoding (default: off)
    preprocessed_frames_root: str = "/jiangwenjia/LongVideo/DatasetCreate1/output/video_frames"  # Root dir for preprocessed frames

    # Multi-GPU evaluation configuration (to avoid OOM)
    scout_device: str = "cuda:0"  # Device for ScoutSampler during E2E eval
    qwen_device: str = "cuda:1"   # Device for Qwen2.5-VL during E2E eval

    # Logging configuration
    log_interval: int = 10  # Log every N steps
    eval_interval: int = 100  # Evaluate every N steps
    save_interval: int = 500  # Save checkpoint every N steps
    output_dir: str = "/jiangwenjia/LongVideo/TrainSampler1/outputs"
    experiment_name: str = "scout_sampler_v1"
    use_wandb: bool = True  # Enable wandb logging

    # Task selection
    tasks: Optional[List[str]] = None  # Tasks to train on (None = all registered tasks)

    # Query template
    query_template: str = "The current frame contains content related to: {query}"

    # End-to-end evaluation configuration
    enable_e2e_eval: bool = True  # Enable end-to-end LLM-based evaluation
    skip_initial_e2e_eval: bool = False  # Run E2E eval at epoch 0 (before training starts)
    e2e_eval_interval_epochs: int = 2  # Run end-to-end eval every N epochs
    e2e_max_eval_samples: Optional[int] = None  # Max samples for e2e eval (None = all validation samples)
    e2e_top_k: int = 16  # Number of buckets to select for LLM inference
    e2e_min_bucket_distance: int = 10  # Minimum frames between bucket peaks
    qwen_model_path: str = "/jiangwenjia/model/Qwen/Qwen2.5-VL-7B-Instruct"  # Qwen2.5-VL model path

    def __post_init__(self):
        """Validate configuration."""
        assert self.num_trainable_layers >= 0, "num_trainable_layers must be >= 0"
        assert self.batch_size > 0, "batch_size must be > 0"
        assert self.learning_rate > 0, "learning_rate must be > 0"
        assert self.gaussian_sigma > 0, "gaussian_sigma must be > 0"
        assert 0 < self.train_ratio <= 1, "train_ratio must be in (0, 1], use 1.0 for no validation split"

    def get_task_jsonl_paths(self) -> List[str]:
        """Return JSONL paths based on tasks field. None = all registered tasks."""
        if self.tasks is None:
            return list(TASK_REGISTRY.values())
        paths = []
        for task in self.tasks:
            if task not in TASK_REGISTRY:
                raise ValueError(f"Unknown task: {task}. Available: {list(TASK_REGISTRY.keys())}")
            paths.append(TASK_REGISTRY[task])
        return paths


@dataclass
class OverfitConfig(TrainConfig):
    """Configuration for overfitting test - Optimized for speed."""

    batch_size: int = 8  # Reduced to 8 for more stable gradients with 3 trainable layers
    num_epochs: int = 100  # Test with 100 epochs
    learning_rate: float = 5e-5  # Slightly higher LR for faster convergence
    log_interval: int = 1
    eval_interval: int = 10
    gradient_accumulation_steps: int = 1  # No accumulation needed
    use_wandb: bool = True  # Enable wandb to track GPU usage
    max_samples: int = 20  # Number of samples for overfitting test

    # E2E eval optimization - reduce frequency to speed up training
    e2e_eval_interval_epochs: int = 5  # Evaluate every 5 epochs
    skip_initial_e2e_eval: bool = False  # Run E2E eval at epoch 0 (baseline)
