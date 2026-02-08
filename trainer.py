"""
Training loop and metrics for ScoutSampler.
"""

import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import warnings
warnings.filterwarnings("ignore")
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import numpy as np
from dataclasses import asdict
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Optional, Dict, Any, Tuple, List
from sklearn.metrics import roc_auc_score, average_precision_score
import time

# Wandb support
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from config import TrainConfig
from model import ScoutSampler, create_model
from dataset import BestOfNDataset, collate_fn, create_dataloaders
from losses import ScoutSamplerLoss, create_loss_function

# End-to-end evaluation
try:
    from end_to_end_eval import run_end_to_end_eval
    E2E_EVAL_AVAILABLE = True
except ImportError:
    E2E_EVAL_AVAILABLE = False
    print("Warning: end_to_end_eval module not available")


def compute_metrics(
    scores: torch.Tensor,
    labels: torch.Tensor,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute evaluation metrics.

    Metrics:
    - Pearson correlation between scores and soft labels
    - ROC-AUC (treating soft labels > 0.5 as positive)
    - Average Precision
    - Precision/Recall at threshold
    """
    scores_np = scores.numpy().flatten()
    labels_np = labels.numpy().flatten()

    # Filter out padded positions (assuming padded labels are 0)
    valid_mask = labels_np >= 0
    scores_np = scores_np[valid_mask]
    labels_np = labels_np[valid_mask]

    if len(scores_np) == 0:
        return {
            'correlation': 0.0,
            'roc_auc': 0.5,
            'avg_precision': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
        }

    # Binary labels for classification metrics
    binary_labels = (labels_np > 0.5).astype(float)

    metrics = {}

    # Pearson correlation
    if len(scores_np) > 1 and np.std(scores_np) > 0 and np.std(labels_np) > 0:
        corr = np.corrcoef(scores_np, labels_np)[0, 1]
        metrics['correlation'] = float(corr) if not np.isnan(corr) else 0.0
    else:
        metrics['correlation'] = 0.0

    # ROC-AUC
    try:
        if len(np.unique(binary_labels)) > 1:
            metrics['roc_auc'] = roc_auc_score(binary_labels, scores_np)
        else:
            metrics['roc_auc'] = 0.5
    except Exception:
        metrics['roc_auc'] = 0.5

    # Average Precision
    try:
        if len(np.unique(binary_labels)) > 1:
            metrics['avg_precision'] = average_precision_score(binary_labels, scores_np)
        else:
            metrics['avg_precision'] = 0.0
    except Exception:
        metrics['avg_precision'] = 0.0

    # Precision/Recall at threshold
    pred_positive = scores_np > threshold
    true_positive = binary_labels > 0.5

    tp = np.sum(pred_positive & true_positive)
    fp = np.sum(pred_positive & ~true_positive)
    fn = np.sum(~pred_positive & true_positive)

    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)
    f1 = 2 * precision * recall / (precision + recall + 1e-7)

    metrics['precision'] = float(precision)
    metrics['recall'] = float(recall)
    metrics['f1'] = float(f1)

    return metrics


class ScoutSamplerTrainer:
    """Trainer for ScoutSampler model."""

    def __init__(
        self,
        config: TrainConfig,
        train_loader: Optional[DataLoader] = None,
        val_loader: Optional[DataLoader] = None,
        rank: int = 0,
        local_rank: int = 0,
        world_size: int = 1,
    ):
        self.config = config
        self.rank = rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.is_distributed = world_size > 1
        self.is_main_process = rank == 0

        # Device setup
        if self.is_distributed:
            self.device = torch.device(f"cuda:{local_rank}")
        else:
            self.device = torch.device(config.device)

        # Initialize model
        self.model = create_model(config)
        self.model = self.model.to(self.device)

        # Wrap model with DDP for multi-GPU training
        if self.is_distributed:
            self.model = DDP(
                self.model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=True,  # Required: some SigLIP params may not receive gradients
            )
            self.model_unwrapped = self.model.module
            self.num_gpus = world_size  # Number of GPUs in distributed training
            if self.is_main_process:
                print(f"[Rank {rank}] DDP initialized on GPU {local_rank}, world_size={world_size}")
        else:
            self.model_unwrapped = self.model
            self.num_gpus = torch.cuda.device_count()
            print(f"GPUs available: {self.num_gpus} (using single GPU for training)")

        # Initialize loss
        self.criterion = create_loss_function(config)

        # Store or create dataloaders
        if train_loader is not None:
            self.train_loader = train_loader
            self.val_loader = None  # Disable validation for full data training
        else:
            self._init_dataloaders()

        # Initialize optimizer and scheduler
        self._init_optimizer()

        # Mixed precision
        self.scaler = GradScaler() if config.mixed_precision else None

        # Logging
        self.global_step = 0
        self.best_metric = float('inf')
        self.best_e2e_accuracy = 0.0  # Track best end-to-end accuracy

        # Create output directory (only on main process)
        self.output_dir = os.path.join(config.output_dir, config.experiment_name)
        if self.is_main_process:
            os.makedirs(self.output_dir, exist_ok=True)

        # Synchronize all processes
        if self.is_distributed:
            dist.barrier()

        # Initialize wandb (only on main process)
        self.use_wandb = config.use_wandb and WANDB_AVAILABLE and self.is_main_process
        if self.use_wandb:
            # Convert config dataclass to dictionary for wandb
            config_dict = asdict(config)
            wandb.init(
                project="scout-sampler",
                name=config.experiment_name,
                config=config_dict,
                dir=self.output_dir,
            )
            # Watch model for gradient tracking
            wandb.watch(self.model_unwrapped, log="gradients", log_freq=100)
            print("Wandb initialized successfully")
        elif config.use_wandb and not WANDB_AVAILABLE and self.is_main_process:
            print("Warning: wandb requested but not available")

        # Print model info (only on main process)
        if self.is_main_process:
            trainable, total = self.model_unwrapped.count_trainable_params()
            print(f"Trainable parameters: {trainable:,}")
            print(f"Total parameters: {total:,}")
            print(f"Trainable ratio: {trainable/total*100:.2f}%")
            if self.is_distributed:
                print(f"Distributed training on {self.world_size} GPUs")
            else:
                print(f"Single GPU training")

    def _init_dataloaders(self):
        """Initialize train dataloader only (no validation for full data training)."""
        train_loader, _ = create_dataloaders(
            self.config,
            self.model_unwrapped.processor,
            split="train",  # Only train split, use all data
            rank=self.rank,
            world_size=self.world_size,
        )
        self.train_loader = train_loader
        self.val_loader = None  # No validation

    def _init_optimizer(self):
        """Initialize optimizer and learning rate scheduler."""
        trainable_params = self.model_unwrapped.get_trainable_params()

        self.optimizer = AdamW(
            trainable_params,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        # Total training steps
        num_training_steps = (
            len(self.train_loader) * self.config.num_epochs //
            self.config.gradient_accumulation_steps
        )
        num_warmup_steps = int(num_training_steps * self.config.warmup_ratio)

        # Ensure at least 1 warmup step
        num_warmup_steps = max(1, num_warmup_steps)

        # Linear warmup + cosine decay
        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=0.1,
            total_iters=num_warmup_steps,
        )

        cosine_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, num_training_steps - num_warmup_steps),
            eta_min=1e-7,
        )

        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[num_warmup_steps],
        )

    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        loss_components = {
            'rank': 0, 'bce': 0, 'intra': 0, 'infonce': 0
        }
        num_batches = 0
        epoch_start_time = time.time()

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")

        for batch_idx, batch in enumerate(pbar):
            batch_start_time = time.time()

            # Move to device
            pixel_values = batch["pixel_values"].to(self.device)
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            soft_labels = batch["soft_labels"].to(self.device)
            frame_mask = batch["frame_mask"].to(self.device)
            frames_per_video = batch["frames_per_video"]
            winner_groups = batch["winner_groups"]
            loser_groups = batch["loser_groups"]
            frame_offsets = batch["frame_offsets"]  # List[List[int]] - actual frame indices

            # Forward pass
            with autocast(enabled=self.config.mixed_precision):
                scores = self.model(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    frames_per_video=frames_per_video,
                )

                losses = self.criterion(
                    scores=scores,
                    image_features=None,  # Not used by loss function
                    soft_labels=soft_labels,
                    winner_groups=winner_groups,
                    loser_groups=loser_groups,
                    frame_mask=frame_mask,
                    frame_offsets=frame_offsets,  # Kept for compatibility
                )

                loss = losses['total'] / self.config.gradient_accumulation_steps

            # Backward pass
            if self.scaler:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # Accumulation step
            if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                if self.scaler:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm
                    )
                    self.optimizer.step()

                self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1

            # Update metrics
            total_loss += losses['total'].item()
            for key in loss_components:
                loss_components[key] += losses[key].item()
            num_batches += 1

            batch_time = time.time() - batch_start_time

            # Logging
            if self.global_step % self.config.log_interval == 0 and self.global_step > 0:
                avg_loss = total_loss / num_batches
                avg_loss_components = {k: v / num_batches for k, v in loss_components.items()}
                current_lr = self.scheduler.get_last_lr()[0]

                pbar.set_postfix({
                    'loss': f'{avg_loss:.4f}',
                    'lr': f'{current_lr:.2e}'
                })

                # Wandb logging
                if self.use_wandb:
                    log_dict = {
                        'train/loss': avg_loss,
                        'train/lr': current_lr,
                        'train/epoch': epoch,
                        'train/batch_time': batch_time,
                        'train/samples_per_sec': self.config.batch_size / batch_time,
                    }
                    # Add loss components
                    for k, v in avg_loss_components.items():
                        log_dict[f'train/loss_{k}'] = v

                    # Add GPU memory usage
                    if torch.cuda.is_available():
                        for i in range(self.num_gpus):
                            mem_allocated = torch.cuda.memory_allocated(i) / 1024**3
                            mem_reserved = torch.cuda.memory_reserved(i) / 1024**3
                            log_dict[f'gpu{i}/memory_allocated_gb'] = mem_allocated
                            log_dict[f'gpu{i}/memory_reserved_gb'] = mem_reserved

                    wandb.log(log_dict, step=self.global_step)

            # Evaluation - DISABLED for full data training
            # if (self.val_loader is not None and
            #     self.global_step % self.config.eval_interval == 0 and
            #     self.global_step > 0):
            #     val_metrics = self.evaluate()
            #     self.model.train()
            #
            #     if val_metrics['val_loss'] < self.best_metric:
            #         self.best_metric = val_metrics['val_loss']
            #         self.save_checkpoint('best')

            # Save checkpoint
            if self.global_step % self.config.save_interval == 0 and self.global_step > 0:
                self.save_checkpoint(f'step_{self.global_step}')

        epoch_time = time.time() - epoch_start_time
        avg_epoch_loss = total_loss / max(num_batches, 1)

        # Log epoch summary to wandb
        if self.use_wandb:
            wandb.log({
                'epoch/loss': avg_epoch_loss,
                'epoch/time_minutes': epoch_time / 60,
                'epoch/number': epoch,
            }, step=self.global_step)

        return avg_epoch_loss

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """Evaluate on validation set."""
        if self.val_loader is None:
            return {'val_loss': float('inf')}

        self.model.eval()
        total_loss = 0
        all_scores = []
        all_labels = []
        num_batches = 0

        for batch in tqdm(self.val_loader, desc="Evaluating", leave=False):
            pixel_values = batch["pixel_values"].to(self.device)
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            soft_labels = batch["soft_labels"].to(self.device)
            frame_mask = batch["frame_mask"].to(self.device)
            frames_per_video = batch["frames_per_video"]
            winner_groups = batch["winner_groups"]
            loser_groups = batch["loser_groups"]
            frame_offsets = batch["frame_offsets"]  # List[List[int]] - actual frame indices

            with autocast(enabled=self.config.mixed_precision):
                scores = self.model(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    frames_per_video=frames_per_video,
                )

                losses = self.criterion(
                    scores=scores,
                    image_features=None,  # Not used by loss function
                    soft_labels=soft_labels,
                    winner_groups=winner_groups,
                    loser_groups=loser_groups,
                    frame_mask=frame_mask,
                    frame_offsets=frame_offsets,  # Kept for compatibility
                )

            total_loss += losses['total'].item()
            num_batches += 1

            # Collect predictions for metrics
            # Mask out padded positions
            masked_scores = scores * frame_mask
            masked_labels = soft_labels * frame_mask

            all_scores.append(masked_scores.cpu())
            all_labels.append(masked_labels.cpu())

        # Synchronize losses across all processes in distributed training
        if self.is_distributed:
            total_loss_tensor = torch.tensor(total_loss, device=self.device)
            num_batches_tensor = torch.tensor(num_batches, device=self.device)

            dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(num_batches_tensor, op=dist.ReduceOp.SUM)

            avg_loss = total_loss_tensor.item() / max(num_batches_tensor.item(), 1)
        else:
            avg_loss = total_loss / max(num_batches, 1)

        # Compute additional metrics
        all_scores = torch.cat(all_scores, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        metrics = compute_metrics(all_scores, all_labels)
        metrics['val_loss'] = avg_loss

        # Print and log only on main process
        if self.is_main_process:
            print(f"\nValidation - Loss: {avg_loss:.4f}")
            print(f"  Correlation: {metrics['correlation']:.4f}")
            print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
            print(f"  F1: {metrics['f1']:.4f}")

        # Wandb logging for validation (only on main process)
        if self.use_wandb:
            wandb.log({
                'val/loss': avg_loss,
                'val/correlation': metrics['correlation'],
                'val/roc_auc': metrics['roc_auc'],
                'val/avg_precision': metrics['avg_precision'],
                'val/precision': metrics['precision'],
                'val/recall': metrics['recall'],
                'val/f1': metrics['f1'],
            }, step=self.global_step)

        return metrics

    def save_checkpoint(self, name: str):
        """Save model checkpoint (only on main process)."""
        # Save checkpoint on main process
        if self.is_main_process:
            checkpoint_path = os.path.join(self.output_dir, f'{name}.pt')

            # Save full model state for easier loading (use unwrapped model to avoid DDP wrapper)
            model_state = self.model_unwrapped.state_dict()
            state_dict = {}
            for k, v in model_state.items():
                # Save trainable parameters and fusion/score_head
                if 'fusion' in k or 'score_head' in k:
                    state_dict[k] = v

            torch.save({
                'model_state_dict': model_state,  # Save full state
                'trainable_state_dict': state_dict,  # Also save trainable only
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
                'global_step': self.global_step,
                'best_metric': self.best_metric,
                'config': self.config.__dict__,
            }, checkpoint_path)

            print(f"Saved checkpoint: {checkpoint_path}")

            # Log checkpoint to wandb
            if self.use_wandb and name == 'best':
                wandb.save(checkpoint_path)

        # CRITICAL: Synchronize ALL processes after checkpoint save
        # This ensures rank 1 waits for rank 0 to finish saving before proceeding
        if self.is_distributed:
            dist.barrier()

    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(
            checkpoint_path,
            map_location=f'cuda:{self.local_rank}' if self.is_distributed else self.device
        )

        model_state = checkpoint['model_state_dict']

        # Handle DDP 'module.' prefix: add or remove as needed
        if self.is_distributed and not any(k.startswith('module.') for k in model_state.keys()):
            # Loading non-DDP checkpoint into DDP model: add 'module.' prefix
            model_state = {'module.' + k: v for k, v in model_state.items()}
        elif not self.is_distributed and any(k.startswith('module.') for k in model_state.keys()):
            # Loading DDP checkpoint into non-DDP model: remove 'module.' prefix
            model_state = {k.replace('module.', ''): v for k, v in model_state.items()}

        self.model.load_state_dict(model_state)
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.global_step = checkpoint['global_step']
        self.best_metric = checkpoint['best_metric']

        if self.is_main_process:
            print(f"Loaded checkpoint from: {checkpoint_path}")
            print(f"  Global step: {self.global_step}")
            print(f"  Best metric: {self.best_metric:.4f}")

    def train(self):
        """Full training loop."""
        if self.is_main_process:
            print(f"\nStarting training for {self.config.num_epochs} epochs...")
            print(f"Output directory: {self.output_dir}")

        # ========================================
        # INITIAL EVALUATION (BEFORE TRAINING) - DISABLED
        # ========================================
        # Note: Initial evaluation disabled to save time
        # Uncomment below to enable initial validation

        # if self.is_main_process:
        #     print(f"\n{'='*60}")
        #     print("INITIAL EVALUATION (Epoch 0 - Before Training)")
        #     print(f"{'='*60}")

        # # Initial validation metrics
        # if self.val_loader is not None:
        #     if self.is_main_process:
        #         print("\n[Validation Metrics]")
        #     initial_val_metrics = self.evaluate()

        # Initial end-to-end evaluation (also disabled)
        if False and self.config.enable_e2e_eval and E2E_EVAL_AVAILABLE:  # Disabled
            print(f"\n[End-to-End Evaluation]")
            try:
                # MEMORY OPTIMIZATION: Temporarily move training model to CPU
                # to free GPU memory for E2E evaluation (ScoutSampler inference needs ~20GB peak)
                if self.is_main_process:
                    print("📦 Moving training model to CPU to free GPU memory for E2E eval...")

                # Save current device
                original_device = next(self.model.parameters()).device

                # Move model to CPU and clear cache
                self.model.cpu()
                torch.cuda.empty_cache()

                if self.is_main_process:
                    print(f"✓ GPU memory cleared. Running E2E evaluation...")

                initial_e2e_accuracy = run_end_to_end_eval(
                    model=self.model_unwrapped,
                    processor=self.model_unwrapped.processor,
                    config=self.config,
                    max_eval_samples=self.config.e2e_max_eval_samples,
                    scout_device=getattr(self.config, 'scout_device', 'cuda:0'),
                    qwen_device=getattr(self.config, 'qwen_device', 'cuda:1'),
                )

                # Log initial E2E accuracy to wandb
                if self.use_wandb:
                    wandb.log({
                        'e2e_accuracy': initial_e2e_accuracy,
                        'epoch': 0,
                    })

                print(f"\n{'='*60}")
                print(f"Baseline E2E Accuracy (untrained): {initial_e2e_accuracy:.2%}")
                print(f"{'='*60}")

                # Restore model to original device
                self.model.to(original_device)
                if self.is_main_process:
                    print(f"✓ Training model restored to {original_device}")

            except Exception as e:
                # Ensure model is restored even if evaluation fails
                try:
                    if 'original_device' in locals():
                        self.model.to(original_device)
                except:
                    pass
                print(f"Warning: Initial E2E evaluation failed: {str(e)}")
                import traceback
                traceback.print_exc()

        if self.is_main_process:
            print(f"\n{'='*60}")
            print("STARTING TRAINING")
            print(f"{'='*60}")

        try:
            for epoch in range(1, self.config.num_epochs + 1):
                # Synchronize before starting new epoch
                if self.is_distributed:
                    dist.barrier()

                # Set epoch for DistributedSampler to ensure proper shuffling
                if self.is_distributed and hasattr(self.train_loader.sampler, 'set_epoch'):
                    self.train_loader.sampler.set_epoch(epoch)

                # Synchronize after setting epoch to ensure all processes are ready
                if self.is_distributed:
                    dist.barrier()

                if self.is_main_process:
                    print(f"\n{'='*50}")
                    print(f"Epoch {epoch}/{self.config.num_epochs}")
                    print(f"{'='*50}")

                train_loss = self.train_epoch(epoch)

                if self.is_main_process:
                    print(f"Train Loss: {train_loss:.4f}")

                # Synchronize all processes after epoch training
                if self.is_distributed:
                    dist.barrier()

                # End-of-epoch evaluation - DISABLED for full data training
                # if self.val_loader is not None:
                #     val_metrics = self.evaluate()

                # End-to-end evaluation (every N epochs)
                if (self.config.enable_e2e_eval and
                    E2E_EVAL_AVAILABLE and
                    epoch % self.config.e2e_eval_interval_epochs == 0):
                    print(f"\n{'='*60}")
                    print(f"Running End-to-End Evaluation (Epoch {epoch})")
                    print(f"{'='*60}")

                    try:
                        # MEMORY OPTIMIZATION: Move training model to CPU
                        if self.is_main_process:
                            print("📦 Moving training model to CPU to free GPU memory...")

                        original_device = next(self.model.parameters()).device
                        self.model.cpu()
                        torch.cuda.empty_cache()

                        if self.is_main_process:
                            print(f"✓ GPU memory cleared. Running E2E evaluation...")

                        e2e_accuracy = run_end_to_end_eval(
                            model=self.model_unwrapped,
                            processor=self.model_unwrapped.processor,
                            config=self.config,
                            max_eval_samples=self.config.e2e_max_eval_samples,
                            scout_device=getattr(self.config, 'scout_device', 'cuda:0'),
                            qwen_device=getattr(self.config, 'qwen_device', 'cuda:1'),
                        )

                        # Log to wandb
                        if self.use_wandb:
                            wandb.log({
                                'e2e_accuracy': e2e_accuracy,
                                'epoch': epoch,
                            })

                        # Save best e2e model
                        if e2e_accuracy > self.best_e2e_accuracy:
                            self.best_e2e_accuracy = e2e_accuracy
                            print(f"New best E2E accuracy: {e2e_accuracy:.2%}")
                            self.save_checkpoint('best_e2e')

                        # Restore model to GPU
                        self.model.to(original_device)
                        if self.is_main_process:
                            print(f"✓ Training model restored to {original_device}")

                    except Exception as e:
                        # Ensure model is restored even if evaluation fails
                        try:
                            if 'original_device' in locals():
                                self.model.to(original_device)
                        except:
                            pass
                        print(f"Warning: End-to-end evaluation failed: {str(e)}")
                        import traceback
                        traceback.print_exc()

                # Save epoch checkpoint every 2 epochs (with barrier inside save_checkpoint)
                if epoch % 2 == 0:
                    self.save_checkpoint(f'epoch_{epoch}')

            if self.is_main_process:
                print("\nTraining completed!")
                print(f"Best validation loss: {self.best_metric:.4f}")
                if self.config.enable_e2e_eval and E2E_EVAL_AVAILABLE:
                    print(f"Best E2E accuracy: {self.best_e2e_accuracy:.2%}")
                print(f"Checkpoints saved to: {self.output_dir}")

        finally:
            # Close wandb run (only on main process)
            if self.use_wandb:
                wandb.finish()


class OverfitTrainer(ScoutSamplerTrainer):
    """Trainer for overfitting test."""

    def __init__(self, config: TrainConfig, dataset: BestOfNDataset):
        # Create optimized dataloader for maximum throughput
        train_loader = DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,  # Use config value for parallelism
            collate_fn=collate_fn,
            pin_memory=True,  # Faster CPU->GPU transfer
            prefetch_factor=2,  # Prefetch 2 batches per worker
            persistent_workers=True if config.num_workers > 0 else False,  # Reuse workers
        )

        # Initialize parent with the train_loader, no val_loader
        super().__init__(config, train_loader=train_loader, val_loader=None)

    def train_overfit(self) -> Tuple[List[float], List[float]]:
        """
        Train on small dataset to verify model can overfit.

        Returns:
            epoch_losses: List of epoch losses
            final_scores_vs_labels: List of (scores, labels) for final predictions
        """
        print(f"\nOverfit test: {len(self.train_loader.dataset)} samples")
        print(f"Training for {self.config.num_epochs} epochs...")
        print(f"Using wandb: {self.use_wandb}")

        epoch_losses = []
        loss_components_history = []

        try:
            for epoch in range(1, self.config.num_epochs + 1):
                self.model.train()
                total_loss = 0
                loss_components = {'rank': 0, 'bce': 0, 'intra': 0, 'infonce': 0}
                num_batches = 0

                for batch in self.train_loader:
                    # Move to device
                    pixel_values = batch["pixel_values"].to(self.device)
                    input_ids = batch["input_ids"].to(self.device)
                    attention_mask = batch["attention_mask"].to(self.device)
                    soft_labels = batch["soft_labels"].to(self.device)
                    frame_mask = batch["frame_mask"].to(self.device)
                    frames_per_video = batch["frames_per_video"]
                    winner_groups = batch["winner_groups"]
                    loser_groups = batch["loser_groups"]
                    frame_offsets = batch["frame_offsets"]  # List[List[int]] - actual frame indices

                    # Forward pass
                    self.optimizer.zero_grad()

                    with autocast(enabled=self.config.mixed_precision):
                        scores = self.model(
                            pixel_values=pixel_values,
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            frames_per_video=frames_per_video,
                        )

                        losses = self.criterion(
                            scores=scores,
                            image_features=None,  # Not used by loss function
                            soft_labels=soft_labels,
                            winner_groups=winner_groups,
                            loser_groups=loser_groups,
                            frame_mask=frame_mask,
                            frame_offsets=frame_offsets,  # Kept for compatibility
                        )

                        loss = losses['total']

                    # Backward pass
                    if self.scaler:
                        self.scaler.scale(loss).backward()
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        loss.backward()
                        self.optimizer.step()

                    total_loss += loss.item()
                    for key in loss_components:
                        loss_components[key] += losses[key].item()
                    num_batches += 1

                avg_loss = total_loss / max(num_batches, 1)
                avg_loss_components = {k: v / max(num_batches, 1) for k, v in loss_components.items()}
                epoch_losses.append(avg_loss)
                loss_components_history.append(avg_loss_components)

                # Wandb logging
                if self.use_wandb:
                    log_dict = {
                        'overfit/loss': avg_loss,
                        'overfit/epoch': epoch,
                    }
                    for k, v in avg_loss_components.items():
                        log_dict[f'overfit/loss_{k}'] = v

                    # Add GPU memory usage
                    if torch.cuda.is_available():
                        for i in range(self.num_gpus):
                            mem_allocated = torch.cuda.memory_allocated(i) / 1024**3
                            log_dict[f'gpu{i}/memory_allocated_gb'] = mem_allocated

                    wandb.log(log_dict, step=epoch)

                if epoch % self.config.log_interval == 0 or epoch == 1:
                    print(f"Epoch {epoch:3d}/{self.config.num_epochs} | Loss: {avg_loss:.6f} | "
                          f"rank: {avg_loss_components['rank']:.4f} | "
                          f"intra: {avg_loss_components['intra']:.4f} | "
                          f"infonce: {avg_loss_components['infonce']:.4f}")

            # Final evaluation on training data
            print("\n" + "="*50)
            print("Final predictions vs labels:")
            print("="*50)

            self.model.eval()
            final_correlations = []
            with torch.no_grad():
                for batch in self.train_loader:
                    pixel_values = batch["pixel_values"].to(self.device)
                    input_ids = batch["input_ids"].to(self.device)
                    attention_mask = batch["attention_mask"].to(self.device)
                    soft_labels = batch["soft_labels"]
                    frame_mask = batch["frame_mask"]
                    frames_per_video = batch["frames_per_video"]

                    scores = self.model(
                        pixel_values=pixel_values,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        frames_per_video=frames_per_video,
                    )

                    # Compare scores vs labels
                    scores_cpu = scores.cpu()
                    for i in range(scores_cpu.shape[0]):
                        valid_len = int(frame_mask[i].sum().item())
                        pred = scores_cpu[i, :valid_len].numpy()
                        label = soft_labels[i, :valid_len].numpy()

                        # Compute correlation
                        if len(pred) > 1 and np.std(pred) > 0 and np.std(label) > 0:
                            corr = np.corrcoef(pred, label)[0, 1]
                        else:
                            corr = 0.0

                        final_correlations.append(corr)
                        print(f"Sample {i}: Correlation = {corr:.4f}")
                        print(f"  Pred  range: [{pred.min():.3f}, {pred.max():.3f}]")
                        print(f"  Label range: [{label.min():.3f}, {label.max():.3f}]")

            # Log final results to wandb
            if self.use_wandb and final_correlations:
                wandb.log({
                    'overfit/final_avg_correlation': np.mean(final_correlations),
                    'overfit/final_loss': epoch_losses[-1] if epoch_losses else 0,
                })

            return epoch_losses

        finally:
            # Close wandb run
            if self.use_wandb:
                wandb.finish()


if __name__ == "__main__":
    # Quick test
    from config import TrainConfig

    config = TrainConfig(
        batch_size=1,
        num_epochs=2,
        log_interval=1,
        eval_interval=10,
        save_interval=100,
    )

    # Note: This requires actual data to run
    print("Trainer module loaded successfully.")
    print("Run train.py or overfit_test.py to start training.")
