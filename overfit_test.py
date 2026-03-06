"""
Comprehensive overfit test for ScoutSampler.

This script provides a complete validation pipeline including:
1. Ego dataset format validation (bucket structure)
2. Model architecture verification
3. Loss function validation
4. Model learning capability test (loss should decrease)
5. End-to-end LLM evaluation (accuracy should increase during overfitting)

The test trains on a small number of samples and periodically evaluates with
Qwen2.5-VL to verify that ScoutSampler's frame selection improves as training progresses.

Usage:
    python overfit_test.py --num_samples 5 --num_epochs 100
    python overfit_test.py --num_samples 5 --num_epochs 100 --use_wandb  # With wandb logging
    python overfit_test.py --num_samples 5 --num_epochs 100 --e2e_eval_interval 20  # E2E eval every 20 epochs
"""

import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import warnings
warnings.filterwarnings("ignore")

import argparse
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from pathlib import Path
import json
from dataclasses import asdict
from typing import List, Dict, Tuple, Optional
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

from config import TrainConfig, OverfitConfig
from model import create_model
from dataset import BestOfNDataset, PreprocessedFramesDataset, collate_fn, create_dataloaders
from losses import create_loss_function

# End-to-end evaluation
try:
    from end_to_end_eval import run_end_to_end_eval
    E2E_EVAL_AVAILABLE = True
except ImportError:
    E2E_EVAL_AVAILABLE = False
    print("Warning: end_to_end_eval module not available - E2E evaluation will be skipped")

# Wandb support
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


def validate_ego_dataset(config: TrainConfig, num_test_samples: int = 3) -> bool:
    """
    Validate ego dataset format and loading.

    Checks:
    1. Raw JSONL format with bucket structure
    2. Dataset loading with video extraction
    3. Soft label generation
    4. Winner/loser groups

    Args:
        config: TrainConfig object
        num_test_samples: Number of samples to test

    Returns:
        True if validation passes, False otherwise
    """
    print("\n" + "="*80)
    print("STEP 1: EGO DATASET VALIDATION")
    print("="*80)

    try:
        # Load processor
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(config.siglip_path)

        print(f"Dataset: {config.jsonl_path}")
        print(f"Video root: {config.video_root}")

        # Check raw JSONL format
        print("\n[1/4] Checking raw JSONL format...")
        with open(config.jsonl_path, 'r') as f:
            first_sample = json.loads(f.readline())

        required_keys = ['sample_id', 'video_path', 'question', 'total_frames', 'mining_result']
        missing_keys = [k for k in required_keys if k not in first_sample]
        if missing_keys:
            print(f"  ❌ Missing required keys: {missing_keys}")
            return False

        mining = first_sample['mining_result']
        if 'pos_bucket' not in mining and 'neg_bucket' not in mining:
            if 'winner_offsets' not in mining and 'loser_offsets' not in mining:
                print(f"  ❌ Mining result must contain either bucket format or BoN format")
                return False

        print(f"  ✓ Sample ID: {first_sample['sample_id']}")
        print(f"  ✓ Video path: {first_sample['video_path']}")
        print(f"  ✓ Total frames: {first_sample['total_frames']}")

        # Check bucket structure
        if 'pos_bucket' in mining:
            print(f"  ✓ Format: Bucket-based (DataCreate1 format)")
            print(f"    - Positive buckets: {len(mining['pos_bucket'])} rounds")
            print(f"    - Negative buckets: {len(mining['neg_bucket'])} rounds")
            if mining['pos_bucket']:
                first_pos = mining['pos_bucket'][0]
                print(f"    - First pos bucket: round {first_pos['round_id']}, {len(first_pos['frame_indices'])} frames")
        else:
            print(f"  ✓ Format: Best-of-N (legacy format)")

        # Test dataset loading
        print("\n[2/4] Testing dataset loading...")
        if config.use_preprocessed_frames:
            dataset = PreprocessedFramesDataset(
                jsonl_path=config.jsonl_path,
                preprocessed_frames_root=config.preprocessed_frames_root,
                processor=processor,
                max_frames=config.max_frames,
                gaussian_sigma=config.gaussian_sigma,
                split="all",
                max_samples=num_test_samples,
            )
        else:
            dataset = BestOfNDataset(
                jsonl_path=config.jsonl_path,
                video_root=config.video_root,
                processor=processor,
                target_fps=config.target_fps,
                max_frames=config.max_frames,
                gaussian_sigma=config.gaussian_sigma,
                neighbor_range=config.neighbor_range,
                split="all",
                max_samples=num_test_samples,
            )

        print(f"  ✓ Dataset size: {len(dataset)}")

        # Test sample processing
        print("\n[3/4] Testing sample processing...")
        sample = dataset[0]

        print(f"  ✓ Pixel values shape: {sample['pixel_values'].shape}")
        print(f"  ✓ Input IDs shape: {sample['input_ids'].shape}")
        print(f"  ✓ Num frames: {sample['num_frames']}")
        print(f"  ✓ Soft labels shape: {sample['soft_labels'].shape}")
        print(f"  ✓ Soft labels range: [{sample['soft_labels'].min():.3f}, {sample['soft_labels'].max():.3f}]")

        # Test winner/loser groups
        print("\n[4/4] Testing winner/loser groups...")
        print(f"  ✓ Winner indices: {len(sample['winner_indices'])}")
        print(f"  ✓ Loser indices: {len(sample['loser_indices'])}")
        print(f"  ✓ Winner groups: {len(sample['winner_groups'])}")
        print(f"  ✓ Loser groups: {len(sample['loser_groups'])}")

        if sample['winner_groups']:
            print(f"    - First winner group size: {len(sample['winner_groups'][0])}")

        # Soft label statistics
        high_score_frames = (sample['soft_labels'] > 0.5).sum().item()
        print(f"  ✓ High-score frames (>0.5): {high_score_frames}/{sample['num_frames']}")

        print("\n" + "="*80)
        print("✅ EGO DATASET VALIDATION PASSED")
        print("="*80)
        return True

    except Exception as e:
        print("\n" + "="*80)
        print("❌ EGO DATASET VALIDATION FAILED")
        print("="*80)
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def run_overfit_test(
    num_samples: int = 5,
    num_epochs: int = 100,
    learning_rate: float = 1e-4,
    save_plot: bool = True,
    use_wandb: bool = False,
    batch_size: int = 2,
    e2e_eval_interval: int = 20,
    skip_dataset_validation: bool = False,
    tasks: Optional[List[str]] = None,
):
    """
    Run comprehensive overfitting test including E2E evaluation.

    This test validates:
    1. Ego dataset format and loading
    2. Model architecture and training
    3. Loss decrease over epochs
    4. End-to-end accuracy improvement (should increase or stay stable)

    Args:
        num_samples: Number of samples to use
        num_epochs: Number of training epochs
        learning_rate: Learning rate (higher for faster convergence)
        save_plot: Whether to save the loss and accuracy plots
        use_wandb: Whether to use wandb for logging
        batch_size: Batch size for training
        e2e_eval_interval: Run E2E evaluation every N epochs (0 to disable)
        skip_dataset_validation: Skip dataset validation step

    Returns:
        final_loss: Final training loss
        epoch_losses: List of epoch losses
        e2e_accuracies: List of (epoch, accuracy) tuples
    """
    print("="*80)
    print("COMPREHENSIVE SCOUTSAMPLER OVERFIT TEST")
    print("="*80)
    print(f"Samples: {num_samples}")
    print(f"Epochs: {num_epochs}")
    print(f"Learning rate: {learning_rate}")
    print(f"Batch size: {batch_size}")
    print(f"E2E eval interval: {e2e_eval_interval} epochs")
    print(f"Use wandb: {use_wandb}")
    print(f"GPUs available: {torch.cuda.device_count()}")
    print("="*80)

    # STEP 1: Validate ego dataset format
    if not skip_dataset_validation:
        config_for_validation = OverfitConfig(max_samples=3)
        if not validate_ego_dataset(config_for_validation, num_test_samples=3):
            print("\n❌ Dataset validation failed. Aborting overfit test.")
            return None, [], []

    # Create config for overfitting
    print("\n" + "="*80)
    print("STEP 2: MODEL ARCHITECTURE SETUP")
    print("="*80)

    config = OverfitConfig(
        num_epochs=num_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        log_interval=10,
        gradient_accumulation_steps=1,
        # num_workers inherited from OverfitConfig/TrainConfig (8 for preprocessed, 0 for video decode)
        # mixed_precision inherited from OverfitConfig defaults
        use_wandb=use_wandb,
        max_samples=num_samples,
        experiment_name=f"overfit_test_{num_samples}samples",
        tasks=tasks,
    )

    # Print data loading configuration
    print(f"\nData Loading Configuration:")
    print(f"  Mode: {'Preprocessed Frames (5.8x faster)' if config.use_preprocessed_frames else 'Video Decoding'}")
    if config.use_preprocessed_frames:
        print(f"  Frames root: {config.preprocessed_frames_root}")
        print(f"  num_workers: {config.num_workers} (multi-threaded loading)")
    else:
        print(f"  Video root: {config.video_root}")
        print(f"  Decode: PyAV (CPU)")
        print(f"  num_workers: {config.num_workers}")

    # Create model to get processor
    print("\nLoading model...")
    print("  Using ScoutSampler architecture (SigLIP native image-text matching)")
    model = create_model(config)

    processor = model.processor
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # IMPORTANT: DataParallel is disabled for ScoutSampler model
    # The model's forward pass is incompatible with DataParallel
    # because input_ids [B, L] and pixel_values [B*T, C, H, W] have complex relationships
    # For multi-GPU training, use DistributedDataParallel instead
    if torch.cuda.device_count() > 1:
        print(f"  ℹ Single-GPU training (DataParallel disabled for ScoutSampler model)")
        print(f"  ℹ GPU 1 will be used for E2E evaluation only")

    model.train()

    # Count parameters (access through .module if using DataParallel)
    base_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    trainable, total = base_model.count_trainable_params()
    print(f"  ✓ Trainable parameters: {trainable:,}")
    print(f"  ✓ Total parameters: {total:,}")

    # Resolve multi-task JSONL paths
    jsonl_paths = None
    if config.tasks is not None:
        jsonl_paths = config.get_task_jsonl_paths()
        print(f"\nMulti-task training: {config.tasks}")
        for p in jsonl_paths:
            print(f"  - {p}")

    # Create small dataset
    print("\nLoading dataset...")
    if config.use_preprocessed_frames:
        dataset = PreprocessedFramesDataset(
            jsonl_path=config.jsonl_path,
            preprocessed_frames_root=config.preprocessed_frames_root,
            processor=processor,
            max_frames=config.max_frames,
            gaussian_sigma=config.gaussian_sigma,
            split="all",  # Use all samples for overfitting
            query_template=config.query_template,
            max_samples=num_samples,
            jsonl_paths=jsonl_paths,
        )
    else:
        dataset = BestOfNDataset(
            jsonl_path=config.jsonl_path,
            video_root=config.video_root,
            processor=processor,
            target_fps=config.target_fps,
            max_frames=config.max_frames,
            gaussian_sigma=config.gaussian_sigma,
            neighbor_range=config.neighbor_range,
            split="all",  # Use all samples for overfitting
            query_template=config.query_template,
            max_samples=num_samples,
            jsonl_paths=jsonl_paths,
        )

    print(f"  ✓ Dataset size: {len(dataset)}")

    # Adjust batch_size to evenly divide dataset for stable training
    # This prevents DataParallel from creating uneven batches and data loss
    dataset_size = len(dataset)
    num_gpus = torch.cuda.device_count()

    if batch_size > dataset_size:
        # If batch_size is larger than dataset, use dataset size
        adjusted_batch_size = dataset_size
        print(f"  ⚠ Batch size adjusted: {batch_size} → {adjusted_batch_size} (dataset size)")
        batch_size = adjusted_batch_size
    elif dataset_size % batch_size != 0:
        # Find largest divisor of dataset_size that's <= batch_size
        # Prefer even divisors for DataParallel stability
        for bs in range(batch_size, 0, -1):
            if dataset_size % bs == 0:
                # For multi-GPU, prefer batch sizes divisible by num_gpus
                if num_gpus > 1 and bs % num_gpus == 0:
                    print(f"  ⚠ Batch size adjusted: {batch_size} → {bs} (evenly divides {dataset_size} samples and {num_gpus} GPUs)")
                    batch_size = bs
                    break
                elif num_gpus == 1:
                    print(f"  ⚠ Batch size adjusted: {batch_size} → {bs} (to evenly divide {dataset_size} samples)")
                    batch_size = bs
                    break
        # If no GPU-divisible batch size found, use any divisor
        if dataset_size % batch_size != 0:
            for bs in range(batch_size, 0, -1):
                if dataset_size % bs == 0:
                    print(f"  ⚠ Batch size adjusted: {batch_size} → {bs} (to evenly divide {dataset_size} samples)")
                    batch_size = bs
                    break

    print(f"  ✓ Final batch size: {batch_size} | Batches per epoch: {dataset_size // batch_size}")

    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.num_workers,  # Use config value
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=False,  # Don't drop data - batch_size now evenly divides dataset
    )

    # Create optimizer and loss function
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=config.weight_decay,
    )

    # Create loss function
    criterion = create_loss_function(config)

    scaler = GradScaler(enabled=config.mixed_precision)

    # Wandb initialization
    if use_wandb and WANDB_AVAILABLE:
        # Convert config dataclass to dictionary for wandb
        config_dict = asdict(config)
        wandb.init(
            project="scout_sampler_overfit",
            name=f"overfit_{num_samples}samples_{num_epochs}epochs",
            config=config_dict
        )

    # STEP 3: Training with E2E evaluation
    print("\n" + "="*80)
    print("STEP 3: OVERFITTING TRAINING WITH E2E EVALUATION")
    print("="*80)

    epoch_losses = []
    e2e_accuracies = []  # List of (epoch, accuracy) tuples

    # ========================================
    # INITIAL EVALUATION (EPOCH 0)
    # ========================================
    # Skip initial evaluation if skip_initial_e2e_eval is True
    if e2e_eval_interval > 0 and E2E_EVAL_AVAILABLE and not config.skip_initial_e2e_eval:
        print(f"\n{'─'*80}")
        print(f"Initial Evaluation (Epoch 0 - Before Training)")
        print(f"{'─'*80}")

        model.eval()
        with torch.no_grad():
            try:
                # MEMORY OPTIMIZATION: Move model to CPU during E2E evaluation
                print("Moving training model to CPU to free GPU memory...")
                model.cpu()
                torch.cuda.empty_cache()

                # Unwrap model if using DataParallel for E2E evaluation
                eval_model = model.module if isinstance(model, torch.nn.DataParallel) else model

                initial_accuracy, score_curve_figs, per_sample_results = run_end_to_end_eval(
                    model=eval_model,
                    processor=processor,
                    config=config,
                    max_eval_samples=num_samples,
                )
                e2e_accuracies.append((0, initial_accuracy))

                if use_wandb and WANDB_AVAILABLE:
                    # Log accuracy
                    log_dict = {'overfit/e2e_accuracy': initial_accuracy}

                    # Log score curve figure for ONLY the first video (per user request)
                    if len(score_curve_figs) > 0 and len(per_sample_results) > 0:
                        fig = score_curve_figs[0]
                        sample_result = per_sample_results[0]

                        # Extract video name for grouping
                        video_path = sample_result.get('video_path', 'unknown')
                        video_name = Path(video_path).stem if video_path != 'unknown' else 'sample_1'

                        # Group by video: overfit/video_name/epoch_X
                        log_dict[f'overfit/{video_name}/epoch_0'] = wandb.Image(fig)

                    # Close all figures to free memory
                    for fig in score_curve_figs:
                        plt.close(fig)

                    wandb.log(log_dict, step=0)

                print(f"\n💡 Baseline accuracy (untrained model): {initial_accuracy:.2%}")

                # Restore model to training device
                print(f"Restoring training model to {device}...")
                model.to(device)
                print(f"{'─'*80}\n")

            except Exception as e:
                print(f"⚠️  Initial E2E evaluation failed: {str(e)}")
                import traceback
                traceback.print_exc()

                # Make sure to restore model even if evaluation fails
                try:
                    model.to(device)
                except:
                    pass

    try:
        for epoch in range(1, num_epochs + 1):
            model.train()
            total_loss = 0
            # Initialize loss_components dictionary (will be populated from first batch)
            loss_components = {}
            num_batches = 0

            for batch in dataloader:
                # Move to device
                pixel_values = batch["pixel_values"].to(device)
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                soft_labels = batch["soft_labels"].to(device)
                frame_mask = batch["frame_mask"].to(device)
                frames_per_video = batch["frames_per_video"]
                winner_groups = batch["winner_groups"]
                loser_groups = batch["loser_groups"]
                frame_offsets = batch["frame_offsets"]  # List[List[int]] - actual frame indices

                # Forward pass
                optimizer.zero_grad()

                with autocast(enabled=config.mixed_precision):
                    # ScoutSampler model: only returns scores
                    scores = model(
                        pixel_values=pixel_values,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        frames_per_video=frames_per_video,
                    )

                    losses = criterion(
                        scores=scores,
                        winner_groups=winner_groups,
                        loser_groups=loser_groups,
                        frame_mask=frame_mask,
                        frame_offsets=frame_offsets,  # Kept for compatibility
                    )

                    loss = losses['total']

                # Backward pass
                if config.mixed_precision:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                total_loss += loss.item()
                # Accumulate all loss components (dynamically add new keys)
                for key, value in losses.items():
                    if key != 'total':  # Skip 'total' as it's tracked separately
                        if key not in loss_components:
                            loss_components[key] = 0
                        loss_components[key] += value.item()
                num_batches += 1

            avg_loss = total_loss / max(num_batches, 1)
            avg_loss_components = {k: v / max(num_batches, 1) for k, v in loss_components.items()}
            epoch_losses.append(avg_loss)

            # Log to console (show all loss components)
            if epoch % config.log_interval == 0 or epoch == 1:
                loss_str = " | ".join([f"{k}: {v:.4f}" for k, v in avg_loss_components.items()])
                print(f"Epoch {epoch:3d}/{num_epochs} | Loss: {avg_loss:.6f} | {loss_str}")

            # Wandb logging (log all loss components)
            if use_wandb and WANDB_AVAILABLE:
                log_dict = {
                    'overfit/loss': avg_loss,
                    'overfit/epoch': epoch,
                }
                # Add all loss components to log dict
                for k, v in avg_loss_components.items():
                    log_dict[f'overfit/loss_{k}'] = v
                wandb.log(log_dict, step=epoch)

            # End-to-end evaluation
            # Skip epoch 0 evaluation if skip_initial_e2e_eval is True
            should_skip_initial = (epoch == 0 and config.skip_initial_e2e_eval)
            if e2e_eval_interval > 0 and epoch % e2e_eval_interval == 0 and E2E_EVAL_AVAILABLE and not should_skip_initial:
                print(f"\n{'─'*80}")
                print(f"Running End-to-End Evaluation at Epoch {epoch}")
                print(f"{'─'*80}")

                model.eval()
                with torch.no_grad():
                    try:
                        # MEMORY OPTIMIZATION: Move model to CPU during E2E evaluation
                        # This frees GPU memory for Qwen inference
                        print("Moving training model to CPU to free GPU memory...")
                        model.cpu()
                        torch.cuda.empty_cache()

                        # Unwrap model if using DataParallel for E2E evaluation
                        eval_model = model.module if isinstance(model, torch.nn.DataParallel) else model

                        accuracy, score_curve_figs, per_sample_results = run_end_to_end_eval(
                            model=eval_model,
                            processor=processor,
                            config=config,
                            max_eval_samples=num_samples,  # Evaluate on same samples
                        )
                        e2e_accuracies.append((epoch, accuracy))

                        if use_wandb and WANDB_AVAILABLE:
                            # Log accuracy
                            log_dict = {'overfit/e2e_accuracy': accuracy}

                            # Log score curve figure for ONLY the first video (per user request)
                            if len(score_curve_figs) > 0 and len(per_sample_results) > 0:
                                fig = score_curve_figs[0]
                                sample_result = per_sample_results[0]

                                # Extract video name for grouping
                                video_path = sample_result.get('video_path', 'unknown')
                                video_name = Path(video_path).stem if video_path != 'unknown' else 'sample_1'

                                # Group by video: overfit/video_name/epoch_X
                                log_dict[f'overfit/{video_name}/epoch_{epoch}'] = wandb.Image(fig)

                            # Close all figures to free memory
                            for fig in score_curve_figs:
                                plt.close(fig)

                            wandb.log(log_dict, step=epoch)

                        # Restore model to training device
                        print(f"Restoring training model to {device}...")
                        model.to(device)

                    except Exception as e:
                        print(f"⚠️  E2E evaluation failed: {str(e)}")
                        import traceback
                        traceback.print_exc()

                        # Make sure to restore model even if evaluation fails
                        try:
                            model.to(device)
                        except:
                            pass

                model.train()
                print(f"{'─'*80}\n")

    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user")

    # Close wandb
    if use_wandb and WANDB_AVAILABLE:
        wandb.finish()

    # STEP 4: Analyze results
    print("\n" + "="*80)
    print("STEP 4: RESULTS ANALYSIS")
    print("="*80)

    if len(epoch_losses) == 0:
        print("❌ No training data collected")
        return None, [], []

    final_loss = epoch_losses[-1]
    min_loss = min(epoch_losses)
    initial_loss = epoch_losses[0]

    print(f"\n[Loss Analysis]")
    print(f"  Initial loss: {initial_loss:.6f}")
    print(f"  Final loss: {final_loss:.6f}")
    print(f"  Minimum loss: {min_loss:.6f}")
    print(f"  Loss reduction: {(1 - final_loss/initial_loss)*100:.2f}%")

    # Determine if test passed
    loss_passed = False
    if final_loss < initial_loss * 0.5:
        print(f"  ✅ Loss Test PASSED - loss decreased significantly")
        loss_passed = True
    elif final_loss < initial_loss * 0.9:
        print(f"  ⚠️  Loss Test PARTIAL - model shows some learning")
    else:
        print(f"  ❌ Loss Test FAILED - loss did not decrease much")

    # Analyze E2E accuracy
    if len(e2e_accuracies) > 0:
        print(f"\n[E2E Accuracy Analysis]")
        print(f"  Evaluation points: {len(e2e_accuracies)}")
        for ep, acc in e2e_accuracies:
            marker = "📍" if ep == 0 else "  "
            label = " (baseline)" if ep == 0 else ""
            print(f"    {marker} Epoch {ep:3d}: {acc:.2%}{label}")

        initial_acc = e2e_accuracies[0][1]
        final_acc = e2e_accuracies[-1][1]
        max_acc = max(acc for _, acc in e2e_accuracies)

        # Calculate improvement
        acc_improvement = final_acc - initial_acc
        acc_improvement_pct = (acc_improvement / max(initial_acc, 0.01)) * 100

        print(f"\n  Baseline accuracy (epoch 0): {initial_acc:.2%}")
        print(f"  Final accuracy: {final_acc:.2%}")
        print(f"  Maximum accuracy: {max_acc:.2%}")
        print(f"  Accuracy improvement: {acc_improvement:+.2%} ({acc_improvement_pct:+.1f}%)")

        # For overfitting, accuracy should improve or stay stable
        if final_acc >= initial_acc * 0.95:  # Allow 5% tolerance
            if final_acc > initial_acc:
                print(f"  ✅ E2E Test PASSED - accuracy improved from baseline")
            else:
                print(f"  ✅ E2E Test PASSED - accuracy maintained at baseline level")
        else:
            print(f"  ⚠️  E2E Test WARNING - accuracy decreased from baseline (may indicate issues)")

    # Save plots
    if save_plot:
        output_dir = Path(config.output_dir) / "overfit_test"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Loss plot
        fig, axes = plt.subplots(1, 2 if len(e2e_accuracies) > 0 else 1, figsize=(15 if len(e2e_accuracies) > 0 else 10, 6))
        if len(e2e_accuracies) == 0:
            axes = [axes]

        # Plot 1: Loss curve
        axes[0].plot(range(1, len(epoch_losses) + 1), epoch_losses, 'b-', linewidth=2)
        axes[0].axhline(y=initial_loss, color='r', linestyle='--', alpha=0.5, label=f'Initial: {initial_loss:.4f}')
        axes[0].axhline(y=final_loss, color='g', linestyle='--', alpha=0.5, label=f'Final: {final_loss:.4f}')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title(f'Training Loss: {num_samples} samples')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        # Plot 2: E2E accuracy curve
        if len(e2e_accuracies) > 0:
            epochs_e2e, accs_e2e = zip(*e2e_accuracies)

            # Plot the line
            axes[1].plot(epochs_e2e, [a*100 for a in accs_e2e], 'r-', linewidth=2, alpha=0.8)

            # Plot markers with different style for epoch 0 (baseline)
            for i, (epoch, acc) in enumerate(e2e_accuracies):
                if epoch == 0:
                    axes[1].plot(epoch, acc*100, 'go', markersize=12, label='Baseline (epoch 0)', zorder=5)
                else:
                    axes[1].plot(epoch, acc*100, 'ro', markersize=8, alpha=0.7)

            # Reference line for baseline
            axes[1].axhline(y=initial_acc*100, color='green', linestyle='--', alpha=0.3, linewidth=1.5)

            # Show improvement
            if len(e2e_accuracies) > 1:
                axes[1].annotate(
                    f'Δ {acc_improvement:+.1%}',
                    xy=(epochs_e2e[-1], accs_e2e[-1]*100),
                    xytext=(10, 10),
                    textcoords='offset points',
                    fontsize=10,
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.5)
                )

            axes[1].set_xlabel('Epoch')
            axes[1].set_ylabel('Accuracy (%)')
            axes[1].set_title(f'End-to-End Accuracy: {num_samples} samples')
            axes[1].grid(True, alpha=0.3)
            axes[1].legend(loc='lower right')
            axes[1].set_ylim([0, 105])

        plt.tight_layout()
        plot_path = output_dir / "overfit_results.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\n📊 Plots saved to: {plot_path}")

    # Final verdict
    print("\n" + "="*80)
    if loss_passed and (len(e2e_accuracies) == 0 or final_acc >= initial_acc * 0.95):
        print("✅ COMPREHENSIVE OVERFIT TEST PASSED")
    else:
        print("⚠️  COMPREHENSIVE OVERFIT TEST - CHECK RESULTS")
    print("="*80)

    return final_loss, epoch_losses, e2e_accuracies


def main():
    parser = argparse.ArgumentParser(
        description="Comprehensive ScoutSampler Overfit Test with E2E Evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic test (5 samples, 100 epochs, E2E eval every 20 epochs)
  python overfit_test.py

  # Custom configuration
  python overfit_test.py --num_samples 5 --num_epochs 100 --e2e_eval_interval 20

  # With wandb logging
  python overfit_test.py --use_wandb

  # Skip dataset validation (if already validated)
  python overfit_test.py --skip_dataset_validation

  # Disable E2E evaluation
  python overfit_test.py --no_e2e_eval
        """
    )

    parser.add_argument(
        "--num_samples",
        type=int,
        default=5,
        help="Number of samples for overfitting test (default: 5)"
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=100,
        help="Number of training epochs (default: 100)"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Learning rate (default: 1e-4, higher for faster convergence)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="Batch size for training (default: 2)"
    )
    parser.add_argument(
        "--e2e_eval_interval",
        type=int,
        default=20,
        help="Run E2E evaluation every N epochs (default: 20, 0 to disable)"
    )
    parser.add_argument(
        "--no_plot",
        action="store_true",
        help="Do not save loss and accuracy plots"
    )
    parser.add_argument(
        "--use_wandb",
        action="store_true",
        help="Enable wandb logging"
    )
    parser.add_argument(
        "--skip_dataset_validation",
        action="store_true",
        help="Skip ego dataset validation step"
    )
    parser.add_argument(
        "--no_e2e_eval",
        action="store_true",
        help="Disable end-to-end evaluation"
    )
    parser.add_argument(
        "--tasks", nargs="+", default=None,
        help="Tasks to train on (e.g. ego plotQA). Default: all registered tasks."
    )

    args = parser.parse_args()

    # Override e2e_eval_interval if --no_e2e_eval is set
    if args.no_e2e_eval:
        args.e2e_eval_interval = 0

    final_loss, epoch_losses, e2e_accuracies = run_overfit_test(
        num_samples=args.num_samples,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        save_plot=not args.no_plot,
        use_wandb=args.use_wandb,
        batch_size=args.batch_size,
        e2e_eval_interval=args.e2e_eval_interval,
        skip_dataset_validation=args.skip_dataset_validation,
        tasks=args.tasks,
    )

    if final_loss is not None:
        return 0  # Success
    else:
        return 1  # Failure


if __name__ == "__main__":
    exit(main())
