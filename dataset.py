"""
Dataset and video processing for ScoutSampler training.
"""

import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
# Increase decord EOF retry limit to handle problematic video files
os.environ["DECORD_EOF_RETRY_MAX"] = "81920"  # 8x default (10240) - optimized for large videos

import warnings
warnings.filterwarnings("ignore")

import json
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from PIL import Image

try:
    import decord
    from decord import VideoReader, cpu, gpu
    DECORD_AVAILABLE = True
except ImportError:
    DECORD_AVAILABLE = False
    print("Warning: decord not available, falling back to cv2 (slower)")


class VideoFrameExtractor:
    """Extract frames from video using decord with GPU acceleration."""

    def __init__(
        self,
        target_fps: float = 1.0,
        use_gpu: bool = True,
        gpu_id: int = 0,
        num_gpus: int = 1,
        enable_multi_gpu_decode: bool = True,
    ):
        """
        Args:
            target_fps: Target frames per second for uniform sampling
            use_gpu: Use GPU acceleration with decord (much faster)
            gpu_id: GPU device ID for decord
            num_gpus: Number of GPUs available for decoding (for multi-GPU load balancing)
            enable_multi_gpu_decode: Enable round-robin across multiple GPUs
        """
        self.target_fps = target_fps
        self.use_gpu = use_gpu and DECORD_AVAILABLE
        self.gpu_id = gpu_id
        self.num_gpus = num_gpus
        self.enable_multi_gpu_decode = enable_multi_gpu_decode

        # For multi-GPU load balancing
        self._decode_counter = 0

        # Set decord context
        if self.use_gpu:
            try:
                self.ctx = gpu(gpu_id)
                self.device_type = "GPU"
            except:
                print(f"Warning: GPU {gpu_id} not available for decord, fallback to CPU")
                self.ctx = cpu(0)
                self.use_gpu = False
                self.device_type = "CPU"
        else:
            if DECORD_AVAILABLE:
                self.ctx = cpu(0)
                self.device_type = "CPU"
            else:
                self.ctx = None
                self.device_type = "cv2"

    def _get_decode_context(self):
        """Get decord context with optional multi-GPU load balancing."""
        if not self.use_gpu or not self.enable_multi_gpu_decode or self.num_gpus <= 1:
            return self.ctx

        # Round-robin across multiple GPUs for better utilization
        selected_gpu = self._decode_counter % self.num_gpus
        self._decode_counter += 1

        try:
            return gpu(selected_gpu)
        except:
            return self.ctx

    def get_video_info(self, video_path: str) -> Dict:
        """Get video metadata."""
        if DECORD_AVAILABLE:
            vr = VideoReader(video_path, ctx=self.ctx)
            info = {
                "total_frames": len(vr),
                "fps": vr.get_avg_fps(),
                "width": vr[0].shape[1],
                "height": vr[0].shape[0],
            }
            return info
        else:
            # Fallback to cv2
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {video_path}")

            info = {
                "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                "fps": cap.get(cv2.CAP_PROP_FPS),
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            }
            cap.release()
            return info

    def extract_frames_at_offsets(
        self,
        video_path: str,
        frame_offsets: List[int],
    ) -> Tuple[List[np.ndarray], List[int]]:
        """
        Extract frames at specific frame offsets using batch decoding (5-10x faster than cv2).

        Args:
            video_path: Path to video file
            frame_offsets: List of frame indices to extract

        Returns:
            frames: List of RGB numpy arrays [H, W, C]
            valid_offsets: List of successfully extracted offsets
        """
        if DECORD_AVAILABLE:
            # Use multi-GPU load balancing if enabled
            decode_ctx = self._get_decode_context()
            vr = VideoReader(video_path, ctx=decode_ctx)
            total_frames = len(vr)

            # Filter valid offsets
            valid_offsets = [o for o in frame_offsets if 0 <= o < total_frames]
            if not valid_offsets:
                return [], []

            # Sort and deduplicate
            unique_offsets = sorted(set(valid_offsets))

            try:
                # Batch extraction - KEY OPTIMIZATION: 5-10x faster than sequential
                frame_arrays = vr.get_batch(unique_offsets).asnumpy()  # [N, H, W, C] RGB
                frames = [frame for frame in frame_arrays]
                return frames, unique_offsets
            except Exception as e:
                print(f"Warning: Batch extraction failed ({e}), fallback to sequential")
                # Fallback to sequential extraction
                frames = []
                extracted_offsets = []
                for offset in unique_offsets:
                    try:
                        frame = vr[offset].asnumpy()
                        frames.append(frame)
                        extracted_offsets.append(offset)
                    except:
                        continue
                return frames, extracted_offsets
        else:
            # Fallback to cv2 (slower)
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {video_path}")

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frames = []
            valid_offsets = []

            # Sort and deduplicate offsets
            unique_offsets = sorted(set(frame_offsets))

            for offset in unique_offsets:
                if offset < 0 or offset >= total_frames:
                    continue

                cap.set(cv2.CAP_PROP_POS_FRAMES, offset)
                ret, frame = cap.read()

                if ret:
                    # BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(frame_rgb)
                    valid_offsets.append(offset)

            cap.release()
            return frames, valid_offsets

    def extract_uniform_frames(
        self,
        video_path: str,
        max_frames: Optional[int] = None,
    ) -> Tuple[List[np.ndarray], List[int]]:
        """
        Extract frames at uniform FPS.

        Args:
            video_path: Path to video file
            max_frames: Maximum number of frames to extract

        Returns:
            frames: List of RGB numpy arrays
            offsets: List of frame offsets that were extracted
        """
        if DECORD_AVAILABLE:
            # Use multi-GPU load balancing if enabled
            decode_ctx = self._get_decode_context()
            vr = VideoReader(video_path, ctx=decode_ctx)
            video_fps = vr.get_avg_fps()
            total_frames = len(vr)

            # Calculate sample interval
            sample_interval = max(1, int(video_fps / self.target_fps))
            offsets = list(range(0, total_frames, sample_interval))

            if max_frames and len(offsets) > max_frames:
                # Uniformly subsample
                indices = np.linspace(0, len(offsets) - 1, max_frames, dtype=int)
                offsets = [offsets[i] for i in indices]

            return self.extract_frames_at_offsets(video_path, offsets)
        else:
            # Fallback to cv2
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {video_path}")

            video_fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            # Calculate sample interval
            sample_interval = max(1, int(video_fps / self.target_fps))

            offsets = list(range(0, total_frames, sample_interval))
            if max_frames and len(offsets) > max_frames:
                # Uniformly subsample
                indices = np.linspace(0, len(offsets) - 1, max_frames, dtype=int)
                offsets = [offsets[i] for i in indices]

            cap.release()
            return self.extract_frames_at_offsets(video_path, offsets)


def create_soft_labels(
    frame_offsets: List[int],
    winner_offsets: List[int],
    sigma: float = 2.0,
) -> np.ndarray:
    """
    Create soft labels using Gaussian smoothing of winner offsets.

    M_soft(t) = max_{i in I_winner} exp(-(t - i)^2 / (2 * sigma^2))

    Args:
        frame_offsets: List of frame offsets that were sampled [T]
        winner_offsets: List of winner frame offsets
        sigma: Gaussian sigma parameter (in frame offset units)

    Returns:
        soft_labels: [T] array of soft labels in [0, 1]
    """
    T = len(frame_offsets)
    soft_labels = np.zeros(T)

    if not winner_offsets:
        return soft_labels

    # Convert to numpy
    frame_offsets = np.array(frame_offsets)
    winner_offsets = np.array(winner_offsets)

    # For each sampled frame, compute max Gaussian response to any winner
    for t_idx, t_offset in enumerate(frame_offsets):
        # Distances to all winner offsets
        distances = np.abs(t_offset - winner_offsets)

        # Gaussian response
        responses = np.exp(-distances ** 2 / (2 * sigma ** 2))

        # Take maximum
        soft_labels[t_idx] = np.max(responses)

    return soft_labels


class PreprocessedFramesDataset(Dataset):
    """
    Dataset for ScoutSampler training using preprocessed frame images (10-20x faster than video decoding).

    This dataset loads frames directly from disk as JPG files instead of decoding videos.
    Frame directory structure:
        preprocessed_frames_root/
            ego_0/
                000000.jpg
                000020.jpg
                ...
            ego_1/
                000000.jpg
                ...

    Supports the same data formats as BestOfNDataset (BoN and Bucket formats).
    """

    def __init__(
        self,
        jsonl_path: str,
        preprocessed_frames_root: str,
        processor,
        max_frames: int = 64,
        gaussian_sigma: float = 2.0,
        split: str = "train",
        train_ratio: float = 0.9,
        query_template: str = "The current frame contains content related to: {query}",
        max_samples: Optional[int] = None,
    ):
        """
        Args:
            jsonl_path: Path to dataset JSONL (supports both BoN and bucket formats)
            preprocessed_frames_root: Root directory for preprocessed frames
            processor: SigLIP2 processor for image/text preprocessing
            max_frames: Maximum frames per video
            gaussian_sigma: Sigma for Gaussian smoothing of labels
            split: "train" or "val"
            train_ratio: Ratio of data for training
            query_template: Template for query reformatting
            max_samples: Maximum number of samples (for debugging/overfitting)
        """
        self.preprocessed_frames_root = Path(preprocessed_frames_root)
        self.processor = processor
        self.max_frames = max_frames
        self.gaussian_sigma = gaussian_sigma
        self.query_template = query_template

        # Load all samples
        with open(jsonl_path, 'r') as f:
            all_samples = [json.loads(line) for line in f]

        # Limit samples if specified
        if max_samples is not None:
            all_samples = all_samples[:max_samples]

        # Split train/val/all
        np.random.seed(42)
        indices = np.random.permutation(len(all_samples))
        split_idx = int(len(indices) * train_ratio)

        if split == "train":
            self.samples = [all_samples[i] for i in indices[:split_idx]]
        elif split == "val":
            self.samples = [all_samples[i] for i in indices[split_idx:]]
        else:  # "all"
            self.samples = all_samples

    def __len__(self):
        return len(self.samples)

    def _get_all_bon_offsets(self, sample: Dict) -> Tuple[List[int], List[int]]:
        """
        Get all unique offsets from winner and loser groups.

        Supports two formats:
        1. BoN format: mining_result.winner_offsets = [[...], [...]], loser_offsets = [[...], [...]]
        2. Bucket format: mining_result.pos_bucket = [{frame_indices: [...]}, ...], neg_bucket = [...]
        """
        winner_offsets = []
        loser_offsets = []

        mining = sample.get("mining_result", sample)

        # Try bucket format first (DataCreate1 format)
        if "pos_bucket" in mining:
            # Bucket format: extract frame_indices from each round
            for round_data in mining.get("pos_bucket", []):
                winner_offsets.extend(round_data.get("frame_indices", []))
            for round_data in mining.get("neg_bucket", []):
                loser_offsets.extend(round_data.get("frame_indices", []))
        # Fall back to BoN format (DatasetCreate format)
        elif "winner_offsets" in mining:
            for group in mining.get("winner_offsets", []):
                winner_offsets.extend(group)
            for group in mining.get("loser_offsets", []):
                loser_offsets.extend(group)

        return list(set(winner_offsets)), list(set(loser_offsets))

    def _get_available_frame_offsets(self, video_name: str) -> List[int]:
        """
        Get all available frame offsets from the preprocessed frames directory.

        Args:
            video_name: Video name without extension (e.g., "ego_0")

        Returns:
            List of available frame offsets
        """
        frames_dir = self.preprocessed_frames_root / video_name
        if not frames_dir.exists():
            return []

        # List all JPG files and extract offsets from filenames
        frame_files = sorted(frames_dir.glob("*.jpg"))
        offsets = []
        for f in frame_files:
            try:
                # Filename format: {offset:06d}.jpg
                offset = int(f.stem)
                offsets.append(offset)
            except ValueError:
                continue

        return sorted(offsets)

    def _select_sample_offsets(
        self,
        available_offsets: List[int],
        winner_offsets: List[int],
        loser_offsets: List[int],
    ) -> List[int]:
        """
        Select which frames to use from available preprocessed frames.

        Strategy: Include all BoN offsets + fill remaining with uniform sampling.
        STRICTLY enforce max_frames limit.
        """
        available_set = set(available_offsets)

        # All BoN offsets that are available
        all_bon = set(winner_offsets + loser_offsets)
        bon_offsets_available = sorted([o for o in all_bon if o in available_set])

        # If BoN offsets alone exceed max_frames, subsample them
        if len(bon_offsets_available) > self.max_frames:
            indices = np.linspace(0, len(bon_offsets_available) - 1, self.max_frames, dtype=int)
            bon_offsets_available = [bon_offsets_available[i] for i in indices]
            return sorted(bon_offsets_available)

        # Start with BoN offsets
        selected_offsets = set(bon_offsets_available)

        # Fill remaining slots with uniform sampling from available offsets
        remaining_slots = self.max_frames - len(selected_offsets)
        if remaining_slots > 0:
            # Get non-BoN offsets
            non_bon_offsets = [o for o in available_offsets if o not in selected_offsets]

            if len(non_bon_offsets) > 0:
                # Uniformly sample
                if len(non_bon_offsets) <= remaining_slots:
                    selected_offsets.update(non_bon_offsets)
                else:
                    indices = np.linspace(0, len(non_bon_offsets) - 1, remaining_slots, dtype=int)
                    selected_offsets.update([non_bon_offsets[i] for i in indices])

        return sorted(list(selected_offsets))[:self.max_frames]

    def _load_frames_from_disk(
        self,
        video_name: str,
        frame_offsets: List[int],
    ) -> Tuple[List[Image.Image], List[int]]:
        """
        Load frames from preprocessed JPG files.

        Args:
            video_name: Video name without extension (e.g., "ego_0")
            frame_offsets: List of frame offsets to load

        Returns:
            frames: List of PIL Images
            valid_offsets: List of successfully loaded offsets
        """
        frames_dir = self.preprocessed_frames_root / video_name
        frames = []
        valid_offsets = []

        for offset in frame_offsets:
            frame_path = frames_dir / f"{offset:06d}.jpg"
            if frame_path.exists():
                try:
                    img = Image.open(frame_path).convert("RGB")
                    frames.append(img)
                    valid_offsets.append(offset)
                except Exception as e:
                    print(f"Warning: Failed to load {frame_path}: {e}")
                    continue

        return frames, valid_offsets

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]

        # Extract video name from video_path (e.g., "ego_35.mp4" -> "ego_35")
        video_path = sample["video_path"]
        video_name = Path(video_path).stem  # Remove extension
        question = sample["question"]

        # Get BoN offsets
        winner_offsets, loser_offsets = self._get_all_bon_offsets(sample)

        # Get available preprocessed frames
        available_offsets = self._get_available_frame_offsets(video_name)
        if len(available_offsets) == 0:
            raise ValueError(f"No preprocessed frames found for {video_name}")

        # Select frames to use
        sample_offsets = self._select_sample_offsets(
            available_offsets, winner_offsets, loser_offsets
        )

        # Load frames from disk (much faster than video decoding!)
        pil_frames, valid_offsets = self._load_frames_from_disk(
            video_name, sample_offsets
        )

        if len(pil_frames) == 0:
            raise ValueError(f"Failed to load any frames for {video_name}")

        # Create offset to index mapping
        offset_to_idx = {off: i for i, off in enumerate(valid_offsets)}

        # Create soft labels using Gaussian smoothing
        soft_labels = create_soft_labels(
            valid_offsets,
            winner_offsets,
            self.gaussian_sigma
        )

        # Prepare text input
        query_text = self.query_template.format(query=question.lower())

        # Process images with SigLIP2 processor
        pixel_values = self.processor(
            images=pil_frames,
            return_tensors="pt"
        )["pixel_values"]  # [T, C, H, W]

        # Process text
        text_inputs = self.processor(
            text=[query_text],
            padding="max_length",
            max_length=64,
            return_tensors="pt"
        )

        # Create attention mask (SigLIP2 processor doesn't return it)
        input_ids = text_inputs["input_ids"]
        attention_mask = (input_ids != 0).long()

        # Map winner/loser offsets to frame indices for MIL loss
        winner_indices = [offset_to_idx[o] for o in winner_offsets if o in offset_to_idx]
        loser_indices = [offset_to_idx[o] for o in loser_offsets if o in offset_to_idx]

        # Get winner/loser group structure (for computing group features)
        mining = sample.get("mining_result", sample)

        # Support both bucket format and BoN format
        if "pos_bucket" in mining:
            winner_groups = [
                [offset_to_idx[o] for o in round_data.get("frame_indices", []) if o in offset_to_idx]
                for round_data in mining.get("pos_bucket", [])
            ]
            loser_groups = [
                [offset_to_idx[o] for o in round_data.get("frame_indices", []) if o in offset_to_idx]
                for round_data in mining.get("neg_bucket", [])
            ]
        else:
            winner_groups = [
                [offset_to_idx[o] for o in group if o in offset_to_idx]
                for group in mining.get("winner_offsets", [])
            ]
            loser_groups = [
                [offset_to_idx[o] for o in group if o in offset_to_idx]
                for group in mining.get("loser_offsets", [])
            ]

        return {
            "pixel_values": pixel_values,  # [T, C, H, W]
            "input_ids": input_ids.squeeze(0),  # [L]
            "attention_mask": attention_mask.squeeze(0),  # [L]
            "soft_labels": torch.tensor(soft_labels, dtype=torch.float32),  # [T]
            "winner_indices": winner_indices,
            "loser_indices": loser_indices,
            "winner_groups": winner_groups,
            "loser_groups": loser_groups,
            "frame_offsets": valid_offsets,
            "num_frames": len(valid_offsets),
            "sample_id": sample.get("unique_id", f"sample_{idx}"),
        }


class BestOfNDataset(Dataset):
    """
    Dataset for ScoutSampler training using contrastive frame mining results.

    Supports two data formats:
    1. Best-of-N (BoN) format: winner_offsets/loser_offsets as lists of lists
    2. Bucket sampling format: pos_bucket/neg_bucket with round-based structure

    Each sample contains:
    - Video frames sampled at fixed FPS (including positive/negative offsets + neighbors)
    - Query text (reformatted)
    - Soft labels from Gaussian-smoothed winner/positive offsets
    - Winner/loser group information for MIL loss
    """

    def __init__(
        self,
        jsonl_path: str,
        video_root: str,
        processor,
        target_fps: float = 1.0,
        max_frames: int = 64,
        gaussian_sigma: float = 2.0,
        neighbor_range: int = 5,
        split: str = "train",
        train_ratio: float = 0.9,
        query_template: str = "The current frame contains content related to: {query}",
        max_samples: Optional[int] = None,
        use_gpu_decode: bool = True,
        decode_gpu_id: int = 0,
        num_decode_gpus: int = 2,  # New: Number of GPUs for multi-GPU decode
        enable_multi_gpu_decode: bool = True,  # New: Enable multi-GPU load balancing
    ):
        """
        Args:
            jsonl_path: Path to dataset JSONL (supports both BoN and bucket formats)
            video_root: Root directory for videos (e.g., /jiangwenjia/data/MLVU/MLVU)
            processor: SigLIP2 processor for image/text preprocessing
            target_fps: Target FPS for frame sampling
            max_frames: Maximum frames per video
            gaussian_sigma: Sigma for Gaussian smoothing of labels
            neighbor_range: Include +-N frames around BoN offsets
            split: "train" or "val"
            train_ratio: Ratio of data for training
            query_template: Template for query reformatting
            max_samples: Maximum number of samples (for debugging/overfitting)
            use_gpu_decode: Use GPU for video decoding with decord (5-10x faster)
            decode_gpu_id: GPU ID for video decoding (base GPU for round-robin)
            num_decode_gpus: Number of GPUs available for round-robin decoding
            enable_multi_gpu_decode: Enable multi-GPU load balancing
        """
        self.video_root = Path(video_root)
        self.processor = processor
        self.target_fps = target_fps
        self.max_frames = max_frames
        self.gaussian_sigma = gaussian_sigma
        self.neighbor_range = neighbor_range
        self.query_template = query_template

        # Use GPU-accelerated video decoding with multi-GPU support
        self.frame_extractor = VideoFrameExtractor(
            target_fps=target_fps,
            use_gpu=use_gpu_decode,
            gpu_id=decode_gpu_id,
            num_gpus=num_decode_gpus,
            enable_multi_gpu_decode=enable_multi_gpu_decode,
        )

        # Load all samples
        with open(jsonl_path, 'r') as f:
            all_samples = [json.loads(line) for line in f]

        # Limit samples if specified
        if max_samples is not None:
            all_samples = all_samples[:max_samples]

        # Split train/val/all
        np.random.seed(42)
        indices = np.random.permutation(len(all_samples))
        split_idx = int(len(indices) * train_ratio)

        if split == "train":
            self.samples = [all_samples[i] for i in indices[:split_idx]]
        elif split == "val":
            self.samples = [all_samples[i] for i in indices[split_idx:]]
        else:  # "all"
            self.samples = all_samples

    def __len__(self):
        return len(self.samples)

    def _get_all_bon_offsets(self, sample: Dict) -> Tuple[List[int], List[int]]:
        """
        Get all unique offsets from winner and loser groups.

        Supports two formats:
        1. BoN format: mining_result.winner_offsets = [[...], [...]], loser_offsets = [[...], [...]]
        2. Bucket format: mining_result.pos_bucket = [{frame_indices: [...]}, ...], neg_bucket = [...]
        """
        winner_offsets = []
        loser_offsets = []

        mining = sample.get("mining_result", sample)

        # Try bucket format first (DataCreate1 format)
        if "pos_bucket" in mining:
            # Bucket format: extract frame_indices from each round
            for round_data in mining.get("pos_bucket", []):
                winner_offsets.extend(round_data.get("frame_indices", []))
            for round_data in mining.get("neg_bucket", []):
                loser_offsets.extend(round_data.get("frame_indices", []))
        # Fall back to BoN format (DatasetCreate format)
        elif "winner_offsets" in mining:
            for group in mining.get("winner_offsets", []):
                winner_offsets.extend(group)
            for group in mining.get("loser_offsets", []):
                loser_offsets.extend(group)

        return list(set(winner_offsets)), list(set(loser_offsets))

    def _determine_sample_offsets(
        self,
        video_path: str,
        winner_offsets: List[int],
        loser_offsets: List[int],
    ) -> List[int]:
        """
        Determine which frames to sample.

        Strategy: Sample at fixed FPS, ensuring BoN offsets are included.
        STRICTLY enforce max_frames limit.
        """
        info = self.frame_extractor.get_video_info(video_path)
        total_frames = info["total_frames"]
        video_fps = info["fps"]

        # All BoN offsets (must include)
        all_bon = set(winner_offsets + loser_offsets)
        bon_offsets_in_range = sorted([o for o in all_bon if 0 <= o < total_frames])

        # If BoN offsets alone exceed max_frames, subsample them
        if len(bon_offsets_in_range) > self.max_frames:
            indices = np.linspace(0, len(bon_offsets_in_range) - 1, self.max_frames, dtype=int)
            bon_offsets_in_range = [bon_offsets_in_range[i] for i in indices]
            return sorted(bon_offsets_in_range)

        # Base uniform sampling
        sample_interval = max(1, int(video_fps / self.target_fps))
        uniform_offsets = set(range(0, total_frames, sample_interval))

        # Add BoN offsets (without neighbors to save space)
        uniform_offsets.update(bon_offsets_in_range)

        # Sort all offsets
        offsets = sorted(uniform_offsets)

        # STRICTLY enforce max_frames
        if len(offsets) > self.max_frames:
            # Keep all BoN offsets if possible
            bon_set = set(bon_offsets_in_range)
            non_bon_offsets = [o for o in offsets if o not in bon_set]

            remaining_slots = self.max_frames - len(bon_offsets_in_range)
            if remaining_slots > 0 and len(non_bon_offsets) > 0:
                # Uniformly subsample non-BoN offsets
                if len(non_bon_offsets) > remaining_slots:
                    indices = np.linspace(0, len(non_bon_offsets) - 1, remaining_slots, dtype=int)
                    non_bon_offsets = [non_bon_offsets[i] for i in indices]
                offsets = sorted(bon_offsets_in_range + non_bon_offsets)
            else:
                offsets = bon_offsets_in_range

        return offsets[:self.max_frames]  # Final safety check

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]

        video_path = str(self.video_root / sample["video_path"])
        question = sample["question"]

        # Get BoN offsets
        winner_offsets, loser_offsets = self._get_all_bon_offsets(sample)

        # Determine frames to sample
        sample_offsets = self._determine_sample_offsets(
            video_path, winner_offsets, loser_offsets
        )

        # Extract frames
        frames, valid_offsets = self.frame_extractor.extract_frames_at_offsets(
            video_path, sample_offsets
        )

        # Convert to PIL Images for processor
        pil_frames = [Image.fromarray(f) for f in frames]

        # Create offset to index mapping
        offset_to_idx = {off: i for i, off in enumerate(valid_offsets)}

        # Create soft labels using Gaussian smoothing
        soft_labels = create_soft_labels(
            valid_offsets,
            winner_offsets,
            self.gaussian_sigma
        )

        # Prepare text input
        query_text = self.query_template.format(query=question.lower())

        # Process images with SigLIP2 processor
        pixel_values = self.processor(
            images=pil_frames,
            return_tensors="pt"
        )["pixel_values"]  # [T, C, H, W]

        # Process text
        text_inputs = self.processor(
            text=[query_text],
            padding="max_length",
            max_length=64,
            return_tensors="pt"
        )

        # Create attention mask (SigLIP2 processor doesn't return it)
        input_ids = text_inputs["input_ids"]
        # attention_mask: 1 for non-padding tokens, 0 for padding
        # In SigLIP2, padding token is 0
        attention_mask = (input_ids != 0).long()

        # Map winner/loser offsets to frame indices for MIL loss
        winner_indices = [offset_to_idx[o] for o in winner_offsets if o in offset_to_idx]
        loser_indices = [offset_to_idx[o] for o in loser_offsets if o in offset_to_idx]

        # Get winner/loser group structure (for computing group features)
        mining = sample.get("mining_result", sample)

        # Support both bucket format and BoN format
        if "pos_bucket" in mining:
            # Bucket format: extract frame_indices from each round
            winner_groups = [
                [offset_to_idx[o] for o in round_data.get("frame_indices", []) if o in offset_to_idx]
                for round_data in mining.get("pos_bucket", [])
            ]
            loser_groups = [
                [offset_to_idx[o] for o in round_data.get("frame_indices", []) if o in offset_to_idx]
                for round_data in mining.get("neg_bucket", [])
            ]
        else:
            # BoN format: winner_offsets and loser_offsets are lists of lists
            winner_groups = [
                [offset_to_idx[o] for o in group if o in offset_to_idx]
                for group in mining.get("winner_offsets", [])
            ]
            loser_groups = [
                [offset_to_idx[o] for o in group if o in offset_to_idx]
                for group in mining.get("loser_offsets", [])
            ]

        return {
            "pixel_values": pixel_values,  # [T, C, H, W]
            "input_ids": input_ids.squeeze(0),  # [L]
            "attention_mask": attention_mask.squeeze(0),  # [L]
            "soft_labels": torch.tensor(soft_labels, dtype=torch.float32),  # [T]
            "winner_indices": winner_indices,
            "loser_indices": loser_indices,
            "winner_groups": winner_groups,
            "loser_groups": loser_groups,
            "frame_offsets": valid_offsets,
            "num_frames": len(valid_offsets),
            "sample_id": sample.get("unique_id", f"sample_{idx}"),
        }


def collate_fn(batch: List[Dict]) -> Dict:
    """
    Custom collate function to handle variable-length sequences.

    Pads frames and labels to max length in batch.
    """
    max_frames = max(item["num_frames"] for item in batch)
    batch_size = len(batch)

    # Get dimensions
    sample = batch[0]
    _, C, H, W = sample["pixel_values"].shape

    # Find max input_ids length in batch (may vary due to different queries)
    # SigLIP has max_position_embeddings=64, truncate if needed
    MAX_TEXT_LEN = 64
    max_L = min(max(item["input_ids"].shape[0] for item in batch), MAX_TEXT_LEN)

    # Initialize padded tensors
    pixel_values = torch.zeros(batch_size * max_frames, C, H, W)
    input_ids = torch.zeros(batch_size, max_L, dtype=torch.long)
    attention_mask = torch.zeros(batch_size, max_L, dtype=torch.long)
    soft_labels = torch.zeros(batch_size, max_frames)
    frame_mask = torch.zeros(batch_size, max_frames)  # 1 for valid frames

    winner_groups_batch = []
    loser_groups_batch = []
    frame_offsets_batch = []

    for i, item in enumerate(batch):
        T = item["num_frames"]

        # Fill pixel values
        start_idx = i * max_frames
        pixel_values[start_idx:start_idx + T] = item["pixel_values"]

        # Text inputs (handle variable length, truncate if > 64)
        L = min(item["input_ids"].shape[0], MAX_TEXT_LEN)
        input_ids[i, :L] = item["input_ids"][:L]
        attention_mask[i, :L] = item["attention_mask"][:L]

        # Labels and mask
        soft_labels[i, :T] = item["soft_labels"]
        frame_mask[i, :T] = 1.0

        # Winner/loser groups
        winner_groups_batch.append(item["winner_groups"])
        loser_groups_batch.append(item["loser_groups"])
        frame_offsets_batch.append(item["frame_offsets"])

    return {
        "pixel_values": pixel_values,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "soft_labels": soft_labels,
        "frame_mask": frame_mask,
        "frames_per_video": max_frames,
        "winner_groups": winner_groups_batch,
        "loser_groups": loser_groups_batch,
        "frame_offsets": frame_offsets_batch,
    }


def create_dataloaders(
    config,
    processor,
    split: str = "both",
    rank: int = 0,
    world_size: int = 1,
) -> Tuple[Optional[DataLoader], Optional[DataLoader]]:
    """
    Create train and/or validation dataloaders.

    Args:
        config: TrainConfig object
        processor: SigLIP2 processor
        split: "train", "val", or "both"
        rank: Process rank for distributed training
        world_size: Total number of processes

    Returns:
        train_loader, val_loader (either can be None depending on split)
    """
    train_loader = None
    val_loader = None
    is_distributed = world_size > 1

    max_samples = getattr(config, 'max_samples', None)
    use_preprocessed_frames = getattr(config, 'use_preprocessed_frames', False)

    # Choose dataset class based on config
    if use_preprocessed_frames:
        if rank == 0:
            print(f"[INFO] Using PreprocessedFramesDataset (10-20x faster, multi-worker enabled)")
        dataset_class = PreprocessedFramesDataset
        # Preprocessed frames can use multi-worker loading!
        effective_num_workers = config.num_workers
    else:
        if rank == 0:
            print(f"[INFO] Using BestOfNDataset with video decoding")
        dataset_class = BestOfNDataset
        # Video decoding requires num_workers=0 for GPU decode
        use_gpu_decode = getattr(config, 'use_gpu_decode', True)
        num_decode_gpus = getattr(config, 'num_decode_gpus', 2)
        enable_multi_gpu_decode = getattr(config, 'enable_multi_gpu_decode', True)
        local_rank = rank % torch.cuda.device_count() if is_distributed and torch.cuda.is_available() else 0
        effective_num_workers = 0 if use_gpu_decode else config.num_workers

    if split in ("train", "both"):
        if use_preprocessed_frames:
            train_dataset = PreprocessedFramesDataset(
                jsonl_path=config.jsonl_path,
                preprocessed_frames_root=config.preprocessed_frames_root,
                processor=processor,
                max_frames=config.max_frames,
                gaussian_sigma=config.gaussian_sigma,
                split="train",
                train_ratio=config.train_ratio,
                query_template=config.query_template,
                max_samples=max_samples,
            )
        else:
            train_dataset = BestOfNDataset(
                jsonl_path=config.jsonl_path,
                video_root=config.video_root,
                processor=processor,
                target_fps=config.target_fps,
                max_frames=config.max_frames,
                gaussian_sigma=config.gaussian_sigma,
                neighbor_range=config.neighbor_range,
                split="train",
                train_ratio=config.train_ratio,
                query_template=config.query_template,
                max_samples=max_samples,
                use_gpu_decode=use_gpu_decode,
                decode_gpu_id=local_rank,
                num_decode_gpus=num_decode_gpus,
                enable_multi_gpu_decode=enable_multi_gpu_decode,
            )

        # Use DistributedSampler for multi-GPU training
        if is_distributed:
            train_sampler = DistributedSampler(
                train_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                seed=42,
                drop_last=True,  # Avoid hang on uneven last batch
            )
            shuffle = False  # Sampler handles shuffling
        else:
            train_sampler = None
            shuffle = True

        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            sampler=train_sampler,
            shuffle=shuffle,
            num_workers=effective_num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
            prefetch_factor=2 if effective_num_workers > 0 else None,  # Prefetch batches
            persistent_workers=True if effective_num_workers > 0 else False,
        )
        if rank == 0:
            print(f"Train samples: {len(train_dataset)} (per GPU: {len(train_dataset) // world_size if is_distributed else len(train_dataset)})")
            print(f"Train DataLoader: num_workers={effective_num_workers}, batch_size={config.batch_size}")

    if split in ("val", "both"):
        if use_preprocessed_frames:
            val_dataset = PreprocessedFramesDataset(
                jsonl_path=config.jsonl_path,
                preprocessed_frames_root=config.preprocessed_frames_root,
                processor=processor,
                max_frames=config.max_frames,
                gaussian_sigma=config.gaussian_sigma,
                split="val",
                train_ratio=config.train_ratio,
                query_template=config.query_template,
                max_samples=max_samples,
            )
        else:
            val_dataset = BestOfNDataset(
                jsonl_path=config.jsonl_path,
                video_root=config.video_root,
                processor=processor,
                target_fps=config.target_fps,
                max_frames=config.max_frames,
                gaussian_sigma=config.gaussian_sigma,
                neighbor_range=config.neighbor_range,
                split="val",
                train_ratio=config.train_ratio,
                query_template=config.query_template,
                max_samples=max_samples,
                use_gpu_decode=use_gpu_decode,
                decode_gpu_id=local_rank,
                num_decode_gpus=num_decode_gpus,
                enable_multi_gpu_decode=enable_multi_gpu_decode,
            )

        # Use DistributedSampler for validation too
        if is_distributed:
            val_sampler = DistributedSampler(
                val_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=False,  # No shuffle for validation
                seed=42,
                drop_last=False,
            )
            shuffle_val = False
        else:
            val_sampler = None
            shuffle_val = False

        val_loader = DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            sampler=val_sampler,
            shuffle=shuffle_val,
            num_workers=effective_num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
            prefetch_factor=2 if effective_num_workers > 0 else None,  # Prefetch batches
            persistent_workers=True if effective_num_workers > 0 else False,
        )
        if rank == 0:
            print(f"Val samples: {len(val_dataset)} (per GPU: {len(val_dataset) // world_size if is_distributed else len(val_dataset)})")
            print(f"Val DataLoader: num_workers={effective_num_workers}, batch_size={config.batch_size}")

    return train_loader, val_loader


if __name__ == "__main__":
    # Quick test
    from config import TrainConfig
    from transformers import AutoProcessor

    config = TrainConfig()
    processor = AutoProcessor.from_pretrained(config.siglip_path)

    # Test dataset
    dataset = BestOfNDataset(
        jsonl_path=config.jsonl_path,
        video_root=config.video_root,
        processor=processor,
        target_fps=config.target_fps,
        max_frames=config.max_frames,
        gaussian_sigma=config.gaussian_sigma,
        neighbor_range=config.neighbor_range,
        split="train",
        max_samples=2,
    )

    print(f"Dataset size: {len(dataset)}")

    # Test single sample
    sample = dataset[0]
    print(f"Sample keys: {sample.keys()}")
    print(f"Pixel values shape: {sample['pixel_values'].shape}")
    print(f"Input IDs shape: {sample['input_ids'].shape}")
    print(f"Soft labels shape: {sample['soft_labels'].shape}")
    print(f"Num frames: {sample['num_frames']}")
    print(f"Winner groups: {len(sample['winner_groups'])}")
    print(f"Loser groups: {len(sample['loser_groups'])}")
