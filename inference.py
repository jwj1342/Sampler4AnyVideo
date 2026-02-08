"""
Inference pipeline for ScoutSampler.

Usage:
    python inference.py \
        --video_path /path/to/video.mp4 \
        --query "What is happening in the video?" \
        --top_k 16 \
        --model_path outputs/best.pt
"""

import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import argparse
import torch
import numpy as np
import cv2
from PIL import Image
from typing import Dict, List, Optional, Tuple
from pathlib import Path

from config import TrainConfig
from model import ScoutSampler, create_model
from dataset import VideoFrameExtractor


class ScoutSamplerInference:
    """Inference pipeline for ScoutSampler model."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        config: Optional[TrainConfig] = None,
        device: str = "cuda",
    ):
        """
        Initialize inference pipeline.

        Args:
            model_path: Path to trained model checkpoint (optional)
            config: TrainConfig object (uses default if not provided)
            device: Device to run inference on
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.config = config or TrainConfig()

        # Create model
        self.model = create_model(self.config)
        self.model = self.model.to(self.device)

        # Load checkpoint if provided
        if model_path is not None:
            self.load_checkpoint(model_path)

        self.model.eval()

        # Frame extractor
        self.frame_extractor = VideoFrameExtractor(self.config.target_fps)

        # Query template
        self.query_template = self.config.query_template

    def load_checkpoint(self, checkpoint_path: str):
        """Load model weights from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded model from: {checkpoint_path}")
        else:
            # Direct state dict
            self.model.load_state_dict(checkpoint)
            print(f"Loaded state dict from: {checkpoint_path}")

    @torch.no_grad()
    def predict_video(
        self,
        video_path: str,
        query: str,
        top_k: int = 16,
        return_frames: bool = False,
        batch_size: int = 16,
    ) -> Dict:
        """
        Run inference on a video and return top-k most relevant frames.

        Args:
            video_path: Path to video file
            query: User query string
            top_k: Number of top frames to return
            return_frames: Whether to return actual frame images
            batch_size: Batch size for processing frames

        Returns:
            {
                "frame_indices": List[int],  # Original frame indices in video
                "sampled_indices": List[int],  # Indices in sampled frames
                "scores": List[float],  # Relevance scores
                "all_scores": np.ndarray,  # Scores for all sampled frames
                "all_frame_indices": List[int],  # All sampled frame indices
                "frames": List[np.ndarray],  # Optional: frame images (RGB)
            }
        """
        # Extract frames at target FPS
        frames, frame_indices = self.frame_extractor.extract_uniform_frames(
            video_path,
            max_frames=self.config.max_frames
        )

        if len(frames) == 0:
            raise ValueError(f"No frames extracted from video: {video_path}")

        # Convert to PIL Images
        pil_frames = [Image.fromarray(f) for f in frames]

        # Prepare text input
        query_text = self.query_template.format(query=query.lower())

        # Process text (same for all frames)
        text_inputs = self.model.processor(
            text=[query_text],
            padding="max_length",
            truncation=True,  # Truncate if text is too long
            max_length=64,
            return_tensors="pt"
        )
        input_ids = text_inputs["input_ids"].to(self.device)

        # Handle attention_mask - create if not present
        if "attention_mask" in text_inputs:
            attention_mask = text_inputs["attention_mask"].to(self.device)
        else:
            # Create attention_mask manually (all 1s for valid tokens)
            attention_mask = torch.ones_like(input_ids).to(self.device)

        # Process frames in batches
        all_scores = []

        for i in range(0, len(pil_frames), batch_size):
            batch_frames = pil_frames[i:i + batch_size]

            # Process images
            pixel_values = self.model.processor(
                images=batch_frames,
                return_tensors="pt"
            )["pixel_values"].to(self.device)

            # Get scores
            batch_size_actual = len(batch_frames)
            scores = self.model(
                pixel_values=pixel_values,
                input_ids=input_ids.expand(1, -1),
                attention_mask=attention_mask.expand(1, -1),
                frames_per_video=batch_size_actual,
            )

            all_scores.append(scores.cpu().numpy().flatten())

        # Concatenate all scores
        all_scores = np.concatenate(all_scores)

        # Get top-k indices
        top_k = min(top_k, len(all_scores))
        top_indices = np.argsort(all_scores)[-top_k:][::-1]  # Descending order

        # Map to original frame indices
        top_frame_indices = [frame_indices[i] for i in top_indices]
        top_scores = [float(all_scores[i]) for i in top_indices]

        result = {
            "frame_indices": top_frame_indices,
            "sampled_indices": top_indices.tolist(),
            "scores": top_scores,
            "all_scores": all_scores,
            "all_frame_indices": frame_indices,
            "video_path": video_path,
            "query": query,
        }

        # Optionally return frame images
        if return_frames:
            result["frames"] = [frames[i] for i in top_indices]

        return result

    @torch.no_grad()
    def score_frames(
        self,
        frames: List[np.ndarray],
        query: str,
        batch_size: int = 16,
    ) -> np.ndarray:
        """
        Score a list of frames against a query.

        Args:
            frames: List of RGB numpy arrays [H, W, C]
            query: User query string
            batch_size: Batch size for processing

        Returns:
            scores: np.ndarray of shape [num_frames]
        """
        # Convert to PIL Images
        pil_frames = [Image.fromarray(f) for f in frames]

        # Prepare text input
        query_text = self.query_template.format(query=query.lower())

        text_inputs = self.model.processor(
            text=[query_text],
            padding="max_length",
            truncation=True,  # Truncate if text is too long
            max_length=64,
            return_tensors="pt"
        )
        input_ids = text_inputs["input_ids"].to(self.device)

        # Handle attention_mask - create if not present
        if "attention_mask" in text_inputs:
            attention_mask = text_inputs["attention_mask"].to(self.device)
        else:
            # Create attention_mask manually (all 1s for valid tokens)
            attention_mask = torch.ones_like(input_ids).to(self.device)

        # Process frames in batches
        all_scores = []

        for i in range(0, len(pil_frames), batch_size):
            batch_frames = pil_frames[i:i + batch_size]

            pixel_values = self.model.processor(
                images=batch_frames,
                return_tensors="pt"
            )["pixel_values"].to(self.device)

            batch_size_actual = len(batch_frames)
            scores = self.model(
                pixel_values=pixel_values,
                input_ids=input_ids.expand(1, -1),
                attention_mask=attention_mask.expand(1, -1),
                frames_per_video=batch_size_actual,
            )

            all_scores.append(scores.cpu().numpy().flatten())

        return np.concatenate(all_scores)


def save_frames(
    frames: List[np.ndarray],
    frame_indices: List[int],
    scores: List[float],
    output_dir: str,
    prefix: str = "frame",
):
    """Save frames with their scores as filenames."""
    os.makedirs(output_dir, exist_ok=True)

    for i, (frame, idx, score) in enumerate(zip(frames, frame_indices, scores)):
        filename = f"{prefix}_{i:02d}_idx{idx:06d}_score{score:.3f}.jpg"
        filepath = os.path.join(output_dir, filename)

        # Convert RGB to BGR for cv2
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.imwrite(filepath, frame_bgr)

    print(f"Saved {len(frames)} frames to: {output_dir}")


def visualize_scores(
    all_scores: np.ndarray,
    frame_indices: List[int],
    top_indices: List[int],
    output_path: str,
):
    """Visualize score distribution over video timeline."""
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(14, 4))

        # Plot all scores
        ax.plot(frame_indices, all_scores, 'b-', alpha=0.7, label='Frame scores')

        # Highlight top-k frames
        top_frame_idx = [frame_indices[i] for i in top_indices]
        top_scores_vals = [all_scores[i] for i in top_indices]
        ax.scatter(top_frame_idx, top_scores_vals, c='red', s=50, zorder=5, label='Top-k frames')

        ax.set_xlabel('Frame Index')
        ax.set_ylabel('Relevance Score')
        ax.set_title('ScoutSampler Frame Relevance Scores')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()

        print(f"Saved visualization to: {output_path}")

    except ImportError:
        print("matplotlib not installed, skipping visualization")


def main():
    parser = argparse.ArgumentParser(description="ScoutSampler Inference")

    parser.add_argument(
        "--video_path",
        type=str,
        required=True,
        help="Path to video file"
    )
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="User query for frame selection"
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=16,
        help="Number of top frames to return"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to trained model checkpoint"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./inference_results",
        help="Directory to save output frames"
    )
    parser.add_argument(
        "--save_frames",
        action="store_true",
        help="Save top-k frames as images"
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Generate score visualization"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run inference on"
    )

    args = parser.parse_args()

    # Initialize inference pipeline
    print("Initializing ScoutSampler...")
    inference = ScoutSamplerInference(
        model_path=args.model_path,
        device=args.device,
    )

    # Run inference
    print(f"\nProcessing video: {args.video_path}")
    print(f"Query: {args.query}")
    print(f"Top-k: {args.top_k}")

    result = inference.predict_video(
        video_path=args.video_path,
        query=args.query,
        top_k=args.top_k,
        return_frames=args.save_frames,
    )

    # Print results
    print(f"\n{'='*50}")
    print("Results:")
    print(f"{'='*50}")
    print(f"Total frames sampled: {len(result['all_frame_indices'])}")
    print(f"\nTop-{args.top_k} frames:")

    for i, (idx, score) in enumerate(zip(result['frame_indices'], result['scores'])):
        print(f"  {i+1:2d}. Frame {idx:6d} | Score: {score:.4f}")

    # Save frames if requested
    if args.save_frames and 'frames' in result:
        output_dir = os.path.join(args.output_dir, Path(args.video_path).stem)
        save_frames(
            result['frames'],
            result['frame_indices'],
            result['scores'],
            output_dir,
        )

    # Generate visualization if requested
    if args.visualize:
        output_dir = os.path.join(args.output_dir, Path(args.video_path).stem)
        os.makedirs(output_dir, exist_ok=True)
        vis_path = os.path.join(output_dir, "score_visualization.png")
        visualize_scores(
            result['all_scores'],
            result['all_frame_indices'],
            result['sampled_indices'][:args.top_k],
            vis_path,
        )

    print(f"\nInference completed!")

    return result


if __name__ == "__main__":
    main()
