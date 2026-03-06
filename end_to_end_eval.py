"""
End-to-end evaluation of ScoutSampler using LLM (Qwen2.5-VL) for question answering.

This module evaluates the actual downstream task performance by:
1. Using ScoutSampler to score frames at 1fps (sparse sampling to reduce computation)
2. Identifying high-score regions as "buckets" using peak detection
3. Selecting top-K buckets and taking the highest-scoring frame from each bucket
4. Feeding selected frames to Qwen2.5-VL for question answering
5. Computing accuracy by comparing predictions with ground truth

Key improvements:
- Bucket-based frame selection for better temporal coverage
- 1fps sampling to avoid computation explosion
- Chain-of-Thought prompting for better LLM performance
- Robust answer extraction with multiple fallback patterns
"""

import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import warnings
warnings.filterwarnings("ignore")

import json
import subprocess
import torch
import av
import numpy as np
from PIL import Image
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from tqdm import tqdm
import re
from scipy.signal import find_peaks
from scipy.ndimage import maximum_filter1d
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt


# MCQ prompt template (from BaselineDesign)
MCQ_SYSTEM_PROMPT = """Carefully watch this video and pay attention to every detail. Based on your observations, select the best option that accurately addresses the question."""

MCQ_USER_TEMPLATE = """{question}

Please follow this format:
1. First, provide your reasoning and analysis based on the video content
2. Then, clearly state your final answer as "Final Answer: (X)" where X is the option letter"""


def format_mcq_question(question: str, candidates: List[str]) -> str:
    """Format question with lettered options."""
    formatted = f"Question: {question}\nOptions:\n"
    for idx, candidate in enumerate(candidates):
        letter = chr(ord('A') + idx)
        formatted += f"({letter}) {candidate}\n"
    return formatted.strip()


def build_mcq_conversation(
    question: str,
    candidates: List[str],
    include_system: bool = True,
) -> List[Dict[str, Any]]:
    """Build conversation for MCQ task with CoT prompting."""
    formatted_question = format_mcq_question(question, candidates)
    full_prompt = MCQ_USER_TEMPLATE.format(question=formatted_question)

    messages = []
    if include_system:
        messages.append({
            "role": "system",
            "content": MCQ_SYSTEM_PROMPT
        })

    messages.append({
        "role": "user",
        "content": [
            {"type": "video"},  # Placeholder
            {"type": "text", "text": full_prompt}
        ]
    })

    return messages


def extract_answer_option(text: str, valid_options: List[str] = ['A', 'B', 'C', 'D']) -> Optional[str]:
    """
    Extract answer option from LLM output with multiple fallback patterns.

    Priority order:
    1. "Final Answer: (X)" format (preferred CoT format)
    2. Last occurrence of "(X)" pattern
    3. "answer is X" or "option X" patterns
    4. First character if it's a valid option

    Args:
        text: Model output text
        valid_options: List of valid option letters

    Returns:
        Extracted option letter or None
    """
    if not text:
        return None

    text = text.strip()

    # Pattern 1: "Final Answer: (X)" or "Final Answer: X"
    match = re.search(r'Final\s+Answer:\s*\(?([A-Za-z])\)?', text, re.IGNORECASE)
    if match:
        option = match.group(1).upper()
        if option in valid_options:
            return option

    # Pattern 2: Find all "(X)" and take the last one
    matches = re.findall(r'\(([A-Za-z])\)', text)
    if matches:
        for option in reversed(matches):
            option = option.upper()
            if option in valid_options:
                return option

    # Pattern 3: "answer is X" or "option X"
    match = re.search(r'(?:answer|option)\s+is\s+\(?([A-Za-z])\)?', text, re.IGNORECASE)
    if match:
        option = match.group(1).upper()
        if option in valid_options:
            return option

    # Pattern 4: Standalone letter
    match = re.search(r'\b([A-Z])\b', text)
    if match:
        option = match.group(1)
        if option in valid_options:
            return option

    # Pattern 5: First character
    if text[0].upper() in valid_options:
        return text[0].upper()

    return None


def detect_score_buckets(
    scores: np.ndarray,
    min_bucket_distance: int = 10,
    prominence_threshold: float = 0.1,
) -> List[Tuple[int, int, float]]:
    """
    Detect high-score regions (buckets) using peak detection.

    A bucket is a contiguous region of high scores. We use peak detection
    to identify local maxima, then expand around each peak to form buckets.

    Args:
        scores: [T] array of frame scores
        min_bucket_distance: Minimum frames between bucket peaks
        prominence_threshold: Minimum prominence for peak detection

    Returns:
        List of (peak_idx, bucket_start, bucket_end, peak_score) tuples
    """
    if len(scores) == 0:
        return []

    # Adaptive prominence threshold based on score distribution
    # Use the minimum of: (1) provided threshold, (2) 20% of score range
    # This ensures peak detection works even when score variance is small
    score_range = np.max(scores) - np.min(scores)
    adaptive_prominence = min(prominence_threshold, max(score_range * 0.2, 1e-4))

    # Find peaks in the score curve
    peaks, properties = find_peaks(
        scores,
        distance=min_bucket_distance,
        prominence=adaptive_prominence,
    )

    if len(peaks) == 0:
        # No peaks found, return the global maximum as a single bucket
        peak_idx = np.argmax(scores)
        return [(peak_idx, peak_idx, peak_idx, scores[peak_idx])]

    # Sort peaks by score (descending)
    peak_scores = scores[peaks]
    sorted_indices = np.argsort(peak_scores)[::-1]
    sorted_peaks = peaks[sorted_indices]

    # For each peak, define bucket boundaries
    buckets = []
    for peak_idx in sorted_peaks:
        # Expand left until score drops below threshold
        left = peak_idx
        threshold = scores[peak_idx] * 0.5  # 50% of peak
        while left > 0 and scores[left - 1] >= threshold:
            left -= 1

        # Expand right
        right = peak_idx
        while right < len(scores) - 1 and scores[right + 1] >= threshold:
            right += 1

        buckets.append((peak_idx, left, right, scores[peak_idx]))

    return buckets


def select_frames_by_buckets(
    scores: np.ndarray,
    offsets: List[int],
    top_k_buckets: int = 16,
    min_bucket_distance: int = 10,
) -> Tuple[List[int], List[int], List[float]]:
    """
    Select frames using bucket-based strategy.

    Strategy:
    1. Detect high-score buckets (contiguous regions)
    2. Select top-K buckets by peak score
    3. From each bucket, take the frame with highest score
    4. If buckets < top_k, fill remaining slots with top-scoring frames

    This ensures temporal diversity and ALWAYS returns top_k frames.

    Args:
        scores: [T] array of frame scores
        offsets: [T] list of frame indices in original video
        top_k_buckets: Number of buckets to select (will always return this many frames)
        min_bucket_distance: Minimum frames between buckets

    Returns:
        selected_offsets: Frame indices in original video
        selected_indices: Indices in the scored frames array
        selected_scores: Scores of selected frames
    """
    # Detect buckets
    buckets = detect_score_buckets(
        scores,
        min_bucket_distance=min_bucket_distance,
        prominence_threshold=0.05,
    )

    # Select top-K buckets
    top_buckets = buckets[:min(top_k_buckets, len(buckets))]

    # From each bucket, select the highest-scoring frame
    selected_indices = []
    selected_offsets = []
    selected_scores = []

    for peak_idx, left, right, peak_score in top_buckets:
        # Take the peak frame from this bucket
        selected_indices.append(peak_idx)
        selected_offsets.append(offsets[peak_idx])
        selected_scores.append(peak_score)

    # If we have fewer frames than top_k, fill with highest-scoring remaining frames
    if len(selected_indices) < top_k_buckets and len(scores) > 0:
        # Get all frame indices sorted by score
        all_indices = np.argsort(scores)[::-1]  # Descending order

        # Filter out already selected frames
        selected_set = set(selected_indices)
        remaining_indices = [idx for idx in all_indices if idx not in selected_set]

        # Add remaining frames to reach top_k
        needed = min(top_k_buckets - len(selected_indices), len(remaining_indices))
        for idx in remaining_indices[:needed]:
            selected_indices.append(int(idx))
            selected_offsets.append(offsets[idx])
            selected_scores.append(float(scores[idx]))

    # Sort by time (original video order) for better temporal coherence
    sorted_data = sorted(zip(selected_offsets, selected_indices, selected_scores))
    selected_offsets, selected_indices, selected_scores = zip(*sorted_data) if sorted_data else ([], [], [])

    return list(selected_offsets), list(selected_indices), list(selected_scores)


def plot_score_curve(
    scores: np.ndarray,
    offsets: List[int],
    selected_indices: List[int],
    video_path: str,
    question: str,
    video_fps: float = 30.0,
    figsize: Tuple[int, int] = (12, 4),
    winner_frames: Optional[List[int]] = None,
) -> plt.Figure:
    """
    Create a visualization of the frame score curve with selected frames.

    Args:
        scores: [T] array of frame scores
        offsets: [T] list of frame indices in original video
        selected_indices: Indices of selected frames in the scores array
        video_path: Path to video (for title)
        question: Question text (for title)
        video_fps: Video FPS for time axis
        figsize: Figure size
        winner_frames: Optional list of winner frame indices (pos_bucket frames) from ground truth

    Returns:
        matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Convert offsets to time (seconds)
    times = np.array(offsets) / video_fps if video_fps > 0 else np.array(offsets)

    # Plot score curve
    ax.plot(times, scores, 'b-', linewidth=1.5, alpha=0.7, label='Frame scores')
    ax.fill_between(times, scores, alpha=0.2)

    # Mark winner frames (ground truth positive frames) with green vertical spans
    if winner_frames is not None and len(winner_frames) > 0:
        winner_times = np.array(winner_frames) / video_fps if video_fps > 0 else np.array(winner_frames)
        for wt in winner_times:
            # Add vertical line for each winner frame
            ax.axvline(x=wt, color='green', linestyle='-', alpha=0.4, linewidth=1.5, zorder=1)
        # Add a dummy plot for legend
        ax.plot([], [], color='green', linestyle='-', alpha=0.4, linewidth=1.5,
                label=f'Winner frames (n={len(winner_frames)})')

    # Mark selected frames
    selected_times = times[selected_indices]
    selected_scores = scores[selected_indices]
    ax.scatter(selected_times, selected_scores, c='red', s=80, zorder=5,
               label=f'Selected frames (n={len(selected_indices)})', marker='*')

    # Add vertical lines for selected frames
    for t in selected_times:
        ax.axvline(x=t, color='red', linestyle='--', alpha=0.3, linewidth=0.8)

    # Formatting
    ax.set_xlabel('Time (seconds)', fontsize=11)
    ax.set_ylabel('Relevance Score', fontsize=11)

    # Title with video name and truncated question
    video_name = Path(video_path).name
    question_short = question[:60] + '...' if len(question) > 60 else question
    ax.set_title(f'{video_name}\n"{question_short}"', fontsize=10)

    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='upper right', fontsize=9)

    # Add statistics text box
    stats_text = f'Mean: {np.mean(scores):.3f}\nMax: {np.max(scores):.3f}\nStd: {np.std(scores):.3f}'
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    return fig


class EndToEndEvaluator:
    """
    End-to-end evaluator using ScoutSampler + Qwen2.5-VL.

    Workflow:
    1. Extract frames at 1fps (sparse sampling)
    2. Score frames using ScoutSampler
    3. Detect high-score buckets
    4. Select top-K buckets, one frame per bucket
    5. Feed selected frames to Qwen2.5-VL
    6. Compare prediction with ground truth
    """

    def __init__(
        self,
        scout_sampler_model,
        scout_processor,
        qwen_model_path: str = "/jiangwenjia/model/Qwen/Qwen2.5-VL-7B-Instruct",
        scout_device: str = "cuda:0",
        qwen_device: str = "cuda:1",
        top_k_buckets: int = 16,
        target_fps: float = 1.0,
        min_bucket_distance: int = 10,
        query_template: str = "The current frame contains content related to: {query}",
    ):
        """
        Args:
            scout_sampler_model: Trained ScoutSampler model
            scout_processor: SigLIP2 processor
            qwen_model_path: Path to Qwen2.5-VL model
            scout_device: Device for ScoutSampler (default: cuda:0)
            qwen_device: Device for Qwen model (default: cuda:1)
            top_k_buckets: Number of buckets to select
            target_fps: FPS for frame extraction (1.0 = 1fps to reduce computation)
            min_bucket_distance: Minimum frames between bucket peaks
            query_template: Query template for ScoutSampler
        """
        self.scout_device = torch.device(scout_device if torch.cuda.is_available() else "cpu")
        self.qwen_device = torch.device(qwen_device if torch.cuda.is_available() else "cpu")
        self.top_k_buckets = top_k_buckets
        self.target_fps = target_fps
        self.min_bucket_distance = min_bucket_distance
        self.query_template = query_template

        # ScoutSampler on GPU 0
        self.scout_model = scout_sampler_model.to(self.scout_device)
        self.scout_processor = scout_processor
        self.scout_model.eval()
        print(f"ScoutSampler loaded on {self.scout_device}")

        # Initialize Qwen2.5-VL on GPU 1
        print(f"Loading Qwen2.5-VL model on {self.qwen_device}...")
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

        self.qwen_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            qwen_model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map={"": self.qwen_device},  # Force all layers to qwen_device
        )
        self.qwen_model.eval()

        self.qwen_processor = AutoProcessor.from_pretrained(qwen_model_path)
        self.qwen_processor.tokenizer.padding_side = "left"

        print(f"Qwen2.5-VL loaded successfully on {self.qwen_device}")

        # Print GPU memory allocation
        print(f"\nGPU Memory Allocation:")
        if torch.cuda.is_available():
            if self.scout_device.type == 'cuda':
                scout_mem = torch.cuda.memory_allocated(self.scout_device.index) / 1024**3
                print(f"  {self.scout_device}: {scout_mem:.2f} GB (ScoutSampler)")
            if self.qwen_device.type == 'cuda':
                qwen_mem = torch.cuda.memory_allocated(self.qwen_device.index) / 1024**3
                print(f"  {self.qwen_device}: {qwen_mem:.2f} GB (Qwen2.5-VL)")

    def extract_frames_at_fps(self, video_path: str) -> Tuple[List[Image.Image], List[int], float]:
        """
        Extract frames at target FPS using ffmpeg-CPU subprocess pipe (sequential decode).

        Benchmark: ffmpeg-CPU ~44 fps vs PyAV seek-per-frame ~7 fps for sequential 1fps 1080p.
        For a 600s video at 1fps: ~13s (ffmpeg-CPU) vs ~81s (PyAV seek).

        Returns:
            frames: List of PIL Images
            offsets: List of frame indices in original video
            video_fps: Original video FPS
        """
        # Step 1: Read video metadata from header only (no decoding)
        container = av.open(video_path)
        stream = container.streams.video[0]
        video_fps = float(stream.average_rate) if stream.average_rate else 30.0
        width = stream.width
        height = stream.height
        container.close()

        sample_interval = max(1, int(round(video_fps / self.target_fps)))

        # Step 2: ffmpeg-CPU pipe — sequential decode with fps filter (~44fps benchmark)
        cmd = [
            'ffmpeg', '-i', video_path,
            '-vf', f'fps={self.target_fps}',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-',
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        frame_size = width * height * 3

        frames = []
        offsets = []
        frame_idx = 0
        while True:
            raw = proc.stdout.read(frame_size)
            if len(raw) < frame_size:
                break
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
            frames.append(Image.fromarray(arr))
            offsets.append(frame_idx * sample_interval)
            frame_idx += 1

        proc.stdout.close()
        proc.wait()

        return frames, offsets, video_fps

    def extract_frames_by_indices(self, video_path: str, frame_indices: List[int]) -> List[Image.Image]:
        """Extract specific frames by indices using PyAV seek."""
        container = av.open(video_path)
        stream = container.streams.video[0]
        video_fps = float(stream.average_rate) if stream.average_rate else 30.0
        time_base = stream.time_base

        # Sort indices for efficient sequential seeking, track original order
        indexed_pairs = sorted(enumerate(frame_indices), key=lambda x: x[1])
        result = [None] * len(frame_indices)

        last_frame = None
        for orig_idx, frame_idx in indexed_pairs:
            try:
                target_sec = frame_idx / video_fps
                ts = int(target_sec / time_base)
                container.seek(ts, stream=stream)
                for frame in container.decode(stream):
                    pil_img = frame.to_image()
                    result[orig_idx] = pil_img
                    last_frame = pil_img
                    break
            except Exception:
                pass

        container.close()

        # Fill any missing frames with fallback
        for i in range(len(result)):
            if result[i] is None:
                if last_frame is not None:
                    result[i] = last_frame.copy()
                else:
                    result[i] = Image.new('RGB', (224, 224), color='black')

        return result

    @torch.no_grad()
    def score_frames_with_scout(
        self,
        frames: List[Image.Image],
        query: str,
        max_batch_frames: int = 512,
    ) -> np.ndarray:
        """
        Score frames using ScoutSampler with batch processing to avoid OOM.

        Args:
            frames: List of PIL images
            query: Query text
            max_batch_frames: Maximum frames per batch (to avoid OOM)

        Returns:
            scores: [T] array of relevance scores
        """
        # Prepare text query
        query_text = self.query_template.format(query=query.lower())

        # Process text once (same for all batches)
        text_inputs = self.scout_processor(
            text=[query_text],
            padding="max_length",
            max_length=64,
            return_tensors="pt"
        )
        input_ids = text_inputs["input_ids"].to(self.scout_device)
        attention_mask = (input_ids != 0).long()

        # Process frames in batches to avoid OOM
        T = len(frames)
        all_scores = []

        for start_idx in range(0, T, max_batch_frames):
            end_idx = min(start_idx + max_batch_frames, T)
            batch_frames = frames[start_idx:end_idx]
            batch_size = len(batch_frames)

            # Process images for this batch
            pixel_values = self.scout_processor(
                images=batch_frames,
                return_tensors="pt"
            )["pixel_values"].to(self.scout_device)  # [batch_size, C, H, W]

            # Get scores for this batch
            batch_scores = self.scout_model(
                pixel_values,
                input_ids,
                attention_mask,
                frames_per_video=batch_size,
            )  # [1, batch_size]

            # DEBUG: Check if scores are valid
            if start_idx == 0:
                print(f"  [DEBUG] Model training mode: {self.scout_model.training}")
                print(f"  [DEBUG] First batch scores: {batch_scores.squeeze(0)[:5].cpu().numpy()}")
                print(f"  [DEBUG] pixel_values range: [{pixel_values.min():.3f}, {pixel_values.max():.3f}]")

            # Move to CPU and collect
            all_scores.append(batch_scores.squeeze(0).cpu())

            # Clean up batch
            del pixel_values, batch_scores
            if self.scout_device.type == 'cuda':
                torch.cuda.empty_cache()

        # Concatenate all batch scores
        scores = torch.cat(all_scores, dim=0).numpy()  # [T]

        # Final cleanup
        del input_ids, attention_mask
        if self.scout_device.type == 'cuda':
            torch.cuda.empty_cache()

        return scores

    @torch.no_grad()
    def run_qwen_inference(
        self,
        frames: List[Image.Image],
        question: str,
        candidates: List[str],
        video_fps: float = 1.0,
    ) -> str:
        """
        Run Qwen2.5-VL inference on selected frames.

        Uses qwen_vl_utils.process_vision_info for correct input format.

        Returns:
            prediction: Model's text output
        """
        # Build conversation with frames as video placeholder
        # This is the correct format used in BaselineDesign
        messages = build_mcq_conversation(question, candidates, include_system=True)

        # Inject frames into conversation (replace video placeholder)
        conversation = self._inject_frames(messages, frames)

        # Apply chat template
        text_prompt = self.qwen_processor.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True
        )

        # Process vision info using qwen_vl_utils (THE KEY FIX!)
        # This correctly handles the vision inputs and returns proper video_kwargs
        try:
            from qwen_vl_utils import process_vision_info
            image_inputs, video_inputs, video_kwargs = process_vision_info(
                conversation,
                return_video_kwargs=True
            )
        except ImportError:
            print("Warning: qwen_vl_utils not available, using fallback")
            image_inputs = None
            video_inputs = frames
            video_kwargs = {'fps': [video_fps]}

        # Process inputs with correct parameters
        inputs = self.qwen_processor(
            text=[text_prompt],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
            **video_kwargs  # This includes fps and other temporal info
        ).to(self.qwen_device)

        # Generate with deterministic decoding for evaluation
        output_ids = self.qwen_model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
            num_beams=1,
        )

        # Decode - only the generated part
        input_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[0][input_len:]

        prediction = self.qwen_processor.decode(
            generated_ids,
            skip_special_tokens=True
        )

        # Clean up GPU 1 cache
        del inputs, output_ids, generated_ids
        if self.qwen_device.type == 'cuda':
            torch.cuda.empty_cache()

        return prediction.strip()

    def _inject_frames(
        self,
        conversation: List[Dict[str, Any]],
        frames: List[Image.Image]
    ) -> List[Dict[str, Any]]:
        """
        Replace video placeholder with actual frames.

        This follows the BaselineDesign pattern.
        """
        import copy
        conversation = copy.deepcopy(conversation)

        for message in conversation:
            if message["role"] == "user":
                content = message["content"]
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "video":
                            # Replace placeholder with actual frames
                            item["video"] = frames
                            # Add fps info if not present
                            if "fps" not in item:
                                item["fps"] = 1.0

        return conversation

    def evaluate_single_sample(
        self,
        video_path: str,
        question: str,
        candidates: List[str],
        ground_truth: str,
        winner_frames: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate a single sample end-to-end.

        Args:
            winner_frames: Optional list of winner frame indices (pos_bucket frames) from ground truth

        Returns:
            result: Dict with evaluation results
        """
        try:
            # Step 1: Extract frames at 1fps (sparse sampling)
            frames, offsets, video_fps = self.extract_frames_at_fps(video_path)

            if len(frames) == 0:
                return {
                    'correct': False,
                    'prediction': 'ERROR: No frames extracted',
                    'ground_truth': ground_truth,
                    'error': 'No frames extracted',
                }

            # Step 2: Score frames with ScoutSampler
            scores = self.score_frames_with_scout(frames, question, max_batch_frames=512)

            # Step 3: Select frames using bucket strategy
            selected_offsets, selected_indices, selected_scores = select_frames_by_buckets(
                scores=scores,
                offsets=offsets,
                top_k_buckets=self.top_k_buckets,
                min_bucket_distance=self.min_bucket_distance,
            )

            # Print frame selection details for debugging
            print(f"\n{'─'*60}")
            print(f"📊 Frame Selection Analysis")
            print(f"{'─'*60}")
            print(f"Video: {os.path.basename(video_path)}")
            print(f"Question: {question[:80]}...")
            print(f"Total frames extracted: {len(frames)} (at {video_fps:.1f} fps → 1 fps)")
            print(f"Score statistics:")
            print(f"  - Mean: {np.mean(scores):.4f}")
            print(f"  - Max:  {np.max(scores):.4f}")
            print(f"  - Min:  {np.min(scores):.4f}")
            print(f"  - Std:  {np.std(scores):.4f}")
            print(f"\nSelected {len(selected_offsets)} frames (top-{self.top_k_buckets} buckets):")
            for i, (offset, score) in enumerate(zip(selected_offsets, selected_scores)):
                time_sec = offset / video_fps if video_fps > 0 else offset
                print(f"  [{i+1:2d}] Frame {offset:5d} (t={time_sec:6.1f}s) | score={score:.4f}")
            print(f"Ground truth: {ground_truth}")
            print(f"{'─'*60}\n")

            if len(selected_offsets) == 0:
                return {
                    'correct': False,
                    'prediction': 'ERROR: No frames selected',
                    'ground_truth': ground_truth,
                    'error': 'No frames selected by bucket strategy',
                }

            # Generate score curve visualization
            try:
                score_curve_fig = plot_score_curve(
                    scores=scores,
                    offsets=offsets,
                    selected_indices=selected_indices,
                    video_path=video_path,
                    question=question,
                    video_fps=video_fps,
                    winner_frames=winner_frames,
                )
            except Exception as e:
                print(f"Warning: Failed to generate score curve plot: {e}")
                score_curve_fig = None

            # Step 4: Extract selected frames from original video
            selected_frames = self.extract_frames_by_indices(video_path, selected_offsets)

            # Step 5: Run Qwen2.5-VL inference
            prediction = self.run_qwen_inference(
                selected_frames,
                question,
                candidates,
                video_fps=video_fps,
            )

            # Step 6: Extract answer options and compare
            valid_options = [chr(ord('A') + i) for i in range(len(candidates))]
            pred_option = extract_answer_option(prediction, valid_options)
            # Ground truth may be text (e.g. "Yellow") or a letter (e.g. "A").
            # First try to match against candidates list, then fall back to letter extraction.
            gt_option = None
            if candidates:
                for i, cand in enumerate(candidates):
                    if ground_truth.strip().lower() == cand.strip().lower():
                        gt_option = chr(ord('A') + i)
                        break
            if gt_option is None:
                gt_option = extract_answer_option(ground_truth, valid_options)

            correct = (pred_option == gt_option) if (pred_option and gt_option) else False

            # Print prediction results
            print(f"🤖 Qwen Prediction:")
            print(f"  Raw output: {prediction[:150]}...")
            print(f"  Extracted option: {pred_option}")
            print(f"  Ground truth: {gt_option}")
            print(f"  Result: {'✓ CORRECT' if correct else '✗ INCORRECT'}")
            print(f"{'─'*60}\n")

            return {
                'correct': correct,
                'prediction': prediction,
                'prediction_option': pred_option,
                'ground_truth': ground_truth,
                'ground_truth_option': gt_option,
                'num_frames_scored': len(frames),
                'num_buckets_detected': len(selected_offsets),
                'selected_frame_indices': selected_offsets,
                'selected_scores': selected_scores,
                'mean_score': float(np.mean(scores)),
                'max_score': float(np.max(scores)),
                'score_curve_fig': score_curve_fig,  # matplotlib Figure for visualization
                'video_path': video_path,
                'question': question,
            }

        except Exception as e:
            import traceback
            error_details = f"{str(e)}\n{traceback.format_exc()}"
            print(f"\n⚠️  E2E Evaluation Error: {error_details}")
            return {
                'correct': False,
                'prediction': f'ERROR: {str(e)}',
                'ground_truth': ground_truth,
                'error': error_details,
            }

    def evaluate_dataset(
        self,
        dataset_jsonl: str,
        video_root: str,
        max_samples: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate entire dataset end-to-end.

        Args:
            dataset_jsonl: Path to JSONL file
            video_root: Root directory for videos
            max_samples: Maximum number of samples to evaluate

        Returns:
            results: Dict with aggregated metrics
        """
        video_root = Path(video_root)

        # Load samples
        with open(dataset_jsonl, 'r') as f:
            samples = [json.loads(line) for line in f]

        if max_samples:
            samples = samples[:max_samples]

        print(f"\n{'='*60}")
        print(f"End-to-End Evaluation: {len(samples)} samples")
        print(f"Strategy: Bucket-based frame selection (top-{self.top_k_buckets} buckets)")
        print(f"Sampling: {self.target_fps} FPS")
        print(f"{'='*60}\n")

        per_sample_results = []
        score_curve_figs = []  # Collect all matplotlib figures
        correct_count = 0
        error_count = 0

        for sample in tqdm(samples, desc="E2E Evaluation"):
            video_path = str(video_root / sample['video_path'])
            question = sample['question']
            candidates = sample.get('candidates', [])
            ground_truth = sample['ground_truth']

            # Extract winner frames from mining_result (pos_bucket)
            winner_frames = None
            if 'mining_result' in sample and 'pos_bucket' in sample['mining_result']:
                # Collect all frame_indices from pos_bucket
                winner_frames = []
                for bucket in sample['mining_result']['pos_bucket']:
                    if 'frame_indices' in bucket:
                        winner_frames.extend(bucket['frame_indices'])
                winner_frames = sorted(list(set(winner_frames)))  # Remove duplicates and sort

            result = self.evaluate_single_sample(
                video_path,
                question,
                candidates,
                ground_truth,
                winner_frames=winner_frames,
            )

            if result.get('error'):
                error_count += 1
            elif result['correct']:
                correct_count += 1

            # Collect score curve figure
            if 'score_curve_fig' in result and result['score_curve_fig'] is not None:
                score_curve_figs.append(result['score_curve_fig'])

            per_sample_results.append({
                'sample_id': sample.get('sample_id', 'unknown'),
                **result
            })

        accuracy = correct_count / len(samples) if len(samples) > 0 else 0.0

        return {
            'accuracy': accuracy,
            'total_samples': len(samples),
            'correct_samples': correct_count,
            'error_samples': error_count,
            'per_sample_results': per_sample_results,
            'score_curve_figs': score_curve_figs,  # List of matplotlib Figures
        }


def run_end_to_end_eval(
    model,
    processor,
    config,
    val_dataset_jsonl: Optional[str] = None,
    max_eval_samples: Optional[int] = None,
    scout_device: Optional[str] = None,
    qwen_device: Optional[str] = None,
) -> Tuple[float, List[plt.Figure], List[Dict]]:
    """
    Convenience function to run end-to-end evaluation during training.

    Args:
        model: Trained ScoutSampler model
        processor: SigLIP2 processor
        config: TrainConfig object
        val_dataset_jsonl: Optional path to validation JSONL (defaults to config.jsonl_path)
        max_eval_samples: Maximum number of samples to evaluate
        scout_device: Device for ScoutSampler (if None, uses config.scout_device, default: cuda:0)
        qwen_device: Device for Qwen model (if None, uses config.qwen_device, default: cuda:1)

    Returns:
        accuracy: Overall accuracy on validation set
        score_curve_figs: List of matplotlib Figures showing frame score curves
        per_sample_results: List of per-sample results (including video_path)
    """
    # Use config devices if not explicitly specified
    if scout_device is None:
        scout_device = getattr(config, 'scout_device', 'cuda:0')
    if qwen_device is None:
        qwen_device = getattr(config, 'qwen_device', 'cuda:1')

    evaluator = EndToEndEvaluator(
        scout_sampler_model=model,
        scout_processor=processor,
        qwen_model_path=getattr(config, 'qwen_model_path', '/jiangwenjia/model/Qwen/Qwen2.5-VL-7B-Instruct'),
        scout_device=scout_device,
        qwen_device=qwen_device,
        top_k_buckets=getattr(config, 'e2e_top_k', 16),
        target_fps=config.target_fps,
        min_bucket_distance=getattr(config, 'e2e_min_bucket_distance', 10),
        query_template=config.query_template,
    )

    results = evaluator.evaluate_dataset(
        dataset_jsonl=val_dataset_jsonl or config.jsonl_path,
        video_root=config.video_root,
        max_samples=max_eval_samples,
    )

    print(f"\n{'='*60}")
    print(f"End-to-End Evaluation Results")
    print(f"{'='*60}")
    print(f"Accuracy: {results['accuracy']:.2%} ({results['correct_samples']}/{results['total_samples']})")
    if results['error_samples'] > 0:
        print(f"Errors: {results['error_samples']}")
    print(f"{'='*60}\n")

    return results['accuracy'], results.get('score_curve_figs', []), results.get('per_sample_results', [])


if __name__ == "__main__":
    # Test script
    import argparse
    from config import TrainConfig
    from model import create_model
    from transformers import AutoProcessor

    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to ScoutSampler checkpoint')
    parser.add_argument('--max_samples', type=int, default=10, help='Max samples to evaluate')
    args = parser.parse_args()

    # Load config and model
    config = TrainConfig()
    processor = AutoProcessor.from_pretrained(config.siglip_path)

    model = create_model(config)
    checkpoint = torch.load(args.checkpoint, map_location='cuda')
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.cuda()

    # Run evaluation
    accuracy = run_end_to_end_eval(
        model=model,
        processor=processor,
        config=config,
        max_eval_samples=args.max_samples,
    )
