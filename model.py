"""
ScoutSampler model using SigLIP's native image-text matching.

Core architecture:
- No fusion module
- No score head
- Directly use SigLIP's logits_per_image as frame relevance scores
- Simple and efficient for long video frame selection
"""

import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import torch
import torch.nn as nn
from transformers import AutoModel, AutoProcessor


class ScoutSampler(nn.Module):
    """
    ScoutSampler: Direct use of SigLIP image-text matching scores.

    Architecture:
        Video Frames [B, T, C, H, W] + Query Text [B, L]
            ↓
        SigLIP (image-text matching)
            ↓
        Logits [B*T] → Sigmoid → Scores [B, T] ∈ [0, 1]

    The model fine-tunes SigLIP's last N layers to adapt the image-text
    matching scores to video frame selection task.
    """

    def __init__(
        self,
        siglip_path: str = "/jiangwenjia/model/SigLIP2/siglip2-so400m-patch16-512",
        num_trainable_layers: int = 1,
        device: str = "cuda"
    ):
        """
        Args:
            siglip_path: Path to pretrained SigLIP model
            num_trainable_layers: Number of last layers to unfreeze (0 = all frozen)
            device: Device to load model on
        """
        super().__init__()

        self.num_trainable_layers = num_trainable_layers

        # Load SigLIP model and processor
        self.siglip = AutoModel.from_pretrained(
            siglip_path,
            torch_dtype=torch.float32,  # Full precision for training
            attn_implementation="sdpa"
        )
        self.processor = AutoProcessor.from_pretrained(siglip_path)

        # Freeze backbone, keep last N layers trainable
        self._freeze_backbone()

        # Enable gradient checkpointing to reduce memory usage
        if num_trainable_layers > 0:
            self.siglip.vision_model.encoder.gradient_checkpointing = True
            self.siglip.text_model.encoder.gradient_checkpointing = True

        print(f"ScoutSampler initialized:")
        print(f"  - num_trainable_layers: {num_trainable_layers}")
        trainable, total = self.count_trainable_params()
        print(f"  - Trainable params: {trainable:,} / {total:,} ({trainable/total*100:.2f}%)")
        print(f"  - Gradient checkpointing: enabled" if num_trainable_layers > 0 else "  - Gradient checkpointing: disabled")

    def _freeze_backbone(self):
        """Freeze all layers except the last num_trainable_layers."""
        # Freeze all parameters first
        for param in self.siglip.parameters():
            param.requires_grad = False

        if self.num_trainable_layers <= 0:
            return

        # Vision encoder: unfreeze last k layers
        vision_layers = self.siglip.vision_model.encoder.layers
        num_vision_layers = len(vision_layers)  # 27 for so400m

        for i in range(num_vision_layers - self.num_trainable_layers, num_vision_layers):
            for param in vision_layers[i].parameters():
                param.requires_grad = True

        # Unfreeze vision post-layernorm and head
        if hasattr(self.siglip.vision_model, 'post_layernorm'):
            for param in self.siglip.vision_model.post_layernorm.parameters():
                param.requires_grad = True
        if hasattr(self.siglip.vision_model, 'head'):
            for param in self.siglip.vision_model.head.parameters():
                param.requires_grad = True

        # Text encoder: unfreeze last k layers
        text_layers = self.siglip.text_model.encoder.layers
        num_text_layers = len(text_layers)  # 27 for so400m

        for i in range(num_text_layers - self.num_trainable_layers, num_text_layers):
            for param in text_layers[i].parameters():
                param.requires_grad = True

        # Unfreeze text head
        if hasattr(self.siglip.text_model, 'head'):
            for param in self.siglip.text_model.head.parameters():
                param.requires_grad = True

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        frames_per_video: int
    ) -> torch.Tensor:
        """
        Forward pass using SigLIP's vision and text encoders separately.

        Key improvement: Avoid SigLIP's pooling head which loses frame differences.
        Instead, we manually compute similarity using last_hidden_state.

        Args:
            pixel_values: [B*T, C, H, W] - All frames from all videos in batch
            input_ids: [B, L] - Text query for each video
            attention_mask: [B, L] - Attention mask for text
            frames_per_video: T - Number of frames per video

        Returns:
            scores: [B, T] - Relevance scores for each frame ∈ [0, 1]
        """
        # Compute batch size from pixel_values (DataParallel-safe)
        # pixel_values is [B*T, C, H, W], so B = (B*T) / T
        batch_size = pixel_values.shape[0] // frames_per_video

        # Expand text to match each frame
        # Each frame in a video gets the same query
        input_ids_expanded = input_ids.repeat_interleave(frames_per_video, dim=0)  # [B*T, L]
        attention_mask_expanded = attention_mask.repeat_interleave(frames_per_video, dim=0)  # [B*T, L]

        # Extract vision features (avoid pooling!)
        # Use last_hidden_state instead of pooler_output
        vision_outputs = self.siglip.vision_model(
            pixel_values=pixel_values,
            output_hidden_states=False
        )
        # vision_outputs.last_hidden_state: [B*T, num_patches, D]
        # Average pool over patches to get frame-level features
        vision_features = vision_outputs.last_hidden_state.mean(dim=1)  # [B*T, D]

        # Extract text features
        text_outputs = self.siglip.text_model(
            input_ids=input_ids_expanded,
            attention_mask=attention_mask_expanded,
            output_hidden_states=False
        )
        # text_outputs.last_hidden_state: [B*T, L, D]
        # Average pool over sequence to get text-level features
        text_features = text_outputs.last_hidden_state.mean(dim=1)  # [B*T, D]

        # Normalize features (as SigLIP does)
        vision_features = vision_features / vision_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # Compute similarity scores (cosine similarity)
        # logit_scale is learned in SigLIP
        logit_scale = self.siglip.logit_scale.exp()
        logits = logit_scale * (vision_features * text_features).sum(dim=-1)  # [B*T]

        # Apply sigmoid to convert to 0-1 scores
        scores = torch.sigmoid(logits)

        # Reshape to [B, T]
        scores = scores.view(batch_size, frames_per_video)

        return scores

    def count_trainable_params(self):
        """Count trainable and total parameters."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, total

    def get_trainable_params(self):
        """Get list of trainable parameters for optimizer."""
        return [p for p in self.parameters() if p.requires_grad]


def create_model(config):
    """Create ScoutSampler model from config."""
    model = ScoutSampler(
        siglip_path=config.siglip_path,
        num_trainable_layers=config.num_trainable_layers,
        device=config.device,
    )
    return model


if __name__ == "__main__":
    # Quick test
    from config import TrainConfig

    config = TrainConfig()
    model = create_model(config)

    # Test forward pass
    batch_size = 2
    frames_per_video = 64

    pixel_values = torch.randn(batch_size * frames_per_video, 3, 512, 512)
    input_ids = torch.randint(0, 1000, (batch_size, 64))
    attention_mask = torch.ones(batch_size, 64)

    scores = model(pixel_values, input_ids, attention_mask, frames_per_video)

    print(f"\nTest forward pass:")
    print(f"  Input: {batch_size} videos × {frames_per_video} frames")
    print(f"  Output scores shape: {scores.shape}")
    print(f"  Score range: [{scores.min():.4f}, {scores.max():.4f}]")
    print(f"  ✓ Forward pass successful!")
