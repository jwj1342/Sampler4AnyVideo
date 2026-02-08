"""
Loss functions for ScoutSampler training.

Core architecture uses:
- Direct ranking loss on scores (no image features needed)
- Soft label BCE for direct supervision
"""

import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict


class SoftLabelBCELoss(nn.Module):
    """
    Soft Label Binary Cross-Entropy Loss for frame selection.

    Provides direct supervision signal to the score head:
    - Winner frames → target label = winner_label (default: 0.9)
    - Loser frames → target label = loser_label (default: 0.1)

    L_BCE = -[y*log(s) + (1-y)*log(1-s)]
    """

    def __init__(self, winner_label: float = 0.9, loser_label: float = 0.1):
        super().__init__()
        self.winner_label = winner_label
        self.loser_label = loser_label

    def forward(
        self,
        scores: torch.Tensor,
        winner_groups: List[List[List[int]]],
        loser_groups: List[List[List[int]]],
        frame_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute soft label BCE loss.

        Args:
            scores: [B, T] relevance scores (in [0, 1])
            winner_groups: Per-batch winner groups
            loser_groups: Per-batch loser groups
            frame_mask: [B, T] valid frame mask

        Returns:
            loss: scalar tensor
        """
        batch_size = scores.shape[0]
        losses = []

        for b in range(batch_size):
            sample_scores = scores[b]

            # Collect winner frame indices
            winner_frame_indices = []
            for group in winner_groups[b]:
                winner_frame_indices.extend(group)

            # Collect loser frame indices
            loser_frame_indices = []
            for group in loser_groups[b]:
                loser_frame_indices.extend(group)

            if not winner_frame_indices or not loser_frame_indices:
                continue

            # BCE for winner frames
            winner_scores = sample_scores[winner_frame_indices]
            winner_targets = torch.full_like(winner_scores, self.winner_label)
            loss_winner = F.binary_cross_entropy(
                winner_scores, winner_targets, reduction='mean'
            )

            # BCE for loser frames
            loser_scores = sample_scores[loser_frame_indices]
            loser_targets = torch.full_like(loser_scores, self.loser_label)
            loss_loser = F.binary_cross_entropy(
                loser_scores, loser_targets, reduction='mean'
            )

            loss = (loss_winner + loss_loser) / 2.0
            losses.append(loss)

        if not losses:
            return torch.tensor(0.0, device=scores.device, requires_grad=True)

        return torch.stack(losses).mean()


class MILRankingLoss(nn.Module):
    """
    Top-k Multiple Instance Learning Ranking Loss.

    Instead of averaging all frames in winner/loser groups, only uses top-k% highest scores.
    This reduces noise from irrelevant frames in long segments.

    L_rank = max(0, gamma - (topk_avg_winner_score - topk_avg_loser_score))

    The loss encourages winner frames to have higher scores than loser frames
    with at least a margin of gamma, focusing on the most confident predictions.
    """

    def __init__(self, gamma: float = 0.5, topk_ratio: float = 0.15):
        """
        Args:
            gamma: Margin for ranking loss (default: 0.5)
            topk_ratio: Ratio of top scores to use (default: 0.15 = top 15%)
        """
        super().__init__()
        self.gamma = gamma
        self.topk_ratio = topk_ratio

    def forward(
        self,
        scores: torch.Tensor,
        winner_groups: List[List[List[int]]],
        loser_groups: List[List[List[int]]],
        frame_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute Top-k MIL ranking loss.

        Args:
            scores: [B, T] relevance scores
            winner_groups: Per-batch winner groups (list of lists of frame indices)
            loser_groups: Per-batch loser groups (list of lists of frame indices)
            frame_mask: [B, T] valid frame mask

        Returns:
            loss: scalar tensor
        """
        batch_size = scores.shape[0]
        losses = []

        for b in range(batch_size):
            sample_scores = scores[b]  # [T]
            sample_mask = frame_mask[b]  # [T]

            # Collect winner frame indices
            winner_frame_indices = []
            for group in winner_groups[b]:
                winner_frame_indices.extend(group)

            if not winner_frame_indices:
                continue

            # Get winner scores and compute top-k average
            winner_scores = sample_scores[winner_frame_indices]  # [N_w]
            k_winner = max(1, int(len(winner_scores) * self.topk_ratio))
            topk_winner_scores, _ = torch.topk(winner_scores, k_winner)
            avg_winner_score = topk_winner_scores.mean()

            # Collect loser frame indices
            loser_frame_indices = []
            for group in loser_groups[b]:
                loser_frame_indices.extend(group)

            if not loser_frame_indices:
                continue

            # Get loser scores and compute top-k average
            loser_scores = sample_scores[loser_frame_indices]  # [N_l]
            k_loser = max(1, int(len(loser_scores) * self.topk_ratio))
            topk_loser_scores, _ = torch.topk(loser_scores, k_loser)
            avg_loser_score = topk_loser_scores.mean()

            # Margin ranking loss
            # We want: avg_winner_score > avg_loser_score + gamma
            loss = F.relu(self.gamma - (avg_winner_score - avg_loser_score))
            losses.append(loss)

        if not losses:
            return torch.tensor(0.0, device=scores.device, requires_grad=True)

        return torch.stack(losses).mean()


class IntraBagVarianceLoss(nn.Module):
    """
    Intra-Bag Variance Loss to enforce diversity within positive bags.

    Forces the model to distinguish between high-relevance and low-relevance frames
    within the same positive bag. This solves the "双盲噪声" problem where all frames
    in a bag get similar scores.

    L_intra = max(0, margin - (top_k_avg - bottom_k_avg))

    We enforce: top_k_avg - bottom_k_avg > margin

    This creates a "贫富差距" (wealth gap) within positive bags, forcing the model
    to identify which frames are truly relevant vs. just noise.
    """

    def __init__(self, margin: float = 0.3, topk_ratio: float = 0.2, bottomk_ratio: float = 0.2):
        """
        Args:
            margin: Minimum gap required between top-k and bottom-k scores (default: 0.3)
            topk_ratio: Ratio of frames to consider as "high-relevance" (default: 0.2 = top 20%)
            bottomk_ratio: Ratio of frames to consider as "low-relevance" (default: 0.2 = bottom 20%)
        """
        super().__init__()
        self.margin = margin
        self.topk_ratio = topk_ratio
        self.bottomk_ratio = bottomk_ratio

    def forward(
        self,
        scores: torch.Tensor,
        winner_groups: List[List[List[int]]],
        frame_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute intra-bag variance loss on winner groups only.

        Args:
            scores: [B, T] relevance scores
            winner_groups: Per-batch winner groups (list of lists of frame indices)
            frame_mask: [B, T] valid frame mask

        Returns:
            loss: scalar tensor
        """
        batch_size = scores.shape[0]
        losses = []

        for b in range(batch_size):
            sample_scores = scores[b]  # [T]

            # Process each winner group independently
            for group in winner_groups[b]:
                if len(group) < 3:  # Need at least 3 frames to compute top/bottom
                    continue

                # Get scores for this group
                group_scores = sample_scores[group]  # [N]

                # Compute top-k and bottom-k
                k_top = max(1, int(len(group_scores) * self.topk_ratio))
                k_bottom = max(1, int(len(group_scores) * self.bottomk_ratio))

                # Top-k highest scores
                topk_scores, _ = torch.topk(group_scores, k_top)
                avg_top = topk_scores.mean()

                # Bottom-k lowest scores (use -topk on negated scores)
                bottomk_scores, _ = torch.topk(-group_scores, k_bottom)
                avg_bottom = -bottomk_scores.mean()

                # Margin ranking loss: enforce avg_top > avg_bottom + margin
                # Loss = max(0, margin - (avg_top - avg_bottom))
                gap = avg_top - avg_bottom
                loss = F.relu(self.margin - gap)
                losses.append(loss)

        if not losses:
            return torch.tensor(0.0, device=scores.device, requires_grad=True)

        return torch.stack(losses).mean()


class ScoutSamplerLoss(nn.Module):
    """
    Combined loss for ScoutSampler training.

    L_total = lambda_rank * L_rank + lambda_bce * L_BCE + lambda_intra * L_intra

    Where:
    - L_rank: Top-k MIL ranking loss (inter-bag: winner vs loser separation)
    - L_BCE: Soft label BCE loss (direct score supervision)
    - L_intra: Intra-bag variance loss (intra-bag: force diversity within winner bags)
    """

    def __init__(
        self,
        lambda_rank: float = 0.4,
        lambda_bce: float = 0.1,
        lambda_intra: float = 0.5,
        gamma: float = 0.5,
        topk_ratio: float = 0.15,
        bce_winner_label: float = 0.9,
        bce_loser_label: float = 0.1,
        intra_margin: float = 0.3,
        intra_topk_ratio: float = 0.2,
        intra_bottomk_ratio: float = 0.2,
    ):
        """
        Args:
            lambda_rank: Weight for Top-k MIL ranking loss (inter-bag, default: 0.4)
            lambda_bce: Weight for BCE loss (default: 0.1)
            lambda_intra: Weight for intra-bag variance loss (default: 0.5)
            gamma: Margin for MIL ranking loss (default: 0.5)
            topk_ratio: Ratio of top scores to use in ranking loss (default: 0.15 = top 15%)
            bce_winner_label: Target label for winner frames (default: 0.9)
            bce_loser_label: Target label for loser frames (default: 0.1)
            intra_margin: Margin for intra-bag variance (default: 0.3)
            intra_topk_ratio: Ratio of frames to consider as high-relevance (default: 0.2)
            intra_bottomk_ratio: Ratio of frames to consider as low-relevance (default: 0.2)
        """
        super().__init__()

        self.mil_ranking = MILRankingLoss(gamma=gamma, topk_ratio=topk_ratio)
        self.bce_loss = SoftLabelBCELoss(
            winner_label=bce_winner_label, loser_label=bce_loser_label
        )
        self.intra_bag_loss = IntraBagVarianceLoss(
            margin=intra_margin,
            topk_ratio=intra_topk_ratio,
            bottomk_ratio=intra_bottomk_ratio,
        )

        self.lambda_rank = lambda_rank
        self.lambda_bce = lambda_bce
        self.lambda_intra = lambda_intra

    def forward(
        self,
        scores: torch.Tensor,
        winner_groups: List,
        loser_groups: List,
        frame_mask: torch.Tensor,
        frame_offsets: List[List[int]] = None,  # Not used, kept for compatibility
        soft_labels: torch.Tensor = None,  # Not used, kept for compatibility
        image_features: torch.Tensor = None,  # Not used, kept for compatibility
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss.

        Args:
            scores: [B, T] relevance scores (in [0, 1])
            winner_groups: Per-batch winner groups
            loser_groups: Per-batch loser groups
            frame_mask: [B, T] valid frame mask
            frame_offsets: Deprecated, kept for compatibility
            soft_labels: Deprecated, kept for compatibility
            image_features: Deprecated, kept for compatibility

        Returns:
            Dict with 'total' loss and individual loss components
        """
        # Top-k MIL Ranking Loss (Inter-bag constraint: winner vs loser)
        loss_rank = self.mil_ranking(
            scores, winner_groups, loser_groups, frame_mask
        )

        # Soft Label BCE Loss - Direct supervision
        loss_bce = self.bce_loss(
            scores, winner_groups, loser_groups, frame_mask
        )

        # Intra-Bag Variance Loss (Intra-bag constraint: diversity within winner bags)
        loss_intra = self.intra_bag_loss(
            scores, winner_groups, frame_mask
        )

        # Combined loss
        total_loss = (
            self.lambda_rank * loss_rank +
            self.lambda_bce * loss_bce +
            self.lambda_intra * loss_intra
        )

        return {
            'total': total_loss,
            'rank': loss_rank,
            'bce': loss_bce,
            'intra': loss_intra,
            'infonce': torch.tensor(0.0, device=scores.device),  # Disabled, return 0
        }


def create_loss_function(config):
    """Create loss function from config."""
    return ScoutSamplerLoss(
        lambda_rank=getattr(config, 'lambda_rank', 0.4),
        lambda_bce=getattr(config, 'lambda_bce', 0.1),
        lambda_intra=getattr(config, 'lambda_intra', 0.5),
        gamma=config.mil_gamma,
        topk_ratio=getattr(config, 'mil_topk_ratio', 0.15),
        bce_winner_label=getattr(config, 'bce_winner_label', 0.9),
        bce_loser_label=getattr(config, 'bce_loser_label', 0.1),
        intra_margin=getattr(config, 'intra_margin', 0.3),
        intra_topk_ratio=getattr(config, 'intra_topk_ratio', 0.2),
        intra_bottomk_ratio=getattr(config, 'intra_bottomk_ratio', 0.2),
    )


if __name__ == "__main__":
    # Quick test
    batch_size = 2
    T = 32

    # Create dummy data
    scores = torch.rand(batch_size, T)
    frame_mask = torch.ones(batch_size, T)
    frame_mask[:, -5:] = 0  # Mask last 5 frames

    winner_groups = [
        [[0, 5, 10], [15, 20]],
        [[2, 7, 12], [17, 22]],
    ]
    loser_groups = [
        [[25, 26, 27]],
        [[23, 24, 25]],
    ]

    # Test loss with BCE
    print("Testing ScoutSamplerLoss with BCE (lambda_rank=0.5, lambda_bce=0.5):")
    loss_fn = ScoutSamplerLoss(lambda_rank=0.5, lambda_bce=0.5)
    losses = loss_fn(
        scores,
        winner_groups, loser_groups, frame_mask
    )

    print("Loss components:")
    for name, value in losses.items():
        print(f"  {name}: {value.item():.4f}")
    print("✓ Loss computation with BCE successful!")
