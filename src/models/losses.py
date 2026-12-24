import torch
import torch.nn.functional as F
from torch import Tensor, nn


class FocalLoss(nn.Module):
    """Binary focal loss: down-weights easy examples and re-weights the two classes."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha  # weight of the fraud class; non-fraud gets 1 - alpha
        self.gamma = gamma

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_correct = torch.exp(-bce)
        weight = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        return (weight * (1 - p_correct) ** self.gamma * bce).mean()
