import torch
import torch.nn.functional as F
from torch import nn

from levi_roseman.training.residual_block import ResidualBlock


class LModel(nn.Module):
    """CNN that predicts chess moves from encoded board positions."""

    def __init__(self):
        """Initialize the convolutional, residual, and fully connected layers."""

        super().__init__()

        self.conv = nn.Conv2d(67, 64, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(64)

        self.residual_trunk = nn.Sequential(
            ResidualBlock(64),
            ResidualBlock(64),
            ResidualBlock(64),
            ResidualBlock(64),
            ResidualBlock(64),
            ResidualBlock(64),
        )

        self.policy_head = nn.Conv2d(64, 73, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return move prediction logits for a batch of chess positions.

        Args:
            x: Encoded chessboard tensors with shape (B, 67, 8, 8).

        Returns:
            Move prediction logits with shape (B, 4672).
        """

        x = F.relu(self.bn(self.conv(x)))
        x = self.residual_trunk(x)
        x = self.policy_head(x)
        x = x.permute(0, 2, 3, 1)
        x = x.reshape(x.shape[0], 4672)

        return x
