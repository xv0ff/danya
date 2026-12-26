import torch
import torch.nn.functional as F
from torch import nn

from levi_roseman.training.residual_block import ResidualBlock


class LModel(nn.Module):
    """CNN that predicts chess moves from encoded board positions."""

    def __init__(self):
        """Initialize the convolutional, residual, and fully connected layers."""

        super().__init__()

        self.conv1 = nn.Conv2d(19, 64, 3, padding=1)
        self.residual_blocks = nn.Sequential(
            ResidualBlock(64),
            ResidualBlock(64),
            ResidualBlock(64),
            ResidualBlock(64),
        )
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(4096, 512)
        self.fc2 = nn.Linear(512, 4672)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return move prediction logits for a batch of chess positions.

        Args:
            x: Encoded chessboard tensors with shape (B, 19, 8, 8).

        Returns:
            Move prediction logits with shape (B, 4672).
        """

        x = F.relu(self.conv1(x))
        x = self.residual_blocks(x)
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x
