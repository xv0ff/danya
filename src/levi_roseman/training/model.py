import torch
import torch.nn.functional as F
from torch import nn

from levi_roseman.training.residual_block import ResidualBlock
from levi_roseman.training.auxiliary_head import AuxiliaryHead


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
            ResidualBlock(64)
        )

        self.policy_head = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(64, 73, 1)
        )

        self.value_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4096, 256),
            nn.ReLU(True),
            nn.Linear(256, 1),
            nn.Tanh()
        )

        self.auxiliary_head = AuxiliaryHead(64)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Return move prediction logits and position value estimates.

        Args:
            x: Encoded chessboard tensors with shape (B, 67, 8, 8).

        Returns:
            A tuple containing:
                - Policy logits with shape (B, 4672).
                - Value predictions with shape (B,).
        """

        x = F.relu(self.bn(self.conv(x)))
        x = self.residual_trunk(x)

        policy = self.policy_head(x)
        policy = policy.permute(0, 2, 3, 1)
        policy = policy.reshape(policy.shape[0], 4672)
        value = self.value_head(x).squeeze(-1)
        auxiliary = self.auxiliary_head(x)

        return policy, value, auxiliary
