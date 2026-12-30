import torch
from torch import nn

from levi_roseman.training.se_block import SEBlock


class ResidualBlock(nn.Module):
    """A convolutional residual block with an identity skip connection."""

    def __init__(self, channels: int):
        """Initialize the convolutional and batch normalization layers."""

        super().__init__()

        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels, 8)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply convolutions and add the original input through a skip connection.

        Args:
            x: Input feature map of shape (batch, channels, height, width).

        Returns:
            Transformed feature map with the same shape as the input.
        """

        residual = x
        out = self.bn1(self.conv1(x))
        out = self.relu(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out += residual
        out = self.relu(out)

        return out
