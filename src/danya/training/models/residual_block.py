import torch
from torch import nn

from danya.config import CNN_CONV_KERNEL_SIZE, CNN_SE_REDUCTION_RATIO
from danya.training.models.se_block import SEBlock


class ResidualBlock(nn.Module):
    """A convolutional residual block with an identity skip connection."""

    def __init__(self, channels: int):
        """Initialize the convolutional and batch normalization layers."""

        super().__init__()
        
        padding = CNN_CONV_KERNEL_SIZE // 2

        # Learns spatial features through two convolutions while preserving the input dimensions.
        self.conv1 = nn.Conv2d(channels, channels, CNN_CONV_KERNEL_SIZE, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, CNN_CONV_KERNEL_SIZE, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

        # Recalibrates channel-wise feature responses using squeeze-and-excitation.
        self.se = SEBlock(channels, CNN_SE_REDUCTION_RATIO)

        self.relu = nn.ReLU(True)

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
