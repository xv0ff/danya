import torch
from torch import nn


class SEBlock(nn.Module):
    """Apply squeeze-and-excitation channel recalibration."""

    def __init__(self, channels: int, reduction: int) -> None:
        """Initialize a squeeze-and-excitation block."""

        super().__init__()

        hidden_channels = channels // reduction

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(channels, hidden_channels)
        self.relu = nn.ReLU(True)
        self.fc2 = nn.Linear(hidden_channels, channels * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, _, _ = x.shape

        # Aggregate each channel into a single value.
        out = self.pool(x).view(batch_size, channels)

        # Generate channel-wise scale and bias parameters.
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)

        scale, bias = out.chunk(2, dim=1)

        # Reshape parameters for broadcasting across spatial dimensions.
        scale = torch.sigmoid(scale).view(batch_size, channels, 1, 1)
        bias = bias.view(batch_size, channels, 1, 1)

        return scale * x + bias
