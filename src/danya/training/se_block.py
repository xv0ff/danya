import torch
from torch import nn


class SEBlock(nn.Module):
    """Apply squeeze-and-excitation channel recalibration."""

    def __init__(self, channels: int, reduction: int) -> None:
        """Initialize a squeeze-and-excitation block."""

        super().__init__()

        hidden_channels = max(channels // reduction, 1)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(channels, hidden_channels)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden_channels, channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, _, _ = x.shape

        out = self.pool(x).flatten(1)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.sigmoid(out)

        out = out.view(batch_size, channels, 1, 1)

        return x * out
