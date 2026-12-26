import torch
import torch.nn as nn
import torch.nn.functional as F


class LModel(nn.Module):
    """CNN that predicts chess moves from encoded board positions."""
    
    def __init__(self):
        """Initialize the convolutional and fully connected layers."""

        super().__init__()

        self.conv1 = nn.Conv2d(19, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv4 = nn.Conv2d(64, 64, 3, padding=1)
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
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x