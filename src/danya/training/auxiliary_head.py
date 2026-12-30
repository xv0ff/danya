import torch
from torch import nn


class AuxiliaryHead(nn.Module):
    """Predict auxiliary properties of a recorded chess move."""

    def __init__(self, channels: int) -> None:
        super().__init__()

        self.shared = nn.Sequential(
            nn.Conv2d(channels, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.moved_piece = nn.Linear(64, 12)
        self.captured_piece = nn.Linear(64, 13)
        self.gives_check = nn.Linear(64, 1)
        self.from_square = nn.Conv2d(64, 1, 1)
        self.to_square = nn.Conv2d(64, 1, 1)
        self.legal_moves = nn.Linear(64, 4672)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.shared(x)
        pooled = self.pool(x).flatten(1)

        return {
            "moved_piece": self.moved_piece(pooled),
            "captured_piece": self.captured_piece(pooled),
            "gives_check": self.gives_check(pooled),
            "from_square": self.from_square(x).flatten(1),
            "to_square": self.to_square(x).flatten(1),
            "legal_moves": self.legal_moves(pooled)
        }
