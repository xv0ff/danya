
import torch
from torch import nn

from danya.config import (
    AUXILIARY_BINARY_CLASSES,
    AUXILIARY_CAPTURED_PIECE_CLASSES,
    MODEL_CHANNELS,
    MODEL_POINTWISE_KERNEL_SIZE,
)


class AuxiliaryHead(nn.Module):
    """Predict auxiliary properties of a recorded chess move."""

    def __init__(self, channels: int) -> None:
        super().__init__()

        self.shared = nn.Sequential(
            nn.Conv2d(
                channels,
                MODEL_CHANNELS,
                kernel_size=MODEL_POINTWISE_KERNEL_SIZE,
                bias=False,
            ),
            nn.BatchNorm2d(MODEL_CHANNELS),
            nn.ReLU(inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d(MODEL_POINTWISE_KERNEL_SIZE)

        # Move characteristics
        self.moved_piece = nn.Linear(MODEL_CHANNELS, 12)
        self.captured_piece = nn.Linear(
            MODEL_CHANNELS,
            AUXILIARY_CAPTURED_PIECE_CLASSES,
        )
        self.gives_check = nn.Linear(MODEL_CHANNELS, 1)
        self.from_square = nn.Conv2d(
            MODEL_CHANNELS,
            1,
            MODEL_POINTWISE_KERNEL_SIZE,
        )
        self.to_square = nn.Conv2d(
            MODEL_CHANNELS,
            1,
            MODEL_POINTWISE_KERNEL_SIZE,
        )
        self.legal_moves = nn.Conv2d(
            MODEL_CHANNELS,
            73,
            MODEL_POINTWISE_KERNEL_SIZE,
        )

        # Board understanding
        self.attacked_squares = nn.Conv2d(
            MODEL_CHANNELS,
            AUXILIARY_BINARY_CLASSES,
            MODEL_POINTWISE_KERNEL_SIZE,
        )
        self.defended_squares = nn.Conv2d(
            MODEL_CHANNELS,
            AUXILIARY_BINARY_CLASSES,
            MODEL_POINTWISE_KERNEL_SIZE,
        )
        self.is_pinned = nn.Conv2d(
            MODEL_CHANNELS,
            AUXILIARY_BINARY_CLASSES,
            MODEL_POINTWISE_KERNEL_SIZE,
        )
        self.is_passed_pawn = nn.Conv2d(
            MODEL_CHANNELS,
            AUXILIARY_BINARY_CLASSES,
            MODEL_POINTWISE_KERNEL_SIZE,
        )

        # Positional understanding
        self.material_balance = nn.Linear(MODEL_CHANNELS, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.shared(x)
        pooled = self.pool(x).flatten(1)

        return {
            "moved_piece": self.moved_piece(pooled),
            "captured_piece": self.captured_piece(pooled),
            "gives_check": self.gives_check(pooled),
            "from_square": self.from_square(x).flatten(1),
            "to_square": self.to_square(x).flatten(1),
            "legal_moves": self.legal_moves(x).permute(0, 2, 3, 1).reshape(x.shape[0], 4672),

            "attacked_squares": self.attacked_squares(x),
            "defended_squares": self.defended_squares(x),
            "is_pinned": self.is_pinned(x),
            "is_passed_pawn": self.is_passed_pawn(x),

            "material_balance": self.material_balance(pooled).squeeze(-1)
        }
