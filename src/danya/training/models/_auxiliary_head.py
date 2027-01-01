import torch
from torch import nn

from danya.config import (
    AUXILIARY_BINARY_CLASSES,
    AUXILIARY_CAPTURED_PIECE_CLASSES,
    AUXILIARY_MOVED_PIECE_CLASSES,
)

BOARD_SIZE = 8
BOARD_SQUARES = BOARD_SIZE * BOARD_SIZE
ACTION_PLANES = 73


class LTransformerAuxiliaryHead(nn.Module):
    """Predict move and board targets from square tokens and pooled context."""

    def __init__(self, model_dim: int) -> None:
        super().__init__()

        self.global_projection = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
        )

        self.moved_piece = nn.Linear(model_dim, AUXILIARY_MOVED_PIECE_CLASSES)
        self.captured_piece = nn.Linear(model_dim, AUXILIARY_CAPTURED_PIECE_CLASSES)
        self.gives_check = nn.Linear(model_dim, 1)
        self.from_square = nn.Linear(model_dim, BOARD_SQUARES)
        self.to_square = nn.Linear(model_dim, BOARD_SQUARES)
        self.legal_moves = nn.Linear(model_dim, ACTION_PLANES)

        self.attacked_squares = nn.Linear(model_dim, AUXILIARY_BINARY_CLASSES)
        self.defended_squares = nn.Linear(model_dim, AUXILIARY_BINARY_CLASSES)
        self.is_pinned = nn.Linear(model_dim, AUXILIARY_BINARY_CLASSES)
        self.is_passed_pawn = nn.Linear(model_dim, AUXILIARY_BINARY_CLASSES)
        self.material_balance = nn.Linear(model_dim, 1)

    @staticmethod
    def _spatial_logits(logits: torch.Tensor) -> torch.Tensor:
        batch_size = logits.shape[0]
        return (
            logits.reshape(batch_size, BOARD_SIZE, BOARD_SIZE, AUXILIARY_BINARY_CLASSES)
            .permute(0, 3, 1, 2)
            .contiguous()
        )

    def forward(
        self,
        square_tokens: torch.Tensor,
        pooled_tokens: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        global_features = self.global_projection(pooled_tokens)

        return {
            "moved_piece": self.moved_piece(global_features),
            "captured_piece": self.captured_piece(global_features),
            "gives_check": self.gives_check(global_features).squeeze(-1),
            "from_square": self.from_square(global_features),
            "to_square": self.to_square(global_features),
            "legal_moves": self.legal_moves(square_tokens).reshape(
                square_tokens.shape[0], BOARD_SQUARES * ACTION_PLANES
            ),
            "attacked_squares": self._spatial_logits(
                self.attacked_squares(square_tokens)
            ),
            "defended_squares": self._spatial_logits(
                self.defended_squares(square_tokens)
            ),
            "is_pinned": self._spatial_logits(self.is_pinned(square_tokens)),
            "is_passed_pawn": self._spatial_logits(self.is_passed_pawn(square_tokens)),
            "material_balance": self.material_balance(global_features).squeeze(-1),
        }
