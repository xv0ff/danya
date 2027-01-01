import math

import torch
from torch import nn

from danya.training.data.move_encoder import MoveEncoder
from danya.training.models._auxiliary_head import LTransformerAuxiliaryHead
from danya.training.models._transformer_block import LChessTransformerBlock

INPUT_PLANES = 67
BOARD_SIZE = 8
BOARD_SQUARES = BOARD_SIZE * BOARD_SIZE
ACTION_PLANES = 73
ACTION_COUNT = BOARD_SQUARES * ACTION_PLANES

DEFAULT_MODEL_DIM = 128
DEFAULT_NUM_HEADS = 4
DEFAULT_NUM_LAYERS = 6
DEFAULT_DROPOUT = 0.1
DEFAULT_GEOMETRIC_TEMPLATES = 8


class LTransformerModel(nn.Module):
    """Square-token policy/value transformer with dynamic chess-geometry attention."""

    def __init__(
        self,
        model_dim: int = DEFAULT_MODEL_DIM,
        num_heads: int = DEFAULT_NUM_HEADS,
        num_layers: int = DEFAULT_NUM_LAYERS,
        dropout: float = DEFAULT_DROPOUT,
        geometric_templates: int = DEFAULT_GEOMETRIC_TEMPLATES,
    ) -> None:
        super().__init__()

        if model_dim <= 0:
            raise ValueError("model_dim must be greater than 0.")
        if num_heads <= 0 or model_dim % num_heads:
            raise ValueError("num_heads must be positive and divide model_dim.")
        if num_layers <= 0:
            raise ValueError("num_layers must be greater than 0.")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in the range [0, 1).")
        if geometric_templates <= 0:
            raise ValueError("geometric_templates must be greater than 0.")

        self.model_dim = model_dim
        self.input_projection = nn.Sequential(
            nn.Linear(INPUT_PLANES, model_dim),
            nn.LayerNorm(model_dim),
        )
        self.transformer_blocks = nn.ModuleList(
            LChessTransformerBlock(
                model_dim,
                num_heads,
                dropout,
                geometric_templates,
            )
            for _ in range(num_layers)
        )
        self.final_norm = nn.LayerNorm(model_dim)

        self.policy_query = nn.Linear(model_dim, model_dim, bias=False)
        self.policy_key = nn.Linear(model_dim, model_dim, bias=False)
        self.policy_planes = nn.Linear(model_dim, ACTION_PLANES)
        self.register_buffer(
            "action_destinations",
            self._build_action_destinations(),
            persistent=False,
        )

        self.value_head = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Tanh(),
        )
        self.auxiliary_head = LTransformerAuxiliaryHead(model_dim)

    @staticmethod
    def _build_action_destinations() -> torch.Tensor:
        destinations = torch.full(
            (BOARD_SQUARES, ACTION_PLANES),
            -1,
            dtype=torch.long,
        )

        for source in range(BOARD_SQUARES):
            source_row, source_file = divmod(source, BOARD_SIZE)
            source_rank = BOARD_SIZE - 1 - source_row

            for plane in range(ACTION_PLANES):
                if plane < 56:
                    dx, dy = MoveEncoder.QUEEN_DIRECTIONS[plane // 7]
                    distance = plane % 7 + 1
                elif plane < 64:
                    dx, dy = MoveEncoder.KNIGHT_MOVES[plane - 56]
                    distance = 1
                else:
                    direction = (plane - 64) // 3
                    dx = MoveEncoder.UNDERPROMOTION_FILES[direction]
                    dy = 1
                    distance = 1

                destination_file = source_file + dx * distance
                destination_rank = source_rank + dy * distance
                if (
                    0 <= destination_file < BOARD_SIZE
                    and 0 <= destination_rank < BOARD_SIZE
                ):
                    destination_row = BOARD_SIZE - 1 - destination_rank
                    destinations[source, plane] = (
                        destination_row * BOARD_SIZE + destination_file
                    )

        return destinations

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        batch_size = x.shape[0]
        square_features = x.flatten(2).transpose(1, 2)
        square_tokens = self.input_projection(square_features)

        for block in self.transformer_blocks:
            square_tokens = block(square_tokens)

        square_tokens = self.final_norm(square_tokens)
        pooled_tokens = square_tokens.mean(dim=1)

        queries = self.policy_query(square_tokens)
        keys = self.policy_key(square_tokens)
        source_destination_logits = (queries @ keys.transpose(-1, -2)) / math.sqrt(
            self.model_dim
        )
        valid_destinations = self.action_destinations.ge(0)
        safe_destinations = self.action_destinations.clamp_min(0)
        destination_logits = source_destination_logits.gather(
            2,
            safe_destinations.unsqueeze(0).expand(batch_size, -1, -1),
        )
        policy_logits = self.policy_planes(square_tokens) + destination_logits
        policy_logits = policy_logits.masked_fill(
            ~valid_destinations.unsqueeze(0),
            torch.finfo(policy_logits.dtype).min,
        )
        policy = policy_logits.reshape(batch_size, ACTION_COUNT)

        value = self.value_head(pooled_tokens).squeeze(-1)
        auxiliary = self.auxiliary_head(square_tokens, pooled_tokens)
        return policy, value, auxiliary
