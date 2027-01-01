import torch
import torch.nn.functional as F
from torch import nn

BOARD_SQUARES = 64


class LGeometricAttentionBias(nn.Module):
    """Generate board-conditioned attention biases from learned square-pair templates."""

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        template_count: int = 8,
    ) -> None:
        super().__init__()

        hidden_dim = max(model_dim // 2, 1)
        self.num_heads = num_heads
        self.template_count = template_count
        self.context_projection = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_heads * template_count),
        )
        self.templates = nn.Parameter(
            torch.empty(num_heads, template_count, BOARD_SQUARES, BOARD_SQUARES)
        )
        self.base_bias = nn.Parameter(
            torch.zeros(num_heads, BOARD_SQUARES, BOARD_SQUARES)
        )
        nn.init.normal_(self.templates, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch_size = tokens.shape[0]
        context = tokens.mean(dim=1)
        template_weights = self.context_projection(context).reshape(
            batch_size, self.num_heads, self.template_count
        )
        dynamic_bias = torch.einsum(
            "bhk,hkij->bhij",
            template_weights,
            self.templates,
        )
        return dynamic_bias + self.base_bias.unsqueeze(0)


class LChessTransformerBlock(nn.Module):
    """Pre-normalized transformer block with chess-geometry attention bias."""

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        template_count: int = 8,
    ) -> None:
        super().__init__()

        if model_dim % num_heads:
            raise ValueError("model_dim must be divisible by num_heads.")

        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = model_dim // num_heads

        self.attention_norm = nn.LayerNorm(model_dim)
        self.qkv_projection = nn.Linear(model_dim, 3 * model_dim, bias=False)
        self.attention_output = nn.Linear(model_dim, model_dim, bias=False)
        self.geometric_bias = LGeometricAttentionBias(
            model_dim,
            num_heads,
            template_count,
        )
        self.attention_dropout = nn.Dropout(dropout)

        self.feedforward_norm = nn.LayerNorm(model_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(model_dim, 4 * model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * model_dim, model_dim),
        )
        self.feedforward_dropout = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch_size, token_count, _ = tokens.shape
        normalized = self.attention_norm(tokens)
        qkv = self.qkv_projection(normalized)
        qkv = qkv.reshape(
            batch_size,
            token_count,
            3,
            self.num_heads,
            self.head_dim,
        ).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)

        attention_bias = self.geometric_bias(normalized).to(query.dtype)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_bias,
            dropout_p=self.attention_dropout.p if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(
            batch_size, token_count, self.model_dim
        )
        tokens = tokens + self.attention_dropout(self.attention_output(attended))
        tokens = tokens + self.feedforward_dropout(
            self.feedforward(self.feedforward_norm(tokens))
        )
        return tokens
