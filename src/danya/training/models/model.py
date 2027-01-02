import torch
import torch.nn.functional as F
from torch import nn

from danya.config import (
    CNN_CHANNEL_COUNT,
    CNN_CONV_KERNEL_SIZE,
    CNN_POINTWISE_KERNEL_SIZE,
    CNN_RESIDUAL_BLOCK_COUNT,
    CNN_VALUE_HIDDEN_SIZE,
)
from danya.training.models.auxiliary_head import AuxiliaryHead
from danya.training.models.residual_block import ResidualBlock


class LModel(nn.Module):
    """CNN that predicts chess moves from encoded board positions."""

    def __init__(self):
        """Initialize the convolutional, residual, and fully connected layers."""

        super().__init__()

        padding = CNN_CONV_KERNEL_SIZE // 2

        # Projects the 67-channel board representation into the model's feature space,
        # combining input planes into an initial set of spatial feature maps.
        self.conv = nn.Conv2d(67, CNN_CHANNEL_COUNT, CNN_CONV_KERNEL_SIZE, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(CNN_CHANNEL_COUNT)

        # Extracts increasingly complex chess features through stacked residual blocks,
        # using skip connections to preserve information and facilitate gradient flow.
        self.residual_trunk = nn.Sequential(*(
            ResidualBlock(CNN_CHANNEL_COUNT)
            for _ in range(CNN_RESIDUAL_BLOCK_COUNT)
        ))

        # Uses a 3x3 convolution to capture local spatial relationships between
        # board features before projecting them into 73 move planes.
        self.policy_head = nn.Sequential(
            nn.Conv2d(CNN_CHANNEL_COUNT, CNN_CHANNEL_COUNT, CNN_CONV_KERNEL_SIZE, padding=padding, bias=False),
            nn.BatchNorm2d(CNN_CHANNEL_COUNT),
            nn.ReLU(True),
            nn.Conv2d(CNN_CHANNEL_COUNT, 73, CNN_POINTWISE_KERNEL_SIZE)
        )

        # Aggregates spatial board features through flattening and fully connected
        # layers to estimate the expected game outcome from the current player's perspective.
        self.value_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(CNN_CHANNEL_COUNT * 8 * 8, CNN_VALUE_HIDDEN_SIZE),
            nn.ReLU(True),
            nn.Linear(CNN_VALUE_HIDDEN_SIZE, 1),
            nn.Tanh()
        )

        # Uses shared convolutional features and separate prediction branches to
        # learn additional properties of the recorded move through auxiliary supervision.
        self.auxiliary_head = AuxiliaryHead(CNN_CHANNEL_COUNT)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """
        Return policy logits, position values, and auxiliary predictions.

        Args:
            x: Encoded chessboard tensors with shape (B, 67, 8, 8).

        Returns:
            A tuple containing:
                - Policy logits with shape (B, 4672).
                - Value predictions with shape (B,).
                - A dictionary of auxiliary predictions.
        """

        x = F.relu(self.bn(self.conv(x)))
        x = self.residual_trunk(x)

        policy = self.policy_head(x)
        policy = policy.permute(0, 2, 3, 1)
        policy = policy.reshape(policy.shape[0], 4672)
        value = self.value_head(x).squeeze(-1)
        auxiliary = self.auxiliary_head(x)

        return policy, value, auxiliary
