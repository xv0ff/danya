import unittest

import torch

from danya.training.models.residual_block import ResidualBlock


class TestResidualBlock(unittest.TestCase):
    """Tests for the ResidualBlock class."""

    def setUp(self) -> None:
        """Initialize a residual block with 64 channels."""

        self.block = ResidualBlock(64)

    def test_output_shape(self) -> None:
        """Verify that the output shape matches the input shape."""

        inputs = torch.randn(4, 64, 8, 8)
        outputs = self.block(inputs)

        self.assertEqual(outputs.shape, inputs.shape)

    def test_gradient_propagation(self) -> None:
        """Verify that gradients propagate through the residual block."""

        inputs = torch.randn(4, 64, 8, 8, requires_grad=True)
        outputs = self.block(inputs)

        outputs.sum().backward()

        self.assertIsNotNone(inputs.grad)
        self.assertTrue(torch.isfinite(inputs.grad).all().item())

    def test_different_batch_sizes(self) -> None:
        """Verify that the block supports different batch sizes."""

        for batch_size in (1, 2, 8):
            with self.subTest(batch_size=batch_size):
                inputs = torch.randn(batch_size, 64, 8, 8)
                outputs = self.block(inputs)

                self.assertEqual(outputs.shape, (batch_size, 64, 8, 8))
