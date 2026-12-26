from unittest import TestCase

import torch

from levi_roseman.training.model import LModel


class TestLModel(TestCase):
    """Tests for the LModel neural network."""

    def setUp(self) -> None:
        """Initialize a model for each test."""

        self.model = LModel()

    def test_forward_output_shape(self) -> None:
        """Verify that a batch produces the expected output shape."""

        inputs = torch.randn(16, 19, 8, 8)
        outputs = self.model(inputs)

        self.assertEqual(outputs.shape, (16, 4672))

    def test_forward_single_input(self) -> None:
        """Verify that the model handles a batch containing one position."""

        inputs = torch.randn(1, 19, 8, 8)
        outputs = self.model(inputs)

        self.assertEqual(outputs.shape, (1, 4672))

    def test_forward_different_batch_sizes(self) -> None:
        """Verify that the model supports varying batch sizes."""

        for batch_size in (2, 8, 32):
            with self.subTest(batch_size=batch_size):
                inputs = torch.randn(batch_size, 19, 8, 8)
                outputs = self.model(inputs)

                self.assertEqual(outputs.shape, (batch_size, 4672))

    def test_gradient_flow(self) -> None:
        """Verify that backpropagation computes gradients for all parameters."""

        inputs = torch.randn(2, 19, 8, 8)
        outputs = self.model(inputs)
        loss = outputs.sum()
        loss.backward()

        for name, parameter in self.model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
