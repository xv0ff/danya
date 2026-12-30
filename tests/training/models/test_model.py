from unittest import TestCase

import torch

from danya.training.models.model import LModel


class TestLModel(TestCase):
    """Tests for the LModel neural network."""

    def setUp(self) -> None:
        """Initialize a model for each test."""

        self.model = LModel()

    def test_forward_output_shape(self) -> None:
        """Verify that a batch produces the expected output shape."""

        inputs = torch.randn(16, 67, 8, 8)
        policy, value, auxiliary = self.model(inputs)

        self.assertEqual(policy.shape, (16, 4672))
        self.assertEqual(value.shape, (16,))
        self.assertEqual(auxiliary["legal_moves"].shape, (16, 4672))

    def test_forward_single_input(self) -> None:
        """Verify that the model handles a batch containing one position."""

        inputs = torch.randn(1, 67, 8, 8)
        policy, value, auxiliary = self.model(inputs)

        self.assertEqual(policy.shape, (1, 4672))
        self.assertEqual(value.shape, (1,))
        self.assertEqual(auxiliary["legal_moves"].shape, (1, 4672))

    def test_forward_different_batch_sizes(self) -> None:
        """Verify that the model supports varying batch sizes."""

        for batch_size in (2, 8, 32):
            with self.subTest(batch_size=batch_size):
                inputs = torch.randn(batch_size, 67, 8, 8)
                policy, value, auxiliary = self.model(inputs)

                self.assertEqual(policy.shape, (batch_size, 4672))
                self.assertEqual(value.shape, (batch_size,))
                self.assertEqual(auxiliary["legal_moves"].shape, (batch_size, 4672))

    def test_gradient_flow(self) -> None:
        """Verify that backpropagation computes gradients for all parameters."""

        inputs = torch.randn(2, 67, 8, 8)
        policy, value, auxiliary = self.model(inputs)
        loss = policy.sum() + value.sum()
        loss += sum(output.sum() for output in auxiliary.values())
        loss.backward()

        for name, parameter in self.model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
