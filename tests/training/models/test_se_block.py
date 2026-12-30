from unittest import TestCase

import torch

from danya.training.models.se_block import SEBlock


class TestSEBlock(TestCase):
    def test_forward_preserves_shape_and_finite_values(self) -> None:
        inputs = torch.randn(3, 16, 8, 8)

        outputs = SEBlock(16, 4)(inputs)

        self.assertEqual(outputs.shape, inputs.shape)
        self.assertTrue(torch.isfinite(outputs).all().item())

    def test_reduction_larger_than_channels(self) -> None:
        inputs = torch.randn(2, 4, 8, 8)

        outputs = SEBlock(4, 8)(inputs)

        self.assertEqual(outputs.shape, inputs.shape)

    def test_gradient_propagation(self) -> None:
        block = SEBlock(8, 2)
        inputs = torch.randn(2, 8, 8, 8, requires_grad=True)

        block(inputs).sum().backward()

        self.assertIsNotNone(inputs.grad)
        self.assertTrue(torch.isfinite(inputs.grad).all().item())
        for name, parameter in block.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
