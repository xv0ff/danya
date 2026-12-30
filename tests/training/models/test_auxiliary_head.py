from unittest import TestCase

import torch

from danya.training.models.auxiliary_head import AuxiliaryHead


class TestAuxiliaryHead(TestCase):
    def setUp(self) -> None:
        self.head = AuxiliaryHead(64)

    def test_forward_output_shapes(self) -> None:
        batch_size = 3
        outputs = self.head(torch.randn(batch_size, 64, 8, 8))

        self.assertEqual(
            set(outputs),
            {
                "moved_piece",
                "captured_piece",
                "gives_check",
                "from_square",
                "to_square",
                "legal_moves",
                "attacked_squares",
                "defended_squares",
                "is_pinned",
                "is_passed_pawn",
                "material_balance",
            },
        )
        self.assertEqual(outputs["moved_piece"].shape, (batch_size, 12))
        self.assertEqual(outputs["captured_piece"].shape, (batch_size, 13))
        self.assertEqual(outputs["gives_check"].shape, (batch_size, 1))
        self.assertEqual(outputs["from_square"].shape, (batch_size, 64))
        self.assertEqual(outputs["to_square"].shape, (batch_size, 64))
        self.assertEqual(outputs["legal_moves"].shape, (batch_size, 4672))
        for name in ("attacked_squares", "defended_squares", "is_pinned", "is_passed_pawn"):
            with self.subTest(output=name):
                self.assertEqual(outputs[name].shape, (batch_size, 2, 8, 8))
        self.assertEqual(outputs["material_balance"].shape, (batch_size,))

    def test_gradient_propagation(self) -> None:
        inputs = torch.randn(2, 64, 8, 8, requires_grad=True)
        outputs = self.head(inputs)
        loss = sum(output.sum() for output in outputs.values())

        loss.backward()

        self.assertIsNotNone(inputs.grad)
        self.assertTrue(torch.isfinite(inputs.grad).all().item())
        for name, parameter in self.head.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
