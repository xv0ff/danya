import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import danya.training.data.dataset as dataset_module
from danya.training.data.dataset import LDataset

TEST_METADATA = {
    "training": {
        "total_examples": 7,
        "chunks": [
            {"file": "training-0000000000000000.pt", "examples": 2},
            {"file": "training-0000000000000001.pt", "examples": 1},
            {"file": "training-0000000000000002.pt", "examples": 2},
            {"file": "training-0000000000000003.pt", "examples": 1},
            {"file": "training-0000000000000004.pt", "examples": 1},
        ],
    }
}


class TestDataset(unittest.TestCase):
    """Tests for the LDataset class."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tensors_path = Path(self.temp_dir.name)

        self.patch_tensors_path = patch.object(
            dataset_module, "PATH_TENSORS_DIR", self.tensors_path
        )
        self.patch_metadata_path = patch.object(
            dataset_module, "PATH_TENSORS_METADATA_FILE", self.tensors_path / "metadata.json"
        )

        self.patch_tensors_path.start()
        self.patch_metadata_path.start()

        self._write_chunk("training-0000000000000000.pt", [10, 20])
        self._write_chunk("training-0000000000000001.pt", [30])
        self._write_chunk("training-0000000000000002.pt", [40, 50])
        self._write_chunk("training-0000000000000003.pt", [70])
        self._write_chunk("training-0000000000000004.pt", [80])

        self._write_metadata(TEST_METADATA)

    def tearDown(self) -> None:
        self.patch_metadata_path.stop()
        self.patch_tensors_path.stop()
        self.temp_dir.cleanup()

    @staticmethod
    def _write_chunk(filename: str, values: list[int]) -> None:
        """Write a serialized chunk containing boards and target mappings."""

        torch.save(
            {
                "boards": torch.tensor([[[value]] for value in values], dtype=torch.float32),
                "policy": torch.tensor(values, dtype=torch.uint16),
                "value": torch.tensor([value % 3 - 1 for value in values], dtype=torch.int8),
                "moved_piece": torch.zeros(len(values), dtype=torch.uint8),
            },
            dataset_module.PATH_TENSORS_DIR / filename
        )

    def _write_metadata(self, metadata: dict) -> None:
        """Write test dataset metadata."""

        with dataset_module.PATH_TENSORS_METADATA_FILE.open("w", encoding="utf-8") as file:
            json.dump(metadata, file)

    def test_len(self) -> None:
        """Test that the dataset reports the total number of examples."""

        dataset = LDataset("training")

        self.assertEqual(len(dataset), 7)

    def test_getitem_first_chunk(self) -> None:
        """Test retrieving an example from the first chunk."""

        dataset = LDataset("training")
        board, targets = dataset[0]

        self.assertEqual(board.item(), 10)
        self.assertEqual(targets["policy"].item(), 10)
        self.assertEqual(targets["value"].item(), 0)
        self.assertEqual(targets["moved_piece"].item(), 0)

    def test_getitem_chunk_boundary(self) -> None:
        """Test retrieving examples across chunk boundaries."""

        dataset = LDataset("training")

        self.assertEqual(dataset[1][1]["policy"].item(), 20)
        self.assertEqual(dataset[2][1]["policy"].item(), 30)
        self.assertEqual(dataset[3][1]["policy"].item(), 40)

    def test_getitem_last_example(self) -> None:
        """Test retrieving the final example in the dataset."""

        dataset = LDataset("training")

        self.assertEqual(dataset[6][1]["policy"].item(), 80)

    def test_getitems_contiguous_range(self) -> None:
        """Test batched retrieval handles a contiguous range in one chunk."""

        dataset = LDataset("training")
        examples = dataset.__getitems__([0, 1])
        labels = [targets["policy"].item() for _, targets in examples]

        self.assertEqual(labels, [10, 20])

    def test_getitems_contiguous_negative_indices(self) -> None:
        """Test batched retrieval normalizes negative indices."""

        dataset = LDataset("training")
        examples = dataset.__getitems__([-2, -1])
        labels = [targets["policy"].item() for _, targets in examples]

        self.assertEqual(labels, [70, 80])

    def test_getitems_preserves_order_across_chunks(self) -> None:
        """Test batched retrieval loads chunks once and preserves index order."""

        dataset = LDataset("training")
        examples = dataset.__getitems__([6, 0, 3, -1])
        labels = [targets["policy"].item() for _, targets in examples]

        self.assertEqual(labels, [80, 10, 40, 80])
        self.assertEqual(len(examples), 4)

    def test_getitems_loads_each_chunk_once(self) -> None:
        """Test batched retrieval does not reload a shared chunk."""

        dataset = LDataset("training")

        with patch.object(dataset_module.torch, "load", wraps=torch.load) as mock_load:
            dataset.__getitems__([0, 1])

        mock_load.assert_called_once()

    def test_chunk_is_cached(self) -> None:
        """Test that accessing the same chunk does not load it twice."""

        dataset = LDataset("training")

        with patch.object(dataset_module.torch, "load", wraps=torch.load) as mock_load:
            dataset[0]
            dataset[1]

        mock_load.assert_called_once()
        args, kwargs = mock_load.call_args
        self.assertTrue(kwargs["mmap"])
        self.assertTrue(kwargs["weights_only"])
        self.assertEqual(args[1], "cpu")

    def test_negative_index(self) -> None:
        """Test retrieving examples using negative indices."""

        dataset = LDataset("training")

        self.assertEqual(dataset[-1][1]["policy"].item(), 80)

    def test_index_out_of_range(self) -> None:
        """Test that invalid indices raise IndexError."""

        dataset = LDataset("training")

        with self.assertRaises(IndexError):
            dataset[7]

        with self.assertRaises(IndexError):
            dataset[-8]

    def test_inconsistent_metadata(self) -> None:
        """Test that inconsistent metadata raises ValueError."""

        self._write_metadata({
            "training": {
                "total_examples": 8,
                "chunks": TEST_METADATA["training"]["chunks"],
            }
        })

        with self.assertRaises(ValueError):
            LDataset("training")
