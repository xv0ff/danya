import torch
from torch.utils.data import DataLoader

from levi_roseman.training.dataset import LDataset


class LDataLoader(DataLoader):
    """DataLoader for the Levi Roseman training and validation datasets."""

    def __init__(
        self,
        dataset: LDataset,
        batch_size: int = 64,
        shuffle: bool = False,
        pin_memory: bool = False,
    ):
        """Initialize a DataLoader for an LDataset."""

        super().__init__(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            pin_memory=pin_memory,
        )

    @staticmethod
    def create(batch_size: int = 64) -> tuple[LDataLoader, LDataLoader]:
        """
        Create DataLoaders for the training and validation datasets.

        Args:
            batch_size: Number of examples per batch.

        Returns:
            A tuple containing the training and validation DataLoaders.
        """

        pin_memory = torch.cuda.is_available()
        training_dataset = LDataset("training")
        validation_dataset = LDataset("validation")

        training_loader = LDataLoader(training_dataset, batch_size, True, pin_memory)
        validation_loader = LDataLoader(validation_dataset, batch_size, False, pin_memory)

        return training_loader, validation_loader
