import torch
from torch.utils.data import DataLoader

from levi_roseman.training.batch_sampler import LBatchSampler
from levi_roseman.training.dataset import LDataset

# Default number of training examples processed in each batch.
DEFAULT_BATCH_SIZE = 256

# Default number of workers used to process each batch.
DEFAULT_NUM_WORKERS = 4

# Default number of batches to prepare in advance.
DEFAULT_PREFETCH_FACTOR = 2


class LDataLoader(DataLoader):
    """DataLoader for the Levi Roseman training and validation datasets."""

    @staticmethod
    def create(
        batch_size: int = DEFAULT_BATCH_SIZE,
        num_workers: int = DEFAULT_NUM_WORKERS,
        prefetch_factor: int = DEFAULT_PREFETCH_FACTOR
    ) -> tuple[LDataLoader, LDataLoader]:
        """
        Create DataLoaders for the training and validation datasets.

        Args:
            batch_size: Number of examples per batch.
            num_workers: Number of workers per batch.
            prefetch_factor: Number of batches to prepare in advance.

        Returns:
            A tuple containing the training and validation DataLoaders.
        """

        pin_memory = torch.cuda.is_available()
        training_dataset = LDataset("training")
        validation_dataset = LDataset("validation")

        training_sampler = LBatchSampler(training_dataset, batch_size, True)
        validation_sampler = LBatchSampler(validation_dataset, batch_size, False)

        training_loader = LDataLoader(
            training_dataset,
            batch_sampler=training_sampler,
            pin_memory=pin_memory,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            prefetch_factor=prefetch_factor if num_workers > 0 else None
        )

        validation_loader = LDataLoader(
            validation_dataset,
            batch_sampler=validation_sampler,
            pin_memory=pin_memory,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            prefetch_factor=prefetch_factor if num_workers > 0 else None
        )

        return training_loader, validation_loader
