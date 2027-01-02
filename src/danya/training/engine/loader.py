import torch
from torch.utils.data import DataLoader

from danya.config import (
    DATA_WORKER_COUNT,
    DATALOADER_BATCH_SIZE,
    DATALOADER_PREFETCH_FACTOR,
    DATASET_TRAINING_SPLIT,
    DATASET_VALIDATION_SPLIT,
)
from danya.training.data.dataset import LDataset
from danya.training.engine.batch_sampler import LBatchSampler


class LDataLoader(DataLoader):
    """DataLoader for the Danya training and validation datasets."""

    @staticmethod
    def create(
        batch_size: int = DATALOADER_BATCH_SIZE,
        num_workers: int = DATA_WORKER_COUNT,
        prefetch_factor: int = DATALOADER_PREFETCH_FACTOR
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
        training_dataset = LDataset(DATASET_TRAINING_SPLIT)
        validation_dataset = LDataset(DATASET_VALIDATION_SPLIT)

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
