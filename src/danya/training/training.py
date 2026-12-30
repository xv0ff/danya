import logging

from danya.training.checkpoint import LCheckpoint
from danya.training.loader import LDataLoader
from danya.training.model import LModel
from danya.training.trainer import LTrainer


def train_model(epochs: int, resume: bool = False) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    model = LModel()
    training_loader, validation_loader = LDataLoader.create()
    trainer = LTrainer(model, training_loader, validation_loader)

    state = (
        LCheckpoint.load("latest", model, trainer.optimizer, trainer.device, trainer.scaler)
        if resume
        else None
    )

    trainer.train(epochs, state)
