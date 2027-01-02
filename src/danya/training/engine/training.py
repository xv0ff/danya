import logging

from danya.config import CHECKPOINT_LATEST_NAME
from danya.training.engine.checkpoint import LCheckpoint
from danya.training.engine.loader import LDataLoader
from danya.training.engine.trainer import LTrainer
from danya.training.models.model import LModel


def train_model(epochs: int, resume: bool = False) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    model = LModel()
    training_loader, validation_loader = LDataLoader.create()
    trainer = LTrainer(model, training_loader, validation_loader)

    state = (
        LCheckpoint.load(
            CHECKPOINT_LATEST_NAME,
            model,
            trainer.optimizer,
            trainer.device,
            trainer.scaler,
        )
        if resume
        else None
    )

    trainer.train(epochs, state)
