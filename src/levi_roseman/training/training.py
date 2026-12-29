import logging

from levi_roseman.training.checkpoint import LCheckpoint
from levi_roseman.training.loader import LDataLoader
from levi_roseman.training.model import LModel
from levi_roseman.training.trainer import LTrainer


def train_model(epochs: int, resume: bool = False) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    model = LModel()
    training_loader, validation_loader = LDataLoader.create()
    trainer = LTrainer(model, training_loader, validation_loader)

    if resume:
        trainer.train(epochs, *LCheckpoint.load(
            "latest", model,
            trainer.optimizer, trainer.device, trainer.scaler
        ))
    else:
        trainer.train(epochs)
