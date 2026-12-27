from levi_roseman.training.checkpoint import LCheckpoint
from levi_roseman.training.loader import LDataLoader
from levi_roseman.training.model import LModel
from levi_roseman.training.trainer import LTrainer


def train_model(epochs: int, resume: bool = False) -> None:
    model = LModel()
    training_loader, validation_loader = LDataLoader.create()
    trainer = LTrainer(model, training_loader, validation_loader)

    if resume:
        trainer.train(epochs, *LCheckpoint.load(
            "latest", model,
            trainer.optimizer, trainer.device
        ))
    else:
        trainer.train(epochs)
