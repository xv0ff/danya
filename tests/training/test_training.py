from unittest import TestCase
from unittest.mock import patch

from levi_roseman.training.checkpoint import LTrainingState
from levi_roseman.training.training import train_model


class TestTrainModel(TestCase):
    """Tests for the training orchestration function."""

    @patch("levi_roseman.training.training.LDataLoader.create")
    @patch("levi_roseman.training.training.LCheckpoint.load")
    @patch("levi_roseman.training.training.LTrainer")
    def test_fresh_training(self, mock_trainer, mock_load, mock_create):
        """Test that a fresh training run initializes and trains the model."""

        epochs = 5
        loaders = ("training_loader", "validation_loader")
        mock_create.return_value = loaders

        train_model(epochs)

        mock_create.assert_called_once_with()
        mock_load.assert_not_called()
        mock_trainer.assert_called_once()

        trainer_instance = mock_trainer.return_value
        self.assertEqual(mock_trainer.call_args.args[1:], loaders)
        trainer_instance.train.assert_called_once_with(epochs, None)

    @patch("levi_roseman.training.training.LDataLoader.create")
    @patch("levi_roseman.training.training.LCheckpoint.load")
    @patch("levi_roseman.training.training.LTrainer")
    def test_resume_training(self, mock_trainer, mock_load, mock_create):
        """Test that training resumes using the latest checkpoint."""

        epochs = 5
        checkpoint_state = LTrainingState(10, [1.2, 1.0], [1.3, 1.1], 1.1)

        mock_create.return_value = ("training_loader", "validation_loader")
        mock_load.return_value = checkpoint_state

        train_model(epochs, resume=True)

        mock_create.assert_called_once_with()
        mock_load.assert_called_once()
        self.assertEqual(mock_load.call_args.args[0], "latest")

        trainer_instance = mock_trainer.return_value
        trainer_instance.train.assert_called_once_with(epochs, checkpoint_state)

    @patch("levi_roseman.training.training.LDataLoader.create")
    @patch("levi_roseman.training.training.LCheckpoint.load")
    @patch("levi_roseman.training.training.LTrainer")
    def test_resume_loads_optimizer_and_device(self, mock_trainer, mock_load, mock_create):
        """Test that checkpoint loading receives the correct model, optimizer, and device."""

        mock_create.return_value = ("training_loader", "validation_loader")

        train_model(epochs=3, resume=True)

        trainer_instance = mock_trainer.return_value
        model = mock_trainer.call_args.args[0]

        mock_load.assert_called_once_with(
            "latest",
            model,
            trainer_instance.optimizer,
            trainer_instance.device,
            trainer_instance.scaler,
        )
