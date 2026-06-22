"""Training utilities for torch and sklearn-based supervised models."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader


class TorchModelTrainer:
    """Train one generic torch model with logging, checkpointing, and early stopping.

    This trainer is intentionally agnostic to the detailed tensor layout of the
    model inputs and targets. It only assumes:

    - the model is a ``torch.nn.Module``
    - the dataloaders produce supervised batches as ``(inputs, targets)``
    - the first dimension of both tensors is the batch dimension

    Early stopping compares each eligible epoch's validation loss against the
    best validation loss seen so far. An epoch is eligible only after
    ``early_stopping_min_epochs`` has been reached. Before that point, the
    trainer records losses and checkpoints but does not save a best model or
    increment the no-improvement counter. An eligible epoch is treated as
    improved only when the loss decreases by more than
    ``early_stopping_min_delta``; otherwise the no-improvement counter is
    incremented. Training stops once that counter reaches
    ``early_stopping_patience``.

    Args:
        model: Torch model to optimize.
        train_loader: Dataloader used for gradient-based training.
        val_loader: Dataloader used for validation after every epoch.
        optimizer: Torch optimizer bound to ``model.parameters()``.
        loss_fn: Main training loss. It must accept ``(predictions, targets)``
            and return one scalar tensor.
        device: Compute device used during training.
        scheduler: Optional learning-rate scheduler. If it is a
            ``ReduceLROnPlateau`` scheduler, it is stepped with validation loss.
            Other schedulers are stepped once per epoch with no arguments.
        save_dir: Directory where checkpoints, exported models, and training
            statistics are written.
        log_interval: Number of batches between step-level progress logs.
        save_interval: Number of epochs between periodic checkpoint saves. If
            ``None``, don't save checkpoints periodically.
        early_stopping_patience: Number of consecutive epochs without a
            sufficient validation-loss improvement before training stops
            early. ``None`` or ``0`` disables early stopping.
        early_stopping_min_delta: Minimum decrease in validation loss required
            to count as an actual improvement for early stopping and best-model
            tracking.
        early_stopping_min_epochs: Minimum epoch number before validation loss
            can update the best model or increment the early-stopping counter.
        logger: Optional logger instance. When omitted, a module-scoped logger
            is created with ``logging.getLogger``.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        loss_fn: torch.nn.Module | Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        device: torch.device,
        save_dir: str | Path,
        scheduler: torch.optim.lr_scheduler.LRScheduler | ReduceLROnPlateau | None = None,
        log_interval: int = 1,
        save_interval: int | None = None,
        early_stopping_patience: int | None = None,
        early_stopping_min_delta: float = 0.0,
        early_stopping_min_epochs: int = 1,
        logger: logging.Logger | None = None,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.scheduler = scheduler
        self.log_interval = log_interval
        self.save_interval = save_interval
        self.early_stopping_patience = None if early_stopping_patience in (None, 0) else int(early_stopping_patience)
        self.early_stopping_min_delta = float(early_stopping_min_delta)
        self.early_stopping_min_epochs = int(early_stopping_min_epochs)
        self.logger = logger or logging.getLogger(__name__)

        self.save_dir = Path(save_dir)
        self.checkpoint_dir = self.save_dir / "checkpoints"
        self.model_dir = self.save_dir / "models"
        self.stats_dir = self.save_dir / "train_stats"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.stats_dir.mkdir(parents=True, exist_ok=True)

        self.current_epoch = 0
        self.global_step = 0
        self.best_epoch: int | None = None
        self.best_val_loss = float("inf")
        self.early_stopping_counter = 0
        self.stopped_early = False
        self.history: list[dict[str, Any]] = []

    def train(
        self,
        num_epochs: int,
        resume_from: str | Path | None = None,
        restore_best_model: bool = True,
    ) -> dict[str, Any]:
        """Run the full training loop.

        Args:
            num_epochs: Total number of epochs to train for. If a checkpoint is
                restored, training resumes from the next epoch until this total
                count is reached.
            resume_from: Optional checkpoint path to restore before training.
            restore_best_model: Whether to load the best validation-loss model
                back into memory after the loop finishes.

        Returns:
            A summary dictionary describing the finished training run.
        """
        if resume_from is not None:
            self._load_checkpoint(resume_from)

        self.logger.info(
            "Starting training | target_epochs={} | start_epoch={} | global_step={}.".format(
                num_epochs,
                self.current_epoch + 1,
                self.global_step,
            )
        )
        fit_start_time = time.time()

        for epoch in range(self.current_epoch + 1, num_epochs + 1):
            self.current_epoch = epoch
            epoch_start_time = time.time()
            self.logger.info("Epoch {}/{} started.".format(epoch, num_epochs))

            # Training
            self.model.train()
            train_start_time = time.time()
            train_weighted_loss_sum = 0.0
            train_sample_count = 0

            for batch_index, (features, targets) in enumerate(self.train_loader, start=1):
                features = features.to(self.device)
                targets = targets.to(self.device)

                self.optimizer.zero_grad(set_to_none=True)
                predictions = self.model(features)
                loss = self.loss_fn(predictions, targets)
                loss.backward()

                self.optimizer.step()
                self.global_step += 1

                batch_size = int(features.shape[0])
                train_loss_value = float(loss.item())
                train_weighted_loss_sum += train_loss_value * batch_size
                train_sample_count += batch_size

                if batch_index % self.log_interval == 0:
                    self.logger.info(
                        "Train step | epoch={} | batch={}/{} | loss={:.6f}.".format(
                            epoch,
                            batch_index,
                            len(self.train_loader),
                            train_loss_value,
                        )
                    )

            if train_sample_count <= 0:
                raise ValueError("No samples were observed during the train epoch.")

            train_loss = train_weighted_loss_sum / train_sample_count
            train_duration_seconds = time.time() - train_start_time

            # Validation
            self.model.eval()
            val_start_time = time.time()
            val_weighted_loss_sum = 0.0
            val_sample_count = 0

            with torch.no_grad():
                for batch_index, (features, targets) in enumerate(self.val_loader, start=1):
                    features = features.to(self.device)
                    targets = targets.to(self.device)

                    predictions = self.model(features)
                    loss = self.loss_fn(predictions, targets)

                    batch_size = int(features.shape[0])
                    val_loss_value = float(loss.item())
                    val_weighted_loss_sum += val_loss_value * batch_size
                    val_sample_count += batch_size

                    if batch_index % self.log_interval == 0:
                        self.logger.info(
                            "Val step | epoch={} | batch={}/{} | loss={:.6f}.".format(
                                epoch,
                                batch_index,
                                len(self.val_loader),
                                val_loss_value,
                            )
                        )

            if val_sample_count <= 0:
                raise ValueError("No samples were observed during the val epoch.")

            val_loss = val_weighted_loss_sum / val_sample_count
            val_duration_seconds = time.time() - val_start_time

            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            epoch_record: dict[str, Any] = {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "learning_rate": self._get_learning_rate(),
                "train_duration_seconds": float(train_duration_seconds),
                "val_duration_seconds": float(val_duration_seconds),
                "epoch_duration_seconds": float(time.time() - epoch_start_time),
                "train_sample_count": int(train_sample_count),
                "val_sample_count": int(val_sample_count),
            }
            self.history.append(epoch_record)

            # Checkpointing and Early Stopping
            best_model_eligible = (epoch >= self.early_stopping_min_epochs)
            improved = best_model_eligible and self._is_improvement(float(val_loss))
            if not best_model_eligible:
                self.logger.info(
                    "Validation loss recorded before best-model eligibility | epoch={} | min_epoch={} | val_loss={:.6f}.".format(
                        epoch,
                        self.early_stopping_min_epochs,
                        float(val_loss),
                    )
                )
            elif improved:
                self.best_val_loss = float(val_loss)
                self.best_epoch = epoch
                self.early_stopping_counter = 0
                self.logger.info(
                    "Validation loss improved at epoch {} | best_val_loss={:.6f}.".format(
                        epoch,
                        self.best_val_loss,
                    )
                )
                best_model_save_path = self.model_dir / "best_model.pt"
                self._save_model(best_model_save_path)
                self.logger.info("Saved best model to {!r}.".format(best_model_save_path))

                best_checkpoint_save_path = self.checkpoint_dir / "best_checkpoint.pt"
                self._save_checkpoint(best_checkpoint_save_path)
                self.logger.info("Saved best checkpoint to {!r}.".format(best_checkpoint_save_path))

            elif self.early_stopping_patience is not None:
                self.early_stopping_counter += 1
                self.logger.info(
                    "Validation loss did not improve enough | epoch={} | patience_counter={}/{}.".format(
                        epoch,
                        self.early_stopping_counter,
                        self.early_stopping_patience,
                    )
                )

            latest_checkpoint_save_path = self.checkpoint_dir / "latest_checkpoint.pt"
            self._save_checkpoint(latest_checkpoint_save_path)
            self.logger.info("Saved latest checkpoint to {!r}.".format(latest_checkpoint_save_path))
            if self.save_interval is not None and epoch % self.save_interval == 0:
                periodic_checkpoint_save_path = self.checkpoint_dir / "epoch_{:04d}.pt".format(epoch)
                self._save_checkpoint(periodic_checkpoint_save_path)
                self.logger.info("Saved periodic checkpoint to {!r}.".format(periodic_checkpoint_save_path))

            self.logger.info(
                "Epoch {}/{} finished | train_loss={:.6f} | val_loss={:.6f} | lr={:.8f}.".format(
                    epoch,
                    num_epochs,
                    float(train_loss),
                    float(val_loss),
                    self._get_learning_rate(),
                )
            )

            if self._should_stop_early():
                self.stopped_early = True
                self.logger.info(
                    "Early stopping triggered at epoch {} | best_epoch={} | best_val_loss={:.6f}.".format(
                        epoch,
                        self.best_epoch,
                        self.best_val_loss,
                    )
                )
                break

        if restore_best_model and self.best_epoch is not None:
            best_model_path = self.model_dir / "best_model.pt"
            state_dict = torch.load(best_model_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state_dict)
            self.logger.info("Restored best model weights from {!r}.".format(best_model_path))

        model_save_path = self.model_dir / "last_model.pt"
        self._save_model(model_save_path)
        self.logger.info("Latest model saved to {!r}.".format(model_save_path))

        history_frame = pd.DataFrame(self.history)
        history_save_path = self.stats_dir / "history.csv"
        history_frame.to_csv(history_save_path, index=False)
        self.logger.info("Training history saved to {!r}.".format(history_save_path))
        
        training_seconds = time.time() - fit_start_time
        self.logger.info(
            "Training completed | epochs={} | best_epoch={} | best_val_loss={:.6f} | training_seconds={:.2f}.".format(
                self.current_epoch,
                self.best_epoch,
                self.best_val_loss,
                training_seconds,
            )
        )
        
        trainer_summary = {
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "training_seconds": training_seconds,
            "stopped_early": self.stopped_early,
            "num_epochs_ran": len(self.history),
        }

        return trainer_summary

    def _save_checkpoint(self, checkpoint_path: str | Path) -> str:
        """Save a restorable training checkpoint.

        Args:
            checkpoint_path: Destination path of the checkpoint file.

        Returns:
            The string path of the written checkpoint.
        """
        destination = Path(checkpoint_path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss,
            "early_stopping_counter": self.early_stopping_counter,
            "stopped_early": self.stopped_early,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": None if self.scheduler is None else self.scheduler.state_dict(),
            "history": self.history,
            "save_dir": str(self.save_dir),
        }
        torch.save(checkpoint, destination)
        return str(destination)

    def _load_checkpoint(
        self,
        checkpoint_path: str | Path,
    ) -> dict[str, Any]:
        """Restore training state from a checkpoint.

        Args:
            checkpoint_path: Path of a checkpoint previously saved by
                :meth:`_save_checkpoint`.

        Returns:
            The raw checkpoint dictionary.
        """
        source = Path(checkpoint_path)
        checkpoint = torch.load(source, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        checkpoint_scheduler_state = checkpoint["scheduler_state_dict"]
        if self.scheduler is None and checkpoint_scheduler_state is not None:
            raise ValueError("The checkpoint contains `scheduler_state_dict`, but this trainer has no scheduler.")
        if self.scheduler is not None and checkpoint_scheduler_state is None:
            raise ValueError("This trainer has a scheduler, but the checkpoint does not contain `scheduler_state_dict`.")
        if self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint_scheduler_state)

        self.current_epoch = int(checkpoint.get("epoch", 0))
        self.global_step = int(checkpoint.get("global_step", 0))
        self.best_epoch = checkpoint.get("best_epoch")
        self.best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
        if self.best_epoch is not None and int(self.best_epoch) < self.early_stopping_min_epochs:
            self.best_epoch = None
            self.best_val_loss = float("inf")
        self.early_stopping_counter = int(checkpoint.get("early_stopping_counter", 0))
        self.stopped_early = bool(checkpoint.get("stopped_early", False))
        checkpoint_history = checkpoint.get("history", [])
        if not isinstance(checkpoint_history, list):
            raise ValueError("Checkpoint `history` must be a list.")
        self.history = list(checkpoint_history)

        return checkpoint

    def _save_model(self, model_path: str | Path) -> str:
        """Save only the model weights.

        Args:
            model_path: Destination path of the model file.

        Returns:
            The string path of the written model file.
        """
        destination = Path(model_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), destination)
        return str(destination)

    def _is_improvement(self, candidate_value: float) -> bool:
        """Return whether a validation loss counts as a real improvement."""
        return candidate_value < (self.best_val_loss - self.early_stopping_min_delta)

    def _should_stop_early(self) -> bool:
        """Return whether training should stop because patience has been exhausted."""
        if self.early_stopping_patience is None:
            return False
        return self.early_stopping_counter >= self.early_stopping_patience

    def _get_learning_rate(self) -> float:
        """Return the learning rate of the first optimizer parameter group."""
        if not self.optimizer.param_groups:
            raise ValueError("Optimizer has no parameter groups.")
        return float(self.optimizer.param_groups[0]["lr"])
