"""Training callbacks for monitoring and control."""

import logging
from transformers import TrainerCallback, TrainerState, TrainerControl, TrainingArguments

from src.config import get_logger

logger = get_logger(__name__)


class MetricsLoggingCallback(TrainerCallback):
    """Log training metrics to custom logger."""

    def on_log(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, logs=None, **kwargs):
        """Log metrics."""
        if logs:
            logger.info(f"Step {state.global_step}: {logs}")


class EarlyStoppingCallback(TrainerCallback):
    """Early stopping based on evaluation metric."""

    def __init__(self, patience: int = 3, threshold: float = 0.01):
        self.patience = patience
        self.threshold = threshold
        self.best_metric = None
        self.wait_count = 0

    def on_evaluate(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, metrics=None, **kwargs):
        """Check for early stopping."""
        if metrics and "eval_loss" in metrics:
            current_loss = metrics["eval_loss"]
            
            if self.best_metric is None or current_loss < self.best_metric - self.threshold:
                self.best_metric = current_loss
                self.wait_count = 0
            else:
                self.wait_count += 1
                
            if self.wait_count >= self.patience:
                logger.info(f"Early stopping triggered after {self.wait_count} evaluations without improvement")
                control.should_training_stop = True
