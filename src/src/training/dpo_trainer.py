"""DPO (Direct Preference Optimization) training."""

import logging
import torch
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from trl import DPOTrainer
from datasets import Dataset

from src.config import settings, get_logger

logger = get_logger(__name__)


@dataclass
class DPOConfig:
    """DPO training configuration."""

    base_model: str = settings.BASE_MODEL
    output_dir: str = str(settings.MODELS_DIR / "dpo_output")
    num_epochs: int = 1
    batch_size: int = 2
    learning_rate: float = 5e-7
    beta: float = settings.DPO_BETA
    max_prompt_length: int = settings.DPO_MAX_PROMPT_LENGTH
    max_length: int = settings.DPO_MAX_LENGTH


class DPOFineTuner:
    """Trainer for Direct Preference Optimization."""

    def __init__(self, config: Optional[DPOConfig] = None):
        """Initialize DPO trainer."""
        self.config = config or DPOConfig()
        self.tokenizer = None
        self.model = None
        self.ref_model = None

    def setup_models(self) -> None:
        """Load model and reference model."""
        logger.info(f"Loading model for DPO: {self.config.base_model}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.base_model, token=settings.HUGGINGFACE_TOKEN
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.base_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=settings.HUGGINGFACE_TOKEN,
        )

        self.ref_model = AutoModelForCausalLM.from_pretrained(
            self.config.base_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=settings.HUGGINGFACE_TOKEN,
        )

    def prepare_dataset(self, examples: list[dict]) -> Dataset:
        """Prepare preference dataset."""
        logger.info(f"Preparing DPO dataset with {len(examples)} examples")
        return Dataset.from_list(examples)

    def train(self, train_dataset: Dataset) -> None:
        """Run DPO training."""
        training_args = TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            learning_rate=self.config.learning_rate,
            logging_steps=10,
            save_steps=100,
            bf16=True,
        )

        dpo_trainer = DPOTrainer(
            model=self.model,
            ref_model=self.ref_model,
            args=training_args,
            train_dataset=train_dataset,
            tokenizer=self.tokenizer,
            beta=self.config.beta,
            max_prompt_length=self.config.max_prompt_length,
            max_length=self.config.max_length,
        )

        dpo_trainer.train()
        logger.info("DPO training completed")

    def save_model(self) -> None:
        """Save DPO model."""
        save_path = Path(self.config.output_dir)
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        logger.info(f"Model saved to {save_path}")
