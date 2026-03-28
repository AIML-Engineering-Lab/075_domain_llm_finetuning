"""Training utilities for fine-tuning LLMs."""

import logging
import torch
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)
from datasets import Dataset

from src.config import settings, get_logger

logger = get_logger(__name__)


@dataclass
class SFTConfig:
    """Supervised Fine-Tuning configuration."""

    base_model: str = settings.BASE_MODEL
    output_dir: str = str(settings.MODELS_DIR / "sft_output")
    num_epochs: int = settings.NUM_EPOCHS
    batch_size: int = settings.BATCH_SIZE
    learning_rate: float = settings.LEARNING_RATE
    max_seq_length: int = settings.MAX_SEQ_LENGTH
    gradient_accumulation_steps: int = settings.GRADIENT_ACCUMULATION_STEPS
    warmup_steps: int = settings.WARMUP_STEPS
    save_steps: int = 500
    logging_steps: int = 100
    use_peft: bool = settings.USE_PEFT
    use_qlora: bool = settings.USE_QLORA
    lora_r: int = settings.LORA_R
    lora_alpha: int = settings.LORA_ALPHA
    mixed_precision: str = settings.MIXED_PRECISION
    gradient_checkpointing: bool = settings.GRADIENT_CHECKPOINTING


class SFTTrainer:
    """Trainer for supervised fine-tuning with optional PEFT."""

    def __init__(self, config: Optional[SFTConfig] = None):
        """
        Initialize SFT trainer.
        
        Args:
            config: Training configuration.
        """
        self.config = config or SFTConfig()
        self.tokenizer = None
        self.model = None
        self.trainer = None

    def setup_model(self) -> None:
        """Load and configure model with optional quantization and PEFT."""
        logger.info(f"Loading model: {self.config.base_model}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.base_model,
            trust_remote_code=True,
            token=settings.HUGGINGFACE_TOKEN,
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        # Quantization config for QLoRA
        bnb_config = None
        if self.config.use_qlora:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=settings.BNB_4BIT,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            logger.info("Using 4-bit quantization (QLoRA)")

        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.base_model,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            token=settings.HUGGINGFACE_TOKEN,
            torch_dtype=torch.bfloat16 if self.config.mixed_precision == "bf16" else torch.float16,
        )

        # Enable gradient checkpointing
        if self.config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

        # Prepare for k-bit training
        if self.config.use_qlora:
            self.model = prepare_model_for_kbit_training(self.model)

        # Apply PEFT (LoRA)
        if self.config.use_peft:
            peft_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=settings.LORA_R,
                lora_alpha=settings.LORA_ALPHA,
                lora_dropout=settings.LORA_DROPOUT,
                target_modules=settings.LORA_TARGET_MODULES,
                bias="none",
            )
            self.model = get_peft_model(self.model, peft_config)
            self.model.print_trainable_parameters()
            logger.info("Applied LoRA adapters")

    def prepare_dataset(self, examples: list[dict]) -> Dataset:
        """
        Prepare dataset for training.
        
        Args:
            examples: List of instruction examples.
            
        Returns:
            Tokenized dataset.
        """
        logger.info(f"Preparing dataset with {len(examples)} examples")

        # Format prompts
        def format_example(example):
            instruction = example.get("instruction", "")
            input_text = example.get("input", "")
            output_text = example.get("output", "")

            if input_text:
                prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output_text}"
            else:
                prompt = f"### Instruction:\n{instruction}\n\n### Response:\n{output_text}"

            return {"text": prompt}

        formatted_data = [format_example(ex) for ex in examples]
        dataset = Dataset.from_list(formatted_data)

        # Tokenize
        def tokenize_function(examples):
            return self.tokenizer(
                examples["text"],
                truncation=True,
                max_length=self.config.max_seq_length,
                padding="max_length",
            )

        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=dataset.column_names,
        )

        return tokenized_dataset

    def train(self, train_dataset: Dataset, eval_dataset: Optional[Dataset] = None) -> None:
        """
        Run training.
        
        Args:
            train_dataset: Training dataset.
            eval_dataset: Optional evaluation dataset.
        """
        logger.info("Starting training...")

        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            warmup_steps=self.config.warmup_steps,
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            save_total_limit=3,
            evaluation_strategy="steps" if eval_dataset else "no",
            eval_steps=self.config.save_steps if eval_dataset else None,
            bf16=self.config.mixed_precision == "bf16",
            fp16=self.config.mixed_precision == "fp16",
            gradient_checkpointing=self.config.gradient_checkpointing,
            optim="paged_adamw_8bit" if self.config.use_qlora else "adamw_torch",
            lr_scheduler_type="cosine",
            report_to=["mlflow"] if settings.MLFLOW_TRACKING_URI else [],
        )

        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer, mlm=False
        )

        # Initialize trainer
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
        )

        # Train
        self.trainer.train()
        logger.info("Training completed")

    def save_model(self, output_path: Optional[Path] = None) -> None:
        """
        Save trained model and tokenizer.
        
        Args:
            output_path: Path to save model. Uses config output_dir if not specified.
        """
        save_path = output_path or Path(self.config.output_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving model to {save_path}")

        if self.config.use_peft:
            # Save PEFT adapters
            self.model.save_pretrained(save_path)
        else:
            # Save full model
            self.trainer.save_model(str(save_path))

        # Save tokenizer
        self.tokenizer.save_pretrained(save_path)
        logger.info("Model saved successfully")


def run_sft_training(
    train_examples: list[dict],
    eval_examples: Optional[list[dict]] = None,
    config: Optional[SFTConfig] = None,
) -> Path:
    """
    Run supervised fine-tuning pipeline.
    
    Args:
        train_examples: Training examples.
        eval_examples: Evaluation examples.
        config: Training configuration.
        
    Returns:
        Path to saved model.
    """
    trainer = SFTTrainer(config)
    trainer.setup_model()

    train_dataset = trainer.prepare_dataset(train_examples)
    eval_dataset = trainer.prepare_dataset(eval_examples) if eval_examples else None

    trainer.train(train_dataset, eval_dataset)
    trainer.save_model()

    return Path(trainer.config.output_dir)
