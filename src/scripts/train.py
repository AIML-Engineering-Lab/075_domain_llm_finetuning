"""Training script for fine-tuning LLMs."""

import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import settings, setup_logging, get_logger
from src.data import DataLoader, DataPreprocessor
from src.training import SFTTrainer, SFTConfig

setup_logging()
logger = get_logger(__name__)


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description="Train LLM model")
    parser.add_argument("--dataset", required=True, help="Path to training dataset (JSONL)")
    parser.add_argument("--output", default=str(settings.MODELS_DIR / "trained_model"))
    parser.add_argument("--base-model", default=settings.BASE_MODEL, help="Base model to fine-tune")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--use-qlora", action="store_true", help="Use QLoRA (4-bit quantization)")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha")
    
    args = parser.parse_args()
    
    logger.info("Loading and preprocessing data...")
    loader = DataLoader()
    examples = loader.load_jsonl(Path(args.dataset))
    
    preprocessor = DataPreprocessor()
    examples = preprocessor.process_batch(examples)
    
    logger.info(f"Training on {len(examples)} examples")
    
    # Configure training
    config = SFTConfig(
        base_model=args.base_model,
        output_dir=args.output,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        use_qlora=args.use_qlora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
    )
    
    # Train
    trainer = SFTTrainer(config)
    trainer.setup_model()
    dataset = trainer.prepare_dataset(examples)
    trainer.train(dataset)
    trainer.save_model()
    
    logger.info(f"Training complete! Model saved to {args.output}")


if __name__ == "__main__":
    main()
