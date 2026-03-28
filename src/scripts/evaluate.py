"""Evaluation script."""

import sys
import argparse
import json
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import setup_logging, get_logger
from src.data import DataLoader
from src.evaluation import run_evaluation

setup_logging()
logger = get_logger(__name__)


def main():
    """Run model evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate model")
    parser.add_argument("--model", required=True, help="Path to model")
    parser.add_argument("--test-data", required=True, help="Path to test dataset (JSONL)")
    parser.add_argument("--output", help="Path to save evaluation results")
    
    args = parser.parse_args()
    
    logger.info("Loading test data...")
    loader = DataLoader()
    test_examples = loader.load_jsonl(Path(args.test_data))
    
    logger.info(f"Evaluating on {len(test_examples)} examples")
    results = run_evaluation(
        args.model,
        test_examples,
        Path(args.output) if args.output else None
    )
    
    print("\n=== Evaluation Results ===")
    for metric, value in results.items():
        print(f"{metric}: {value:.4f}" if isinstance(value, float) else f"{metric}: {value}")
    
    logger.info("Evaluation complete!")


if __name__ == "__main__":
    main()
