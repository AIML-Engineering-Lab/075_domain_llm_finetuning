"""Data loading utilities for various sources."""

import json
import logging
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd
from datasets import load_dataset, Dataset, DatasetDict

from src.config import settings

logger = logging.getLogger(__name__)


class DataLoader:
    """Load data from various sources for fine-tuning."""

    def __init__(self, cache_dir: Optional[Path] = None):
        """
        Initialize data loader.
        
        Args:
            cache_dir: Directory to cache downloaded datasets.
        """
        self.cache_dir = cache_dir or settings.CACHE_DIR

    def load_huggingface_dataset(
        self, dataset_name: str, subset: Optional[str] = None, split: Optional[str] = None
    ) -> Dataset | DatasetDict:
        """
        Load dataset from HuggingFace Hub.
        
        Args:
            dataset_name: Name of the dataset on HuggingFace Hub.
            subset: Optional subset/configuration of the dataset.
            split: Specific split to load (train/validation/test).
            
        Returns:
            Loaded dataset.
        """
        logger.info(f"Loading HuggingFace dataset: {dataset_name}")
        
        try:
            dataset = load_dataset(
                dataset_name,
                subset,
                split=split,
                cache_dir=str(self.cache_dir),
                token=settings.HUGGINGFACE_TOKEN,
            )
            logger.info(f"Successfully loaded dataset with {len(dataset)} examples")
            return dataset
        except Exception as e:
            logger.error(f"Failed to load dataset {dataset_name}: {e}")
            raise

    def load_jsonl(self, file_path: Path) -> list[dict]:
        """
        Load data from JSONL file.
        
        Args:
            file_path: Path to JSONL file.
            
        Returns:
            List of dictionaries representing each line.
        """
        logger.info(f"Loading JSONL file: {file_path}")
        
        data = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError as e:
                    logger.warning(f"Skipping invalid JSON on line {line_num}: {e}")
                    
        logger.info(f"Loaded {len(data)} records from {file_path}")
        return data

    def load_csv(self, file_path: Path) -> pd.DataFrame:
        """
        Load data from CSV file.
        
        Args:
            file_path: Path to CSV file.
            
        Returns:
            DataFrame with the data.
        """
        logger.info(f"Loading CSV file: {file_path}")
        
        try:
            df = pd.read_csv(file_path)
            logger.info(f"Loaded {len(df)} rows from {file_path}")
            return df
        except Exception as e:
            logger.error(f"Failed to load CSV {file_path}: {e}")
            raise

    def load_instruction_dataset(
        self, file_path: Optional[Path] = None, dataset_name: Optional[str] = None
    ) -> list[dict]:
        """
        Load instruction dataset in standard format.
        
        Expected format:
        {
            "instruction": "...",
            "input": "...",
            "output": "...",
            "metadata": {...}
        }
        
        Args:
            file_path: Local JSONL file path.
            dataset_name: HuggingFace dataset name.
            
        Returns:
            List of instruction examples.
        """
        if file_path:
            return self.load_jsonl(file_path)
        elif dataset_name:
            dataset = self.load_huggingface_dataset(dataset_name)
            if isinstance(dataset, DatasetDict):
                dataset = dataset["train"]
            return [example for example in dataset]
        else:
            raise ValueError("Either file_path or dataset_name must be provided")

    def load_preference_dataset(self, file_path: Path) -> list[dict]:
        """
        Load preference dataset for DPO training.
        
        Expected format:
        {
            "prompt": "...",
            "chosen": "...",
            "rejected": "...",
            "metadata": {...}
        }
        
        Args:
            file_path: Path to preference data JSONL file.
            
        Returns:
            List of preference examples.
        """
        logger.info(f"Loading preference dataset: {file_path}")
        data = self.load_jsonl(file_path)
        
        # Validate format
        required_keys = {"prompt", "chosen", "rejected"}
        for idx, example in enumerate(data):
            if not required_keys.issubset(example.keys()):
                logger.warning(f"Example {idx} missing required keys: {required_keys - set(example.keys())}")
                
        return data

    def load_documents(self, directory: Path) -> Iterator[dict]:
        """
        Load documents from a directory for RAG indexing.
        
        Args:
            directory: Directory containing document files.
            
        Yields:
            Document dictionaries with 'content', 'source', and 'metadata'.
        """
        logger.info(f"Loading documents from: {directory}")
        
        supported_extensions = {".txt", ".md", ".json", ".jsonl"}
        doc_count = 0
        
        for file_path in directory.rglob("*"):
            if file_path.suffix.lower() not in supported_extensions:
                continue
                
            try:
                if file_path.suffix == ".jsonl":
                    for doc in self.load_jsonl(file_path):
                        yield {
                            "content": doc.get("content", doc.get("text", "")),
                            "source": str(file_path),
                            "metadata": doc.get("metadata", {}),
                        }
                        doc_count += 1
                else:
                    content = file_path.read_text(encoding="utf-8")
                    yield {
                        "content": content,
                        "source": str(file_path),
                        "metadata": {"filename": file_path.name},
                    }
                    doc_count += 1
            except Exception as e:
                logger.error(f"Failed to load {file_path}: {e}")
                
        logger.info(f"Loaded {doc_count} documents from {directory}")


def format_instruction_prompt(example: dict) -> str:
    """
    Format an instruction example into a prompt string.
    
    Args:
        example: Dictionary with 'instruction', 'input', and 'output'.
        
    Returns:
        Formatted prompt string.
    """
    instruction = example.get("instruction", "")
    input_text = example.get("input", "")
    
    if input_text:
        prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
    else:
        prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
        
    return prompt
