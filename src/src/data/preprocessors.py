"""Data preprocessing utilities."""

import re
import hashlib
import logging
from typing import Optional
from collections import defaultdict

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import get_logger

logger = get_logger(__name__)


class DataPreprocessor:
    """Preprocess and clean data for training."""

    def __init__(self, min_length: int = 10, max_length: int = 8192):
        """
        Initialize preprocessor.
        
        Args:
            min_length: Minimum text length to keep.
            max_length: Maximum text length to keep.
        """
        self.min_length = min_length
        self.max_length = max_length

    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.
        
        Args:
            text: Input text.
            
        Returns:
            Cleaned text.
        """
        # Remove extra whitespace
        text = re.sub(r"\s+", " ", text)
        
        # Remove control characters
        text = "".join(char for char in text if ord(char) >= 32 or char == "\n")
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text

    def filter_by_length(self, examples: list[dict], text_field: str = "text") -> list[dict]:
        """
        Filter examples by text length.
        
        Args:
            examples: List of examples.
            text_field: Field containing text to check.
            
        Returns:
            Filtered examples.
        """
        filtered = []
        for example in examples:
            text = example.get(text_field, "")
            if self.min_length <= len(text) <= self.max_length:
                filtered.append(example)
                
        logger.info(f"Filtered {len(examples)} -> {len(filtered)} examples by length")
        return filtered

    def deduplicate(self, examples: list[dict], text_field: str = "text") -> list[dict]:
        """
        Remove duplicate examples based on text content hash.
        
        Args:
            examples: List of examples.
            text_field: Field containing text to hash.
            
        Returns:
            Deduplicated examples.
        """
        seen_hashes = set()
        unique_examples = []
        
        for example in examples:
            text = example.get(text_field, "")
            text_hash = hashlib.sha256(text.encode()).hexdigest()
            
            if text_hash not in seen_hashes:
                seen_hashes.add(text_hash)
                unique_examples.append(example)
                
        logger.info(f"Deduplicated {len(examples)} -> {len(unique_examples)} examples")
        return unique_examples

    def near_duplicate_detection(
        self, examples: list[dict], text_field: str = "text", threshold: float = 0.8
    ) -> list[dict]:
        """
        Remove near-duplicate examples using Jaccard similarity.
        
        Args:
            examples: List of examples.
            text_field: Field containing text.
            threshold: Jaccard similarity threshold for near-duplicates.
            
        Returns:
            Filtered examples.
        """
        logger.info(f"Running near-duplicate detection with threshold {threshold}")
        
        # Extract texts
        texts = [example.get(text_field, "") for example in examples]
        
        # Create TF-IDF vectors for efficiency
        vectorizer = TfidfVectorizer(max_features=1000)
        try:
            vectors = vectorizer.fit_transform(texts)
        except ValueError:
            logger.warning("TF-IDF vectorization failed, returning all examples")
            return examples
        
        # Keep track of which examples to keep
        keep_indices = set(range(len(examples)))
        
        # Simple pairwise comparison (for small datasets)
        if len(examples) < 10000:
            for i in range(len(examples)):
                if i not in keep_indices:
                    continue
                    
                tokens_i = set(texts[i].lower().split())
                
                for j in range(i + 1, len(examples)):
                    if j not in keep_indices:
                        continue
                        
                    tokens_j = set(texts[j].lower().split())
                    
                    # Calculate Jaccard similarity
                    intersection = len(tokens_i & tokens_j)
                    union = len(tokens_i | tokens_j)
                    
                    if union > 0:
                        jaccard = intersection / union
                        if jaccard >= threshold:
                            keep_indices.discard(j)
        
        filtered = [examples[i] for i in sorted(keep_indices)]
        logger.info(f"Near-duplicate detection: {len(examples)} -> {len(filtered)} examples")
        return filtered

    def redact_pii(self, text: str) -> str:
        """
        Redact personally identifiable information (basic implementation).
        
        Args:
            text: Input text.
            
        Returns:
            Text with PII redacted.
        """
        # Email addresses
        text = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "[EMAIL]", text)
        
        # Phone numbers (basic patterns)
        text = re.sub(r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b", "[PHONE]", text)
        
        # Social security numbers
        text = re.sub(r"\b\d{3}-\d{2}-\d{4}\b", "[SSN]", text)
        
        # Credit card numbers (basic)
        text = re.sub(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b", "[CARD]", text)
        
        return text

    def process_batch(
        self,
        examples: list[dict],
        text_fields: list[str] = ["instruction", "input", "output"],
        dedupe: bool = True,
        near_dedupe: bool = False,
        redact: bool = False,
    ) -> list[dict]:
        """
        Process a batch of examples with multiple operations.
        
        Args:
            examples: List of examples to process.
            text_fields: Fields to apply text cleaning to.
            dedupe: Whether to perform exact deduplication.
            near_dedupe: Whether to perform near-duplicate detection.
            redact: Whether to redact PII.
            
        Returns:
            Processed examples.
        """
        logger.info(f"Processing batch of {len(examples)} examples")
        
        # Clean text fields
        for example in examples:
            for field in text_fields:
                if field in example:
                    text = example[field]
                    text = self.clean_text(text)
                    if redact:
                        text = self.redact_pii(text)
                    example[field] = text
        
        # Deduplication
        if dedupe:
            # Try deduplicating on the first text field
            primary_field = text_fields[0] if text_fields else "text"
            examples = self.deduplicate(examples, text_field=primary_field)
        
        if near_dedupe:
            primary_field = text_fields[0] if text_fields else "text"
            examples = self.near_duplicate_detection(examples, text_field=primary_field)
        
        logger.info(f"Batch processing complete: {len(examples)} examples remaining")
        return examples


def split_dataset(
    examples: list[dict], train_ratio: float = 0.8, val_ratio: float = 0.1, seed: int = 42
) -> dict[str, list[dict]]:
    """
    Split dataset into train/validation/test sets.
    
    Args:
        examples: List of examples.
        train_ratio: Proportion for training.
        val_ratio: Proportion for validation.
        seed: Random seed for reproducibility.
        
    Returns:
        Dictionary with 'train', 'validation', and 'test' splits.
    """
    import random
    
    random.seed(seed)
    shuffled = examples.copy()
    random.shuffle(shuffled)
    
    total = len(shuffled)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    
    splits = {
        "train": shuffled[:train_end],
        "validation": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }
    
    logger.info(
        f"Split dataset: train={len(splits['train'])}, "
        f"val={len(splits['validation'])}, test={len(splits['test'])}"
    )
    
    return splits
