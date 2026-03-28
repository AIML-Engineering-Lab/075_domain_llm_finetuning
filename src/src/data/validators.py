"""Data validation utilities."""

import logging
from typing import Optional

from src.config import get_logger

logger = get_logger(__name__)


class DataValidator:
    """Validate dataset quality and format."""

    def __init__(self):
        """Initialize validator."""
        self.validation_errors = []

    def validate_instruction_format(self, examples: list[dict]) -> tuple[bool, list[str]]:
        """
        Validate instruction dataset format.
        
        Args:
            examples: List of examples to validate.
            
        Returns:
            Tuple of (is_valid, error_messages).
        """
        errors = []
        required_fields = {"instruction", "output"}
        
        for idx, example in enumerate(examples):
            # Check required fields
            missing_fields = required_fields - set(example.keys())
            if missing_fields:
                errors.append(f"Example {idx}: Missing fields {missing_fields}")
            
            # Check for empty values
            for field in required_fields:
                if field in example and not example[field].strip():
                    errors.append(f"Example {idx}: Empty {field} field")
        
        is_valid = len(errors) == 0
        if is_valid:
            logger.info(f"Validated {len(examples)} instruction examples successfully")
        else:
            logger.warning(f"Validation found {len(errors)} errors")
            
        return is_valid, errors

    def validate_preference_format(self, examples: list[dict]) -> tuple[bool, list[str]]:
        """
        Validate preference dataset format for DPO.
        
        Args:
            examples: List of preference examples.
            
        Returns:
            Tuple of (is_valid, error_messages).
        """
        errors = []
        required_fields = {"prompt", "chosen", "rejected"}
        
        for idx, example in enumerate(examples):
            # Check required fields
            missing_fields = required_fields - set(example.keys())
            if missing_fields:
                errors.append(f"Example {idx}: Missing fields {missing_fields}")
            
            # Check for empty values
            for field in required_fields:
                if field in example and not example[field].strip():
                    errors.append(f"Example {idx}: Empty {field} field")
            
            # Check that chosen and rejected are different
            if "chosen" in example and "rejected" in example:
                if example["chosen"] == example["rejected"]:
                    errors.append(f"Example {idx}: Chosen and rejected responses are identical")
        
        is_valid = len(errors) == 0
        if is_valid:
            logger.info(f"Validated {len(examples)} preference examples successfully")
        else:
            logger.warning(f"Validation found {len(errors)} errors")
            
        return is_valid, errors

    def check_quality_metrics(
        self, examples: list[dict], text_field: str = "output", min_avg_length: int = 50
    ) -> dict:
        """
        Calculate quality metrics for the dataset.
        
        Args:
            examples: List of examples.
            text_field: Field to analyze.
            min_avg_length: Minimum average length threshold.
            
        Returns:
            Dictionary of quality metrics.
        """
        if not examples:
            return {"error": "Empty dataset"}
        
        lengths = []
        for example in examples:
            if text_field in example:
                lengths.append(len(example[text_field]))
        
        metrics = {
            "total_examples": len(examples),
            "avg_length": sum(lengths) / len(lengths) if lengths else 0,
            "min_length": min(lengths) if lengths else 0,
            "max_length": max(lengths) if lengths else 0,
            "meets_length_threshold": (sum(lengths) / len(lengths) if lengths else 0)
            >= min_avg_length,
        }
        
        logger.info(f"Quality metrics: {metrics}")
        return metrics


def validate_and_report(examples: list[dict], dataset_type: str = "instruction") -> None:
    """
    Validate dataset and log detailed report.
    
    Args:
        examples: List of examples to validate.
        dataset_type: Type of dataset ('instruction' or 'preference').
    """
    validator = DataValidator()
    
    if dataset_type == "instruction":
        is_valid, errors = validator.validate_instruction_format(examples)
    elif dataset_type == "preference":
        is_valid, errors = validator.validate_preference_format(examples)
    else:
        logger.error(f"Unknown dataset type: {dataset_type}")
        return
    
    if not is_valid:
        logger.error("Validation failed with errors:")
        for error in errors[:10]:  # Show first 10 errors
            logger.error(f"  - {error}")
        if len(errors) > 10:
            logger.error(f"  ... and {len(errors) - 10} more errors")
    else:
        logger.info("✓ Dataset validation passed")
    
    # Quality metrics
    metrics = validator.check_quality_metrics(examples)
    logger.info(f"Quality metrics: {metrics}")
