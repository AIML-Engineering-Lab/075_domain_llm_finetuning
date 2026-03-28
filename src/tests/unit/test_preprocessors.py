"""Test preprocessors."""

from src.data import DataPreprocessor


def test_clean_text():
    """Test text cleaning."""
    preprocessor = DataPreprocessor()
    
    text = "  Multiple   spaces   "
    cleaned = preprocessor.clean_text(text)
    
    assert cleaned == "Multiple spaces"


def test_deduplicate(sample_instruction):
    """Test deduplication."""
    preprocessor = DataPreprocessor()
    
    examples = [sample_instruction, sample_instruction.copy()]
    result = preprocessor.deduplicate(examples, text_field="instruction")
    
    assert len(result) == 1


def test_redact_pii():
    """Test PII redaction."""
    preprocessor = DataPreprocessor()
    
    text = "Contact me at test@example.com or call 555-123-4567"
    redacted = preprocessor.redact_pii(text)
    
    assert "@example.com" not in redacted
    assert "555-123-4567" not in redacted
    assert "[EMAIL]" in redacted
    assert "[PHONE]" in redacted
