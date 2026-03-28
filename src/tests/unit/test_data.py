"""Test data loaders."""

import pytest
from pathlib import Path
from src.data import DataLoader


def test_data_loader_initialization():
    """Test DataLoader initialization."""
    loader = DataLoader()
    assert loader.cache_dir is not None


def test_load_jsonl(temp_dir, sample_instruction):
    """Test loading JSONL file."""
    import json
    
    # Create test JSONL file
    test_file = temp_dir / "test.jsonl"
    with open(test_file, "w") as f:
        json.dump(sample_instruction, f)
        f.write("\n")
    
    loader = DataLoader()
    data = loader.load_jsonl(test_file)
    
    assert len(data) == 1
    assert data[0]["instruction"] == sample_instruction["instruction"]


def test_format_instruction_prompt():
    """Test instruction prompt formatting."""
    from src.data.loaders import format_instruction_prompt
    
    example = {
        "instruction": "Test instruction",
        "input": "Test input",
        "output": "Test output",
    }
    
    prompt = format_instruction_prompt(example)
    assert "Test instruction" in prompt
    assert "Test input" in prompt
    assert "### Response:" in prompt
