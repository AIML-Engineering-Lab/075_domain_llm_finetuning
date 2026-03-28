"""Test configuration and fixtures."""

import pytest
from pathlib import Path


@pytest.fixture
def sample_instruction():
    """Sample instruction example."""
    return {
        "instruction": "Summarize the following text",
        "input": "This is a sample text about machine learning.",
        "output": "A brief summary about ML.",
    }


@pytest.fixture
def sample_preference():
    """Sample preference example."""
    return {
        "prompt": "Explain transformer models",
        "chosen": "Transformers use self-attention mechanisms for sequence processing.",
        "rejected": "Transformers are electrical devices.",
    }


@pytest.fixture
def temp_dir(tmp_path):
    """Temporary directory for tests."""
    return tmp_path
