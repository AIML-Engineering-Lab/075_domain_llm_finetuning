"""Integration tests for full pipeline."""

import pytest
from pathlib import Path


@pytest.mark.integration
def test_data_loading_pipeline(temp_dir):
    """Test full data loading pipeline."""
    from src.data import DataLoader, DataPreprocessor
    import json
    
    # Create test data
    test_file = temp_dir / "train.jsonl"
    examples = [
        {"instruction": f"Task {i}", "output": f"Response {i}"}
        for i in range(10)
    ]
    
    with open(test_file, "w") as f:
        for ex in examples:
            json.dump(ex, f)
            f.write("\n")
    
    # Load and process
    loader = DataLoader()
    data = loader.load_jsonl(test_file)
    
    preprocessor = DataPreprocessor()
    processed = preprocessor.process_batch(data)
    
    assert len(processed) == 10


@pytest.mark.integration
def test_rag_pipeline():
    """Test RAG indexing and retrieval."""
    from src.rag import DocumentIndexer
    
    documents = [
        "The capital of France is Paris.",
        "Python is a programming language.",
        "Machine learning is a subset of AI.",
    ]
    
    indexer = DocumentIndexer()
    indexer.add_documents(documents)
    
    results = indexer.search("What is the capital of France?", k=1)
    
    assert len(results) > 0
    assert "Paris" in results[0][0]
