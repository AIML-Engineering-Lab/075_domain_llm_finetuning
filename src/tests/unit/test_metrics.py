"""Test evaluation metrics."""

from src.evaluation import EvaluationMetrics


def test_exact_match():
    """Test exact match metric."""
    metrics = EvaluationMetrics()
    
    predictions = ["hello", "world"]
    references = ["hello", "world"]
    
    score = metrics.exact_match(predictions, references)
    assert score == 1.0


def test_rouge_scores():
    """Test ROUGE scores."""
    metrics = EvaluationMetrics()
    
    predictions = ["the cat sat on the mat"]
    references = ["the cat sat on a mat"]
    
    scores = metrics.rouge_scores(predictions, references)
    
    assert "rouge1" in scores
    assert "rouge2" in scores
    assert "rougeL" in scores
    assert 0 <= scores["rouge1"] <= 1
