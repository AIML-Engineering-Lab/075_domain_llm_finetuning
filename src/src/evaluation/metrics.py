"""Evaluation metrics for LLM outputs."""

import logging
from typing import Optional
import numpy as np
from rouge_score import rouge_scorer
from bert_score import score as bert_score_fn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from src.config import get_logger

logger = get_logger(__name__)


class EvaluationMetrics:
    """Compute various evaluation metrics."""

    def __init__(self):
        """Initialize metrics calculator."""
        self.rouge_scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    def exact_match(self, predictions: list[str], references: list[str]) -> float:
        """Calculate exact match accuracy."""
        if len(predictions) != len(references):
            raise ValueError("Predictions and references must have same length")
        
        matches = sum(pred.strip().lower() == ref.strip().lower() 
                     for pred, ref in zip(predictions, references))
        return matches / len(predictions) if predictions else 0.0

    def rouge_scores(self, predictions: list[str], references: list[str]) -> dict:
        """Calculate ROUGE scores."""
        if not predictions or not references:
            return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
        
        rouge1_scores = []
        rouge2_scores = []
        rougeL_scores = []
        
        for pred, ref in zip(predictions, references):
            scores = self.rouge_scorer.score(ref, pred)
            rouge1_scores.append(scores["rouge1"].fmeasure)
            rouge2_scores.append(scores["rouge2"].fmeasure)
            rougeL_scores.append(scores["rougeL"].fmeasure)
        
        return {
            "rouge1": np.mean(rouge1_scores),
            "rouge2": np.mean(rouge2_scores),
            "rougeL": np.mean(rougeL_scores),
        }

    def bert_score(self, predictions: list[str], references: list[str]) -> dict:
        """Calculate BERTScore."""
        if not predictions or not references:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        
        try:
            P, R, F1 = bert_score_fn(predictions, references, lang="en", verbose=False)
            return {
                "precision": P.mean().item(),
                "recall": R.mean().item(),
                "f1": F1.mean().item(),
            }
        except Exception as e:
            logger.error(f"BERTScore calculation failed: {e}")
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    def classification_metrics(
        self, predictions: list[int], references: list[int]
    ) -> dict:
        """Calculate classification metrics."""
        precision, recall, f1, _ = precision_recall_fscore_support(
            references, predictions, average="weighted", zero_division=0
        )
        accuracy = accuracy_score(references, predictions)
        
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    def hallucination_rate(
        self, predictions: list[str], contexts: list[str], threshold: float = 0.3
    ) -> float:
        """
        Estimate hallucination rate using simple overlap heuristic.
        
        Args:
            predictions: Model predictions.
            contexts: Source contexts that should be referenced.
            threshold: Minimum overlap ratio to consider as grounded.
            
        Returns:
            Estimated hallucination rate.
        """
        if not predictions or not contexts:
            return 0.0
        
        hallucinations = 0
        for pred, context in zip(predictions, contexts):
            pred_words = set(pred.lower().split())
            context_words = set(context.lower().split())
            
            if pred_words:
                overlap = len(pred_words & context_words) / len(pred_words)
                if overlap < threshold:
                    hallucinations += 1
        
        return hallucinations / len(predictions)

    def compute_all_metrics(
        self,
        predictions: list[str],
        references: list[str],
        contexts: Optional[list[str]] = None,
    ) -> dict:
        """
        Compute all available metrics.
        
        Args:
            predictions: Model predictions.
            references: Ground truth references.
            contexts: Optional contexts for hallucination detection.
            
        Returns:
            Dictionary of all metrics.
        """
        logger.info(f"Computing metrics for {len(predictions)} examples")
        
        metrics = {
            "exact_match": self.exact_match(predictions, references),
            **self.rouge_scores(predictions, references),
            **self.bert_score(predictions, references),
        }
        
        if contexts:
            metrics["hallucination_rate"] = self.hallucination_rate(predictions, contexts)
        
        logger.info(f"Metrics computed: {metrics}")
        return metrics
