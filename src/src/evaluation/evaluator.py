"""Model evaluator for comprehensive testing."""

import logging
from pathlib import Path
from typing import Optional
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

from src.evaluation.metrics import EvaluationMetrics
from src.config import settings, get_logger

logger = get_logger(__name__)


class ModelEvaluator:
    """Evaluate fine-tuned models."""

    def __init__(self, model_path: str | Path):
        """
        Initialize evaluator.
        
        Args:
            model_path: Path to model directory.
        """
        self.model_path = Path(model_path)
        self.tokenizer = None
        self.model = None
        self.metrics_calculator = EvaluationMetrics()

    def load_model(self) -> None:
        """Load model and tokenizer."""
        logger.info(f"Loading model from {self.model_path}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self.model.eval()
        logger.info("Model loaded successfully")

    def generate_predictions(
        self,
        prompts: list[str],
        max_new_tokens: int = 256,
        temperature: float = 0.2,
    ) -> list[str]:
        """
        Generate predictions for prompts.
        
        Args:
            prompts: List of input prompts.
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            
        Returns:
            List of generated texts.
        """
        logger.info(f"Generating predictions for {len(prompts)} prompts")
        
        predictions = []
        for prompt in prompts:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=temperature > 0,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            
            generated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Extract only the new generation (remove prompt)
            response = generated[len(prompt):].strip()
            predictions.append(response)
        
        return predictions

    def evaluate(
        self,
        test_examples: list[dict],
        output_path: Optional[Path] = None,
    ) -> dict:
        """
        Run full evaluation on test set.
        
        Args:
            test_examples: List of test examples with 'instruction', 'input', 'output'.
            output_path: Optional path to save results.
            
        Returns:
            Dictionary of evaluation metrics.
        """
        logger.info(f"Evaluating on {len(test_examples)} examples")
        
        if self.model is None:
            self.load_model()
        
        # Prepare prompts and references
        prompts = []
        references = []
        contexts = []
        
        for example in test_examples:
            instruction = example.get("instruction", "")
            input_text = example.get("input", "")
            output_text = example.get("output", "")
            
            if input_text:
                prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
                context = f"{instruction} {input_text}"
            else:
                prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
                context = instruction
            
            prompts.append(prompt)
            references.append(output_text)
            contexts.append(context)
        
        # Generate predictions
        predictions = self.generate_predictions(prompts)
        
        # Compute metrics
        metrics = self.metrics_calculator.compute_all_metrics(
            predictions, references, contexts
        )
        
        # Check against target metrics from PRD
        metrics["meets_accuracy_target"] = metrics.get("exact_match", 0) >= settings.TARGET_ACCURACY
        metrics["meets_f1_target"] = metrics.get("f1", 0) >= settings.TARGET_F1_SCORE
        metrics["meets_hallucination_target"] = metrics.get("hallucination_rate", 1.0) <= settings.TARGET_HALLUCINATION_RATE
        
        logger.info(f"Evaluation results: {metrics}")
        
        # Save results
        if output_path:
            import json
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(metrics, f, indent=2)
            logger.info(f"Results saved to {output_path}")
        
        return metrics


def run_evaluation(
    model_path: str | Path,
    test_examples: list[dict],
    output_path: Optional[Path] = None,
) -> dict:
    """
    Run evaluation pipeline.
    
    Args:
        model_path: Path to model.
        test_examples: Test dataset.
        output_path: Optional path to save results.
        
    Returns:
        Evaluation metrics.
    """
    evaluator = ModelEvaluator(model_path)
    return evaluator.evaluate(test_examples, output_path)
