"""LLM model wrapper for inference."""

import logging
from pathlib import Path
from typing import Optional
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

from src.config import settings, get_logger

logger = get_logger(__name__)


class LLMModel:
    """Wrapper for LLM inference."""

    def __init__(self, model_path: str | Path):
        """
        Initialize model.
        
        Args:
            model_path: Path to model directory.
        """
        self.model_path = Path(model_path)
        self.tokenizer = None
        self.model = None
        self.pipeline = None

    def load(self) -> None:
        """Load model and tokenizer."""
        logger.info(f"Loading model from {self.model_path}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self.model.eval()
        
        self.pipeline = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
        )
        
        logger.info("Model loaded successfully")

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """
        Generate response for prompt.
        
        Args:
            prompt: Input prompt.
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            top_p: Nucleus sampling parameter.
            
        Returns:
            Generated text.
        """
        if self.model is None:
            self.load()
        
        outputs = self.pipeline(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=temperature > 0,
            return_full_text=False,
        )
        
        return outputs[0]["generated_text"]

    def chat(
        self,
        messages: list[dict],
        max_new_tokens: int = 256,
        temperature: float = 0.7,
    ) -> str:
        """
        Generate chat response.
        
        Args:
            messages: List of message dicts with 'role' and 'content'.
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            
        Returns:
            Assistant's response.
        """
        # Apply chat template if available
        if hasattr(self.tokenizer, "apply_chat_template"):
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            # Fallback: simple concatenation
            prompt = "\n".join([f"{msg['role']}: {msg['content']}" for msg in messages])
            prompt += "\nassistant: "
        
        return self.generate(prompt, max_new_tokens, temperature)
