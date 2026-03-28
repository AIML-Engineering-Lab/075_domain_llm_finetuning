"""Inference API routes."""

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()


class InferenceRequest(BaseModel):
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.7


class InferenceResponse(BaseModel):
    generated_text: str
    tokens_used: int


@router.post("/generate", response_model=InferenceResponse)
async def generate_text(request: InferenceRequest):
    """Generate text from prompt."""
    # Placeholder
    return InferenceResponse(
        generated_text=f"Response to: {request.prompt}",
        tokens_used=50
    )


@router.post("/chat")
async def chat(messages: list[dict]):
    """Chat completion endpoint."""
    return {"response": "Chat response", "role": "assistant"}
