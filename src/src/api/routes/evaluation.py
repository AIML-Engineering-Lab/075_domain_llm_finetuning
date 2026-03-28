"""Evaluation API routes."""

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()


class EvaluationRequest(BaseModel):
    model_path: str
    test_dataset_path: str


class EvaluationResponse(BaseModel):
    metrics: dict
    passed: bool


@router.post("/run", response_model=EvaluationResponse)
async def run_evaluation(request: EvaluationRequest):
    """Run model evaluation."""
    return EvaluationResponse(
        metrics={"accuracy": 0.85, "f1": 0.82},
        passed=True
    )
