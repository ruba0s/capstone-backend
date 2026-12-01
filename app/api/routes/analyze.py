"""POST /analyze: one request in, everything the frontend needs out."""
from typing import List

from fastapi import APIRouter
from pydantic import BaseModel

from app.api.routes.explain import explain
from app.api.routes.predict import predict
from app.api.routes.recommendations import RecommendRequest, recommendations
from app.llm.schemas import ExplainRequest, Recommendation
from app.schemas.prediction import PredictionResponse, PredictRequest

router = APIRouter()


class AnalyzeResponse(BaseModel):
    prediction: PredictionResponse         # exactly what /predict returns
    explanation: str                       # plain-English explanation of the result
    recommendations: List[Recommendation]  # habit suggestions, ready to turn into widgets


@router.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: PredictRequest):
    # same input as /predict; a 422 (no data) or 503 (models missing) comes through unchanged
    pred = predict(req)

    explanation = explain(ExplainRequest(
        chronological_age=pred.chronological_age,
        predicted_biological_age=pred.predicted_biological_age,
        factors=pred.factors,
    )).explanation

    recs = recommendations(
        RecommendRequest(prediction=pred, activity=req.activity, sleep=req.sleep)
    ).recommendations

    return AnalyzeResponse(prediction=pred, explanation=explanation, recommendations=recs)