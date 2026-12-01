import json
from typing import Optional

from fastapi import APIRouter
from pydantic import BaseModel

from app.llm.client import ask_llm, parse_json_list
from app.llm.habits import DEFAULTS, pick_habits
from app.llm.prompts import SYSTEM_PROMPT
from app.llm.schemas import Recommendation, RecommendationsResponse
from app.schemas.prediction import ActivityInput, PredictionResponse, SleepInput

router = APIRouter()


class RecommendRequest(BaseModel):
    prediction: PredictionResponse          # paste the /predict response here, unchanged
    activity: Optional[ActivityInput] = None  # the same sections that were sent to /predict
    sleep: Optional[SleepInput] = None


@router.post("/recommendations", response_model=RecommendationsResponse)
def recommendations(req: RecommendRequest):
    recs = pick_habits(req.prediction, req.sleep, req.activity) or DEFAULTS

    p = req.prediction
    top = ", ".join(f"{f.name} {f.value} ({f.impact_years:+.1f} years)" for f in p.factors[:5])
    prompt = (
        f"Predicted age {p.predicted_biological_age} vs real age {p.chronological_age}. Top factors: {top}.\n"
        "These habits were chosen by rules, as a JSON list: "
        + json.dumps([r.model_dump() for r in recs])
        + "\nRewrite only the detail field of each item as one friendly sentence, mentioning the person's "
        "own value when it helps. Keep the order. Say 'linked to', never promise results. "
        "Return ONLY the JSON list with the same keys."
    )
    items = parse_json_list(ask_llm(SYSTEM_PROMPT, prompt, max_tokens=500))

    # use the reworded text only if the LLM returned a clean list of the same length
    if len(items) == len(recs) and all(isinstance(i, dict) and "detail" in i for i in items):
        recs = [
            Recommendation(title=r.title, detail=str(i["detail"]), frequency=r.frequency)
            for r, i in zip(recs, items)
        ]
    return RecommendationsResponse(recommendations=recs)