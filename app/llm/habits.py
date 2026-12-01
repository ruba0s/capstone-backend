"""Rules that choose which habits to suggest. The LLM only rewords them (see routes/recommendations.py)."""
from typing import List, Optional

from app.llm.schemas import Recommendation
from app.schemas.prediction import ActivityInput, PredictionResponse, SleepInput

MIN_IMPACT_YEARS = 0.3        # ignore factors that barely move the prediction
SLEEP_MIN_THRESHOLD = 420     # 7 hours, a common adult sleep guideline
SLEEP_VARIATION_THRESHOLD = 100   # # ~75th percentile of NHANES sleep spread (4,116 adults)

SLEEP_HABIT = Recommendation(
    title="Wind down by 10pm",
    detail="A consistent bedtime is linked to better sleep and recovery.",
    frequency="daily",
)
ACTIVITY_HABIT = Recommendation(
    title="Daily walk",
    detail="More daily movement is linked to slower aging.",
    frequency="daily",
)

# (keywords found in a biomarker factor's name, habit to suggest when that factor pushes the age up)
HABITS = [
    (("blood pressure",), Recommendation(title="10 minute walk", detail="Regular walking is linked to healthier blood pressure.", frequency="daily")),
    (("waist", "bmi"), Recommendation(title="Walk after meals", detail="A short walk after meals is linked to a healthier waist size and weight.", frequency="daily")),
    (("glucose", "hba1c", "a1c"), Recommendation(title="Swap a sugary drink for water", detail="Cutting back on sugary drinks is linked to steadier blood sugar.", frequency="daily")),
    (("cholesterol", "hdl", "triglyceride"), Recommendation(title="Add a fiber-rich food", detail="Oats, beans and vegetables are linked to healthier cholesterol.", frequency="daily")),
    (("creatinine", "bun"), Recommendation(title="Drink water", detail="Staying hydrated supports healthy kidney function.", frequency="3x daily")),
]

# used only when no rule picks anything; sleep is left out so a bedtime habit never shows for good sleepers
DEFAULTS = [
    Recommendation(title="Drink water", detail="Staying hydrated supports overall health.", frequency="3x daily"),
    ACTIVITY_HABIT,
]


def pick_habits(
    prediction: PredictionResponse,
    sleep: Optional[SleepInput] = None,
    activity: Optional[ActivityInput] = None,
    limit: int = 4,
) -> List[Recommendation]:
    picked: List[Recommendation] = []

    def add(rec: Recommendation):
        if len(picked) < limit and rec.title not in {p.title for p in picked}:
            picked.append(rec)

    # factors pushing the prediction older, biggest first
    for f in sorted(prediction.factors, key=lambda f: f.impact_years, reverse=True):
        if f.impact_years < MIN_IMPACT_YEARS:
            break
        if f.source == "activity":
            add(ACTIVITY_HABIT)
            continue
        name = f.name.lower()
        for keywords, rec in HABITS:
            if any(k in name for k in keywords):
                add(rec)
                break

    # sleep and activity can also trigger a habit from the raw values the user sent
    if sleep is not None and (
        sleep.mean_sleep_min < SLEEP_MIN_THRESHOLD
        or sleep.std_sleep_min > SLEEP_VARIATION_THRESHOLD
    ):
        add(SLEEP_HABIT)

    return picked