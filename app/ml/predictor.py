"""
Runs the full prediction for one person with the combined model: one model over every feature,
with anything the user didn't send left empty. Kept separate from the API route so it can be
tested and reused without FastAPI.
"""
import json

import pandas as pd

from app.ml.ensemble import correct_age_bias
from app.ml.features import API_TO_COLUMN, DISPLAY_NAMES, KEY_INPUTS
from app.ml.model import BioAgeModel
from app.ml.registry import ARTIFACTS, COMBINED

# Display names for every model feature (shown in the app and sent to the LLM)
FRIENDLY_NAMES = {
    **DISPLAY_NAMES,  # the 40 biomarker features, from features.py
    # activity
    "avg_daily_activity": "average daily movement",
    "activity_variability": "day-to-day activity variation",
    "avg_active_minutes": "active minutes per day",
    # sleep
    "mean_sleep_min": "average sleep",
    "min_sleep_min": "shortest night",
    "max_sleep_min": "longest night",
    "std_sleep_min": "night-to-night sleep variation",
}
FIXED_TRAITS = {"RIAGENDR"}  # can't be changed, so left out of the factor list

_model = BioAgeModel(COMBINED)
_config = None


def combined_config() -> dict:
    """Bias correction for the combined model, from app/ml/artifacts/combined.json (written by evaluate.py)."""
    global _config
    if _config is None:
        path = ARTIFACTS / "combined.json"
        if not path.exists():
            raise FileNotFoundError("combined.json not found. Run python -m app.ml.train and python -m app.ml.evaluate.")
        _config = json.loads(path.read_text())
    return _config


def predict_biological_age(age: float, inputs: dict) -> dict:
    """
    age:    chronological age in years
    inputs: {"biomarker": {"BMXBMI": 27.1, ...}, "activity": {...}}  (model column names, only the
            values the user actually has; everything else is treated as missing)
    """
    config = combined_config()

    values, source = {}, {}
    for section, cols in inputs.items():
        for col, v in cols.items():
            values[col], source[col] = v, section
    row = pd.DataFrame([values])

    raw = _model.predict(row)
    contribs = _model.contributions(row)
    biological_age = correct_age_bias(raw, age, config["bias"])
    gap = biological_age - age

    # Only show factors the user actually sent. The effect of missing values, fixed traits like
    # sex, the average person's baseline and the age-bias correction all go into other_years.
    shown = [{
        "name": FRIENDLY_NAMES.get(col, col),
        "column": col,
        "source": source[col],
        "value": float(v),
        "impact_years": contribs[col],
    } for col, v in values.items() if col not in FIXED_TRAITS]

    # The most useful things the user could add for a more accurate estimate
    missing = [api for api in KEY_INPUTS if API_TO_COLUMN[api] not in values]
    missing += [section for section in ("activity", "sleep") if section not in inputs]

    return {
        "chronological_age": age,
        "predicted_biological_age": biological_age,
        "gap": gap,
        "factors": sorted(shown, key=lambda f: -abs(f["impact_years"])),
        "other_years": gap - sum(f["impact_years"] for f in shown),  # gap = sum of shown impacts + this
        "raw_prediction": raw,
        "missing_inputs": missing,
    }
