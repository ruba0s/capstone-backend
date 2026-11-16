"""Request and response shapes for POST /predict. Every section and every biomarker value is
optional, but the request needs at least one value."""
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from app.llm.schemas import FactorContribution
from app.ml.features import API_TO_COLUMN, BIOMARKER_FIELDS

# The 40 biomarker fields, generated from features.py so names and ranges live in one place.
# Every field is optional: send whatever the user's latest checkup included.
_biomarker_fields: dict = {
    api: (Optional[float], Field(None, ge=lo, le=hi, description=f"{name} ({unit})"))
    for api, _, name, (lo, hi), unit in BIOMARKER_FIELDS
}
_biomarker_fields["sex"] = (Optional[Literal[1, 2]], Field(None, description="1 = male, 2 = female"))
BiomarkerInput = create_model(
    "BiomarkerInput",
    __config__=ConfigDict(extra="forbid"),  # a misspelled field name is an error, not silently ignored
    **_biomarker_fields,
)


def biomarker_columns(section) -> dict:
    """NHANES column -> value, for the fields the user actually sent."""
    return {API_TO_COLUMN[k]: v for k, v in section.model_dump().items() if v is not None}


class ActivityInput(BaseModel):
    avg_daily_activity: float = Field(ge=0)     # MIMS units per valid minute, averaged over days
    activity_variability: float = Field(ge=0)   # std of daily activity across days
    avg_active_minutes: float = Field(ge=0, le=1440)  # minutes per day


class SleepInput(BaseModel):
    mean_sleep_min: float = Field(ge=0, le=1440)  # average minutes of sleep per day, over 4+ days
    min_sleep_min: float = Field(ge=0, le=1440)
    max_sleep_min: float = Field(ge=0, le=1440)
    std_sleep_min: float = Field(ge=0, le=1440)


class PredictRequest(BaseModel):
    age: int = Field(ge=18, le=80)   # the models were trained on adults 18-80
    biomarker: Optional[BiomarkerInput] = None  # type: ignore[valid-type]
    activity: Optional[ActivityInput] = None
    sleep: Optional[SleepInput] = None

    def model_inputs(self) -> dict:
        """{"biomarker": {column: value}, ...} with only the values that were sent."""
        inputs = {}
        if self.biomarker is not None:
            cols = biomarker_columns(self.biomarker)
            if cols:
                inputs["biomarker"] = cols
        if self.activity is not None:
            inputs["activity"] = self.activity.model_dump()
        if self.sleep is not None:
            inputs["sleep"] = self.sleep.model_dump()
        return inputs

    @model_validator(mode="after")
    def needs_some_data(self):
        if not self.model_inputs():
            raise ValueError("Send at least one value in biomarker, activity or sleep")
        return self


class PredictionResponse(BaseModel):
    chronological_age: int
    predicted_biological_age: float
    gap: float                          # biological minus chronological; + means older
    factors: List[FactorContribution]   # values the user sent, biggest impact first; sex left out
    other_years: float                  # gap = sum(factor impacts) + other_years
    raw_prediction: float               # the model's prediction before the age-bias correction
    missing_inputs: List[str]           # most useful values not sent, most important first
