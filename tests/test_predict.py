"""
Tests for POST /predict. Needs trained models first:
    python -m app.ml.train && python -m app.ml.evaluate
Run from the repo root:  python -m pytest tests -v
"""
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.ml.registry import ARTIFACTS

pytestmark = pytest.mark.skipif(not (ARTIFACTS / "combined.json").exists(),
                                reason="train and evaluate the models first")
client = TestClient(app)

# A typical checkup: body measures, blood pressure and a few common lab values
BIOMARKER = {"sex": 2, "bmi": 27.5, "waist_cm": 92, "systolic_bp": 122, "diastolic_bp": 76,
             "hba1c": 5.4, "glucose": 95, "bun": 13, "creatinine": 0.8, "hdl": 58,
             "total_cholesterol": 190, "hemoglobin": 13.5}
ACTIVITY = {"avg_daily_activity": 9.5, "activity_variability": 1.6, "avg_active_minutes": 40}
SLEEP = {"mean_sleep_min": 470, "min_sleep_min": 400, "max_sleep_min": 560, "std_sleep_min": 55}


def post(**sections):
    return client.post("/predict", json={"age": 35, **sections})


def test_all_three_sections():
    r = post(biomarker=BIOMARKER, activity=ACTIVITY, sleep=SLEEP)
    assert r.status_code == 200, r.text
    body = r.json()
    assert abs(body["predicted_biological_age"] - body["chronological_age"] - body["gap"]) < 0.11
    assert "activity" not in body["missing_inputs"] and "sleep" not in body["missing_inputs"]


def test_factors_add_up_to_gap():
    body = post(biomarker=BIOMARKER, activity=ACTIVITY).json()
    total = sum(f["impact_years"] for f in body["factors"]) + body["other_years"]
    assert abs(total - body["gap"]) < 0.2  # small rounding differences only


def test_sex_is_not_listed_as_a_factor():
    names = [f["name"] for f in post(biomarker=BIOMARKER).json()["factors"]]
    assert "sex" not in names


def test_only_sent_values_are_factors():
    body = post(biomarker={"bmi": 31, "systolic_bp": 140}).json()
    assert {f["name"] for f in body["factors"]} == {"BMI", "systolic blood pressure"}


def test_missing_inputs_lists_what_to_add():
    body = post(biomarker={"bmi": 31}).json()
    assert body["missing_inputs"][0] == "hba1c"  # the most useful missing value comes first
    assert "bmi" not in body["missing_inputs"]
    assert "activity" in body["missing_inputs"]


def test_single_section_works():
    for section in [{"biomarker": BIOMARKER}, {"activity": ACTIVITY}, {"sleep": SLEEP}]:
        assert post(**section).status_code == 200


def test_no_data_is_rejected():
    assert post().status_code == 422
    assert post(biomarker={}).status_code == 422  # an empty biomarker section counts as no data


def test_bad_input_is_rejected():
    assert client.post("/predict", json={"age": 12, "activity": ACTIVITY}).status_code == 422
    assert post(biomarker={"bmi": -5}).status_code == 422
    assert post(biomarker={"hba1c_typo": 5.4}).status_code == 422  # unknown field names are errors
