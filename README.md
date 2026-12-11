# Vitae Backend (Team 3)

The backend for **Vitae**, our CS 4485 capstone. It predicts a person's **biological age** from three kinds of health data (blood and body measurements, wrist-device activity, and sleep) and returns everything the mobile app needs: the predicted age, the factors behind it, a plain-English explanation, and habit suggestions.

The frontend (React Native / Expo) lives in a separate repository: https://github.com/malnaami1/Wearable-Health-Detective

## How it works

1. **Data.** We train on adults (18 to 80) from the public **NHANES 2013-2014** survey. All three datasets share the same participant ID (`SEQN`), so the same people can appear in more than one.
   - *Biomarker:* 40 body, blood pressure, blood chemistry, blood count, cholesterol and HbA1c values (5,557 adults).
   - *Activity:* 3 features from the wrist accelerometer and activity questionnaire (4,550 adults).
   - *Sleep:* 4 features (mean, min, max and variation of nightly sleep minutes) built from the same accelerometer file (4,116 adults).
2. **Model.** One **combined model** is trained on all 47 features. Training picks the better of a linear baseline and scikit-learn's `HistGradientBoostingRegressor` by cross-validation (the boosted trees, which handle missing values natively, are used). Anything the user does not send is left empty, so users can enter only what their last checkup included. During training, copies of the data with groups of values removed teach the model to predict from partial input.
3. **Bias correction.** Models tend to guess people toward the average age, so a small linear correction (fitted on training data) removes that trend.
4. **Explanation.** SHAP values give each value's push on the prediction in years. An LLM (Anthropic API) turns them into a short explanation, and **rules** (not the LLM) choose which habits to suggest; the LLM only rewords them. Without an API key the app still works and uses fallback text.

Biological age here means "the age the model thinks your measurements look like". It is an estimate from survey data, not a clinical measurement, and it is not medical advice.

## Project structure

```
capstone-backend/
├── app/
│   ├── main.py                  FastAPI app, CORS, routers
│   ├── config.py                reads .env (API key, LLM model name)
│   ├── api/routes/
│   │   ├── predict.py           POST /predict  (biological age + factors)
│   │   ├── analyze.py           POST /analyze  (predict + explain + recommend in one call)
│   │   ├── explain.py           POST /explain  (LLM explanation)
│   │   └── recommendations.py   POST /recommendations (habit suggestions)
│   ├── schemas/prediction.py    request/response shapes and input ranges
│   ├── ml/
│   │   ├── features.py          the 40 biomarker features: names, ranges, units (one place)
│   │   ├── activity_features.py activity feature builder
│   │   ├── registry.py          datasets and the combined model, file paths
│   │   ├── split.py             shared train/test split (by participant ID)
│   │   ├── train.py             trains biomarker, activity, sleep and combined models
│   │   ├── evaluate.py          evaluation, ensemble weights, bias correction, plots
│   │   ├── predictor.py         runs one prediction (used by the API)
│   │   ├── model.py             loads a trained model, SHAP contributions
│   │   ├── ensemble.py          weighted average and age-bias correction
│   │   └── artifacts/           trained models and results (generated, not in git)
│   └── llm/
│       ├── client.py            Anthropic API wrapper with fallback
│       ├── habits.py            rules that pick habit suggestions
│       ├── prompts.py           LLM prompts
│       └── schemas.py           response shapes
├── clean_biomarker.py           data prep: biomarker dataset
├── clean_activity.py            data prep: activity, step 1 of 4
├── clean_activity_questionnaire.py   step 2 of 4
├── prepare_activity_features.py      step 3 of 4
├── merge_activity_data.py            step 4 of 4
├── prepare_sleep_multinight.py  data prep: sleep dataset
├── compare_fair.py              compares all models on exactly the same people
├── audit_datasets.py            writes reports/dataset_audit.md
├── tests/test_predict.py        API tests
├── data/raw/                    NHANES downloads (not in git)
├── data/processed/              cleaned datasets (generated, not in git)
├── reports/                     dataset audit and generated plots
├── notebooks/                   exploratory analysis
└── requirements.txt
```

## Requirements

- **OS:** macOS, Linux or Windows (developed on macOS).
- **Python:** 3.9 or newer. Developed on Python 3.9.6 and also run on 3.13.
- **Disk/RAM:** a few hundred MB; training takes a few minutes on a laptop.
- **Libraries** (`requirements.txt`): fastapi, uvicorn, pandas, scikit-learn, python-dotenv, pydantic, anthropic, shap, matplotlib, pytest, httpx. Versions we developed with: fastapi 0.128.8, uvicorn 0.39.0, pandas 2.3.3, numpy 2.0.2, scikit-learn 1.6.1, shap 0.49.1, pydantic 2.13.5, anthropic 0.125.0, matplotlib 3.9.4. The code also runs on newer releases (checked with scikit-learn 1.9.1, pandas 3.0.5 and fastapi 0.167.0).
- **Optional:** an Anthropic API key for the LLM explanation and habit wording.
- No special hardware. The wearable data comes from the NHANES wrist accelerometer files.

## Installation and setup

```bash
git clone https://github.com/ruba0s/capstone-backend.git
cd capstone-backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then add the model API key and name `claude-sonnet-5-5` to .envmkdir -p data/raw data/processed
```

On Windows (PowerShell), use `py -m venv venv`, `venv\Scripts\activate`, `copy .env.example .env` and `mkdir data\raw, data\processed` instead. The rest of the commands are the same.

`.env` settings:

| Variable | Meaning |
|---|---|
| `ANTHROPIC_API_KEY` | Optional. Leave empty to use built-in fallback text instead of the LLM. Never commit this file. |
| `LLM_MODEL` | Anthropic model name used for explanations (default `claude-sonnet-5-5`). |

### Get the data

The data and trained models are **not stored in git**, so you build them yourself. Download these NHANES 2013-2014 `.xpt` files from https://wwwn.cdc.gov/nchs/nhanes/search/DataPage.aspx?Cycle=2013-2014 into `data/raw/`:

`DEMO_H`, `BMX_H`, `BPX_H`, `BIOPRO_H`, `CBC_H`, `GHB_H`, `HDL_H`, `TCHOL_H`, `PAXDAY_H`, `PAQ_H`

(see `data/README.md` for what each one provides), then build the three cleaned datasets from the repo root:

```bash
python clean_biomarker.py                  # -> data/processed/biomarker.csv
python clean_activity.py                   # -> data/processed/activity_cleaned.csv
python clean_activity_questionnaire.py     # -> data/processed/activity_questionnaire.csv
python prepare_activity_features.py        # -> data/processed/activity_features.csv
python merge_activity_data.py              # -> data/processed/activity.csv
python prepare_sleep_multinight.py         # -> data/processed/sleep.csv
```

Run the activity scripts in the order shown. Each script prints how many participants it kept.

### Train the models

```bash
python -W ignore -m app.ml.train       # trains biomarker, activity, sleep and combined; saves to app/ml/artifacts/
python -W ignore -m app.ml.evaluate    # writes ensemble.json, combined.json and plots in reports/figures/
```

`-W ignore` hides harmless numpy "divide by zero / overflow" warnings from the linear baseline. `train` takes a few minutes. The API needs `combined_model.pkl` and `combined.json`, so run both commands before starting the server.

## How to run

Start the API from the repo root:

```bash
python -m uvicorn app.main:app --port 8000
```

Open http://localhost:8000/docs for interactive documentation. A health check at `GET /` returns `{"status": "BioAge API is running"}`.

### Endpoints

| Endpoint | What it does |
|---|---|
| `POST /analyze` | **The one the app uses.** Same input as `/predict`; returns `prediction`, `explanation` and `recommendations`. |
| `POST /predict` | Biological age, gap, factors, and the most useful missing inputs. |
| `POST /explain` | Plain-English explanation of a prediction (LLM, with fallback text). Takes `chronological_age`, `predicted_biological_age` and `factors`, not raw measurements. |
| `POST /recommendations` | Habit suggestions for a prediction. Takes the `/predict` response as `prediction`, plus the `activity` and `sleep` sections that were sent (both optional). |

### Input

`age` (18 to 80) is required. Send at least one of `biomarker`, `activity` or `sleep`. Every biomarker field is optional (40 fields; names, units and allowed ranges are listed in `app/ml/features.py` and `/docs`). An `activity` or `sleep` section, if sent, needs all of its fields. Out-of-range values, missing activity/sleep fields and unknown field names inside `biomarker` are rejected with HTTP 422 (unknown names inside `activity` or `sleep`, or at the top level, are ignored).

```bash
curl -s -X POST http://localhost:8000/analyze -H "Content-Type: application/json" -d '{
  "age": 45,
  "biomarker": {"sex": 1, "bmi": 29, "systolic_bp": 135, "hba1c": 5.9},
  "sleep": {"mean_sleep_min": 390, "min_sleep_min": 300, "max_sleep_min": 520, "std_sleep_min": 110}
}'
```

### Output (`/analyze`)

```
prediction:
  chronological_age, predicted_biological_age, gap (+ means older)
  factors: [{name, value, impact_years, source}]   only the values you sent, biggest impact first; sex is left out
  other_years: gap = sum of factor impacts + other_years (missing values, sex, the average baseline and the bias correction)
  raw_prediction (before bias correction)
  missing_inputs: values that would most improve the estimate
explanation: short plain-English text
recommendations: [{title, detail, frequency}]
```

Errors: **422** for invalid or empty input, **503** if the trained models are missing (run the training steps).

## Testing and reproduction

**API tests** (need the trained models from the steps above). They cover `/predict` only; `/analyze`, `/explain` and `/recommendations` have no automated tests yet:

```bash
python -m pytest tests -v
```

The 8 tests cover predictions with all or some inputs, factors adding up to the age gap, partial and single-section input, the missing-inputs list, and rejection of empty or invalid input. They are skipped if `combined.json` does not exist.

**Reproduce the reported results:**

```bash
python -W ignore -m app.ml.train
python -W ignore -m app.ml.evaluate
python compare_fair.py
```

- `train` prints each model's cross-validated and test mean absolute error (MAE, in years) next to a "guess the average age" baseline (about 15 to 16 years).
- `evaluate` prints the combined model's test MAE and the age-bias slope before and after correction.
- `compare_fair.py` scores every model on exactly the same people. This is the fair comparison to quote, because each model's own test set differs in size and age mix.
- The split is fixed by participant ID (20% test), so reruns use the same people.
- Our reported combined-model MAE is about **7.8 years**, compared with about 12 years before the expanded biomarker data. Your exact number comes from `combined.json` after training.
- Do not quote an error "after bias correction": the correction uses each person's true age, so it makes the error look better than it really is. Use it only to remove the age trend.

`python audit_datasets.py` regenerates `reports/dataset_audit.md` (participants, age range and missing values for each dataset).

## Known issues and limitations

- **Data and models are not in git.** Reproducing the project means downloading NHANES and retraining. Trained `.pkl` files depend on the scikit-learn version, so retrain on each machine instead of copying them between different Python or scikit-learn versions.
- **Population.** Models are trained on US adults aged 18 to 80 from one survey cycle (2013-2014). Results for other populations are unknown, and ages outside 18 to 80 are rejected.
- **Not clinical.** The target is chronological age, so "biological age" is an estimate and has not been validated against health outcomes. Factor impacts show model associations, not causes. Not medical advice.
- **Sleep adds little.** Sleep alone is barely better than guessing the average age and contributes little to the combined model. It is kept as an input mainly for habit suggestions. Sleep values are estimated by an algorithm from a wrist device, not self-reported.
- **Activity and sleep inputs** must be in the same units as the NHANES-derived features (MIMS units per valid minute; minutes of sleep per day averaged over 4 or more days), which today's consumer wearables do not report directly.
- **LLM dependence.** Explanations and habit wording need an Anthropic key and internet access. Without them (or on any API error) the backend still responds: `/explain` returns a one-line statement of the gap, and `/recommendations` returns the rule-chosen habits with their built-in wording, so the app still works but the text is less personal.
- **CORS** allows only `http://localhost:3000` and `http://localhost:5173` (web preview). Add other origins in `app/main.py` if you serve a web build elsewhere.
- **No authentication or storage.** The API keeps no user data and has no login; do not deploy it publicly as is.
- **Unused or legacy files.** `clean_sleep.py` (old self-reported sleep hours), `inspect_activity.py`, the older models `bioage_model.pkl` and `MODEL_PATH` in `app/config.py` are not used by the current pipeline.
- **Optional lab report upload** was not implemented (future work).

## Team

Team 3: Maryam Al-Naami, Reem Husein, Alishba Jafri, Laasya Kongurootu, Ruba Osman, Manaar Quadri. Data source: CDC NHANES 2013-2014.