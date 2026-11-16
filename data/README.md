# Data

`processed/` holds the cleaned datasets the models train on (committed to git).
`raw/` holds the original NHANES 2013-2014 files (not committed). Download each `.xpt` from the
NHANES 2013-2014 data page (https://wwwn.cdc.gov/nchs/nhanes/search/DataPage.aspx?Cycle=2013-2014)
into `raw/`, then run the cleaning scripts from the repo root.

| File | NHANES section | Used for |
|---|---|---|
| `DEMO_H.xpt` | Demographics | age and sex (all datasets) |
| `BMX_H.xpt` | Examination | BMI, waist |
| `BPX_H.xpt` | Examination | blood pressure, pulse |
| `BIOPRO_H.xpt` | Laboratory | metabolic panel, triglycerides |
| `CBC_H.xpt` | Laboratory | complete blood count |
| `GHB_H.xpt` | Laboratory | HbA1c |
| `HDL_H.xpt` | Laboratory | HDL cholesterol |
| `TCHOL_H.xpt` | Laboratory | total cholesterol |
| `PAXDAY_H.xpt` | Examination | wrist accelerometer: activity and sleep |
| `PAQ_H.xpt` | Questionnaire | active minutes (activity) |

| Script | Output |
|---|---|
| `python clean_biomarker.py` | `processed/biomarker.csv` (40 features) |
| `python clean_activity.py`, `clean_activity_questionnaire.py`, `prepare_activity_features.py`, `merge_activity_data.py` | `processed/activity.csv` |
| `python prepare_sleep_multinight.py` | `processed/sleep.csv` |
