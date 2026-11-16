"""
The 40 biomarker features: the single place they're defined.

Each row: (API field name, NHANES column, display name, allowed range, unit).
clean_biomarker.py, train.py, the /predict request format and the factor names all read from this
list, so adding or removing a feature means editing only this file.
"""

BIOMARKER_FIELDS = [
    # Basics and body
    ("sex", "RIAGENDR", "sex", (1, 2), "code (1 = male, 2 = female)"),
    ("bmi", "BMXBMI", "BMI", (10, 80), "kg/m^2"),
    ("waist_cm", "BMXWAIST", "waist circumference", (40, 200), "cm"),
    # Blood pressure (average of up to 3 readings)
    ("systolic_bp", "sys_bp", "systolic blood pressure", (60, 260), "mmHg"),
    ("diastolic_bp", "dia_bp", "diastolic blood pressure", (0, 160), "mmHg"),
    ("pulse", "BPXPLS", "resting pulse", (30, 200), "beats per minute"),
    # Metabolic panel (CMP)
    ("glucose", "LBXSGL", "blood glucose", (20, 800), "mg/dL"),
    ("bun", "LBXSBU", "BUN (kidney)", (1, 150), "mg/dL"),
    ("creatinine", "LBXSCR", "creatinine (kidney)", (0.1, 20), "mg/dL"),
    ("sodium", "LBXSNASI", "sodium", (100, 180), "mmol/L"),
    ("potassium", "LBXSKSI", "potassium", (1.5, 9), "mmol/L"),
    ("chloride", "LBXSCLSI", "chloride", (70, 140), "mmol/L"),
    ("bicarbonate", "LBXSC3SI", "bicarbonate", (5, 50), "mmol/L"),
    ("calcium", "LBXSCA", "calcium", (4, 16), "mg/dL"),
    ("albumin", "LBXSAL", "albumin", (1, 7), "g/dL"),
    ("total_protein", "LBXSTP", "total protein", (3, 12), "g/dL"),
    ("globulin", "LBXSGB", "globulin", (0.5, 8), "g/dL"),
    ("alt", "LBXSATSI", "ALT (liver)", (1, 2000), "U/L"),
    ("ast", "LBXSASSI", "AST (liver)", (1, 2000), "U/L"),
    ("alk_phos", "LBXSAPSI", "alkaline phosphatase", (5, 1500), "U/L"),
    ("bilirubin", "LBXSTB", "bilirubin", (0, 30), "mg/dL"),
    # Lipid panel
    ("total_cholesterol", "LBXTC", "total cholesterol", (50, 700), "mg/dL"),
    ("hdl", "LBDHDD", "HDL cholesterol", (5, 200), "mg/dL"),
    ("triglycerides", "LBXSTR", "triglycerides", (10, 5000), "mg/dL"),
    # Blood count (CBC)
    ("wbc", "LBXWBCSI", "white blood cells", (0.5, 100), "1000 cells/uL"),
    ("lymphocytes_pct", "LBXLYPCT", "lymphocytes %", (0, 100), "%"),
    ("monocytes_pct", "LBXMOPCT", "monocytes %", (0, 100), "%"),
    ("neutrophils_pct", "LBXNEPCT", "neutrophils %", (0, 100), "%"),
    ("eosinophils_pct", "LBXEOPCT", "eosinophils %", (0, 100), "%"),
    ("basophils_pct", "LBXBAPCT", "basophils %", (0, 100), "%"),
    ("rbc", "LBXRBCSI", "red blood cells", (1, 10), "million cells/uL"),
    ("hemoglobin", "LBXHGB", "hemoglobin", (3, 25), "g/dL"),
    ("hematocrit", "LBXHCT", "hematocrit", (10, 75), "%"),
    ("mcv", "LBXMCVSI", "red cell size (MCV)", (50, 130), "fL"),
    ("mch", "LBXMCHSI", "MCH", (10, 50), "pg"),
    ("mchc", "LBXMC", "MCHC", (20, 45), "g/dL"),
    ("rdw", "LBXRDW", "red cell size variation (RDW)", (8, 30), "%"),
    ("platelets", "LBXPLTSI", "platelets", (10, 1500), "1000 cells/uL"),
    ("mpv", "LBXMPSI", "mean platelet volume", (4, 20), "fL"),
    # Diabetes
    ("hba1c", "LBXGH", "HbA1c", (3, 20), "%"),
]

FEATURE_COLS = [col for _, col, _, _, _ in BIOMARKER_FIELDS]
API_TO_COLUMN = {api: col for api, col, _, _, _ in BIOMARKER_FIELDS}
DISPLAY_NAMES = {col: name for _, col, name, _, _ in BIOMARKER_FIELDS}
UNITS = {col: unit for _, col, _, _, unit in BIOMARKER_FIELDS}

# Most useful values to ask for when missing, in order (from permutation importance)
KEY_INPUTS = ["hba1c", "systolic_bp", "bun", "waist_cm", "bmi", "diastolic_bp", "hdl"]

# Groups of values that are often missing together, used to teach the combined model to handle
# partial input (see augment_missing in train.py). A user without blood work is missing every
# lab value at once, not a random few, so we remove whole groups.
BASICS = [API_TO_COLUMN[k] for k in ["sex", "bmi", "waist_cm", "systolic_bp", "diastolic_bp", "pulse"]]
CORE_LABS = [API_TO_COLUMN[k] for k in ["hba1c", "glucose", "bun", "creatinine", "hdl",
                                        "total_cholesterol", "triglycerides"]]
BLOOD_COUNT = [API_TO_COLUMN[k] for k in ["wbc", "lymphocytes_pct", "monocytes_pct", "neutrophils_pct",
                                          "eosinophils_pct", "basophils_pct", "rbc", "hemoglobin", "hematocrit",
                                          "mcv", "mch", "mchc", "rdw", "platelets", "mpv"]]
