"""
Build the biomarker dataset from the NHANES 2013-2014 files -> data/processed/biomarker.csv

Inputs (in data/raw/): DEMO_H, BMX_H, BPX_H, BIOPRO_H, CBC_H, GHB_H, HDL_H, TCHOL_H (.xpt)
Run from the repo root:  python clean_biomarker.py

Keeps the 40 features in app/ml/features.py. Gaps are left empty on purpose: the model
handles missing values itself, and filling them here (before the train/test split) would leak
a little test information into training.
"""
from pathlib import Path

import pandas as pd

from app.ml.features import FEATURE_COLS
from app.ml.registry import MIN_AGE, MODALITIES

RAW = Path("data/raw")
OUT_PATH = MODALITIES["biomarker"]["data"]


def read(name, cols):
    """One NHANES file, keeping SEQN and whichever of `cols` it has."""
    df = pd.read_sas(RAW / f"{name}.xpt", format="xport")
    df["SEQN"] = df["SEQN"].astype(int)
    return df[["SEQN", *[c for c in cols if c in df.columns]]]


def main():
    df = read("DEMO_H", ["RIDAGEYR", "RIAGENDR"])

    bp = read("BPX_H", ["BPXSY1", "BPXSY2", "BPXSY3", "BPXDI1", "BPXDI2", "BPXDI3", "BPXPLS"])
    bp["sys_bp"] = bp[["BPXSY1", "BPXSY2", "BPXSY3"]].mean(axis=1)   # average of the readings taken
    bp["dia_bp"] = bp[["BPXDI1", "BPXDI2", "BPXDI3"]].mean(axis=1)
    bp = bp[["SEQN", "sys_bp", "dia_bp", "BPXPLS"]]

    for name in ["BMX_H", "BIOPRO_H", "CBC_H", "GHB_H", "HDL_H", "TCHOL_H"]:
        df = df.merge(read(name, FEATURE_COLS), on="SEQN", how="left")
    df = df.merge(bp, on="SEQN", how="left")

    n_all = len(df)
    df = df[df["RIDAGEYR"] >= MIN_AGE]
    # Need the body measures and the metabolic panel at minimum (people who gave blood)
    df = df.dropna(subset=["BMXBMI", "LBXSAL"])
    df = df.drop_duplicates(subset="SEQN")[["SEQN", "RIDAGEYR", *FEATURE_COLS]]

    print(f"Participants: {n_all} in DEMO_H -> {len(df)} adults with body measures and blood work")
    print("Age range:", df["RIDAGEYR"].min(), "to", df["RIDAGEYR"].max())
    missing = (df[FEATURE_COLS].isna().mean() * 100).round(1)
    print("Features missing for more than 1% of people:")
    print(missing[missing > 1].sort_values(ascending=False).to_string())

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Saved {OUT_PATH} ({len(FEATURE_COLS)} features)")


if __name__ == "__main__":
    main()
