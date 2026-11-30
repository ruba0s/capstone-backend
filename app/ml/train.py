"""Train the models with the shared split.

Usage (from the repo root):
    python -m app.ml.train                       # biomarker, activity, sleep and combined
    python -m app.ml.train combined              # just the combined model
"""
import pickle
import sys
from functools import reduce

import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.ml.features import BASICS, BLOOD_COUNT, CORE_LABS, FEATURE_COLS
from app.ml.registry import (
    ARTIFACTS, COMBINED, ID_COL, MIN_AGE, MODALITIES, NON_FEATURES, TARGET_COL, model_path, preds_path,
)
from app.ml.split import split_by_person

CANDIDATES = {
    # Linear baseline; the imputer fills gaps with the training median so it can run with missing values
    "linear": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression()),
    # Gradient-boosted trees; only used when the data has no gaps (it can't handle missing values)
    "gbr": GradientBoostingRegressor(random_state=42),
    # Gradient-boosted trees that handle missing values natively; settings chosen by cross-validation
    "hgb": HistGradientBoostingRegressor(loss="absolute_error", learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=20, max_iter=600, random_state=42),
}


def load_dataset(name):
    """Reads a cleaned CSV and returns it with standard column names (SEQN, RIDAGEYR)."""
    cfg = MODALITIES[name]
    df = pd.read_csv(cfg["data"])
    df = df.rename(columns={cfg.get("target", TARGET_COL): TARGET_COL})
    missing = {ID_COL, TARGET_COL} - set(df.columns)
    if missing:
        raise ValueError(f"{cfg['data'].name} is missing required columns: {missing}")

    df[ID_COL] = df[ID_COL].astype(int)  # 73557.0 and 73557 must match across datasets
    df = df.drop_duplicates(subset=ID_COL).dropna(subset=[TARGET_COL])
    df = df[df[TARGET_COL] >= MIN_AGE]
    features = cfg["features"] or [c for c in df.columns if c not in NON_FEATURES]
    # Rows with some missing features are kept: both model types handle gaps
    return df.dropna(subset=features, how="all")[[ID_COL, TARGET_COL, *features]], features


def load_combined():
    """All three datasets joined on SEQN; anyone in at least one is kept, missing sections stay empty."""
    parts = [load_dataset(name) for name in MODALITIES]
    features = [f for _, feats in parts for f in feats]
    ages = pd.concat([df[[ID_COL, TARGET_COL]] for df, _ in parts]).drop_duplicates(ID_COL)
    joined = reduce(lambda a, b: a.merge(b, on=ID_COL, how="outer"),
                    [df.drop(columns=TARGET_COL) for df, _ in parts])
    return ages.merge(joined, on=ID_COL), features


def augment_missing(X, y):
    """Training copies with realistic groups of values removed, so the combined model learns to
    predict from partial input (most users won't send all 40 lab values). Only ever applied to
    training rows, never to the people a model is evaluated on."""
    lab_cols = [c for c in FEATURE_COLS if c in X.columns]
    patterns = {
        "no blood count": BLOOD_COUNT,
        "no HbA1c": [c for c in lab_cols if c == "LBXGH"],
        "core labs only": [c for c in lab_cols if c not in BASICS + CORE_LABS],
        "no blood work": [c for c in lab_cols if c not in BASICS],
    }
    copies_X, copies_y = [X], [y]
    for cols in patterns.values():
        masked = X.copy()
        masked[cols] = float("nan")
        copies_X.append(masked)
        copies_y.append(y)
    return pd.concat(copies_X, ignore_index=True), pd.concat(copies_y, ignore_index=True)


def fit(est, X, y, augment):
    return clone(est).fit(*augment_missing(X, y)) if augment else clone(est).fit(X, y)


def out_of_fold(est, X, y, cv, augment):
    """Like cross_val_predict, but augmentation is applied to each training fold only."""
    pred = pd.Series(index=X.index, dtype=float)
    for tr_idx, va_idx in cv.split(X):
        model = fit(est, X.iloc[tr_idx], y.iloc[tr_idx], augment)
        pred.iloc[va_idx] = model.predict(X.iloc[va_idx])
    return pred.to_numpy()


def train(name):
    df, features = load_combined() if name == COMBINED else load_dataset(name)
    train_df, test_df = split_by_person(df)
    X_train, y_train = train_df[features], train_df[TARGET_COL]
    X_test, y_test = test_df[features], test_df[TARGET_COL]
    print(f"[{name}] {len(train_df)} train / {len(test_df)} test, {len(features)} features")

    # Out-of-fold predictions: each training person is predicted by a model that never saw them.
    # Used to pick the model type here, and by evaluate.py for the weights and the bias correction.
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    augment = name == COMBINED  # only the combined model gets partial-input training copies
    has_gaps = augment or X_train.isna().any().any()
    candidates = {k: v for k, v in CANDIDATES.items() if not (has_gaps and k == "gbr")}
    oof, cv_mae = {}, {}
    for kind, est in candidates.items():
        oof[kind] = out_of_fold(est, X_train, y_train, cv, augment)
        cv_mae[kind] = mean_absolute_error(y_train, oof[kind])

    best = min(cv_mae, key=lambda k: cv_mae[k])  # chosen on CV, not the test set
    model = fit(candidates[best], X_train, y_train, augment)
    test_pred = model.predict(X_test)
    test_mae = mean_absolute_error(y_test, test_pred)
    dummy_mae = mean_absolute_error(y_test, DummyRegressor().fit(X_train, y_train).predict(X_test))

    for kind in candidates:
        print(f"  {kind:<7} CV MAE: {cv_mae[kind]:.2f}")
    print(f"  chosen: {best}  test MAE: {test_mae:.2f}  (guess-the-average: {dummy_mae:.2f})")

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with open(model_path(name), "wb") as f:
        pickle.dump({"model": model, "features": features, "kind": best,
                     "test_mae": test_mae, "dummy_mae": dummy_mae}, f)

    pd.concat([
        pd.DataFrame({ID_COL: train_df[ID_COL], "age": y_train, "pred": oof[best], "split": "train"}),
        pd.DataFrame({ID_COL: test_df[ID_COL], "age": y_test, "pred": test_pred, "split": "test"}),
    ]).to_csv(preds_path(name), index=False)
    print(f"  saved {model_path(name).name} and {preds_path(name).name}\n")


if __name__ == "__main__":
    for n in sys.argv[1:] or [*MODALITIES, COMBINED]:
        train(n)
