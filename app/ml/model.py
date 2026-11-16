import pickle
from typing import Any

import pandas as pd
from app.ml.registry import model_path


class BioAgeModel:
    def __init__(self, name="combined"):
        self.name = name
        self.model: Any = None          # set in _load(): a sklearn model or pipeline
        self.features: list[str] = []   # set in _load()
        self.explainer: Any = None

    def _load(self):
        if self.model is None:
            with open(model_path(self.name), "rb") as f:
                bundle = pickle.load(f)
            self.model = bundle["model"]
            self.features = bundle["features"]
            if bundle["kind"] in ("gbr", "hgb"):
                import shap
                self.explainer = shap.TreeExplainer(self.model)

    def _row(self, features: pd.DataFrame) -> pd.DataFrame:
        """The model's columns in training order; any column not sent becomes empty (NaN)."""
        return features.reindex(columns=self.features).astype(float)

    def predict(self, features: pd.DataFrame) -> float:
        self._load()
        return float(self.model.predict(self._row(features))[0])

    def contributions(self, features: pd.DataFrame) -> dict:
        """Each feature's push on the prediction, in years, relative to an average person."""
        self._load()
        x = self._row(features)
        if self.explainer is not None:
            values = self.explainer.shap_values(x)[0]
        else:
            # Linear model: coefficient x the feature's (imputed, scaled) distance from the training average
            prep, linear = self.model[:-1], self.model[-1]
            values = linear.coef_ * prep.transform(x)[0]
        return {col: float(v) for col, v in zip(self.features, values)}
