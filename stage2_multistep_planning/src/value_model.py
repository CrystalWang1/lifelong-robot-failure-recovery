from __future__ import annotations
from pathlib import Path
from typing import Iterable, Mapping
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

class RecoveryValueModel:
    def __init__(self, state_features: list[str]):
        self.state_features = list(state_features)
        self.model = None

    def fit(self, df: pd.DataFrame, outcome_column: str = "success"):
        cols = self.state_features + ["recovery_skill"]
        missing = [c for c in cols + [outcome_column] if c not in df.columns]
        if missing:
            raise ValueError(f"Training data missing columns: {missing}")
        x = df[cols].copy()
        y = pd.to_numeric(df[outcome_column], errors="coerce")
        keep = y.notna()
        x, y = x.loc[keep], y.loc[keep].astype(int)
        if y.nunique() < 2:
            raise ValueError("Value model requires success and failure outcomes.")
        pre = ColumnTransformer([
            ("num", StandardScaler(), self.state_features),
            ("skill", OneHotEncoder(handle_unknown="ignore"), ["recovery_skill"]),
        ])
        self.model = Pipeline([
            ("preprocess", pre),
            ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ])
        self.model.fit(x, y)
        return self

    def predict_success_probability(self, state: Mapping[str,float], skill: str) -> float:
        if self.model is None:
            raise RuntimeError("Value model is not fit.")
        row = {f: float(state[f]) for f in self.state_features}
        row["recovery_skill"] = skill
        x = pd.DataFrame([row])
        classes = list(self.model.named_steps["classifier"].classes_)
        return float(self.model.predict_proba(x)[0, classes.index(1)])

    def rank_skills(self, state: Mapping[str,float], skills: Iterable[str]):
        ranked = [(s, self.predict_success_probability(state, s)) for s in skills]
        return sorted(ranked, key=lambda x: -x[1])

    def save(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"state_features": self.state_features, "model": self.model}, path)

    @classmethod
    def load(cls, path: str | Path):
        bundle = joblib.load(path)
        obj = cls(bundle["state_features"])
        obj.model = bundle["model"]
        return obj
