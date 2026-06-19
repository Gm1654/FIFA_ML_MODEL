from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from xgboost import XGBClassifier

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
CLASS_LABELS = [-1, 0, 1]
LABEL_TO_KEY = {-1: "away_win", 0: "draw", 1: "home_win"}
XGB_LABEL_MAP = {-1: 0, 0: 1, 1: 2}
XGB_INVERSE_MAP = {0: -1, 1: 0, 2: 1}


class Predictor:
    def __init__(self):
        self.model = None
        self.calibrated_model = None
        self.feature_cols: list[str] = []
        self.comparison_df: pd.DataFrame | None = None
        self.best_name: str | None = None
        self.raw_best_model = None

    def train(self, df: pd.DataFrame, feature_cols: list[str]) -> "Predictor":
        self.feature_cols = feature_cols
        train_df = df[df["date"] < "2022-01-01"].copy()
        test_df = df[df["date"] >= "2022-01-01"].copy()

        x_train = train_df[feature_cols]
        y_train = train_df["outcome"]
        x_test = test_df[feature_cols]
        y_test = test_df["outcome"]

        candidates = {
            "LogisticRegression": LogisticRegression(max_iter=1000),
            "RandomForest": RandomForestClassifier(
                n_estimators=200, random_state=42
            ),
            "XGBoost": XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                random_state=42,
                objective="multi:softprob",
                num_class=3,
            ),
        }

        rows = []
        best_loss = float("inf")
        best_model = None
        best_name = None

        for name, model in candidates.items():
            if name == "XGBoost":
                y_fit = y_train.map(XGB_LABEL_MAP)
                y_eval = y_test.map(XGB_LABEL_MAP)
            else:
                y_fit = y_train
                y_eval = y_test

            model.fit(x_train, y_fit)
            y_pred_raw = model.predict(x_test)
            y_proba = model.predict_proba(x_test)

            if name == "XGBoost":
                y_pred = pd.Series(y_pred_raw).map(XGB_INVERSE_MAP).values
                classes = [XGB_INVERSE_MAP[int(c)] for c in model.classes_]
            else:
                y_pred = y_pred_raw
                classes = list(model.classes_)

            proba_full = np.zeros((len(y_test), len(CLASS_LABELS)))
            for idx, cls in enumerate(classes):
                proba_full[:, CLASS_LABELS.index(cls)] = y_proba[:, idx]

            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average="macro")
            loss = log_loss(y_test, proba_full, labels=CLASS_LABELS)

            rows.append(
                {
                    "model": name,
                    "accuracy": acc,
                    "macro_f1": f1,
                    "log_loss": loss,
                }
            )

            if loss < best_loss:
                best_loss = loss
                best_model = model
                best_name = name

        self.comparison_df = pd.DataFrame(rows).sort_values("log_loss")
        self.best_name = best_name
        self.raw_best_model = best_model

        self.calibrated_model = CalibratedClassifierCV(best_model, method="isotonic")
        if best_name == "XGBoost":
            self.calibrated_model.fit(x_train, y_train.map(XGB_LABEL_MAP))
        else:
            self.calibrated_model.fit(x_train, y_train)
        self.model = self.calibrated_model

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.calibrated_model,
            "raw_best_model": best_model,
            "feature_cols": feature_cols,
            "best_name": best_name,
            "comparison_df": self.comparison_df,
            "class_labels": CLASS_LABELS,
        }
        joblib.dump(payload, MODELS_DIR / "best_model.pkl")

        print("\nModel comparison:")
        print(self.comparison_df.to_string(index=False, float_format="%.4f"))
        print(f"\nBest model: {best_name} (lowest log_loss)")
        return self

    @classmethod
    def load(cls, path: Path | None = None) -> "Predictor":
        model_path = path or (MODELS_DIR / "best_model.pkl")
        payload = joblib.load(model_path)
        predictor = cls()
        predictor.model = payload["model"]
        predictor.calibrated_model = payload["model"]
        predictor.raw_best_model = payload.get("raw_best_model")
        predictor.feature_cols = payload["feature_cols"]
        predictor.best_name = payload.get("best_name")
        predictor.comparison_df = payload.get("comparison_df")
        return predictor

    def predict_match(self, features_dict: dict) -> dict[str, float]:
        if self.model is None:
            raise RuntimeError("Model not trained or loaded.")

        x = pd.DataFrame(
            [{col: features_dict[col] for col in self.feature_cols}]
        )
        proba = self.model.predict_proba(x)[0]
        classes = list(self.model.classes_)

        result = {"home_win": 0.0, "draw": 0.0, "away_win": 0.0}
        for cls, p in zip(classes, proba):
            if self.best_name == "XGBoost":
                cls = XGB_INVERSE_MAP[int(cls)]
            result[LABEL_TO_KEY[int(cls)]] = float(p)

        total = sum(result.values())
        if total > 0:
            result = {k: v / total for k, v in result.items()}
        return result

    def predict_match_fast(self, features_dict: dict) -> dict[str, float]:
        """Uncalibrated inference for high-volume simulation."""
        model = self.raw_best_model
        if model is None:
            return self.predict_match(features_dict)

        x = np.array([[features_dict[col] for col in self.feature_cols]])
        proba = model.predict_proba(x)[0]
        classes = list(model.classes_)

        result = {"home_win": 0.0, "draw": 0.0, "away_win": 0.0}
        for cls, p in zip(classes, proba):
            if self.best_name == "XGBoost":
                cls = XGB_INVERSE_MAP[int(cls)]
            result[LABEL_TO_KEY[int(cls)]] = float(p)

        total = sum(result.values())
        if total > 0:
            result = {k: v / total for k, v in result.items()}
        return result

    def get_feature_importance(self) -> pd.DataFrame:
        if self.raw_best_model is None and self.model is not None:
            base = getattr(self.model, "estimator", None)
            if hasattr(self.model, "calibrated_classifiers_"):
                base = self.model.calibrated_classifiers_[0].estimator
            self.raw_best_model = base

        model = self.raw_best_model
        if model is None:
            return pd.DataFrame(columns=["feature", "importance"])

        if hasattr(model, "feature_importances_"):
            values = model.feature_importances_
        elif hasattr(model, "coef_"):
            values = np.mean(np.abs(model.coef_), axis=0)
        else:
            return pd.DataFrame(columns=["feature", "importance"])

        imp = pd.DataFrame(
            {"feature": self.feature_cols, "importance": values}
        ).sort_values("importance", ascending=False)
        return imp.reset_index(drop=True)
