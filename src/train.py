"""Train and compare models for call priority (step 8 of the plan).

Fits on train (2022-2023) and scores on validation (2024). 2025 is NOT touched here:
it is held back for one final check after a model is chosen.

Models
  baseline  most common priority for each call type (no ML)
  logreg    logistic regression on one-hot encoded inputs, rare priorities weighted up
  logreg_plain  logistic regression, every call weighted equally (chosen model)
  rf        random forest
  xgb       XGBoost, rare priorities weighted up (balanced sample weights)
  xgb_unweighted  XGBoost, every call weighted equally

Every run is logged to MLflow (sqlite:///mlflow.db) with its settings, scores and model.

Usage: python src/train.py            # all models
       python src/train.py xgb rf     # only some
"""

import json
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

DATA = Path("data/processed")
REPORTS = Path("reports")
EXPERIMENT = "tempe-call-priority"

CAT_COLS = [
    "InitialCaseType", "InitialCaseTypeGroup",
    "CallReceivedType", "CallReceivedGroup",
    "Zone", "ReportBeat", "ReportDistrict", "CharacterArea", "PostalCode", "PlaceName",
    "OccurrenceWeekday", "PartOfDay",
]
NUM_COLS = ["OccurrenceHour", "OccurrenceMonth"]
FEATURES = CAT_COLS + NUM_COLS
TARGET = "Priority"
CLASSES = [1, 2, 3, 4, 5, 6, 9]


class CallTypeBaseline(BaseEstimator, ClassifierMixin):
    """Predict the most common priority seen for each call type in training."""

    def fit(self, X, y):
        y = pd.Series(np.asarray(y), index=X.index)
        self.lookup_ = y.groupby(X["InitialCaseType"]).agg(lambda s: s.mode().iat[0]).to_dict()
        self.default_ = y.mode().iat[0]
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return X["InitialCaseType"].map(self.lookup_).fillna(self.default_).astype(int).to_numpy()


class EncodedLabels(BaseEstimator, ClassifierMixin):
    """Wrap a classifier so it sees labels 0..6 (XGBoost needs this) but returns 1..9."""

    def __init__(self, model):
        self.model = model

    def fit(self, X, y, **fit_params):
        self.classes_ = np.array(CLASSES)
        self.model.fit(X, np.searchsorted(self.classes_, y), **fit_params)
        return self

    def predict(self, X):
        return self.classes_[self.model.predict(X).astype(int)]

    def predict_proba(self, X):
        return self.model.predict_proba(X)


def build(name):
    """Return (pipeline, settings to log, use balanced sample weights?)."""
    if name == "baseline":
        return CallTypeBaseline(), {}, False

    if name in ("logreg", "logreg_plain"):
        # "logreg": rare priorities weighted up; "logreg_plain": every call counts the same
        params = {"C": 1.0, "max_iter": 1000,  # plain version converges at ~830 steps
                  "class_weight": "balanced" if name == "logreg" else None}
        prep = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20),
             CAT_COLS + ["OccurrenceHour"]),          # hour as category: 2am != "2 x 1am"
            ("month", OneHotEncoder(handle_unknown="ignore"), ["OccurrenceMonth"]),
        ])
        return Pipeline([("prep", prep), ("model", LogisticRegression(**params))]), params, False

    ordinal = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_COLS),
        ("num", "passthrough", NUM_COLS),
    ])

    if name == "rf":
        params = {"n_estimators": 200, "min_samples_leaf": 3, "max_features": "sqrt",
                  "class_weight": "balanced_subsample", "n_jobs": -1, "random_state": 42}
        return Pipeline([("prep", ordinal), ("model", RandomForestClassifier(**params))]), params, False

    if name in ("xgb", "xgb_unweighted"):
        params = {"n_estimators": 400, "max_depth": 8, "learning_rate": 0.1,
                  "subsample": 0.8, "colsample_bytree": 0.8, "tree_method": "hist",
                  "max_cat_to_onehot": 1, "n_jobs": -1, "random_state": 42}
        prep = ColumnTransformer([
            # unknown categories -> NaN, which XGBoost treats as missing
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), CAT_COLS),
            ("num", "passthrough", NUM_COLS),
        ])
        xgb = XGBClassifier(**params, enable_categorical=True,
                            feature_types=["c"] * len(CAT_COLS) + ["q"] * len(NUM_COLS))
        # "xgb" weights rare priorities up; "xgb_unweighted" treats every call equally
        return Pipeline([("prep", prep), ("model", EncodedLabels(xgb))]), params, name == "xgb"

    raise ValueError(f"unknown model {name}")


def evaluate(y_true, y_pred):
    recalls = recall_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        **{f"recall_p{c}": r for c, r in zip(CLASSES, recalls)},
    }


def main():
    names = sys.argv[1:] or ["baseline", "logreg_plain", "logreg", "rf", "xgb", "xgb_unweighted"]
    train = pd.read_parquet(DATA / "train.parquet")
    val = pd.read_parquet(DATA / "val.parquet")
    X_tr, y_tr = train[FEATURES], train[TARGET].to_numpy()
    X_va, y_va = val[FEATURES], val[TARGET].to_numpy()
    print(f"train {len(train):,} rows (2022-23) | validation {len(val):,} rows (2024)\n")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT)
    REPORTS.mkdir(exist_ok=True)

    results = {}
    for name in names:
        model, params, weighted = build(name)
        print(f"--- {name} ---")
        with mlflow.start_run(run_name=name):
            t0 = time.time()
            fit_kw = {"model__sample_weight": compute_sample_weight("balanced", y_tr)} if weighted else {}
            model.fit(X_tr, y_tr, **fit_kw)
            fit_s = time.time() - t0
            pred = model.predict(X_va)
            m = evaluate(y_va, pred)

            mlflow.log_params({**params, "model_type": name, "features": ",".join(FEATURES),
                               "train_years": "2022-2023", "val_year": "2024",
                               "balanced_sample_weight": weighted})
            mlflow.log_metrics({**m, "fit_seconds": fit_s})
            report = classification_report(y_va, pred, labels=CLASSES, zero_division=0)
            cm = pd.DataFrame(confusion_matrix(y_va, pred, labels=CLASSES),
                              index=[f"true {c}" for c in CLASSES], columns=[f"pred {c}" for c in CLASSES])
            mlflow.log_text(report + "\n\nConfusion matrix (rows = true, cols = predicted)\n" + cm.to_string(),
                            "val_report.txt")
            mlflow.sklearn.log_model(model, name="model", input_example=X_tr.head(5),
                                     serialization_format="cloudpickle")

        results[name] = {**m, "fit_seconds": fit_s}
        print(f"accuracy {m['accuracy']:.3f} | balanced accuracy {m['balanced_accuracy']:.3f} | "
              f"macro F1 {m['macro_f1']:.3f} | {fit_s:.0f}s")
        print(report)

    # Merge with earlier results so running one model doesn't erase the others from the table
    comp_json = REPORTS / "model_comparison.json"
    all_results = json.loads(comp_json.read_text()) if comp_json.exists() else {}
    all_results.update(results)

    table = pd.DataFrame(all_results).T
    cols = ["accuracy", "balanced_accuracy", "macro_f1"] + [f"recall_p{c}" for c in CLASSES] + ["fit_seconds"]
    table = table[cols].round(3).sort_values("balanced_accuracy", ascending=False)
    print("=== Validation (2024) comparison ===")
    print(table.to_string())
    (REPORTS / "model_comparison.txt").write_text(
        "Train 2022-2023, validate 2024\n\n" + table.to_string() + "\n")
    comp_json.write_text(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
