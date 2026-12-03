"""Train the final model and save it as a .pkl for the Streamlit app.

1. Trains plain logistic regression (the chosen model) on all labeled history: 2022-2024.
2. Scores it ONCE on 2025, next to the baseline trained the same way.
3. Saves the whole pipeline (encoding + model) to models/logistic_regression.pkl
   and its details to models/model_info.json.
4. Logs the run to MLflow and registers it as "tempe-call-priority".

Usage: python src/export_model.py

Loading it in an app:
    import joblib, pandas as pd
    model = joblib.load("models/logistic_regression.pkl")
    df[CATEGORICAL] = df[CATEGORICAL].astype(str)   # required: numeric ZIPs etc. crash predict()
    model.predict(df[FEATURES])        # df has the raw columns, see model_info.json
    model.predict_proba(df[FEATURES])  # one column per priority in model.classes_
"""

import json
import sys
import warnings
from datetime import date
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, str(Path(__file__).parent))
from train import CLASSES, FEATURES, TARGET, build, evaluate  # noqa: E402

DATA = Path("data/processed")
MODELS = Path("models")
MODEL_FILE = MODELS / "logistic_regression.pkl"
REGISTERED_NAME = "tempe-call-priority"


def score(y, p):
    step = np.searchsorted(CLASSES, p) - np.searchsorted(CLASSES, y)  # + = less urgent than truth
    return {**evaluate(y, p),
            "wrong": int((p != y).sum()),
            "downgrades": int((step > 0).sum()),
            "over_cautious": int((step < 0).sum()),
            "p1_missed": int(((y == 1) & (p != 1)).sum())}


def main():
    hist = pd.concat([pd.read_parquet(DATA / "train.parquet"), pd.read_parquet(DATA / "val.parquet")])
    test = pd.read_parquet(DATA / "test.parquet")
    X, y = hist[FEATURES], hist[TARGET].to_numpy()
    X_te, y_te = test[FEATURES], test[TARGET].to_numpy()
    print(f"train 2022-2024: {len(hist):,} calls | test 2025: {len(test):,} calls")

    model, params, _ = build("logreg_plain")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        model.fit(X, y)
    converged = not any(issubclass(x.category, ConvergenceWarning) for x in w)
    if not converged:
        raise SystemExit("Logistic regression did not converge; raise max_iter in train.py")

    base, _, _ = build("baseline")
    base.fit(X, y)

    results = {"logistic_regression": score(y_te, model.predict(X_te)),
               "baseline": score(y_te, base.predict(X_te))}
    for name, r in results.items():
        print(f"{name:20s} 2025: accuracy {r['accuracy']:.3f} | balanced {r['balanced_accuracy']:.3f} | "
              f"wrong {r['wrong']:,} | downgrades {r['downgrades']:,} | P1 missed {r['p1_missed']}")

    # ---- save the pkl + a description the app can read
    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_FILE, compress=3)
    info = {
        "model": "Logistic regression (unweighted), scikit-learn Pipeline: one-hot encoding + model",
        "file": str(MODEL_FILE),
        "created": date.today().isoformat(),
        "trained_on": "2022-2024 (Jul 2022 onward; earlier 2022 has no recorded priority)",
        "n_train": len(hist),
        "tested_on": "2025",
        "test_2025": results,
        "features": FEATURES,
        "feature_types": {"categorical": FEATURES[:-2], "numeric": FEATURES[-2:]},
        "classes": [int(c) for c in model.classes_],
        "allowed_values": "data/processed/categories.json (copy in data/sample/categories.json)",
        "unknown_values": "categories not seen in training are ignored by the encoder, not an error",
        "IMPORTANT": "convert every categorical column to str before predicting, e.g. "
                     "df[cat] = df[cat].astype(str). A CSV read with pandas turns ZIP codes into numbers, "
                     "and numeric values in these columns make predict() crash.",
        "how_to_use": [
            "import joblib, json, pandas as pd",
            "info = json.load(open('models/model_info.json'))",
            "model = joblib.load('models/logistic_regression.pkl')",
            "cat = info['feature_types']['categorical']",
            "df[cat] = df[cat].astype(str)",
            "df['predicted_priority'] = model.predict(df[info['features']])",
        ],
        "versions": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__, "joblib": joblib.__version__},
        "params": params,
    }
    (MODELS / "model_info.json").write_text(json.dumps(info, indent=2))
    print(f"Saved {MODEL_FILE} ({MODEL_FILE.stat().st_size / 1024:.0f} KB) and models/model_info.json")

    # ---- model repository: log + register in MLflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("tempe-call-priority")
    with mlflow.start_run(run_name="final_logreg_plain"):
        mlflow.log_params({**params, "model_type": "logreg_plain", "train_years": "2022-2024",
                           "test_year": "2025", "features": ",".join(FEATURES)})
        mlflow.log_metrics({f"test_{k}": v for k, v in results["logistic_regression"].items()})
        mlflow.log_metrics({f"baseline_test_{k}": v for k, v in results["baseline"].items()})
        mlflow.log_artifact(str(MODELS / "model_info.json"))
        info_ = mlflow.sklearn.log_model(model, name="model", input_example=X.head(5),
                                         registered_model_name=REGISTERED_NAME)
    print(f"Registered in MLflow as '{REGISTERED_NAME}' (version {info_.registered_model_version})")


if __name__ == "__main__":
    main()
