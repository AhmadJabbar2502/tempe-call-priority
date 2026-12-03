# Tempe Call Priority (MLOps project)

Predict the priority (1 = most urgent, 9 = least) of a Tempe police call using only
what is known when the call comes in: time, place, how it was received, and the
call-taker's first guess at the call type.

## Run the data pipeline

```bash
pip install -r requirements.txt
python src/ingest.py        # pulls 2022-2025 from Tempe's open data API -> data/raw/calls.parquet
python src/sanity_check.py  # checks -> reports/sanity_check.txt
python src/clean.py         # cleans + splits -> data/processed/{train,val,test}.parquet
python src/train.py         # compares models on 2024 (logged to MLflow)
python src/export_model.py  # final model: trained 2022-2024, tested once on 2025 -> models/
```

## The final model

`models/logistic_regression.pkl` (about 40 KB) is the chosen model: plain logistic regression,
trained on 2022-2024. It is a full scikit-learn pipeline, so it takes the raw columns
(call type, how received, zone, ...) and does its own encoding. `models/model_info.json`
lists the input columns, test scores and the library versions it was saved with.

```python
import joblib, json, pandas as pd
info = json.load(open("models/model_info.json"))
model = joblib.load("models/logistic_regression.pkl")
cat = info["feature_types"]["categorical"]
df[cat] = df[cat].astype(str)          # required: numeric ZIP codes etc. make predict() crash
df["predicted_priority"] = model.predict(df[info["features"]])
```

Load it with scikit-learn 1.2.2 (pinned in requirements.txt).

| Tested on 2025 | Accuracy | Balanced accuracy | Priority-1 calls missed |
|---|---|---|---|
| Logistic regression | 95.6% | 0.817 | 51 |
| Baseline (most common priority per call type) | 95.3% | 0.808 | 78 |

Data source: City of Tempe open data, "Police Transparency - Calls for Service",
ArcGIS FeatureServer
`https://services.arcgis.com/lQySeXwbBg53XWDi/arcgis/rest/services/Calls_For_Service/FeatureServer/0`.

## Splits

| Set   | Years     | Use                 |
|-------|-----------|---------------------|
| train | 2022-2023 | fit models          |
| val   | 2024      | compare models      |
| test  | 2025      | final reported score |

`data/sample/` has 1,000 cleaned calls and the allowed values for every input
(`categories.json`) for building the app without the full data.

## Layout

```
src/         ingest.py, sanity_check.py, clean.py, train.py, export_model.py, model_report.py
models/      logistic_regression.pkl + model_info.json (final model)
data/        raw/ and processed/ (created by the scripts, not in git), sample/
reports/     eda.ipynb (EDA), model_comparison.ipynb, summaries, model_report/ (PDF + charts)
docs/        proposal
```
