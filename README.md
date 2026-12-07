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
python src/make_reference.py      # training-data profile for drift checks -> models/reference_profile.json
python src/simulate_monitoring.py --clear  # replay 2025 calls through the model -> logs/predictions.csv
python src/make_monitoring_sample.py     # 2025 calls the deployed dashboard ships with -> data/sample/
```

## Run the app (prediction + monitoring dashboard)

```bash
streamlit run app/streamlit_app.py      # http://localhost:8501
```

- **Predict priority**: enter one call (call type, how it came in, zone, date and time,
  optionally the priority the call-taker assigned) or upload a CSV/Parquet of calls.
  With a `Priority` column, it lists calls whose assigned priority is less urgent than
  the suggestion, for review. Each suggestion shows how past calls of that type were
  prioritized. A 1,000-call sample file can be downloaded or tried in one click.
- **About**: what the app does, the data, the model's 2025 scores and its limits.
- **Monitoring dashboard**: the model's 2025 test scores vs the baseline; calls per month
  and predicted-priority mix for the built-in 2025 calls, `logs/predictions.csv` or an
  uploaded file; data drift (checked from 500 calls on)
  per input (PSI against `models/reference_profile.json`; 0.1 = watch, 0.25 = drift);
  monthly accuracy, balanced accuracy and priority-1 recall when the assigned priority is
  known; an alert when drift appears or balanced accuracy falls 0.05 below the test score.

## Run it in Docker

```bash
docker build -t tempe-priority .
docker run -p 8501:8501 tempe-priority
```

The image uses Python 3.11 and the exact library versions the model was saved with
(`requirements-app.txt`). It contains the app, `models/` and `categories.json`, not the data.
To keep the prediction log after the container stops, mount a folder:
`docker run -p 8501:8501 -v "${PWD}/logs:/app/logs" tempe-priority`.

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
src/         ingest.py, sanity_check.py, clean.py, train.py, export_model.py, model_report.py,
             make_reference.py, simulate_monitoring.py, make_monitoring_sample.py
app/         streamlit_app.py (entry), predict.py, monitor.py, about.py, common.py
models/      logistic_regression.pkl + model_info.json (final model), reference_profile.json
data/        raw/ and processed/ (created by the scripts, not in git), sample/
reports/     eda.ipynb (EDA), model_comparison.ipynb, summaries, model_report/ (PDF + charts)
docs/        proposal
```
