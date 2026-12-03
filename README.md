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
```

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
src/         ingest.py, sanity_check.py, clean.py, train.py, model_report.py
data/        raw/ and processed/ (created by the scripts, not in git), sample/
reports/     generated summaries, model comparison, model_report/ (PDF + charts)
docs/        proposal
```
