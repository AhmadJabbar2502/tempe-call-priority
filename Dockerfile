# Same Python and library versions the model was saved with (see models/model_info.json).
FROM python:3.11-slim

WORKDIR /app

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY .streamlit/ .streamlit/
COPY app/ app/
COPY models/ models/
COPY data/sample/categories.json data/sample/monitoring_2025.parquet data/sample/sample_calls_2024.csv data/sample/
RUN mkdir -p logs && chmod 777 logs

EXPOSE 8501

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]