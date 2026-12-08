FROM python:3.8-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN pip install --no-cache-dir --prefer-binary fastapi uvicorn pandas scikit-learn joblib

COPY ai_engine ./ai_engine
COPY static ./static
COPY data/processed ./data/processed
COPY data/models ./data/models

EXPOSE 8000

CMD ["uvicorn", "ai_engine.api:app", "--host", "0.0.0.0", "--port", "8000"]
