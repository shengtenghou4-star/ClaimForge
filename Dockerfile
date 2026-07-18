FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CLAIMFORGE_MODEL_PATH=/app/artifacts/model.joblib

WORKDIR /app

RUN groupadd --system claimforge && useradd --system --gid claimforge --home /app claimforge

COPY pyproject.toml README.md ./
COPY src ./src
COPY app ./app
COPY config ./config
COPY examples ./examples
COPY scripts ./scripts

RUN pip install ".[dashboard]" \
    && claimforge demo --rows 8000 \
    && chown -R claimforge:claimforge /app

USER claimforge

EXPOSE 8000 8501

CMD ["uvicorn", "claimforge.service:app", "--host", "0.0.0.0", "--port", "8000"]
