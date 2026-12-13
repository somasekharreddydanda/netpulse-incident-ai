FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml ./
COPY configs ./configs
COPY sql ./sql
COPY src ./src
COPY pipelines ./pipelines
RUN pip install --upgrade pip && pip install --no-cache-dir . && \
    python -m pipelines.generate_telemetry_stream && \
    python -m pipelines.run_streaming_pipeline && \
    python -m pipelines.train_models
EXPOSE 8001
CMD ["uvicorn", "netpulse.api.app:app", "--host", "0.0.0.0", "--port", "8001"]
