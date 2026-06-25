FROM python:3.12-slim

RUN pip install uv --no-cache-dir

WORKDIR /app

COPY pyproject.toml ./

RUN uv sync --no-dev --group serve

WORKDIR /app/model

COPY model/config.py model/data.py model/predict.py model/serve.py ./
COPY model/weights/ ./weights/

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["/app/.venv/bin/uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]
