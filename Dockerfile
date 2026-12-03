FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]"

ENV REQRAG_PROVIDER=heuristic \
    REQRAG_INDEX_DIR=/data/index
EXPOSE 8000
CMD ["uvicorn", "reqrag.api:app", "--host", "0.0.0.0", "--port", "8000"]
