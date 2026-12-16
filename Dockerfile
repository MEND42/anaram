FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ANARAM_DATA_DIR=/app/data

WORKDIR /app

# System libs for lxml / fastembed / DuckDB
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libxml2-dev libxslt1-dev curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY config ./config
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e .

# Pre-warm multilingual ONNX embedding model at image build time
RUN python -c "from anaram.rag import DariEmbedder; DariEmbedder()"

EXPOSE 8000

CMD ["anaram", "--data-dir", "/app/data", "serve", "--host", "0.0.0.0", "--port", "8000"]
