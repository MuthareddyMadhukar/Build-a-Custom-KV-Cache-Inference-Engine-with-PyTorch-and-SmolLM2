FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install system utilities required for psutil / healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    procps \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install -r requirements.txt

COPY decoder.py bench.py ./
COPY inputs ./inputs
COPY scripts ./scripts
COPY tests ./tests

RUN mkdir -p /app/results

CMD ["sh", "-c", "python bench.py --all && python scripts/plot_results.py"]
