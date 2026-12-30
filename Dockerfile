FROM python:3.12-slim-bookworm AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HOME=/tmp OCR_WORKERS=1 OCR_THREADS=2 OCR_MODEL_DIR=/models
WORKDIR /app
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install --timeout 120 -r requirements.txt && pip check
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -o Acquire::Retries=3 -y --no-install-recommends libgomp1 libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

FROM base AS check
RUN apt-get update && apt-get install -y --no-install-recommends fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
ENV OCR_RESULTS=/results
COPY checks/requirements.txt checks/
RUN --mount=type=cache,target=/root/.cache/pip pip install --timeout 120 -r checks/requirements.txt && pip check
COPY ocr.yaml .
COPY ocr ocr
COPY checks checks
CMD ["python", "-m", "pytest", "-q", "checks"]

FROM base AS service
COPY ocr ocr
USER 10001:10001
CMD ["python", "-m", "ocr"]
