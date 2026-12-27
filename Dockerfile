FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# CPU-only torch keeps the image from pulling ~2GB of CUDA wheels that a
# MiniLM cross-encoder never uses.
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

# Bake the cross-encoder into the image so the first query doesn't stall on a
# model download, and so the container works without outbound HF access.
ENV HF_HOME=/opt/models
RUN python -c "\
from sentence_transformers import CrossEncoder; \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', max_length=512)"

COPY . .

RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p downloaded_papers qdrant_storage /opt/models \
    && chown -R appuser:appuser /app /opt/models

USER appuser

EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
