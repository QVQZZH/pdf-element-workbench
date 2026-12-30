# Single-container Dockerfile for Hugging Face Spaces (Docker SDK, port 7860, non-root uid=1000)
# Also works standalone on any Docker host: docker build -t pdf-workbench . && docker run -p 7860:7860 pdf-workbench

# Stage 1: Build Vue 3 + Vite frontend
FROM node:22-alpine AS frontend-builder
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Python 3.12 FastAPI + PyMuPDF + RapidOCR + Noto CJK runtime
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    fonts-noto-cjk \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (required by Hugging Face Spaces uid=1000)
RUN useradd -m -u 1000 user

COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user backend/app ./app
COPY --chown=user:user backend/scripts ./scripts
COPY --chown=user:user --from=frontend-builder /web/dist ./static

RUN mkdir -p /tmp/pdf_element_workbench && chown -R user:user /tmp/pdf_element_workbench /app

USER user

ENV PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    PORT=7860 \
    STATIC_DIR=/app/static \
    DEFAULT_ENGINE_MODE=local_demo

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
