FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_THREAD_LIMIT=1

# Tesseract (the OCR program) is not part of Render's normal Python environment, so it is installed here
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY . .

EXPOSE 10000
CMD ["sh", "-c", "gunicorn app.main:app --bind 0.0.0.0:${PORT:-10000} --workers 1 --threads 2 --timeout 180"]