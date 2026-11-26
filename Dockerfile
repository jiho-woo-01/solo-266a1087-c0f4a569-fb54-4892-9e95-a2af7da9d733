FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app/ ./app/

ENV TRAINER_DATA_DIR=/data \
    FLASK_APP=app/web.py

RUN mkdir -p /data
VOLUME ["/data"]

EXPOSE 5000

# Single-process dev server is sufficient for this lab tool; threaded=True
# lets status polling proceed while the trainer thread runs.
CMD ["python", "app/web.py"]
