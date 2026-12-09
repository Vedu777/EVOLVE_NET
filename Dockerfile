FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements-api.txt requirements.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install --index-url https://download.pytorch.org/whl/cu134 "torch==2.15.0" \
    && python -m pip install -r requirements-api.txt

COPY backend ./backend
COPY configs ./configs
COPY scripts ./scripts
COPY alembic.ini ./alembic.ini

RUN mkdir -p /app/data /app/datasets /app/artifacts /app/experiments

EXPOSE 8000

