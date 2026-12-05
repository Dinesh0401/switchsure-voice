FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    SWITCHSURE_JOB_DB_PATH=/var/lib/switchsure/jobs.sqlite3

WORKDIR /build
COPY packages/switchsure-core ./packages/switchsure-core
COPY apps/api ./apps/api
RUN python -m pip install --no-cache-dir './packages/switchsure-core[crypto]' ./apps/api \
    && groupadd --gid 10001 switchsure \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin switchsure \
    && mkdir -p /var/lib/switchsure \
    && chown -R 10001:10001 /var/lib/switchsure \
    && rm -rf /build

WORKDIR /app
USER 10001:10001
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=2).read()"]

CMD ["uvicorn", "switchsure_api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
