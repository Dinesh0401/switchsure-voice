# Supply the reviewed CUDA 12 + cuDNN 9 Ubuntu 24.04 image by digest.
ARG CUDA_BASE
FROM ${CUDA_BASE}
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/switchsure UV_PYTHON_DOWNLOADS=never \
    PATH="/opt/switchsure/bin:${PATH}"
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates python3 python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/build-tools && /opt/build-tools/bin/pip install --no-cache-dir uv==0.13.9
COPY pyproject.toml uv.lock ./
COPY packages ./packages
COPY apps/api ./apps/api
RUN /opt/build-tools/bin/uv sync --frozen --no-dev --all-packages --extra asr --extra crypto \
        --no-editable --python /usr/bin/python3 --no-cache \
    && rm -rf /opt/build-tools /build \
    && groupadd --gid 10001 switchsure \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin switchsure
WORKDIR /app
USER 10001:10001
EXPOSE 8443
CMD ["python", "-m", "switchsure_api.gpu_worker"]
