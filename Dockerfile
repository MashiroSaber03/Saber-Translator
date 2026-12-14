# syntax=docker/dockerfile:1
FROM scratch AS editor-bundle

FROM rust:1.100.0-bookworm AS editor
WORKDIR /build
ENV CARGO_BUILD_JOBS=2 CARGO_INCREMENTAL=0
RUN apt-get update && apt-get install -y --no-install-recommends python3 pkg-config libfontconfig1-dev \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    rustup target add wasm32-unknown-unknown \
    && cargo install --locked wasm-bindgen-cli --version 0.2.129
COPY editor-runtime.json ./
COPY .github/workflows/editor-runtime.yml .github/workflows/
COPY src/backend_v2/paths.py src/backend_v2/editor_runtime.py src/backend_v2/
COPY scripts/build_editor.py scripts/
COPY scripts/editor scripts/editor
COPY third_party/photocraft third_party/photocraft
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/usr/local/cargo/git,sharing=locked \
    --mount=type=cache,target=/tmp/editor-target,sharing=locked \
    --mount=type=bind,from=editor-bundle,target=/bundle \
    RUSTUP_TOOLCHAIN="$RUST_VERSION" CARGO_TARGET_DIR=/tmp/editor-target \
    python3 scripts/build_editor.py --reuse-web /bundle

FROM node:22-bookworm-slim AS web
WORKDIR /build/vue-frontend
COPY vue-frontend/package.json vue-frontend/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci
COPY vue-frontend ./
COPY src/shared /build/src/shared
RUN npm run build

FROM ghcr.io/astral-sh/uv:0.10.7 AS installer

FROM python:3.12-slim-bookworm AS dependencies
ARG TORCH_VARIANT=cpu
ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1 PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app \
    SABER_MODELS_DIR=/var/lib/saber/models
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libfontconfig1 libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-common.txt requirements-flux3.txt ./
# PyMuPDF and Chroma require the CPU distribution. Install the CUDA wheel last so it supplies the shared module.
RUN --mount=from=installer,source=/uv,target=/usr/local/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=180 UV_CONCURRENT_DOWNLOADS=8 \
    && case "$TORCH_VARIANT" in \
      cpu|cu130) ;; \
      *) exit 2 ;; \
    esac \
    && uv pip install --system --index-url "https://download.pytorch.org/whl/$TORCH_VARIANT" \
      "torch==2.11.0+$TORCH_VARIANT" "torchvision==0.26.0+$TORCH_VARIANT" \
    && uv pip install --system -r requirements-common.txt 'onnxruntime>=1.20,<2' \
    && if [ "$TORCH_VARIANT" = cu130 ]; then \
      uv pip install --system 'onnxruntime-gpu>=1.27,<2'; \
    fi

FROM dependencies AS runtime
LABEL org.opencontainers.image.source="https://github.com/MashiroSaber03/Saber-Translator"
COPY LICENSE saber_v2.py version.json editor-runtime.json ./
COPY src src
COPY saber_cli saber_cli
COPY openapi openapi
COPY plugins plugins
COPY scripts/docker_health.py scripts/
COPY third_party/photocraft/crates/saber/src/manga_styles.json third_party/photocraft/crates/saber/src/
COPY --from=editor /build/native native
COPY --from=editor /build/src/backend_v2/static/photocraft src/backend_v2/static/photocraft
COPY --from=web /build/src/backend_v2/static/vue src/backend_v2/static/vue
RUN groupadd --gid 10001 saber \
    && useradd --create-home --uid 10001 --gid saber saber \
    && install -d -o saber -g saber /var/lib/saber /var/lib/saber/models \
    && printf '%s\n' '#!/bin/sh' 'exec python -m saber_cli "$@"' > /usr/local/bin/saber \
    && chmod 755 /usr/local/bin/saber
USER saber
EXPOSE 5000
HEALTHCHECK --interval=10s --timeout=5s --start-period=120s \
    CMD ["python", "-m", "scripts.docker_health"]
ENTRYPOINT ["python", "saber_v2.py", "--role", "launcher", "--no-browser"]
CMD ["--host", "0.0.0.0", "--data-dir", "/var/lib/saber/data-v2"]
