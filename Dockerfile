# Streamlit chat UI for Remy. Content (persona, vault, resume) is read from
# S3 at startup via CONTENT_BUCKET — nothing from vault/ is baked in.
#
# Base image comes from the ECR Public mirror of Docker Hub's official image
# to avoid Docker Hub pull rate limits in AWS CodeBuild.
FROM public.ecr.aws/docker/library/python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential curl \
    && rm -rf /var/lib/apt/lists/* \
    && pip install uv

# Install the exact versions pinned in uv.lock — the same ones used locally
# and in CI — rather than whatever is newest on PyPI at build time.
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-emit-project --format requirements-txt -o /tmp/requirements.lock \
    && uv pip install --system --no-cache -r /tmp/requirements.lock

COPY apps/ apps/
COPY src/ src/
# Streamlit reads $CWD/.streamlit/config.toml — ships the theme to ECS.
COPY .streamlit/ .streamlit/

# Run as non-root
RUN useradd --create-home appuser
USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD curl -fs http://localhost:8501/_stcore/health || exit 1

# PYTHONPATH lets `from src...` imports resolve when Streamlit runs apps/.
ENV PYTHONPATH=/app
CMD ["streamlit", "run", "apps/streamlit_app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
