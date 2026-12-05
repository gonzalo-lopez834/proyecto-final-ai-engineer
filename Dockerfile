FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first: this layer is cached until pyproject.toml changes.
COPY pyproject.toml README.md ./
COPY src ./src
# Editable on purpose: the settings locate the project root (data/, .env) from the source file's
# location, which must stay under /app rather than inside site-packages.
RUN pip install -e .

COPY data ./data

# Do not run as root inside the container.
RUN useradd --create-home app && mkdir -p /app/outbox && chown -R app:app /app/outbox
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=240s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "tenant_copilot.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
