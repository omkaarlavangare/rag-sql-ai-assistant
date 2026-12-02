FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.29 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    EMBEDDING_CACHE_DIR=/home/app/.cache/fastembed

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY . .
RUN uv sync --frozen --no-dev \
    && useradd --uid 1000 --create-home --shell /usr/sbin/nologin app \
    && mkdir -p /home/app/.cache/fastembed /app/logs \
    && chown -R app:app /app /home/app/.cache

USER app
RUN uv run --no-dev python -c \
    "from fastembed import TextEmbedding; TextEmbedding(model_name='BAAI/bge-small-en-v1.5', cache_dir='/home/app/.cache/fastembed')"

EXPOSE 7860
CMD ["uv", "run", "--no-dev", "chainlit", "run", "app.py", "--host", "0.0.0.0", "--port", "7860", "--headless"]
