# The HTTP API with BM25 retrieval and the NOC 2021 files baked in.
#
#   docker build -t noc-rag-assistant .
#   docker run --rm -p 8000:8000 -e ANTHROPIC_API_KEY noc-rag-assistant
#
# Without ANTHROPIC_API_KEY, /health, /search and dry runs of /ask still work.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[api,answers]"

# The English and French NOC files from Statistics Canada, fetched once at build time.
RUN nocrag download --data /app/data

RUN useradd --create-home --uid 1000 nocrag
USER nocrag

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

# BM25 with the example-title search: no model to download, and on the test titles
# it scores like the tuned embedding hybrid (see "Matching the example titles" in the README).
CMD ["nocrag", "serve", "--data", "/app/data", "--host", "0.0.0.0", "--port", "8000", \
     "--titles", "--titles-weight", "0.5"]
