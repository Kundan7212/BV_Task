FROM scratch AS wheelhouse
FROM python:3.11-slim-bookworm

WORKDIR /app
COPY pyproject.toml uv.lock ./
# A verified local wheelhouse can replace downloads without changing the lock.
ARG PIP_NO_INDEX=0
RUN --mount=from=wheelhouse,target=/wheels \
    python -m pip install --no-cache-dir --find-links /wheels uv==0.9.21 \
    && uv export --locked --no-emit-project --no-header --output-file /tmp/requirements.txt \
    && python -m pip install --no-cache-dir --require-hashes --find-links /wheels -r /tmp/requirements.txt
COPY src ./src
COPY tests ./tests
COPY configs ./configs

ENV PYTHONPATH=/app/src
CMD ["python", "-m", "pytest"]
