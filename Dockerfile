# The pinned CPU environment of SlideWAS (requirements.lock) with the test suite run at build time.
#   docker build -t slidewas .
#   docker run --rm -v /path/to/data:/data -e SLIDEWAS_DATA=/data slidewas python -m slidewas.steps.<step>
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /slidewas
COPY requirements.lock .
RUN pip install -r requirements.lock

COPY . .
ENV PYTHONPATH=/slidewas/src
RUN python -m pytest -q -p no:cacheprovider tests

CMD ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"]
