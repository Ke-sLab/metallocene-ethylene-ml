# Use the SAME Python major/minor and compatible sklearn/xgboost versions as the models.
# This is an example runtime; validate against your actual original training environment.
FROM python:3.10-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    JOB_MODE=async JOB_DB_PATH=/app/runtime/jobs/jobs.sqlite3 \
    CONDITION_RESULTS_DIR=/app/runtime/results
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home appuser
COPY requirements.txt requirements-server.txt ./
RUN pip install --no-cache-dir -r requirements-server.txt
COPY --chown=10001:10001 . .
USER 10001:10001
EXPOSE 8000
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "8", "--timeout", "60", "--access-logfile", "-", "app:app"]
