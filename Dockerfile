FROM python:3.11-slim

# Runs as a non-root user (uid 1000); works on Render and Hugging Face Spaces.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1

RUN mkdir -p $HOME/app/data
WORKDIR $HOME/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .

# If the host checked out Git LFS pointer files instead of the real models, download them.
RUN python scripts/fetch_weights.py

# MALLOC_ARENA_MAX=2: stops memory growing per worker thread (512 MB hosts)
ENV DB_PATH=/home/user/app/data/app.db \
    MALLOC_ARENA_MAX=2
EXPOSE 7860
# PORT is set by Render (and others); defaults to 7860.
# --proxy-headers: the app sits behind the host's proxy; needed for real client IPs (rate limits).
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers --forwarded-allow-ips '*'"]
