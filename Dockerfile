# Waits in a container: the web UI and API, CPU only.
#   docker run --rm -p 127.0.0.1:8199:8199 -v waits-data:/data ghcr.io/dyber-pqc/waits
# then open http://localhost:8199. Publish the port on 127.0.0.1 only: Waits has no login.
# The Terminal panel is off in the container (Waits turns it off whenever it listens beyond loopback).
FROM python:3.15.3-slim@sha256:b70a7fb3e60ceaf202ec9643be7d05cfddd334840ec58c54cda64242d743e41d

LABEL org.opencontainers.image.title="Waits" \
      org.opencontainers.image.description="A visual lab for open-weight language models. Built by Dyber." \
      org.opencontainers.image.source="https://github.com/dyber-pqc/waits" \
      org.opencontainers.image.url="https://waits.build" \
      org.opencontainers.image.vendor="Dyber" \
      org.opencontainers.image.licenses="AGPL-3.0-only"

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    WAITS_HOME=/data HF_HOME=/data/huggingface

# Debian's security updates, so the image doesn't ship system packages with fixed vulnerabilities
RUN apt-get update && apt-get upgrade -y --no-install-recommends && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 10001 waits && mkdir /data && chown waits:waits /data
WORKDIR /app

COPY requirements.txt .
# the base image's own setuptools has known advisories: update it with everything else
RUN pip install "setuptools==84.2.1" \
 && pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

COPY --chown=root:root waits/ waits/
COPY --chown=root:root run.py LICENSE LICENSING.md README.md ./

USER waits
VOLUME /data
EXPOSE 8199
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8199/', timeout=4)" || exit 1
CMD ["python", "run.py", "--host", "0.0.0.0", "--allow-remote", "--no-browser"]
