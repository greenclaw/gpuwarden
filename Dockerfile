# gpuwarden in a container: cron lives INSIDE the image, so the host gets no new system daemon.
# The tool only makes HTTPS calls to RunPod — no Docker socket, no privileged mode, no docker-in-docker.
FROM python:3.15-slim

# >= v3.0.0 required: older builds call REST v1 (rest.runpod.io), retired by RunPod on 2026-11-15.
ARG RUNPODCTL_VERSION=v3.1.1

RUN apt-get update && apt-get install -y --no-install-recommends \
        bash curl ca-certificates cron tini tzdata \
    && curl -fsSL -o /usr/local/bin/runpodctl \
        "https://github.com/runpod/runpodctl/releases/download/${RUNPODCTL_VERSION}/runpodctl-linux-amd64" \
    && chmod +x /usr/local/bin/runpodctl \
    && rm -rf /var/lib/apt/lists/*
# curl stays: cloud.sh needs it at runtime (GraphQL balance, pod health polling)

COPY . /src
RUN pip install --no-cache-dir /src && rm -rf /src

# Config and keys are mounted, never baked in.
ENV GPUWARDEN_CONF_DIR=/config
VOLUME ["/config", "/models"]

COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

# tini reaps cron's children; cron runs in the foreground as PID-managed process.
# nosemgrep: dockerfile.security.missing-user-entrypoint.missing-user-entrypoint -- cron and /etc/environment need root; the container only makes outbound HTTPS calls
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/docker-entrypoint.sh"]
