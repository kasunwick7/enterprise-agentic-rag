# The analysis sandbox: runs LLM-written Python (tools/sandbox.py). One image, two uses:
#
# * Started per run by the API (TOOLS__SANDBOX__MODE=docker, development on the host):
#     docker build -t helix-sandbox:2 infra/sandbox
# * Running as a service on a Unix socket (mode=service, the Compose stack): compose.yaml
#   overrides the user and the entrypoint to start server.py.
#
# The isolation (no network, read-only filesystem, limits, no capabilities) is set by whoever
# starts the container; this image only provides the libraries.
FROM python:3.12-slim

RUN pip install --no-cache-dir "pandas==2.3.*" "numpy==2.3.*" \
 && rm -rf /root/.cache

COPY runner.py server.py /sandbox/
RUN chmod 0444 /sandbox/*.py

USER 65534:65534
WORKDIR /tmp
ENTRYPOINT ["python", "-I", "/sandbox/runner.py"]
