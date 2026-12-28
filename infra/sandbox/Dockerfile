# The analysis sandbox: runs LLM-written Python (tools/sandbox.py). Build once:
#   docker build -t helix-sandbox:1 infra/sandbox
# The container is started with no network, a read-only filesystem, capped memory/CPU/PIDs,
# all capabilities dropped and as an unprivileged user; this image only provides the libraries.
FROM python:3.12-slim

RUN pip install --no-cache-dir "pandas==2.3.*" "numpy==2.3.*" \
 && rm -rf /root/.cache

COPY runner.py /sandbox/runner.py
RUN chmod 0444 /sandbox/runner.py

USER 65534:65534
WORKDIR /tmp
ENTRYPOINT ["python", "-I", "/sandbox/runner.py"]
