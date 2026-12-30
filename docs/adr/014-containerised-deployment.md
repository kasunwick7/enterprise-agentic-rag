# ADR 014 — Containerised deployment

## Context
Until Phase 10 only Postgres, Redis and Keycloak ran in Docker; the API, the UI and the MCP server
ran on the host. The whole system should start with one command, and splitting it into containers
should also make it safer: each part gets only the secrets and the network it needs.

One thing does not carry over. On the host, the API starts a throwaway container per analysis run
(ADR 012). From inside a container that needs the Docker socket, and whoever holds that socket
owns the host. The API is the process that reads untrusted documents and runs an LLM.

## Decision

### One Compose file, two ways to run
`docker compose -f infra/compose.yaml up` starts the three infrastructure services, for working on
the code with `uv run`. Adding `--profile app` starts everything. One file, so the two cannot
drift apart.

### One application image
API, UI, MCP server and ingestion are the same image with a different command (`infra/app/Dockerfile`):
one build, one set of locked versions, one thing to scan. It is built in two stages: uv installs
exactly `uv.lock` in the first; the second has no compiler, no uv and no root. All LLM provider
packages are included, so switching provider stays a configuration change. `.dockerignore` is an
**allow-list**: a new secret file cannot reach an image because somebody forgot to exclude it.

### The sandbox is a service without a network
`infra/sandbox/server.py` waits for code on a **Unix socket** in a volume shared with the API.
The container has `network_mode: none`: there is no address to connect to, in or out.

- Every run is a new process under its own user (one per parallel slot), which belongs to no group
  and can write nowhere: read-only filesystem, no `/dev/shm`, file size limit 0.
- Address space, CPU seconds, processes and open files are limited per run; the container is
  limited to 768 MB and 96 processes. When memory runs out, the kernel kills the run, not the
  server.
- After every run the server kills everything that user still has running. If that fails, the
  server exits, which ends the whole container.
- The server is root inside the container with three capabilities (`SETUID`, `SETGID`, `KILL`):
  exactly what switching to another user and killing it needs.
- Its folder and socket are closed to the users that run code, so a run cannot ask for another run.

`TOOLS__SANDBOX__MODE` selects the adapter: `docker` (host), `service` (Compose), `local`.
`tests/integration/test_live_sandbox_service.py` breaks out of the Python restrictions on purpose
and attacks the container from there.

### Networks follow the trust boundaries
| Network | Members | Why |
|---|---|---|
| `front` | ui, api, keycloak, ingest | the UI reaches the API and sign-in, not the databases |
| `data` | api, keycloak, postgres, redis | |
| `tools` | api, mcp | `internal`: the MCP server has no route to the internet |
| none | sandbox | |

Ports are published on 127.0.0.1 only. The MCP server's port is not published at all.
`tests/unit/infra/test_compose.py` checks these rules, because undoing one in a later edit would
break nothing visible.

### Sign-in with two addresses for Keycloak
The browser knows Keycloak as `localhost:8080`, containers as `keycloak:8080`. Tokens must carry
one issuer, so `KC_HOSTNAME` fixes it to the browser's address. The UI's server reads the discovery
document from the internal address, where `KC_HOSTNAME_BACKCHANNEL_DYNAMIC` makes the token and key
endpoints internal while the login page stays external. The API checks the public issuer and
fetches keys internally.

### Start-up order
The API waits for Postgres (nothing works without it) and for ingestion to finish. It does not wait
for Redis, Keycloak, MCP or the sandbox to be healthy: it degrades without them (ADR 010), and a
start-up that needs everything turns a small outage into a full one.

Ingestion is a job that runs on every start. `bank-ingest --if-changed` compares fingerprints on
disk and exits without calling any API when nothing changed, so a restart costs no quota and works
while Pinecone is down.

Health checks are liveness only. `/health/ready` reports dependencies, but restarting a container
because Pinecone is down would fix nothing.

## Alternatives
- *Mounting the Docker socket* (or a filtering proxy in front of it): keeps one container per run,
  but gives the API a way to the host. A proxy that allows "create container" allows mounting `/`.
- *A sandbox service on a TCP port*: simpler to reach, but then the container has a network, and
  escaped code can talk to the API.
- *gVisor or Firecracker*: the stronger answer for hostile multi-tenant code. Not available on
  Docker Desktop without extra setup; it would slot in under the same adapter.
- *Kubernetes manifests*: more to run and nothing more to learn here. The pieces map directly:
  network policies, a job for ingestion, probes as above.

## Consequences
- Runs share one container and one kernel instead of getting a fresh container each. Separate
  users, no writable place and the kill after each run replace that; a kernel exploit would defeat
  either design.
- Analysis is faster: about 0.1 s for simple code and 0.6 s with pandas, against 0.5–2 s for
  starting a container.
- The first start embeds the 46 documents into Pinecone. The parsed documents live in a volume, so
  `down -v` means doing it again.
- The image is about 1.5 GB, mostly Python packages.
- This is a single-host setup. For production: a real certificate and hostname, Keycloak in
  production mode, managed Postgres and Redis, secrets from a vault instead of `.env` files.
