# ADR 008 — Authentication and RBAC

## Context
Three roles (viewer, analyst, administrator) get different tools and data. The agent must not be
able to bypass authorization, even under prompt injection.

## Decision
- **Keycloak** (OpenID Connect) issues JWTs. The API validates signature, issuer, audience and
  expiry against Keycloak's published keys (JWKS). The realm, clients, roles and demo users are
  imported from a JSON file at container start.
- An `AuthProvider` port has two adapters: Keycloak (real) and static users (tests and offline
  development).
- **One policy file** maps role → allowed tools + maximum data classification:

  | Role    | Tools                                        | Max classification |
  |---------|----------------------------------------------|--------------------|
  | viewer  | chat, knowledge_search                       | internal           |
  | analyst | + python_analysis, MCP tools                 | confidential       |
  | admin   | all tools, incl. admin tools                 | restricted         |

- **Enforced twice:** (1) the LLM is only shown the tools the role allows; (2) the tool executor
  re-checks the policy before running. Retrieval only queries namespaces within clearance.
- The principal travels in the LangGraph runtime context, never in LLM-writable state (ADR 004).

## Consequences
- Keycloak adds a container and realm configuration; the static provider keeps tests fast.
- Policy changes are code changes, so they are reviewed and versioned.
