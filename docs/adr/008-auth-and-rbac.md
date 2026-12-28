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

## As built (Phase 5)
- **The API validates tokens locally** (`auth/keycloak.py`, PyJWT). It checks the signature
  against cached JWKS keys, then `iss`, `aud=helix-api`, `typ=Bearer` (ID tokens are refused),
  `exp/iat` with 30 s leeway, and an algorithm allow-list (RS256), so `alg: none` and
  HS256-with-the-public-key tokens fail before verification. Keycloak is not called per
  request.
- **Key rotation and outages.** An unknown `kid` triggers a JWKS refresh, at most every 30 s,
  so forged key ids can't flood Keycloak. If Keycloak is down, keys already cached keep working;
  with no keys at all the API answers 503, not 401.
- **Roles → principal.** Realm roles `viewer/analyst/admin`; the highest one wins. A user who
  signs in but holds none of them gets **403** (demo user `noah.perera`). The `department` user
  attribute (declared in Keycloak's user profile, editable by admins only) becomes a claim.
- **UI login** is Streamlit's `st.login()`: authorization code flow with **PKCE (S256, enforced
  by Keycloak)** on the confidential client `helix-ui`. Tokens live in Streamlit's signed
  HTTP-only cookie; the access token (15 min) is forwarded to the API. Sign-out ends the
  Keycloak session too (OIDC end-session with `id_token_hint`). An expired token shows "sign in
  again", which is usually one click while the Keycloak session (30 min idle) is alive.
- **Realm hardening:** brute-force lockout, no self-registration, password policy, `sslRequired:
  external`, redirect URIs pinned to the UI.
- `helix-dev-cli` is a **dev-only** public client with the password grant, used for scripted
  tests. OAuth 2.1 removes this grant; never enable it in a real deployment.
- Route guard `require(Permission.X)` in `api/deps.py`; chat routes require `chat`.

## Consequences
- Keycloak adds a container and realm configuration; the static provider keeps tests fast.
- Policy changes are code changes, so they are reviewed and versioned.

## As built (Phase 6)
- Tool RBAC is enforced **three** times, not two: the planner and tool agent only see the
  role's tools, the executor re-checks against the `Principal`, and the MCP server checks a
  signed actor token itself. See [ADR 012](012-tools-sandbox-approval.md).
