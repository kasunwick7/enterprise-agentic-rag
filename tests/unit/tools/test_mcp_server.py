"""The enterprise MCP server: data, identity, access control, approvals, audit."""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import jwt
import pytest
from mcp.client.client import Client
from starlette.testclient import TestClient

from bank_assistant.auth.actor import META_KEY, approval_digest, sign_actor, verify_actor
from bank_assistant.auth.principal import Role
from bank_assistant.errors import AuthenticationError
from bank_assistant.mcp_server.data import INCIDENTS, EnterpriseStore
from bank_assistant.mcp_server.server import build_server
from tests.unit.graph.harness import user
from tests.unit.tools.support import SECRET, TODAY, store

ANALYST, ADMIN, VIEWER = user(Role.ANALYST), user(Role.ADMIN), user(Role.VIEWER)


def meta(role: Role = Role.ANALYST, approved: str | None = None) -> dict[str, Any]:
    return {META_KEY: sign_actor(user(role), SECRET, request_id="req-1", approved=approved)}


@pytest.fixture
def db(tmp_path: Path) -> EnterpriseStore:
    return store(tmp_path)


async def call(db: EnterpriseStore, name: str, args: dict[str, Any], m: dict[str, Any] | None):
    async with Client(build_server(db, SECRET)) as client:
        return await client.call_tool(name, args, meta=m)  # type: ignore[arg-type]


# --- data ----------------------------------------------------------------------------------------


def test_data_is_deterministic_and_matches_the_corpus(tmp_path: Path) -> None:
    a = EnterpriseStore(tmp_path / "a.sqlite", today=TODAY)
    b = EnterpriseStore(tmp_path / "b.sqlite", today=TODAY)
    assert a.services() == b.services()
    assert a.tickets(limit=50) == b.tickets(limit=50)
    # Failures spike on the incident dates of the knowledge base, for the affected service.
    rows = a.transaction_stats(
        TODAY.replace(month=1, day=25), TODAY.replace(month=1, day=27), "payment-gateway"
    )
    rates = {r["day"]: r["failure_rate_pct"] for r in rows}
    assert rates["2026-01-26"] > 4 * max(rates["2026-01-25"], rates["2026-01-27"])
    linked = {t["linked_incident"] for t in a.tickets(limit=50)}
    assert {inc for *_, inc in INCIDENTS} <= linked


def test_cards_hold_no_real_personal_data(db: EnterpriseStore) -> None:
    card = db.card("CARD-10001")
    assert card is not None
    assert card["customer_ref"].startswith("CUST-")
    assert "****" in card["masked_pan"]


# --- identity ------------------------------------------------------------------------------------


def test_actor_tokens_are_verified() -> None:
    token = sign_actor(ANALYST, SECRET, request_id="r")
    actor = verify_actor(token, SECRET)
    assert (actor.user_id, actor.role, actor.request_id) == (ANALYST.user_id, Role.ANALYST, "r")
    with pytest.raises(AuthenticationError):
        verify_actor(token, "another-secret-0123456789abcdef0123")
    expired = sign_actor(ANALYST, SECRET, request_id="r", ttl_s=-60)
    with pytest.raises(AuthenticationError):
        verify_actor(expired, SECRET)
    # The audience matters: a token minted for something else is refused.
    other = jwt.encode(
        {"sub": "x", "role": "admin", "aud": "helix-api", "iss": "helix-assistant",
         "iat": int(time.time()), "exp": int(time.time()) + 60},
        SECRET,
        algorithm="HS256",
    )  # fmt: skip
    with pytest.raises(AuthenticationError):
        verify_actor(other, SECRET)


async def test_tools_refuse_calls_without_a_valid_actor(db: EnterpriseStore) -> None:
    result = await call(db, "list_services", {}, None)
    assert result.is_error
    assert "unauthenticated" in result.content[0].text  # type: ignore[union-attr]
    forged = {META_KEY: sign_actor(ADMIN, "not-the-shared-secret-0123456789ab", request_id="r")}
    result = await call(db, "list_services", {}, forged)
    assert result.is_error


async def test_the_server_enforces_roles_itself(db: EnterpriseStore) -> None:
    ok = await call(db, "list_services", {}, meta(Role.ANALYST))
    assert not ok.is_error
    for role in (Role.VIEWER, Role.ANALYST):
        result = await call(db, "get_card", {"card_id": "CARD-10001"}, meta(role))
        assert result.is_error
        assert "forbidden" in result.content[0].text  # type: ignore[union-attr]
    viewer = await call(db, "list_services", {}, meta(Role.VIEWER))
    assert viewer.is_error


async def test_transaction_stats_validates_ranges(db: EnterpriseStore) -> None:
    good = await call(
        db,
        "get_transaction_stats",
        {"date_from": "2026-01-24", "date_to": "2026-01-31", "service": "payment-gateway"},
        meta(),
    )
    assert not good.is_error
    totals = good.structured_content["totals"]  # type: ignore[index]
    assert totals["worst_day"]["day"] == "2026-01-26"
    too_long = await call(
        db, "get_transaction_stats", {"date_from": "2026-01-01", "date_to": "2026-06-30"}, meta()
    )
    assert too_long.is_error
    bad_service = await call(
        db,
        "get_transaction_stats",
        {"date_from": "2026-01-01", "date_to": "2026-01-02", "service": "x; DROP TABLE cards"},
        meta(),
    )
    assert bad_service.is_error  # rejected by the schema, long before any SQL


# --- approvals and audit -------------------------------------------------------------------------


async def test_writes_need_an_approval_bound_to_their_arguments(db: EnterpriseStore) -> None:
    args = {"card_id": "CARD-10003", "reason": "suspected fraud"}
    no_approval = await call(db, "block_card", args, meta(Role.ADMIN))
    assert no_approval.is_error
    other_card = await call(
        db,
        "block_card",
        {**args, "card_id": "CARD-10004"},
        meta(Role.ADMIN, approved=approval_digest("block_card", args)),
    )
    assert other_card.is_error
    assert db.card("CARD-10004")["status"] == "active"  # type: ignore[index]

    done = await call(db, "block_card", args, meta(Role.ADMIN, approval_digest("block_card", args)))
    assert not done.is_error
    assert db.card("CARD-10003")["status"] == "blocked"  # type: ignore[index]
    # An analyst holding a (stolen) approval digest is still not an administrator.
    analyst = await call(
        db, "block_card", args, meta(Role.ANALYST, approval_digest("block_card", args))
    )
    assert analyst.is_error

    audit = db.audit_log()
    assert [(a["target"], a["approved"]) for a in audit] == [
        ("CARD-10003", 1),
        ("CARD-10004", 0),
        ("CARD-10003", 0),
    ]
    assert {a["actor"] for a in audit} == {ADMIN.user_id}


async def test_update_ticket_status(db: EnterpriseStore) -> None:
    args = {"ticket_id": "CHG-2601", "status": "closed", "note": "verified fixed"}
    result = await call(
        db,
        "update_ticket_status",
        args,
        meta(Role.ADMIN, approval_digest("update_ticket_status", args)),
    )
    assert not result.is_error
    assert db.ticket("CHG-2601")["status"] == "closed"  # type: ignore[index]


async def test_tools_declare_read_only_or_destructive(db: EnterpriseStore) -> None:
    async with Client(build_server(db, SECRET)) as client:
        listed = await client.list_tools()
    hints = {t.name: t.annotations.read_only_hint for t in listed.tools if t.annotations}
    assert hints["block_card"] is False
    assert hints["update_ticket_status"] is False
    assert all(v for k, v in hints.items() if k not in ("block_card", "update_ticket_status"))


def test_a_database_from_an_older_seed_is_rebuilt(tmp_path: Path) -> None:
    path = tmp_path / "old.sqlite"
    store = EnterpriseStore(path, today=TODAY)
    store.set_card_status("CARD-10001", "blocked")
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA user_version = 1")
    rebuilt = EnterpriseStore(path, today=TODAY)
    card = rebuilt.card("CARD-10001")
    assert card is not None
    assert card["status"] == "active"  # fresh data
    EnterpriseStore(path, today=TODAY)  # current version: kept as is


def test_health_needs_no_token_and_tells_nothing(db: EnterpriseStore) -> None:
    with TestClient(build_server(db, SECRET).streamable_http_app(stateless_http=True)) as http:
        response = http.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
