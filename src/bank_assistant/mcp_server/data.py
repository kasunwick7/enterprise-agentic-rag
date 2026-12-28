"""The enterprise data store behind the MCP server: a SQLite file, generated on first use.

Everything here is fictional and deterministic (seeded), shaped to agree with the knowledge
base: transaction failures spike on the dates of the corpus's incident reports, for the
affected service, and tickets link to those incident ids. Cards carry pseudonymous customer
references and masked numbers only; no real or realistic personal data exists anywhere.

Queries use bound parameters throughout; tool arguments never become SQL text.
"""

from __future__ import annotations

import datetime as dt
import random
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from bank_assistant.logging_setup import get_logger

log = get_logger(__name__)

SERVICES: list[dict[str, Any]] = [
    {"name": "payment-gateway", "owner_team": "Payments Platform", "tier": 1},
    {"name": "instant-payments-hub", "owner_team": "Payments Platform", "tier": 1},
    {"name": "card-auth-service", "owner_team": "Cards Engineering", "tier": 1},
    {"name": "identity-service", "owner_team": "Digital Identity", "tier": 1},
    {"name": "internet-banking-web", "owner_team": "Digital Channels", "tier": 2},
    {"name": "fraud-scoring", "owner_team": "Fraud Analytics", "tier": 1},
]
CHANNELS = ("mobile", "internet", "branch", "api")

# (date, service, failure multiplier, incident id) taken from the corpus's incident reports.
# The date is the day the incident happened (its ``incident_date``), not the day the report
# was filed: live data must agree with the documents ("on 26 January the pool ran out").
INCIDENTS: list[tuple[str, str, float, str]] = [
    ("2026-01-26", "payment-gateway", 9.0, "INC-2026-0004"),
    ("2026-03-09", "instant-payments-hub", 14.0, "INC-2026-0015"),
    ("2026-04-06", "identity-service", 6.0, "INC-2026-0019"),
    ("2026-04-30", "card-auth-service", 11.0, "INC-2026-0022"),
    ("2026-06-25", "payment-gateway", 5.0, "INC-2026-0030"),
    ("2026-08-12", "instant-payments-hub", 12.0, "INC-2026-0038"),
    ("2026-09-30", "payment-gateway", 3.0, "INC-2026-0044"),
    ("2026-10-17", "internet-banking-web", 2.5, "INC-2026-0047"),
    ("2026-10-29", "payment-gateway", 7.0, "INC-2026-0051"),
]
# Bump when the generated data changes: an older database file is then rebuilt on start.
SEED_VERSION = 2
TICKET_STATUSES = ("open", "in_progress", "resolved", "closed")
CARD_STATUSES = ("active", "blocked")

_SCHEMA = """
CREATE TABLE services (
  name TEXT PRIMARY KEY, owner_team TEXT NOT NULL, tier INTEGER NOT NULL,
  status TEXT NOT NULL, availability_30d REAL NOT NULL, p95_latency_ms INTEGER NOT NULL,
  error_rate_pct REAL NOT NULL, last_incident TEXT
);
CREATE TABLE transaction_stats (
  day TEXT NOT NULL, service TEXT NOT NULL, channel TEXT NOT NULL,
  volume INTEGER NOT NULL, failed INTEGER NOT NULL, avg_amount_lkr REAL NOT NULL,
  PRIMARY KEY (day, service, channel)
);
CREATE TABLE tickets (
  ticket_id TEXT PRIMARY KEY, title TEXT NOT NULL, service TEXT NOT NULL,
  priority TEXT NOT NULL, status TEXT NOT NULL, assignee_team TEXT NOT NULL,
  opened_at TEXT NOT NULL, linked_incident TEXT
);
CREATE TABLE cards (
  card_id TEXT PRIMARY KEY, customer_ref TEXT NOT NULL, product TEXT NOT NULL,
  masked_pan TEXT NOT NULL, status TEXT NOT NULL, limit_lkr INTEGER NOT NULL
);
CREATE TABLE audit_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, actor TEXT NOT NULL,
  role TEXT NOT NULL, action TEXT NOT NULL, target TEXT NOT NULL, details TEXT NOT NULL,
  approved INTEGER NOT NULL
);
"""


def seed(conn: sqlite3.Connection, end: dt.date, days: int = 365, seed_value: int = 42) -> None:
    rng = random.Random(seed_value)  # noqa: S311 - fake data, not cryptography
    conn.executescript(_SCHEMA)
    conn.execute(f"PRAGMA user_version = {SEED_VERSION:d}")
    spikes = {(d, s): (m, inc) for d, s, m, inc in INCIDENTS}
    last_incident = {s: inc for d, s, _, inc in sorted(INCIDENTS) if d <= end.isoformat()}

    for svc in SERVICES:
        degraded = svc["name"] == "card-auth-service"  # one service to find in a health check
        conn.execute(
            "INSERT INTO services VALUES (?,?,?,?,?,?,?,?)",
            (
                svc["name"],
                svc["owner_team"],
                svc["tier"],
                "degraded" if degraded else "operational",
                round(99.2 if degraded else rng.uniform(99.85, 99.99), 3),
                rng.randint(900, 1400) if degraded else rng.randint(120, 450),
                round(1.8 if degraded else rng.uniform(0.05, 0.4), 2),
                last_incident.get(svc["name"]),
            ),
        )

    rows = []
    for offset in range(days):
        day = end - dt.timedelta(days=days - 1 - offset)
        salary_day = day.day >= 25  # month-end salary run: volumes peak
        for svc in SERVICES:
            if svc["name"] in ("identity-service", "fraud-scoring"):
                continue  # not transaction services
            for channel in CHANNELS:
                volume = int(rng.gauss(4000, 400) * (1.8 if salary_day else 1.0))
                if channel == "branch":
                    volume //= 4
                rate = rng.uniform(0.002, 0.006)
                multiplier, _ = spikes.get((day.isoformat(), svc["name"]), (1.0, None))
                failed = int(volume * min(rate * multiplier, 0.6))
                rows.append(
                    (
                        day.isoformat(),
                        svc["name"],
                        channel,
                        volume,
                        failed,
                        round(rng.uniform(8_000, 60_000), 2),
                    )
                )
    conn.executemany("INSERT INTO transaction_stats VALUES (?,?,?,?,?,?)", rows)

    tickets: list[tuple[Any, ...]] = []
    for n, (inc_day, inc_service, _, inc) in enumerate(INCIDENTS, start=1):
        team = next(s["owner_team"] for s in SERVICES if s["name"] == inc_service)
        tickets.append(
            (
                f"CHG-{2600 + n}",
                f"Post-incident action for {inc}",
                inc_service,
                "P2",
                rng.choice(("in_progress", "resolved", "closed")),
                team,
                inc_day,
                inc,
            )
        )
    for n in range(12):
        svc = rng.choice(SERVICES)
        opened = end - dt.timedelta(days=rng.randint(0, 40))
        tickets.append(
            (
                f"REQ-{5100 + n}",
                rng.choice(_TICKET_TITLES).format(svc=svc["name"]),
                svc["name"],
                rng.choice(("P2", "P3", "P3", "P4")),
                rng.choice(("open", "open", "in_progress")),
                svc["owner_team"],
                opened.isoformat(),
                None,
            )
        )
    conn.executemany("INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?)", tickets)

    cards = [
        (
            f"CARD-{10001 + n}",
            f"CUST-{rng.randint(100000, 999999)}",
            rng.choice(("Helix Classic Debit", "Helix Gold Credit", "Helix Platinum Credit")),
            f"4532 **** **** {rng.randint(1000, 9999)}",
            "active",
            rng.choice((150_000, 300_000, 750_000, 1_500_000)),
        )
        for n in range(25)
    ]
    conn.executemany("INSERT INTO cards VALUES (?,?,?,?,?,?)", cards)
    conn.commit()


_TICKET_TITLES = (
    "Increase connection pool alerting thresholds on {svc}",
    "Renew internal certificates for {svc} ahead of expiry",
    "Capacity review for month-end peak on {svc}",
    "Update runbook links for {svc}",
    "Investigate intermittent 5xx responses on {svc}",
    "Rotate service credentials for {svc}",
)


def _version(path: Path) -> int:
    with closing(sqlite3.connect(path)) as conn:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])


class EnterpriseStore:
    """Small query API over the SQLite file. One connection per call: SQLite is local and
    fast, and this keeps the store safe to use from several requests at once."""

    def __init__(self, path: Path, *, today: dt.date | None = None) -> None:
        self.path = path
        if path.exists() and _version(path) != SEED_VERSION:
            # Demo data only: rebuilding loses card blocks and audit rows made against the
            # old data, which is the point (they referred to data that no longer exists).
            log.warning("enterprise_data_rebuilt", path=str(path), seed_version=SEED_VERSION)
            path.unlink()
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            # closing(): sqlite3's own context manager commits but does not close, which on
            # Windows keeps the file locked.
            with closing(sqlite3.connect(path)) as conn, conn:
                seed(conn, today or dt.date.today())

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._conn() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    # --- reads ---------------------------------------------------------------------------------

    def services(self) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM services ORDER BY tier, name")

    def service(self, name: str) -> dict[str, Any] | None:
        rows = self._all("SELECT * FROM services WHERE name = ?", (name,))
        return rows[0] if rows else None

    def transaction_stats(
        self,
        date_from: dt.date,
        date_to: dt.date,
        service: str | None = None,
        channel: str | None = None,
    ) -> list[dict[str, Any]]:
        """Daily totals (all channels unless one is named), oldest first."""
        sql = (
            "SELECT day, service, SUM(volume) AS volume, SUM(failed) AS failed, "
            "ROUND(100.0 * SUM(failed) / SUM(volume), 3) AS failure_rate_pct "
            "FROM transaction_stats WHERE day BETWEEN ? AND ?"
        )
        params: list[Any] = [date_from.isoformat(), date_to.isoformat()]
        if service:
            sql += " AND service = ?"
            params.append(service)
        if channel:
            sql += " AND channel = ?"
            params.append(channel)
        sql += " GROUP BY day, service ORDER BY day, service"
        return self._all(sql, tuple(params))

    def tickets(
        self,
        status: str | None = None,
        service: str | None = None,
        priority: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM tickets WHERE 1=1"
        params: list[Any] = []
        for column, value in (("status", status), ("service", service), ("priority", priority)):
            if value:
                sql += f" AND {column} = ?"  # column names are fixed above, never user input
                params.append(value)
        sql += " ORDER BY opened_at DESC LIMIT ?"
        params.append(limit)
        return self._all(sql, tuple(params))

    def ticket(self, ticket_id: str) -> dict[str, Any] | None:
        rows = self._all("SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,))
        return rows[0] if rows else None

    def card(self, card_id: str) -> dict[str, Any] | None:
        rows = self._all("SELECT * FROM cards WHERE card_id = ?", (card_id,))
        return rows[0] if rows else None

    def audit_log(self, limit: int = 20) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,))

    # --- writes (admin, approved) --------------------------------------------------------------

    def set_card_status(self, card_id: str, status: str) -> None:
        with self._conn() as conn:
            conn.execute("UPDATE cards SET status = ? WHERE card_id = ?", (status, card_id))

    def set_ticket_status(self, ticket_id: str, status: str) -> None:
        with self._conn() as conn:
            conn.execute("UPDATE tickets SET status = ? WHERE ticket_id = ?", (status, ticket_id))

    def audit(
        self, actor: str, role: str, action: str, target: str, details: str, approved: bool
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO audit_log (at, actor, role, action, target, details, approved) "
                "VALUES (?,?,?,?,?,?,?)",
                (
                    dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                    actor,
                    role,
                    action,
                    target,
                    details,
                    int(approved),
                ),
            )
