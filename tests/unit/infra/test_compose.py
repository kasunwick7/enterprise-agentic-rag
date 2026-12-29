"""The Compose file and the images keep their security promises (ADR 014).

These are easy to undo by accident in a one-line edit, and nothing would look broken.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

from bank_assistant.devtools import setup

ROOT = Path(__file__).resolve().parents[3]
COMPOSE = yaml.safe_load((ROOT / "infra" / "compose.yaml").read_text(encoding="utf-8"))
SERVICES: dict[str, dict[str, Any]] = COMPOSE["services"]
OURS = ["ingest", "mcp", "sandbox", "api", "ui"]


def test_every_port_is_bound_to_loopback() -> None:
    ports = [p for s in SERVICES.values() for p in s.get("ports", [])]
    assert ports
    assert all(str(p).startswith("127.0.0.1:") for p in ports)


@pytest.mark.parametrize("name", OURS)
def test_our_containers_are_locked_down(name: str) -> None:
    service = SERVICES[name]
    assert service["read_only"] is True
    assert service["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in service["security_opt"]
    assert not service.get("privileged")


def test_nothing_holds_the_docker_socket() -> None:
    assert "docker.sock" not in str(SERVICES)


def test_the_sandbox_has_no_network_and_no_secrets() -> None:
    sandbox = SERVICES["sandbox"]
    assert sandbox["network_mode"] == "none"
    assert not {"networks", "ports", "environment", "env_file", "secrets"} & set(sandbox)
    assert set(sandbox["cap_add"]) == {"SETUID", "SETGID", "KILL"}
    assert sandbox["mem_limit"]
    assert sandbox["pids_limit"]


def test_provider_keys_reach_only_the_services_that_call_providers() -> None:
    assert {n for n, s in SERVICES.items() if s.get("env_file")} == {"api", "ingest"}


def test_the_mcp_server_has_no_way_out() -> None:
    assert SERVICES["mcp"]["networks"] == ["tools"]
    assert COMPOSE["networks"]["tools"]["internal"] is True


def test_the_ui_cannot_reach_the_databases() -> None:
    assert SERVICES["ui"]["networks"] == ["front"]
    for name in ("postgres", "redis"):
        assert "front" not in SERVICES[name]["networks"]


def test_the_build_context_is_an_allow_list() -> None:
    lines = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    rules = [line for line in lines if line and not line.startswith("#")]
    assert rules[0] == "*"
    assert not [r for r in rules if r.startswith("!") and ("env" in r or "secret" in r)]


def test_setup_writes_ui_secrets_for_the_host_and_the_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    setup.main([])
    host = tomllib.loads(setup.STREAMLIT_SECRETS.read_text())["auth"]
    container = tomllib.loads(setup.UI_CONTAINER_SECRETS.read_text())["auth"]
    assert host["server_metadata_url"].startswith("http://localhost:8080/")
    assert container["server_metadata_url"].startswith("http://keycloak:8080/")
    # The browser comes back to the same address, with the same client, either way.
    assert container["redirect_uri"] == host["redirect_uri"]
    assert container["client_secret"] == host["client_secret"]
    assert container["cookie_secret"] != host["cookie_secret"]

    env = setup.INFRA_ENV.read_text()
    setup.main([])  # running it again must not rotate anything
    assert setup.INFRA_ENV.read_text() == env
