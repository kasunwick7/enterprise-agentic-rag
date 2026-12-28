"""Run the enterprise MCP server: ``uv run bank-mcp`` (http://127.0.0.1:8100/mcp).

Streamable HTTP, *stateless* (no MCP session kept between requests), with plain JSON
responses: every tool call stands alone, so the server can be restarted or scaled out without
breaking clients. It needs ``TOOLS__MCP__ACTOR_SECRET`` (written by ``bank-dev-setup``).
"""

from __future__ import annotations

import uvicorn

from bank_assistant.config import get_settings
from bank_assistant.errors import ConfigurationError
from bank_assistant.logging_setup import configure_logging, get_logger
from bank_assistant.mcp_server.data import EnterpriseStore
from bank_assistant.mcp_server.server import build_server

log = get_logger(__name__)


def main() -> None:
    settings = get_settings()
    configure_logging(settings)
    mcp = settings.tools.mcp
    if mcp.actor_secret is None:
        raise ConfigurationError("set TOOLS__MCP__ACTOR_SECRET (run `uv run bank-dev-setup`)")
    store = EnterpriseStore(mcp.db_path)
    server = build_server(store, mcp.actor_secret.get_secret_value())
    app = server.streamable_http_app(stateless_http=True, json_response=True, host=mcp.host)
    log.info("mcp_server_starting", url=f"http://{mcp.host}:{mcp.port}/mcp", db=str(mcp.db_path))
    uvicorn.run(app, host=mcp.host, port=mcp.port, log_config=None, access_log=False)


if __name__ == "__main__":
    main()
