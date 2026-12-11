"""Run the UI: ``uv run bank-ui`` (http://localhost:8501).

Start the API first: ``uv run bank-api``.
"""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit.web import cli as streamlit_cli


def main() -> None:
    app = Path(__file__).with_name("app.py")
    sys.argv = [
        "streamlit",
        "run",
        str(app),
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
        *sys.argv[1:],  # e.g. --server.port=8502
    ]
    sys.exit(streamlit_cli.main())


if __name__ == "__main__":
    main()
