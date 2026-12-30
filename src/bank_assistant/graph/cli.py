"""Chat with the assistant in the terminal (development tool until the web UI exists).

    uv run bank-chat --role analyst
    uv run bank-chat --role viewer --thread demo-1 --quiet

Commands: /new (new thread), /thread (show id), /exit.
The user is a local development identity; real authentication arrives in Phase 5.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid

from bank_assistant import aio
from bank_assistant.auth.principal import Principal, Role
from bank_assistant.config import get_settings
from bank_assistant.errors import AppError
from bank_assistant.graph.assistant import open_assistant
from bank_assistant.graph.events import ActivityEvent
from bank_assistant.graph.service import ChatService, ErrorEvent, FinalEvent, TokenEvent
from bank_assistant.logging_setup import configure_logging


def _new_thread() -> str:
    return f"cli-{uuid.uuid4().hex[:8]}"


async def _turn(
    service: ChatService, principal: Principal, thread: str, text: str, quiet: bool
) -> None:
    streaming = False  # cursor is mid-line in the streamed answer
    answered = False  # some answer text was printed
    async for event in service.stream_turn(principal, thread, text):
        if isinstance(event, ActivityEvent):
            if not quiet:
                if streaming:  # finish the streamed answer's line first
                    print()
                    streaming = False
                print(f"  · [{event.node}] {event.message}", flush=True)
        elif isinstance(event, TokenEvent):
            if not answered:
                print("\nassistant> ", end="", flush=True)
                answered = True
            streaming = True
            print(event.text, end="", flush=True)
        elif isinstance(event, FinalEvent):
            if not answered:  # nothing was streamed (e.g. fallback answer): print it whole
                print(f"\nassistant> {event.message}")
            print()
            for c in event.answer.citations:
                print(f"  [{c.marker}] {c.doc_id} - {c.title} ({c.section}, p.{c.pages})")
            for note in event.answer.notes:
                print(f"  ! {note}")
            if event.answer.unknown_markers:
                print(f"  ! cited sources that do not exist: {event.answer.unknown_markers}")
            print()
        elif isinstance(event, ErrorEvent):
            print(f"\n  error ({event.code}): {event.message}\n")


async def _repl(principal: Principal, thread: str, quiet: bool) -> None:
    settings = get_settings()
    async with open_assistant(settings) as service:
        print(
            f"{settings.bank_name} assistant - {principal.name} ({principal.role.value}, "
            f"clearance {principal.clearance.value}). Thread {thread}. /exit to quit.\n"
        )
        while True:
            try:
                text = (await asyncio.to_thread(input, "you> ")).strip()
            except EOFError:
                return
            if not text:
                continue
            if text in ("/exit", "/quit"):
                return
            if text == "/new":
                thread = _new_thread()
                print(f"new thread {thread}\n")
                continue
            if text == "/thread":
                print(f"thread {thread}\n")
                continue
            try:
                await _turn(service, principal, thread, text, quiet)
            except AppError as exc:
                print(f"  error ({exc.code}): {exc.user_message}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chat with the assistant.")
    parser.add_argument("--role", default="analyst", choices=[r.value for r in Role])
    parser.add_argument("--user", default=None, help="user id (default: dev-<role>)")
    parser.add_argument("--thread", default=None)
    parser.add_argument("--quiet", action="store_true", help="hide agent activity")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.model_copy(update={"log_level": "WARNING"}))
    role = Role(args.role)
    user_id = args.user or f"dev-{role.value}"
    principal = Principal(user_id=user_id, username=user_id, role=role, display_name=user_id)
    try:
        aio.run(_repl(principal, args.thread or _new_thread(), args.quiet))
    except AppError as exc:
        print(f"error: {exc.code}: {exc.detail}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
