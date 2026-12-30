"""Helix Assist: the Streamlit chat with a live agent activity panel.

Run with ``uv run bank-ui`` (the API must be running: ``uv run bank-api``).

Sign-in depends on ``AUTH__PROVIDER``: demo users (static) or Keycloak, where ``st.login()``
runs the OIDC authorization-code flow with PKCE and Streamlit keeps the tokens in a signed,
HTTP-only cookie. The app forwards the access token to the API, which validates it itself.

Streamlit re-runs this whole script on every interaction; anything that must survive a
re-run lives in ``st.session_state``. While an answer streams, this script run is busy: if the
user sends another message, Streamlit stops the run, the HTTP stream closes, and the API
cancels the abandoned turn.

Human in the loop: when a turn ends with an ``approval`` event, the conversation is paused.
The app shows an approval card instead of the chat input; Approve or Reject streams the rest
of the same turn from ``/v1/threads/{id}/approval``. The card comes back after a reload,
because the pending action is part of the thread the API returns.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

import streamlit as st

from bank_assistant.config import get_settings
from bank_assistant.ui import render
from bank_assistant.ui.activity import ActivityPanel
from bank_assistant.ui.client import ApiClient, ApiError

settings = get_settings()
SSO = settings.auth.provider == "keycloak"
st.set_page_config(page_title="Helix Assist", page_icon=":material/account_balance:", layout="wide")


@st.cache_resource
def _client() -> ApiClient:
    return ApiClient(settings.ui.api_base_url, settings.ui.request_timeout_s)


ss = st.session_state
client: ApiClient = ss.get("client_override") or _client()  # tests inject a fake client


def _new_thread_id() -> str:
    return f"c-{uuid.uuid4().hex[:10]}"


for key, default in (
    ("token", None),
    ("me", None),
    ("thread_id", None),
    ("messages", []),
    ("panel", None),
    ("threads", {}),
    ("expired", False),
    ("notes", None),  # what the assistant remembers about the user; None = fetch again
    ("ratings", {}),  # answer id -> rating already sent in this session
    ("pending", None),  # the action the conversation is paused on, from the API
):
    ss.setdefault(key, default)
if ss.thread_id is None:
    ss.thread_id = _new_thread_id()


def _sso_token() -> str | None:
    """The Keycloak access token of the signed-in user, read fresh on every run."""
    if not st.user.is_logged_in:
        return None
    token = st.user.tokens.get("access")
    return str(token) if token else None


def _api_failed(exc: ApiError) -> str:
    """Remember an expired session (401) so the page can offer to sign in again."""
    if exc.status == 401:
        ss.expired = True
    return exc.message


def _sign_out() -> None:
    for key in ("token", "me", "panel", "notes"):
        ss[key] = None
    ss.messages, ss.threads, ss.ratings, ss.expired = [], {}, {}, False
    if SSO and st.user.is_logged_in:
        st.logout()  # ends the Keycloak session too (OIDC end-session), then reloads
    st.rerun()


if SSO:
    ss.token = _sso_token()


def _reset_conversation(thread_id: str | None = None) -> None:
    ss.thread_id = thread_id or _new_thread_id()
    ss.messages = []
    ss.panel = None
    ss.pending = None


def _load_history() -> None:
    try:
        thread = client.thread(ss.token, ss.thread_id)
    except ApiError as exc:
        _api_failed(exc)
        thread = {"messages": []}
    history = thread.get("messages", [])
    ss.pending = thread.get("pending_action")
    ss.messages = [
        {
            "role": m["role"],
            "content": m["content"],
            "id": m.get("id"),
            "citations": [
                {"marker": s.get("marker"), "doc_id": s.get("doc_id"), "title": s.get("title")}
                for s in m.get("sources", [])
            ],
        }
        for m in history
    ]
    ss.panel = None


def _citations(answer: dict[str, Any]) -> list[dict[str, Any]]:
    """Document citations, then tool results cited as [T1], in one source list."""
    tools = [
        {"marker": c["marker"], "doc_id": c["tool"], "title": c["title"], "tool": True}
        for c in answer.get("tool_citations", [])
    ]
    return [*answer.get("citations", []), *tools]


def _stream_turn(events: Iterator[dict[str, Any]], answer_slot: Any, panel_slot: Any) -> None:
    """Consume one turn's events: draft tokens, the live panel, then the outcome."""
    panel = ActivityPanel(state="running")
    if ss.panel and ss.pending:  # resuming: continue the paused turn's panel
        panel = ActivityPanel.from_snapshot(ss.panel)
        panel.state = "running"
    draft = ""
    final: dict[str, Any] | None = None
    approval: dict[str, Any] | None = None
    failure: str | None = None
    try:
        for event in events:
            panel.apply(event)
            if (event.get("data") or {}).get("reset_draft"):
                # The output guard rejected the draft; a rewrite streams next (ADR 009).
                draft = ""
                answer_slot.markdown(":material/autorenew: *Rewriting the answer…*")
            if event["event"] == "token":
                draft += event["text"]
                answer_slot.markdown(render.safe(draft) + " ▌")
                continue
            if event["event"] == "final":
                final = event
            elif event["event"] == "approval":
                approval = event
            elif event["event"] == "error":
                failure = event["message"]
            with panel_slot.container():
                render.activity_panel(panel)
    except ApiError as exc:
        failure = _api_failed(exc)
        panel.apply({"event": "error", "message": exc.message})

    ss.pending = None
    if approval is not None:
        ss.pending = {**approval["action"], "expires_at": approval.get("expires_at")}
    elif final is not None:
        answer = final["answer"]
        ss.messages.append(
            {
                "role": "assistant",
                "id": final.get("answer_id"),
                "content": final["message"],  # authoritative; the draft may differ (ADR 009)
                "citations": _citations(answer),
                "notes": answer.get("notes", []),
                "unknown_markers": answer.get("unknown_markers", []),
                "validation": answer.get("validation"),
            }
        )
    else:
        ss.messages.append(
            {"role": "assistant", "content": failure or "No answer was produced.", "error": True}
        )
    ss.panel = panel.snapshot()
    ss.notes = None  # the turn may have changed them


def _send_rating(
    answer_id: str, rating: str, reasons: list[str] | None = None, comment: str = ""
) -> bool:
    try:
        client.rate(ss.token, ss.thread_id, answer_id, rating, reasons, comment)
    except ApiError as exc:
        st.toast(_api_failed(exc), icon=":material/error:")
        return False
    ss.ratings[answer_id] = rating
    ss.notes = None  # "too long" becomes a saved preference
    st.toast("Thanks, your feedback was saved.", icon=":material/check:")
    return True


def _rating(message: dict[str, Any]) -> None:
    """Thumbs under an answer; a thumbs down asks what was wrong."""
    answer_id = message.get("id")
    if not answer_id:
        return
    picked = st.feedback("thumbs", key=f"rate-{answer_id}")
    if picked is None:
        return
    rating = "up" if picked == 1 else "down"
    if ss.ratings.get(answer_id) != rating:
        _send_rating(answer_id, rating)
    if rating == "down":
        with st.form(f"why-{answer_id}", border=True):
            reasons = st.pills(
                "What was wrong?",
                list(render.FEEDBACK_REASONS),
                selection_mode="multi",
                format_func=lambda r: render.FEEDBACK_REASONS.get(r, r),
            )
            comment = st.text_input("Details (optional)", max_chars=500)
            if st.form_submit_button("Send details") and _send_rating(
                answer_id, "down", list(reasons or []), comment
            ):
                st.rerun()  # the sidebar is drawn already: show the new note at once


# --- sign in -----------------------------------------------------------------------------------


def _sso_sign_in() -> None:
    """Keycloak: the login itself happens on Keycloak's pages; back here, ask the API who
    the token belongs to (it may be valid but carry no assistant role: 403)."""
    if not st.user.is_logged_in:
        st.write("Sign in with your Helix Commercial Bank account.")
        if st.button("Sign in with Helix SSO", type="primary", icon=":material/login:"):
            st.login()
        return
    try:
        ss.me = client.me(ss.token or "")
    except ApiError as exc:
        st.error(exc.message, icon=":material/block:")
        if st.button("Sign out", icon=":material/logout:"):
            _sign_out()
        return
    ss.expired = False
    _load_history()
    st.rerun()


def _sign_in_page() -> None:
    st.title(":material/account_balance: Helix Assist")
    st.caption(f"{settings.bank_name} · internal knowledge assistant")
    with st.container(border=True):
        st.markdown("#### Sign in")
        if SSO:
            _sso_sign_in()
            return
        token = ""
        if settings.auth.provider == "static":
            users = settings.auth.static_users
            labels = [f"{u.display_name} — {u.role}" for u in users]
            choice = st.selectbox("Demo user", labels, help="Development identities (ADR 008)")
            token = users[labels.index(choice)].token.get_secret_value() if choice else ""
            with st.expander("Use an access token instead"):
                token = st.text_input("Access token", type="password") or token
        else:
            token = st.text_input("Access token", type="password")
        if st.button("Sign in", type="primary", icon=":material/login:"):
            try:
                ss.me = client.me(token)
            except ApiError as exc:
                st.error(exc.message)
                return
            ss.token = token
            _load_history()
            st.rerun()


if not ss.me:
    _sign_in_page()
    st.stop()

me: dict[str, Any] = ss.me


def _notes_panel() -> None:
    """What the assistant remembers about the user, and the controls to forget it."""
    if ss.notes is None:
        try:
            ss.notes = client.memories(ss.token)
        except ApiError as exc:
            st.caption(f":orange[Saved notes: {render.safe(_api_failed(exc))}]")
            return
    if not ss.notes["enabled"]:
        return
    notes = ss.notes["memories"]
    with st.expander(f"What I remember ({len(notes)})", icon=":material/psychology:"):
        if not notes:
            st.caption(
                "Nothing yet. Tell me how you like your answers or what you work on, for "
                'example "I prefer bullet points", and I will use it in later conversations.'
            )
            return
        for note in notes:
            text, button = st.columns([5, 1])
            text.caption(render.safe(note["text"]))
            if button.button(
                "",
                key=f"forget-{note['id']}",
                icon=":material/close:",
                help="Forget this",
                type="tertiary",
            ):
                _forget(note["id"])
        if st.button("Forget everything", icon=":material/delete_sweep:", key="forget-all"):
            _forget(None)


def _forget(note_id: str | None) -> None:
    try:
        client.forget(ss.token, note_id)
    except ApiError as exc:
        st.error(_api_failed(exc))
        return
    ss.notes = None
    st.rerun()


def _reviews_panel() -> None:
    """Operators only: how answers are rated, and what the bad ones have in common."""
    with st.expander("Answer feedback", icon=":material/thumbs_up_down:"):
        if not st.toggle("Show ratings", key="show-ratings"):  # fetched only when asked for
            return
        try:
            summary = client.feedback_summary(ss.token)
        except ApiError as exc:
            st.caption(f":red[{_api_failed(exc)}]")
            return
        if not summary["total"]:
            st.caption("No ratings yet.")
            return
        st.metric(
            "Satisfaction",
            f"{summary['satisfaction']:.0%}",
            help=f"{summary['up']} up, {summary['down']} down",
        )
        for reason, count in summary["reasons"].items():
            st.caption(f"{render.FEEDBACK_REASONS.get(reason, reason)}: {count}")
        if summary["documents"]:
            listed = ", ".join(f"{doc} ({n})" for doc, n in summary["documents"].items())
            st.caption("Cited in answers rated down: " + render.safe(listed))
        for r in summary["recent_down"][:5]:
            st.markdown(f":red[:material/thumb_down:] {render.safe(r['question'][:160])}")
            if r["comment"]:
                st.caption(render.safe(r["comment"]))


def _drills_panel() -> None:
    """Operators only: inject faults and watch the breakers (dev/test; ADR 010)."""
    try:
        status = client.resilience(ss.token)
    except ApiError as exc:
        st.caption(f":red[{_api_failed(exc)}]")
        return
    active = [f for f in status["faults"].split(",") if f]
    with st.expander(
        f"Resilience drills ({len(active)} active)" if active else "Resilience drills",
        icon=":material/science:",
        expanded=bool(active),
    ):
        for b in status["breakers"]:
            if b["state"] != "closed" or b["total_failures"]:
                icon = {
                    "open": ":red[:material/power_off:]",
                    "half_open": ":orange[:material/sync:]",
                }
                mark = icon.get(b["state"], ":green[:material/power:]")
                st.caption(
                    f"{mark} {render.safe(b['label'])}: {b['state'].replace('_', ' ')} · "
                    f"{b['total_failures']} failures, {b['rejected']} skipped"
                )
        if not status["fault_injection_allowed"]:
            st.caption("Fault injection is disabled in production.")
            return
        catalog: dict[str, str] = status["catalog"]
        options = list(dict.fromkeys([*catalog, *active]))
        picked = st.multiselect(
            "Inject faults",
            options,
            default=active,
            format_func=lambda f: f,
            help="Each fault makes that dependency fail on purpose, through the real timeouts, "
            "breakers and fallbacks.\n\n" + "\n".join(f"- `{k}`: {v}" for k, v in catalog.items()),
        )
        for fault in picked:
            if fault in catalog:
                st.caption(f"`{fault}`: {catalog[fault]}")
        left, right = st.columns(2)
        if left.button("Apply", icon=":material/bolt:", use_container_width=True):
            try:
                client.set_faults(ss.token, ",".join(picked))
            except ApiError as exc:
                st.error(_api_failed(exc))
            else:
                st.rerun()
        if right.button("Reset", icon=":material/restart_alt:", use_container_width=True):
            client.clear_faults(ss.token)
            client.reset_breakers(ss.token)
            st.rerun()


# --- sidebar -----------------------------------------------------------------------------------

with st.sidebar:
    st.markdown(f"### {me['display_name']}")
    st.badge(me["role"], color="blue", icon=":material/badge:")
    st.caption(f"Clearance: **{me['clearance']}**")
    st.caption("Can use: " + ", ".join(me["permissions"]))
    st.divider()
    if st.button("New conversation", icon=":material/add_comment:", use_container_width=True):
        _reset_conversation()
        st.rerun()
    if ss.threads:
        ids = list(ss.threads)
        current = ids.index(ss.thread_id) if ss.thread_id in ids else None
        titles = dict(ss.threads)  # bound now: the label function may run outside the script
        picked = st.selectbox(
            "Conversations", ids, index=current, format_func=lambda t: titles.get(t, t)
        )
        if picked and picked != ss.thread_id:
            ss.thread_id = picked
            _load_history()
            st.rerun()
    if ss.messages and st.button(
        "Delete this conversation", icon=":material/delete:", use_container_width=True
    ):
        try:
            client.delete_thread(ss.token, ss.thread_id)
        except ApiError as exc:
            st.error(_api_failed(exc))
        else:
            ss.threads.pop(ss.thread_id, None)
            _reset_conversation()
            st.rerun()
    _notes_panel()
    if "operate" in me["permissions"]:
        _reviews_panel()
        _drills_panel()
    st.divider()
    health = client.health()
    status = health.get("status", "unknown")
    color = {"ok": "green", "degraded": "orange"}.get(status, "red")
    st.caption(f"Service: :{color}[{status}] · thread `{ss.thread_id}`")
    for name, state in (health.get("circuits") or {}).items():
        st.caption(f":orange[:material/power_off: {render.safe(name)}: {state.replace('_', ' ')}]")
    if st.button("Sign out", icon=":material/logout:", use_container_width=True):
        _sign_out()

# --- main layout -------------------------------------------------------------------------------

st.markdown("### :material/account_balance: Helix Assist")
st.caption(
    f"{settings.bank_name} · ask about policies, architecture, runbooks, incidents, product "
    "specifications and meeting notes, or (analysts and admins) live service and transaction "
    "data. Answers cite their sources."
)
if ss.expired:
    with st.container(border=True):
        st.warning(
            "Your session has expired. Sign in again to continue.", icon=":material/lock_clock:"
        )
        if SSO and st.button("Sign in again", type="primary", icon=":material/login:"):
            st.login()  # Keycloak may still have a session: often no password needed
        elif not SSO and st.button("Sign in again", type="primary"):
            _sign_out()
chat_col, panel_col = st.columns([3, 2], gap="large")

with chat_col:
    for msg in ss.messages:
        with st.chat_message(msg["role"]):
            if msg.get("error"):
                st.error(render.safe(msg["content"]), icon=":material/error:")
                continue
            st.markdown(render.safe(msg["content"]))
            if msg["role"] == "assistant":
                render.assistant_extras(msg)
                _rating(msg)

with panel_col:
    panel_slot = st.empty()
    with panel_slot.container():
        render.activity_panel(ActivityPanel.from_snapshot(ss.panel) if ss.panel else None)

decision: bool | None = None
if ss.pending:
    with chat_col:
        approve, reject, comment = render.approval_card(ss.pending)
    decision = True if approve else False if reject else None
    if decision is not None:
        with chat_col, st.chat_message("assistant"):
            answer_slot = st.empty()
            answer_slot.markdown(":gray[Continuing…]" if decision else ":gray[Cancelling…]")
        _stream_turn(
            client.stream_decision(ss.token, ss.thread_id, decision, comment),
            answer_slot,
            panel_slot,
        )
        st.rerun()

prompt = st.chat_input(
    "Approve or reject the pending action first" if ss.pending else "Ask Helix Assist…",
    disabled=bool(ss.pending),
)
if prompt:
    ss.messages.append({"role": "user", "content": prompt})
    ss.threads.setdefault(ss.thread_id, prompt[:40] + ("…" if len(prompt) > 40 else ""))
    with chat_col:
        with st.chat_message("user"):
            st.markdown(render.safe(prompt))
        with st.chat_message("assistant"):
            answer_slot = st.empty()
            answer_slot.markdown(":gray[Thinking…]")
    _stream_turn(client.stream_chat(ss.token, ss.thread_id, prompt), answer_slot, panel_slot)
    st.rerun()
