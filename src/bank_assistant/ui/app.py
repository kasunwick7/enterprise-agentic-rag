"""Helix Assist: the Streamlit chat with a live agent activity panel.

Run with ``uv run bank-ui`` (the API must be running: ``uv run bank-api``).

Streamlit re-runs this whole script on every interaction; anything that must survive a
re-run lives in ``st.session_state``. While an answer streams, this script run is busy: if the
user sends another message, Streamlit stops the run, the HTTP stream closes, and the API
cancels the abandoned turn.
"""

from __future__ import annotations

import uuid
from typing import Any

import streamlit as st

from bank_assistant.config import get_settings
from bank_assistant.ui import render
from bank_assistant.ui.activity import ActivityPanel
from bank_assistant.ui.client import ApiClient, ApiError

settings = get_settings()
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
):
    ss.setdefault(key, default)
if ss.thread_id is None:
    ss.thread_id = _new_thread_id()


def _reset_conversation(thread_id: str | None = None) -> None:
    ss.thread_id = thread_id or _new_thread_id()
    ss.messages = []
    ss.panel = None


def _load_history() -> None:
    try:
        history = client.history(ss.token, ss.thread_id)
    except ApiError:
        history = []
    ss.messages = [
        {
            "role": m["role"],
            "content": m["content"],
            "citations": [
                {"marker": s.get("marker"), "doc_id": s.get("doc_id"), "title": s.get("title")}
                for s in m.get("sources", [])
            ],
        }
        for m in history
    ]
    ss.panel = None


# --- sign in -----------------------------------------------------------------------------------


def _sign_in_page() -> None:
    st.title(":material/account_balance: Helix Assist")
    st.caption(f"{settings.bank_name} · internal knowledge assistant")
    with st.container(border=True):
        st.markdown("#### Sign in")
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
        picked = st.selectbox(
            "Conversations", ids, index=current, format_func=lambda t: ss.threads[t]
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
            st.error(exc.message)
        else:
            ss.threads.pop(ss.thread_id, None)
            _reset_conversation()
            st.rerun()
    st.divider()
    health = client.health()
    status = health.get("status", "unknown")
    color = {"ok": "green", "degraded": "orange"}.get(status, "red")
    st.caption(f"Service: :{color}[{status}] · thread `{ss.thread_id}`")
    if st.button("Sign out", icon=":material/logout:", use_container_width=True):
        for key in ("token", "me", "panel"):
            ss[key] = None
        ss.messages, ss.threads = [], {}
        st.rerun()

# --- main layout -------------------------------------------------------------------------------

st.markdown("### :material/account_balance: Helix Assist")
st.caption(
    f"{settings.bank_name} · ask about policies, architecture, runbooks, incidents, product "
    "specifications and meeting notes. Answers cite their sources."
)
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

with panel_col:
    panel_slot = st.empty()
    with panel_slot.container():
        render.activity_panel(ActivityPanel.from_snapshot(ss.panel) if ss.panel else None)

prompt = st.chat_input("Ask Helix Assist…")
if prompt:
    ss.messages.append({"role": "user", "content": prompt})
    ss.threads.setdefault(ss.thread_id, prompt[:40] + ("…" if len(prompt) > 40 else ""))
    with chat_col:
        with st.chat_message("user"):
            st.markdown(render.safe(prompt))
        with st.chat_message("assistant"):
            answer_slot = st.empty()
            answer_slot.markdown(":gray[Thinking…]")

    panel = ActivityPanel(state="running")
    draft = ""
    final: dict[str, Any] | None = None
    failure: str | None = None
    try:
        for event in client.stream_chat(ss.token, ss.thread_id, prompt):
            panel.apply(event)
            if event["event"] == "token":
                draft += event["text"]
                answer_slot.markdown(render.safe(draft) + " ▌")
                continue
            if event["event"] == "final":
                final = event
            elif event["event"] == "error":
                failure = event["message"]
            with panel_slot.container():
                render.activity_panel(panel)
    except ApiError as exc:
        failure = exc.message
        panel.apply({"event": "error", "message": exc.message})

    if final is not None:
        answer = final["answer"]
        ss.messages.append(
            {
                "role": "assistant",
                "content": final["message"],  # authoritative; the draft may differ (ADR 009)
                "citations": answer["citations"],
                "notes": answer["notes"],
                "unknown_markers": answer["unknown_markers"],
            }
        )
    else:
        ss.messages.append(
            {"role": "assistant", "content": failure or "No answer was produced.", "error": True}
        )
    ss.panel = panel.snapshot()
    st.rerun()
