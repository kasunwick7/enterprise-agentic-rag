"""Streamlit rendering for the chat and the agent activity panel."""

from __future__ import annotations

from typing import Any, Literal

import streamlit as st

from bank_assistant.ui.activity import ActivityPanel, NodeRun, describe_filters

BadgeColor = Literal["red", "orange", "yellow", "blue", "green", "violet", "gray"]

_STATE_BADGE: dict[str, tuple[str, BadgeColor, str]] = {
    "idle": ("Idle", "gray", ":material/radio_button_unchecked:"),
    "running": ("Running", "blue", ":material/progress_activity:"),
    "paused": ("Waiting for approval", "orange", ":material/pending_actions:"),
    "completed": ("Completed", "green", ":material/check_circle:"),
    "failed": ("Failed", "red", ":material/error:"),
}
_RUN_ICON = {
    "started": ":material/progress_activity:",
    "completed": ":green[:material/check_circle:]",
    "failed": ":red[:material/cancel:]",
}
_CHECK_ICON = {
    "completed": ":green[:material/verified:]",
    "failed": ":orange[:material/report:]",
    "info": ":material/info:",
}
_TOOL_ICON = {
    "started": ":material/progress_activity:",
    "completed": ":green[:material/build_circle:]",
    "failed": ":red[:material/cancel:]",
    "awaiting approval": ":orange[:material/pending_actions:]",
}
_RESEARCH_ICON = {
    "started": ":material/travel_explore:",
    "completed": ":green[:material/check_circle:]",
    "failed": ":orange[:material/report:]",
    "info": ":material/account_tree:",
}
_RESILIENCE_ICON = {
    "completed": ":green[:material/power:]",
    "failed": ":orange[:material/power_off:]",
    "info": ":blue[:material/timer:]",
}
_GUARD_ICON = {
    "completed": ":green[:material/shield:]",
    "failed": ":red[:material/gpp_bad:]",
    "info": ":blue[:material/shield:]",
}
_LEVEL_COLOR = {
    "public": "green",
    "internal": "blue",
    "confidential": "orange",
    "restricted": "red",
}


def safe(text: str) -> str:
    """Escape ``$``: Streamlit markdown reads ``$...$`` as LaTeX math, which would mangle
    amounts like "$5,000" or Pinecone operators like "$in" in API-provided text."""
    return text.replace("$", r"\$")


def _ms(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value / 1000:.1f} s" if value >= 1000 else f"{value:.0f} ms"


def _run_line(run: NodeRun) -> str:
    icon = _RUN_ICON.get(run.status, "")
    extra = " · recovered" if run.recovery else ""
    duration = f" — {_ms(run.duration_ms)}" if run.duration_ms is not None else ""
    indent = "&emsp;↳ " if run.nested else ""
    return f"{indent}{icon} {safe(run.label)}{duration}{extra}"


def activity_panel(panel: ActivityPanel | None) -> None:
    """Draw the panel into the current container."""
    st.markdown("#### :material/hub: Agent activity")
    if panel is None:
        st.caption("Ask a question to see the agents at work.")
        return
    label, color, icon = _STATE_BADGE[panel.state]
    top = st.columns([1, 2])
    top[0].badge(label, color=color, icon=icon)
    active = panel.active_node
    top[1].markdown(
        f"**Active node:** `{active}`" if active else "**Active node:** —",
    )

    with st.container(border=True):
        st.markdown("**LangGraph execution**")
        if panel.timeline:
            st.markdown("  \n".join(_run_line(r) for r in panel.timeline))
        else:
            st.caption("Starting…")

    with st.container(border=True):
        st.markdown("**Supervisor plan**")
        if panel.intent:
            st.badge(f"intent: {panel.intent}", color="violet")
        for line in panel.plan:
            st.caption(safe(line))

    with st.container(border=True):
        st.markdown("**Tool calls · knowledge search**")
        if not panel.searches and not panel.tools and not panel.tool_calls:
            st.caption("No tools used for this message.")
        for row in panel.searches:
            if row.hits is None:
                st.markdown(f":material/progress_activity: `{safe(row.query)}`")
                continue
            if row.error:
                st.markdown(
                    f":red[:material/cancel:] `{safe(row.query)}` — failed: {safe(row.error)}"
                )
                continue
            score = (
                f" · best relevance {row.best_rerank:.2f}" if row.best_rerank is not None else ""
            )
            docs = ", ".join(row.top_docs) or "no documents"
            st.markdown(f":green[:material/search:] `{safe(row.query)}` — {row.hits} hits{score}")
            st.caption(docs)
            if row.filters:
                st.caption(f":material/filter_alt: {safe(describe_filters(row.filters))}")
            for note in row.degraded:
                st.caption(f":orange[degraded: {safe(note)}]")
        for line in panel.tools:
            st.caption(safe(line))
        for call in panel.tool_calls:
            icon = _TOOL_ICON.get(call.status, "")
            took = f" · {_ms(call.duration_ms)}" if call.duration_ms is not None else ""
            st.markdown(f"{icon} **{call.id}** `{call.tool}`{took}")
            if call.args:
                st.caption(safe(call.args))
            if call.error:
                st.caption(f":red[{safe(call.error)}]")
            elif call.status == "awaiting approval":
                st.caption(":orange[waiting for your approval]")

    if panel.research:
        with st.container(border=True):
            st.markdown("**Research agent** · recursive exploration")
            for status, message in panel.research:
                st.markdown(f"{_RESEARCH_ICON.get(status, '')} {safe(message)}")
            for note in panel.research_notes:
                st.caption(f":material/calculate: {safe(note)}")
            if panel.research_code:
                with st.expander("Exploration program", icon=":material/code:"):
                    st.code(panel.research_code, language="python")

    with st.container(border=True):
        st.markdown("**Memory**")
        for line in panel.memory or ["—"]:
            st.caption(safe(line))

    if panel.resilience:  # only when something failed over, was skipped or was injected
        with st.container(border=True):
            st.markdown("**Resilience**")
            for status, message in panel.resilience:
                icon = _RESILIENCE_ICON.get(status, "")
                st.markdown(f"{icon} {safe(message)}")

    with st.container(border=True):
        st.markdown("**Guardrails**")
        if not panel.guards:
            st.caption("Pending…" if panel.state == "running" else "—")
        for status, message in panel.guards:
            st.markdown(f"{_GUARD_ICON.get(status, '')} {safe(message)}")

    with st.container(border=True):
        st.markdown("**Validation**")
        if not panel.validation:
            st.caption("Pending…" if panel.state == "running" else "—")
        for status, message in panel.validation:
            st.markdown(f"{_CHECK_ICON.get(status, '')} {safe(message)}")

    with st.container(border=True):
        st.markdown("**Response generation**")
        streamed = f" · {panel.tokens} chunks streamed" if panel.tokens else ""
        st.caption(f"{safe(panel.response)}{streamed}")

    for error in panel.errors:
        st.error(safe(error), icon=":material/error:")


FEEDBACK_REASONS = {
    "incorrect": "Incorrect",
    "missing_information": "Something is missing",
    "wrong_sources": "Wrong sources",
    "outdated": "Outdated",
    "too_long": "Too long",
    "too_short": "Too short",
}


def approval_card(action: dict[str, Any]) -> tuple[bool, bool, str]:
    """The pending action, its exact arguments, and the decision buttons.

    Returns (approve clicked, reject clicked, comment). The summary and arguments come from
    the API, which built them from the stored action, not from LLM-written text.
    """
    with st.container(border=True):
        st.markdown("##### :orange[:material/pending_actions:] Approval needed")
        st.markdown(safe(str(action.get("summary", ""))))
        expires = str(action.get("expires_at") or "")[:16].replace("T", " ")
        st.caption(
            f"Tool `{action.get('tool')}` · result {action.get('id')} · changes bank data"
            + (f" · expires {expires} UTC" if expires else "")
        )
        st.json(action.get("args") or {}, expanded=True)
        comment = st.text_input("Comment (optional)", max_chars=300, key="approval_comment")
        left, right = st.columns(2)
        approve = left.button(
            "Approve", type="primary", icon=":material/check:", use_container_width=True
        )
        reject = right.button("Reject", icon=":material/close:", use_container_width=True)
    return approve, reject, comment


def validation_badge(check: dict[str, Any] | None) -> None:
    """The output guard's verdict, under the answer."""
    if not check:
        return
    status = check.get("status")
    if status == "passed" and check.get("grounded"):
        st.badge("verified against sources", icon=":material/verified:", color="green")
    elif status == "regenerated":
        st.badge("rewritten after a failed check", icon=":material/autorenew:", color="blue")
    elif status == "revised":
        st.badge("revised by the output guard", icon=":material/edit_note:", color="blue")
    elif status == "unverified":
        st.badge("not fully verified", icon=":material/report:", color="orange")
    elif status == "blocked":
        st.badge("not answered", icon=":material/block:", color="red")
    for issue in check.get("issues") or []:
        st.caption(safe(issue))


def assistant_extras(message: dict[str, Any]) -> None:
    """Notes and sources under an assistant answer."""
    validation_badge(message.get("validation"))
    for note in message.get("notes", []):
        st.caption(f":orange[:material/warning: {safe(note)}]")
    if message.get("unknown_markers"):
        st.caption(
            f":orange[:material/report: cited sources that do not exist: "
            f"{message['unknown_markers']}]"
        )
    citations = message.get("citations") or []
    if citations:
        with st.expander(f"Sources ({len(citations)})", icon=":material/description:"):
            for c in citations:
                level = c.get("access_level")
                badge = f" :{_LEVEL_COLOR.get(level, 'gray')}-badge[{level}]" if level else ""
                where = " · ".join(
                    p for p in (c.get("section"), f"p. {c['pages']}" if c.get("pages") else "") if p
                )
                title = safe(str(c.get("title", "")))
                if c.get("tool") or str(c.get("marker", "")).startswith("T"):
                    st.markdown(f"**[{c['marker']}]** :material/build: `{c['doc_id']}` — {title}")
                    continue
                st.markdown(f"**[{c['marker']}] {c['doc_id']}** — {title}{badge}")
                if where:
                    st.caption(safe(where))
