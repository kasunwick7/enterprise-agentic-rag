"""Guardrails (ADR 009): defence in depth around the agent graph.

Deterministic checks (this package's ``text``, ``injection``, ``pii`` and ``links``) run on
everything, need no model and cannot be argued with. Model-based checks (``classifier``,
``grounding``) catch what patterns miss and fail safe. The graph nodes in ``nodes`` combine them:

    user text ─▶ normalise, mask PII (before it is stored or traced)
              ─▶ input_guard: patterns + classifier ─▶ supervisor ... or refuse
    documents, research sections, tool output ─▶ screened for instructions aimed at the model
    draft answer ─▶ output_guard: citations, PII, links, prompt leaks, grounding
              ─▶ validated, revised, regenerated once, or a safe fallback
"""
