"""The research agent: Recursive Language Model ideas applied to the knowledge base (ADR 006).

For questions that span many documents ("all payment outages last year and their recurring
causes"), stuffing everything into one prompt is expensive, overflows context and lowers
quality. Instead the model never sees the corpus whole:

1. It **writes code** against a small, permission-bound API to explore the corpus
   (``workspace.py``), run by a restricted interpreter (``interpreter.py``).
2. The sections it selects are split into batches and **fanned out** to parallel sub-calls
   (LangGraph ``Send``), each reading only its slice.
3. A slice that is still too large is handed to the **same research graph, one level deeper**
   (recursion, bounded by depth and a sub-call budget).
4. Findings are **reduced** into a report whose every claim points at the sections behind it.
"""
