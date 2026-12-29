"""Evaluate the assistant end to end.

    uv run bank-eval answers                    # all golden cases, compared with the baseline
    uv run bank-eval answers --only sev1-response --no-judge
    uv run bank-eval answers --save-baseline    # accept this run as the new baseline
    uv run bank-eval grade                      # grade what the judge missed in the last run
    uv run bank-eval judge                      # does the judge agree with human labels?
    uv run bank-eval candidates                 # badly rated answers -> draft cases

Exit codes of ``answers`` and ``grade``: 0 may ship, 1 blocked by the gate,
2 not enough could be measured.
Retrieval alone is measured with ``uv run bank-search --eval``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

from bank_assistant import aio
from bank_assistant.config import MemorySettings, ModelSlot, RedisSettings, Settings, get_settings
from bank_assistant.config import RateLimitSettings as Limits
from bank_assistant.errors import AppError
from bank_assistant.evaluation.answer_eval import (
    JUDGE_SCORES,
    AnswerCase,
    AnswerEvaluator,
    Baseline,
    CaseResult,
    Judge,
    Report,
    format_report,
    gate,
    grade_missing,
    load_answer_cases,
    load_judge_cases,
    to_baseline,
)
from bank_assistant.evaluation.candidates import draft_cases, render_drafts
from bank_assistant.feedback.service import FeedbackService, langsmith_scorer
from bank_assistant.graph.assistant import open_assistant
from bank_assistant.graph.prompts import PROMPT_VERSION
from bank_assistant.llm import LLMFactory
from bank_assistant.logging_setup import configure_logging
from bank_assistant.memory.store import open_store
from bank_assistant.observability import tracing_client

EVALS = Path("evals")
CASES = EVALS / "answer_cases.yaml"
JUDGE_CASES = EVALS / "judge_cases.yaml"
BASELINE = EVALS / "baseline.json"
REPORTS = EVALS / "reports"


def _isolated(settings: Settings) -> Settings:
    """Same models, index and tools; throwaway conversations, notes and locks."""
    return settings.model_copy(
        update={
            "memory": MemorySettings(checkpointer="memory"),
            "redis": RedisSettings(),
            "rate_limit": Limits(enabled=False),
        }
    )


def _progress(result: CaseResult) -> None:
    grade = f", judged {result.verdict}" if result.verdict else ""
    print(f"  {result.outcome:12s} {result.id} ({result.latency_s:.0f} s{grade})", flush=True)


async def _answers(args: argparse.Namespace, settings: Settings) -> int:
    cases = load_answer_cases(args.cases)
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c.id in wanted or wanted & set(c.tags)]
    if not cases:
        print("no matching cases", file=sys.stderr)
        return 2
    judge = None if args.no_judge else Judge(LLMFactory(settings).for_slot(ModelSlot.JUDGE))
    async with open_assistant(_isolated(settings)) as service:
        health = await service.health()
        down = {"tools"} if health.get("mcp_server") != "ok" else set()
        if health.get("sandbox") != "ok":
            down.add("python")
        evaluator = AnswerEvaluator(service, judge, pace_s=args.pace)
        results = await evaluator.run(cases, unavailable=frozenset(down), on_result=_progress)
    report = Report(
        created_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        prompt_version=PROMPT_VERSION,
        models={
            slot.value: settings.llm.spec_for(slot).name
            for slot in (ModelSlot.ROUTER, ModelSlot.SYNTHESIZER, ModelSlot.JUDGE)
        },
        to_judge=_to_judge(cases, results) if judge else 0,
        results=results,
    )
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"answers-{report.created_at[:19].replace(':', '')}.json"
    return await _finish(args, settings, report, path, complete=not args.only)


def _to_judge(cases: list[AnswerCase], results: list[CaseResult]) -> int:
    graded = {r.id for r in results if r.outcome not in ("inconclusive", "skipped")}
    return sum(1 for c in cases if c.reference and c.id in graded)


async def _grade(args: argparse.Namespace, settings: Settings) -> int:
    """Finish a run the judge was too busy for, without asking the assistant again."""
    path = args.report or max(REPORTS.glob("answers-*.json"), default=None)
    if path is None:
        print("no report yet: run `bank-eval answers` first", file=sys.stderr)
        return 2
    report = Report.model_validate_json(path.read_text("utf-8"))
    cases = load_answer_cases(args.cases)
    judge = Judge(LLMFactory(settings).for_slot(ModelSlot.JUDGE))

    def save(result: CaseResult, done: list[CaseResult]) -> None:
        _progress(result)
        partial = report.model_copy(update={"results": done})
        _write(path, partial)

    report.results = await grade_missing(
        judge, cases, report.results, pace_s=args.pace, on_graded=save
    )
    report.to_judge = _to_judge(cases, report.results)
    complete = {c.id for c in cases} == {r.id for r in report.results}
    return await _finish(args, settings, report, path, complete=complete)


def _write(path: Path, model: Report | Baseline) -> None:
    path.write_text(model.model_dump_json(indent=2) + "\n", encoding="utf-8")


async def _finish(
    args: argparse.Namespace, settings: Settings, report: Report, path: Path, *, complete: bool
) -> int:
    _write(path, report)
    baseline = (
        Baseline.model_validate_json(BASELINE.read_text("utf-8")) if BASELINE.exists() else None
    )
    verdict = gate(report, baseline, min_pass_rate=args.min_pass_rate)
    print("\n" + format_report(report, baseline))
    print(f"report: {path}")
    if args.push_scores:
        await _push_scores(settings, report.results)
    if args.save_baseline:
        if not verdict.valid or not complete:
            print("baseline not saved: it needs a full run with enough conclusive cases")
            return 2
        _write(BASELINE, to_baseline(report))
        print(f"baseline saved: {BASELINE}")
        return 0
    for reason in verdict.reasons:
        print(f"BLOCKED: {reason}")
    return 0 if verdict.ok else 1 if verdict.valid else 2


async def _push_scores(settings: Settings, results: list[CaseResult]) -> None:
    client = tracing_client(settings)
    if client is None:
        print("scores not pushed: LangSmith tracing is off")
        return
    score = langsmith_scorer(client, settings.langsmith_project)
    for r in results:
        if r.answer_id is None or r.outcome == "inconclusive":
            continue
        await score(r.answer_id, "eval_pass", float(r.passed), "; ".join(r.failed_checks))
        if r.verdict:
            await score(r.answer_id, "eval_correctness", JUDGE_SCORES[r.verdict], r.judge_reason)
    client.flush()
    print("scores attached to the LangSmith traces")


async def _judge(args: argparse.Namespace, settings: Settings) -> int:
    judge = Judge(LLMFactory(settings).for_slot(ModelSlot.JUDGE))
    cases = load_judge_cases(args.cases or JUDGE_CASES)
    agreed = graded = 0
    for case in cases:
        try:
            verdict = await judge.grade(case.question, case.reference, case.answer)
        except Exception as exc:
            print(f"  no verdict {case.id}: {type(exc).__name__}", flush=True)
            continue
        graded += 1
        same = verdict.verdict == case.label
        agreed += same
        mark = "agrees   " if same else "DISAGREES"
        print(f"  {mark} {case.id}: judge {verdict.verdict}, person {case.label}", flush=True)
        if not same:
            print(f"            {verdict.reason}")
    print(f"agreement {agreed}/{graded} ({len(cases) - graded} without a verdict)")
    if graded < 0.8 * len(cases):
        return 2
    return 0 if agreed >= 0.85 * graded else 1


async def _candidates(args: argparse.Namespace, settings: Settings) -> int:
    async with open_store(settings.memory) as store:  # no embeddings: nothing is searched
        records = await FeedbackService(store).records()
    known = load_answer_cases(CASES) if CASES.exists() else []
    drafts = draft_cases(records, known)
    args.out.write_text(render_drafts(drafts), encoding="utf-8")
    print(f"{len(drafts)} draft case(s) from {len(records)} rating(s): {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the assistant end to end.")
    sub = parser.add_subparsers(dest="command", required=True)
    answers = sub.add_parser("answers", help="run the golden cases")
    grade = sub.add_parser("grade", help="grade answers the judge missed in a saved run")
    grade.add_argument("--report", type=Path, default=None, help="default: the newest")
    for command_parser, pace in ((answers, 20.0), (grade, 5.0)):
        command_parser.add_argument("--cases", type=Path, default=CASES)
        command_parser.add_argument(
            "--pace", type=float, default=pace, help="seconds between cases"
        )
        command_parser.add_argument("--min-pass-rate", type=float, default=0.85)
        command_parser.add_argument("--save-baseline", action="store_true")
        command_parser.add_argument(
            "--push-scores", action="store_true", help="attach scores to the LangSmith traces"
        )
    answers.add_argument("--only", help="comma-separated case ids or tags")
    answers.add_argument("--no-judge", action="store_true", help="checks only")
    judge = sub.add_parser("judge", help="compare the judge with human labels")
    judge.add_argument("--cases", type=Path, default=None)
    drafts = sub.add_parser("candidates", help="export badly rated answers as draft cases")
    drafts.add_argument("--out", type=Path, default=EVALS / "candidates.yaml")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.model_copy(update={"log_level": "ERROR"}))
    commands = {
        "answers": _answers,
        "grade": _grade,
        "judge": _judge,
        "candidates": _candidates,
    }
    try:
        return aio.run(commands[args.command](args, settings))
    except AppError as exc:
        print(f"error: {exc.code}: {exc.detail}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
