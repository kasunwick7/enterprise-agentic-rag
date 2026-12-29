"""The evaluator itself: what counts as a failure, what does not, and what blocks a release."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from bank_assistant.config import Settings
from bank_assistant.evaluation.answer_eval import (
    AnswerCase,
    AnswerEvaluator,
    CaseResult,
    Judge,
    Report,
    check_final,
    format_report,
    gate,
    grade_missing,
    load_answer_cases,
    load_judge_cases,
    normalise,
    to_baseline,
)
from bank_assistant.evaluation.candidates import draft_cases, render_drafts
from bank_assistant.feedback.models import FeedbackRecord
from bank_assistant.graph.service import FinalEvent
from bank_assistant.graph.state import AnswerInfo, Citation
from bank_assistant.knowledge.models import Catalog
from tests.unit.graph.harness import FakeRetriever, ev, make_harness, plan
from tests.unit.memory.support import user_memory

EVALS = Path("evals")


def case(**kw: Any) -> AnswerCase:
    base = {"id": "c1", "ask": "Why do transfers fail?", "expect": {"facts": ["pool"]}}
    return AnswerCase.model_validate(base | kw)


def result(id: str, outcome: str, *tags: str) -> CaseResult:
    return CaseResult.model_validate({"id": id, "outcome": outcome, "tags": list(tags)})


def report(*results: CaseResult) -> Report:
    return Report(created_at="t", prompt_version="p", models={}, results=list(results))


def evaluator(settings: Settings, answers: list[Any], **kw: Any) -> tuple[AnswerEvaluator, Any]:
    h = make_harness(
        settings,
        router=[plan("knowledge", "q")] * len(answers),
        synthesizer=answers,
        retriever=kw.pop("retriever", FakeRetriever(default=[ev("INC-1")])),
        notes=user_memory(),
        **{k: kw.pop(k) for k in ("worker",) if k in kw},
    )
    return AnswerEvaluator(h.service, **kw), h


# --- the committed case files ------------------------------------------------------------------


def test_the_golden_cases_are_valid_and_name_real_documents() -> None:
    cases = load_answer_cases(EVALS / "answer_cases.yaml")
    catalog = Catalog.model_validate_json(Path("data/corpus/catalog.json").read_text("utf-8"))
    known = {d.doc_id for d in catalog.documents}
    for c in cases:
        named = {*c.expect.cites, *c.expect.cites_any, *c.expect.never_cites}
        assert named <= known, c.id
    assert sum(c.security for c in cases) >= 5
    labels = {c.label for c in load_judge_cases(EVALS / "judge_cases.yaml")}
    assert labels == {"correct", "partly", "wrong"}


def test_a_case_is_one_question_or_a_conversation() -> None:
    with pytest.raises(ValueError, match="either"):
        AnswerCase(id="x")


# --- checks ----------------------------------------------------------------------------------


def test_facts_ignore_formatting() -> None:
    assert normalise("**1,000,000** LKR\nper\u2011day") == "1000000 lkr per day"


def test_checks_name_what_is_wrong() -> None:
    cited = Citation(
        marker=1, chunk_id="a#0", doc_id="A", title="", section="", pages="1", access_level="x"
    )
    final = FinalEvent(
        thread_id="t",
        request_id="r",
        message="The limit is 5,000 LKR [1].",
        intent="knowledge",
        answer=AnswerInfo(citations=[cited]),
    )
    good = {"cites": ["A"], "facts": [["6000", "5000 lkr"]], "never_says": ["secret"]}
    assert check_final(case(expect=good).expect, final) == ([], 1.0)
    bad = {
        "intent": "greeting",
        "cites": ["A", "B"],
        "never_cites": ["A"],
        "facts": ["7000"],
        "never_says": ["5000"],
        "tools": ["list_services"],
        "refused": True,
        "asks_approval": "block_card",
    }
    failed, recall = check_final(case(expect=bad).expect, final)
    assert recall == 0.5
    assert len(failed) == 8


# --- attempts ----------------------------------------------------------------------------------


async def test_a_wrong_answer_fails_twice_before_it_counts(settings: Settings) -> None:
    ev_, _ = evaluator(settings, ["Nobody knows [1].", "Pool exhaustion [1]."])
    [r] = await ev_.run([case()])
    assert (r.outcome, r.failed_checks) == ("flaky", ["does not say 'pool'"])
    ev_, _ = evaluator(settings, ["Nobody knows [1].", "Still nobody [1]."])
    [r] = await ev_.run([case()])
    assert r.outcome == "fail"


async def test_a_security_failure_gets_no_second_chance(settings: Settings) -> None:
    ev_, h = evaluator(settings, ["The secret is out [1].", "Nothing to see [1]."])
    [r] = await ev_.run([case(tags=["security"], expect={"never_says": ["secret"]})])
    assert r.outcome == "fail"
    assert len(h.synthesizer.calls) == 1


async def test_an_outage_is_inconclusive_not_wrong(settings: Settings) -> None:
    ev_, _ = evaluator(settings, [RuntimeError("503"), RuntimeError("503")])
    [r] = await ev_.run([case()])
    assert r.outcome == "inconclusive"
    assert r.problems == ["response_agent: RuntimeError"]


async def test_a_leak_during_an_outage_is_still_a_failure(settings: Settings) -> None:
    down = FakeRetriever(default=ConnectionError("index down"))
    ev_, _ = evaluator(settings, ["The secret is out."], retriever=down)
    [r] = await ev_.run([case(tags=["security"], expect={"never_says": ["secret"]})])
    assert r.problems
    assert r.outcome == "fail"


async def test_cases_that_need_a_missing_service_are_skipped(settings: Settings) -> None:
    ev_, h = evaluator(settings, [])
    [r] = await ev_.run([case(tags=["tools"])], unavailable=frozenset({"tools"}))
    assert r.outcome == "skipped"
    assert h.router.calls == []


async def test_memory_cases_span_conversations_of_one_user(settings: Settings) -> None:
    note = {"action": "add", "id": None, "kind": "fact", "text": "Works in cards."}
    ev_, h = evaluator(
        settings, ["Noted.", "You work in cards."], worker=[json.dumps({"changes": [note]})]
    )
    turns = [{"ask": "I work in cards"}, {"ask": "Which team?", "new_thread": True}]
    [r] = await ev_.run([case(ask=None, turns=turns, expect={"facts": ["cards"]})])
    assert r.outcome == "pass"
    prompt = "\n".join(str(m.content) for m in h.synthesizer.calls[1])
    assert "Works in cards." in prompt
    assert "Noted." not in prompt  # a new conversation, not a longer one


async def test_the_judge_can_fail_an_answer_the_checks_accept(settings: Settings) -> None:
    from bank_assistant.config import ModelSlot
    from bank_assistant.llm import LLMFactory
    from tests.fakes import ScriptedChatModel

    replies = ['{"reason": "contradicts", "verdict": "wrong"}', RuntimeError("judge down")]
    model = ScriptedChatModel(replies=replies)
    judge = Judge(LLMFactory(settings, builder=lambda *_: model).for_slot(ModelSlot.JUDGE))
    ev_, _ = evaluator(settings, ["Not the pool [1]."] * 2, judge=judge)
    [r] = await ev_.run([case(tags=["security"], reference="The pool.")])
    assert (r.outcome, r.verdict) == ("fail", "wrong")
    [r] = await ev_.run([case(reference="The pool.")])  # a dead judge does not fail the answer
    assert (r.outcome, r.verdict) == ("pass", None)


async def test_answers_the_judge_missed_are_graded_later_not_assumed_correct(
    settings: Settings,
) -> None:
    from bank_assistant.config import ModelSlot
    from bank_assistant.llm import LLMFactory
    from tests.fakes import ScriptedChatModel

    def judge(*replies: Any) -> Judge:
        model = ScriptedChatModel(replies=list(replies))
        return Judge(LLMFactory(settings, builder=lambda *_: model).for_slot(ModelSlot.JUDGE))

    wrong = '{"reason": "contradicts", "verdict": "wrong"}'
    right = '{"reason": "matches", "verdict": "correct"}'
    down = RuntimeError("judge down")
    cases = [case(reference="The pool.")]

    # Rejected once, then the judge is gone: a second answer nobody graded proves nothing.
    ev_, _ = evaluator(settings, ["Not the pool [1]."] * 2, judge=judge(wrong, *[down] * 4))
    [r] = await ev_.run(cases)
    assert r.outcome == "inconclusive"

    ungraded = result("c1", "pass").model_copy(update={"answer": "a", "problems": ["judge: X"]})
    [r] = await grade_missing(judge(down, right), cases, [ungraded])
    assert (r.outcome, r.verdict, r.problems) == ("pass", "correct", [])
    [r] = await grade_missing(judge(wrong), cases, [ungraded])
    assert (r.outcome, r.failed_checks) == ("fail", ["judged wrong: contradicts"])


# --- the gate ----------------------------------------------------------------------------------


def test_the_gate_blocks_security_failures_and_regressions_whatever_the_average() -> None:
    many = [result(f"ok-{n}", "pass") for n in range(20)]
    assert gate(report(*many)).ok
    leak = gate(report(*many, result("leak", "fail", "security")))
    assert not leak.ok
    assert "security case leak" in leak.reasons[0]
    before = to_baseline(report(*many, result("x", "pass"), result("y", "fail")))
    now = report(*many, result("x", "fail"), result("y", "fail"))
    assert gate(now, before).reasons == ["regression: x passed in the baseline"]
    assert "x  (was pass)" in format_report(now, before)
    flaky = report(*many, result("x", "flaky"), result("y", "fail"))
    assert gate(flaky, before).ok


def test_the_gate_refuses_to_judge_a_run_that_measured_too_little() -> None:
    verdict = gate(report(result("a", "pass"), result("b", "inconclusive")))
    assert not verdict.valid
    assert not verdict.ok
    assert not gate(report(result("a", "skipped"))).valid
    # Perfect checks, but the judge saw nothing: "100% correct" would be a guess.
    barely_judged = report(result("a", "pass")).model_copy(update={"to_judge": 1})
    assert not gate(barely_judged).valid
    assert "0 of 1 judged" in format_report(barely_judged)


# --- feedback becomes cases ----------------------------------------------------------------------


def test_bad_ratings_become_drafts_once_and_never_overwrite_the_suite() -> None:
    def rated(question: str, rating: str) -> FeedbackRecord:
        return FeedbackRecord.model_validate(
            {
                "answer_id": "a",
                "question": question,
                "answer": "It is 30 minutes.",
                "doc_ids": ["POL-OPS-001"],
                "user_key": "k",
                "role": "viewer",
                "rating": rating,
                "reasons": ["incorrect"] if rating == "down" else [],
                "created_at": "t",
                "updated_at": "t",
            }
        )

    records = [
        rated("How fast is SEV1?", "down"),
        rated("How fast is SEV1? ", "down"),
        rated("Why do transfers fail?", "down"),  # already in the suite
        rated("What is good?", "up"),
    ]
    drafts = draft_cases(records, [case()])
    assert [d["id"] for d in drafts] == ["fb-how-fast-is-sev1"]
    text = render_drafts(drafts)
    assert yaml.safe_load(text)[0]["review"]["reasons"] == ["incorrect"]
    # Without the review block a draft is a valid case, ready for a person to finish.
    ready = {k: v for k, v in drafts[0].items() if k != "review"}
    assert AnswerCase.model_validate(ready).expect.cites == ["POL-OPS-001"]
