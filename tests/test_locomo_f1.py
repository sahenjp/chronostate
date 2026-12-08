from __future__ import annotations

import json
import string
import threading
from collections import Counter
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import regex
import pytest
from nltk.stem import PorterStemmer

from memsearch.engine import ChronoResonanceRetriever
from memsearch.eval import locomo_f1 as harness
from memsearch.eval.bm25_baseline import BM25BaselineRetriever
from memsearch.eval.metrics import TokenCounter, locomo_f1, normalize_answer
from memsearch.types import BenchmarkExample, Conversation, EvalQuestion, RetrievedTurn, RetrievalResult, Session, Turn

# Qwen3 chat-template thinking markers, taken from the module under test so the
# literal tags appear in exactly one place in the repository.
OPEN = harness.THINK_OPEN
CLOSE = harness.THINK_CLOSE


# --------------------------------------------------------------------------
# Thinking extraction
# --------------------------------------------------------------------------


def test_strip_think_blocks_removes_closed_and_trailing_blocks():
    visible, thinking = harness.strip_think_blocks(OPEN + "reasoning here" + CLOSE + "\n\n7 May 2023")
    assert visible == "7 May 2023"
    assert "reasoning here" in thinking

    visible, thinking = harness.strip_think_blocks(OPEN + "an inner chain" + CLOSE + "\nParis gare, the city")
    assert visible == "Paris gare, the city"
    assert "inner chain" in thinking
    assert harness.has_unterminated_think_block(OPEN + "an unfinished chain") is True
    assert harness.has_unterminated_think_block(OPEN + "done" + CLOSE) is False

    # Multiple complete blocks, with prose between and after them.
    text = OPEN + "one" + CLOSE + " mid " + OPEN + "two" + CLOSE + " done"
    visible, thinking = harness.strip_think_blocks(text)
    assert visible == "mid done"
    assert "one" in thinking and "two" in thinking


def test_extract_final_answer_handles_reasoning_content_and_inline_tags():
    answer, thinking, truncated = harness.extract_final_answer(
        {"reasoning_content": "The date is in session 1.", "content": "7 May 2023"},
        "stop",
    )
    assert (answer, truncated) == ("7 May 2023", False)
    assert "session 1" in thinking

    answer, thinking, truncated = harness.extract_final_answer(
        {"content": OPEN + "the user moved in June" + CLOSE + "June 2023"},
        "stop",
    )
    assert (answer, truncated) == ("June 2023", False)
    assert "June" in thinking

    # Thinking prose never reaches the answer even when the response is only a
    # length-truncated thought.
    answer, thinking, truncated = harness.extract_final_answer(
        {"content": OPEN + "The support group was on 7 May, so the answer is"},
        "length",
    )
    assert answer == ""
    assert truncated is True
    assert thinking.startswith("The support group")


def test_extract_final_answer_marks_all_length_cutoffs_and_keeps_visible_answers():
    answer, _thinking, truncated = harness.extract_final_answer({"content": ""}, "length")
    assert (answer, truncated) == ("", True)

    answer, _thinking, truncated = harness.extract_final_answer(
        {"content": OPEN + "thinking" + CLOSE + "Paris, France"},
        "length",
    )
    assert (answer, truncated) == ("Paris, France", True)


# --------------------------------------------------------------------------
# Official LoCoMo F1 parity
# --------------------------------------------------------------------------

_PS = PorterStemmer()


def _official_normalize(s: str) -> str:
    """Verbatim snap-research/locomo task_eval/evaluation.py normalize_answer."""

    s = s.replace(",", "")

    def remove_articles(text):
        return regex.sub(r"\b(a|an|the|and)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def _official_f1_score(prediction: str, ground_truth: str) -> float:
    """Verbatim snap-research/locomo f1_score."""
    prediction_tokens = [_PS.stem(w) for w in _official_normalize(prediction).split()]
    ground_truth_tokens = [_PS.stem(w) for w in _official_normalize(ground_truth).split()]
    num_same = sum((Counter(prediction_tokens) & Counter(ground_truth_tokens)).values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    return 2 * precision * recall / (precision + recall)


def _official_f1(prediction: str, ground_truth: str) -> float:
    """Verbatim snap-research/locomo multi-answer f1 (np.mean replaced by mean)."""
    predictions = [p.strip() for p in prediction.split(",")]
    ground_truths = [g.strip() for g in ground_truth.split(",")]
    values = [max(_official_f1_score(pred, gt) for pred in predictions) for gt in ground_truths]
    return sum(values) / len(values)


def _official_locomo_f1(prediction: str, answer: str, category: int) -> float:
    """Verbatim category dispatch from eval_question_answering."""
    answer = str(answer)
    if category == 3:
        answer = answer.split(";")[0].strip()
    if category in [2, 3, 4]:
        return _official_f1_score(prediction, answer)
    if category in [1]:
        return _official_f1(prediction, answer)
    if category in [5]:
        lowered = prediction.lower()
        return 1.0 if "no information available" in lowered or "not mentioned" in lowered else 0.0
    raise ValueError(category)


PARITY_CASES = [
    ("7 May 2023", "7 May 2023", 2),
    ("7 May 2023", "7 May, 2023", 2),
    ("the cats", "cat", 4),
    ("cat dog", "cat", 4),
    ("Paris", "Paris; France", 3),
    ("Lyon", "Paris; France", 3),
    ("red, blue", "red, green", 1),
    ("red and blue", "blue, red", 1),
    ("", "anything", 2),
    ("", "anything", 1),
    ("I do not know", "No information available", 5),
    ("It was not mentioned", "anything", 5),
    ("Dr. Smith's clinic", "Dr Smiths Clinic", 4),
    ("green tea every morning", "tea", 4),
    ("2022", "2023", 2),
]


def test_metrics_match_official_locomo_reference_implementation():
    for prediction, answer, category in PARITY_CASES:
        observed = locomo_f1(prediction, answer, category)
        expected = _official_locomo_f1(prediction, answer, category)
        assert abs(observed - expected) < 1e-12, (prediction, answer, category, observed, expected)
        # Both integer and category-name dispatch must agree.
        assert abs(observed - locomo_f1(prediction, answer, str(category))) < 1e-12

    for text in ["The cats, and dogs!", "Dr. Smith's 5 dogs", "", "a an the", "AND, or"]:
        assert normalize_answer(text) == _official_normalize(text)


def _config(**overrides):
    config = {
        "engine": "bm25",
        "unit": "turn",
        "budget_tokens": 2500,
        "base_url": "http://127.0.0.1:1/v1",
        "model": "Qwen3-4B-Q4_K_M",
        "max_tokens": 1600,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "seed": 42,
        "timeout": 5.0,
    }
    config.update(overrides)
    return config


def test_f1_is_fractional_and_reporting_scales_to_percent():
    assert locomo_f1("Paris", "Paris", 4) == 1.0
    assert locomo_f1("Paris", "Lyon", 4) == 0.0
    # metrics stay on the 0-1 scale; the harness report multiplies by 100.
    row = harness.ReaderRow(
        question_id="q", conversation_id="c", category="SH", raw_category=4,
        question="q", gold_answer="Paris", prediction="Paris", thinking="", f1=0.5,
        truncated=False, prompt_tokens=10, completion_tokens=2, context_tokens=8,
        finish_reason="stop", latency_sec=0.1,
    )
    summary = harness.summarize([row], config=_config(), elapsed_sec=1.0)
    assert summary["overall_f1"] == 50.0
    assert summary["per_category"]["SH"]["f1"] == 50.0


# --------------------------------------------------------------------------
# Fair context formatting
# --------------------------------------------------------------------------


def _conversation() -> Conversation:
    sessions = []
    for index, (session_id, stamp, rows) in enumerate(
        [
            ("S1", "1:56 pm on 8 May, 2023", [("Caroline", "I went to the support group."), ("Melanie", "That is good.")]),
            ("S2", "10:00 am on 9 May, 2023", [("Caroline", "I study Psychology."), ("Melanie", "Nice.")]),
        ],
        start=1,
    ):
        sessions.append(
            Session(
                id=session_id,
                timestamp=stamp,
                session_index=index,
                turns=tuple(
                    Turn(
                        id=f"D{index}:{position}",
                        speaker=speaker,
                        text=text,
                        session_id=session_id,
                        turn_index=position,
                        timestamp=stamp,
                    )
                    for position, (speaker, text) in enumerate(rows, start=1)
                ),
            )
        )
    return Conversation(id="conv", sessions=tuple(sessions))


def _result(conversation: Conversation, turn_ids: list[str]) -> RetrievalResult:
    turns = {turn.id: turn for turn in conversation.iter_turns()}
    return RetrievalResult(
        question_id="q",
        retrieved=tuple(
            RetrievedTurn(turn=turns[turn_id], score=1.0, rank=rank, unit_id=turn_id)
            for rank, turn_id in enumerate(turn_ids, start=1)
        ),
        budget_tokens=2500,
        used_tokens=10,
        retriever="test",
        unit="turn",
    )


def test_bm25_context_is_chronological_and_matches_chrono_template():
    conversation = _conversation()
    shuffled = _result(conversation, ["D2:1", "D1:2", "D2:2", "D1:1"])
    chrono = _result(conversation, ["D1:1", "D1:2", "D2:1", "D2:2"])

    bm25_context = harness.build_context(shuffled, conversation, "bm25")
    chrono_context = harness.build_context(chrono, conversation, "chrono")
    assert bm25_context == chrono_context
    assert bm25_context.splitlines() == [
        "[Session 1 | 1:56 pm on 8 May, 2023]",
        "Caroline: I went to the support group.",
        "Melanie: That is good.",
        "",
        "[Session 2 | 10:00 am on 9 May, 2023]",
        "Caroline: I study Psychology.",
        "Melanie: Nice.",
    ]


def test_prompt_template_is_identical_for_both_engines():
    conversation = _conversation()
    first, second = conversation.sessions
    evidence, other = first.turns
    first = replace(first, turns=(replace(evidence, text="I went to the support group yesterday."), other))
    conversation = replace(conversation, sessions=(first, second))
    query = replace(_examples({"Temp": 1})[0].question, question="When did Caroline go to the support group?")
    counter = TokenCounter()
    contexts, messages = [], []
    for engine, retriever in (("chrono", ChronoResonanceRetriever()), ("bm25", BM25BaselineRetriever(unit="turn"))):
        result = retriever.retrieve(conversation, query, 2500, counter)
        context = harness.build_context(result, conversation, engine)
        contexts.append(context)
        messages.append(harness.build_messages(context, query.question))
        assert counter.count(context) == result.used_tokens

    assert messages[0][0] == messages[1][0] == {"role": "system", "content": harness.SYSTEM_PROMPT}
    for context, (_, user_message) in zip(contexts, messages):
        assert user_message == {
            "role": "user",
            "content": f"Conversation excerpts:\n{context}\n\nQuestion: {query.question}\nAnswer:",
        }
    assert "support group yesterday [7 May 2023]." in contexts[0]
    assert "support group yesterday." in contexts[1]


def test_system_prompt_requests_extractive_english_answers_and_concrete_dates():
    assert harness.SYSTEM_PROMPT == (
        "Respond in English. Based on the provided conversation excerpts, answer the question with only a concise short phrase "
        "(typically 1 to 6 words). Use exact key words from the context when possible, in third-person phrasing rather than "
        "copying first-person quotes ('I', 'my', 'we'). Never restate the question or explain your answer. "
        "For date or time questions, always output a concrete calendar date, month, year, or duration "
        "(e.g., '7 May 2023', 'June 2023', '2022', '3 years', 'week before 23 August 2023') using any bracketed resolved date "
        "or session date header, and never leave relative words like 'yesterday', 'last week', 'this month', or 'next month' unresolved. "
        "For multi-item questions, output only the short items separated by commas. "
        "Never answer 'not mentioned', 'unknown', or 'no information'; always give your best concise short-phrase answer inferred from the excerpts."
    )


# --------------------------------------------------------------------------
# Stratified sampling and checkpoint resume
# --------------------------------------------------------------------------


def _examples(category_sizes: dict[str, int]) -> list[BenchmarkExample]:
    examples = []
    conversation = _conversation()
    raw_categories = {"MH": 1, "Temp": 2, "OD": 3, "SH": 4}
    for category, size in category_sizes.items():
        for index in range(size):
            examples.append(
                BenchmarkExample(
                    conversation=conversation,
                    question=EvalQuestion(
                        id=f"q{category}{index}",
                        question="q",
                        answer="yes",
                        category=category,
                        evidence_turn_ids=("D1:1",),
                        benchmark="locomo",
                        raw_category=raw_categories[category],
                    ),
                )
            )
    return examples


def test_stratified_sample_is_balanced_deterministic_and_seeded():
    examples = _examples({"MH": 282, "Temp": 321, "OD": 96, "SH": 841})
    pilot = harness.stratified_sample(examples, 154, seed=42)
    counts = Counter(example.question.category for example in pilot)
    assert len(pilot) == 154
    assert set(counts) == {"MH", "Temp", "OD", "SH"}
    # Proportional ten-percent shares of the 1,540 LoCoMo categories 1-4.
    assert counts == {"MH": 28, "Temp": 32, "OD": 10, "SH": 84}

    again = harness.stratified_sample(examples, 154, seed=42)
    assert [example.question.id for example in pilot] == [example.question.id for example in again]

    rotated = harness.stratified_sample(examples, 154, seed=7)
    assert len(rotated) == 154
    assert Counter(example.question.category for example in rotated) == counts
    assert [example.question.id for example in rotated] != [example.question.id for example in pilot]

    assert harness.stratified_sample(examples, None) == examples
    assert len(harness.stratified_sample(examples, 10_000)) == len(examples)
    tiny = harness.stratified_sample(examples, 3, seed=1)
    assert len(tiny) == 3 and len({example.question.category for example in tiny}) == 3
    assert harness.stratified_sample(examples, 154, seed=42) == pilot
    smallest_balanced = harness.stratified_sample(examples, 4, seed=1)
    assert len(smallest_balanced) == 4
    assert {row.question.category for row in smallest_balanced} == set(harness.CATEGORY_ORDER)


def test_checkpoint_resume_skips_completed_questions(tmp_path, monkeypatch):
    examples = _examples({"SH": 3})

    def fake_complete(_messages, **_kwargs):
        return {
            "choices": [{"message": {"content": "yes"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 3},
        }

    monkeypatch.setattr(harness, "chat_complete", fake_complete)
    path = tmp_path / "ck.jsonl"
    config = _config()

    first = harness.run_evaluation(
        examples,
        config=config,
        concurrency=2,
        checkpoint=harness.CheckpointWriter(path),
        token_counter=TokenCounter(),
        progress=False,
    )
    assert len(first) == 3
    assert [row.f1 for row in first] == [1.0, 1.0, 1.0]
    assert len(path.read_text().splitlines()) == 3

    saved = harness.load_checkpoint(path)
    assert set(saved) == {example.question.id for example in examples}

    def boom(*_args, **_kwargs):
        raise AssertionError("completed questions must not be re-requested")

    monkeypatch.setattr(harness, "chat_complete", boom)
    second = harness.run_evaluation(
        examples,
        config=config,
        concurrency=2,
        checkpoint=harness.CheckpointWriter(path),
        token_counter=TokenCounter(),
        already_done=saved.keys(),
        progress=False,
    )
    assert second == []
    assert len(path.read_text().splitlines()) == 3


def test_checkpoint_keeps_success_over_later_error(tmp_path):
    path = tmp_path / "ck.jsonl"
    writer = harness.CheckpointWriter(path)
    good = harness.ReaderRow(
        question_id="q1", conversation_id="c", category="SH", raw_category=4, question="q",
        gold_answer="a", prediction="a", thinking="", f1=1.0, truncated=False,
        prompt_tokens=1, completion_tokens=1, context_tokens=1, finish_reason="stop",
        latency_sec=0.1,
    )
    bad = harness.ReaderRow(
        question_id="q1", conversation_id="c", category="SH", raw_category=4, question="q",
        gold_answer="a", prediction="", thinking="", f1=0.0, truncated=False,
        prompt_tokens=0, completion_tokens=0, context_tokens=1, finish_reason="",
        latency_sec=0.1, error="HTTP 500",
    )
    writer.append(good)
    writer.append(bad)
    loaded = harness.load_checkpoint(path)
    assert loaded["q1"].error is None and loaded["q1"].f1 == 1.0


# --------------------------------------------------------------------------
# End-to-end runs against a mock llama-server
# --------------------------------------------------------------------------

DATASET = [
    {
        "sample_id": "conv-mock",
        "qa": [
            {"question": "When did Caroline go to the support group?", "answer": "7 May 2023", "evidence": ["D1:1"], "category": 2},
            {"question": "What does Caroline study?", "answer": "Psychology", "evidence": ["D2:1"], "category": 4},
            {"question": "Which colours did Caroline mention?", "answer": "red, green", "evidence": ["D1:2"], "category": 1},
            {"question": "Where does Caroline live?", "answer": "Paris; France", "evidence": ["D2:2"], "category": 3},
        ],
        "conversation": {
            "speaker_a": "Caroline",
            "speaker_b": "Melanie",
            "session_1_date_time": "1:56 pm on 8 May, 2023",
            "session_1": [
                {"speaker": "Caroline", "dia_id": "D1:1", "text": "I went to the support group on 7 May."},
                {"speaker": "Melanie", "dia_id": "D1:2", "text": "I like red and green."},
            ],
            "session_2_date_time": "10:00 am on 9 May, 2023",
            "session_2": [
                {"speaker": "Caroline", "dia_id": "D2:1", "text": "I study Psychology at university."},
                {"speaker": "Melanie", "dia_id": "D2:2", "text": "Caroline lives in Paris."},
            ],
        },
    }
]


class _MockState:
    def __init__(self):
        self.requests: list[dict] = []
        self.lock = threading.Lock()


def _reply(prompt: str) -> tuple[dict, str]:
    question = prompt.rsplit("Question:", 1)[-1].strip()
    if question.startswith("When did Caroline"):
        # Inline closed think block plus a clean short answer.
        return {"content": OPEN + "The header says 7 May, so the group met then." + CLOSE + "7 May 2023"}, "stop"
    if question.startswith("What does Caroline study"):
        # llama-server style separated reasoning field.
        return {"reasoning_content": "Session 2 states Psychology.", "content": "Psychology"}, "stop"
    if question.startswith("Which colours"):
        # Length cut-off inside an unterminated think block: must not leak.
        return {"content": OPEN + "Looking for colours, red and green appear with I like."}, "length"
    return {"content": "Paris"}, "length"


def _handler_factory(state: _MockState):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            prompt = body["messages"][-1]["content"]
            message, finish = _reply(prompt)
            with state.lock:
                state.requests.append(body)
            payload = {
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": len(prompt.split()),
                    "completion_tokens": len(json.dumps(message).split()),
                },
            }
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            return

    return Handler


def test_end_to_end_scoring_and_resume_against_mock_server(tmp_path, capsys):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "locomo10.json").write_text(json.dumps(DATASET))

    state = _MockState()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler_factory(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    checkpoint = tmp_path / "locomo_f1.jsonl"
    summary_path = tmp_path / "locomo_f1.summary.json"
    argv = [
        "--engine", "bm25", "--unit", "session", "--budget", "2500",
        "--base-url", base_url, "--concurrency", "2",
        "--out", str(checkpoint), "--summary-out", str(summary_path),
        "--data-dir", str(data_dir),
    ]
    try:
        assert harness.main(argv) == 0
        first_requests = len(state.requests)
        assert first_requests == 4

        # The reader must see the Qwen3 recommended sampling configuration.
        body = state.requests[0]
        assert (body["temperature"], body["top_p"], body["top_k"], body["min_p"]) == (0.6, 0.95, 20, 0.0)
        assert (body["seed"], body["max_tokens"]) == (42, 1600)
        assert body["presence_penalty"] == 1.0
        assert body["model"] == "Qwen3-4B-Q4_K_M"
        assert body["stream"] is False
        assert body["messages"][0]["role"] == "system"
        assert "[Session 1 | 1:56 pm on 8 May, 2023]" in body["messages"][1]["content"]

        summary = json.loads(summary_path.read_text())
        assert summary["n_evaluated"] == 4
        assert summary["overall_f1"] == 75.0
        assert summary["per_category"]["Temp"]["f1"] == 100.0
        assert summary["per_category"]["SH"]["f1"] == 100.0
        assert summary["per_category"]["OD"]["f1"] == 100.0
        assert summary["per_category"]["MH"]["f1"] == 0.0
        assert summary["truncation_count"] == 2
        assert summary["error_count"] == 0
        assert summary["mean_prompt_tokens"] > 0
        assert summary["mean_completion_tokens"] > 0
        assert summary["mean_context_tokens"] > 0
        assert summary["elapsed_sec"] >= 0.0
        targets = {row["label"]: row for row in summary["comparison"]}
        assert targets["neveremem 2500tok"]["target_f1"] == 59.77
        assert targets["neveremem 4500tok"]["target_f1"] == 54.39
        assert targets["BM25 2500tok"]["target_f1"] == 58.39
        assert targets["BM25 4500tok"]["target_f1"] == 55.73
        assert targets["Mem-T GRPO"]["target_f1"] == 58.65
        assert abs(targets["Mem-T GRPO"]["delta"] - (75.0 - 58.65)) < 1e-9

        rows = [json.loads(line) for line in checkpoint.read_text().splitlines()]
        assert len(rows) == 4
        truncated = {row["raw_category"]: row["prediction"] for row in rows if row["truncated"]}
        assert truncated == {1: "", 3: "Paris"}
        assert all(row["prediction"] != "" for row in rows if not row["truncated"])
        psychology = next(row for row in rows if row["raw_category"] == 4)
        assert psychology["prediction"] == "Psychology"
        assert psychology["thinking"] == "Session 2 states Psychology."
        dated = next(row for row in rows if row["raw_category"] == 2)
        assert dated["prediction"] == "7 May 2023"
        assert "7 May" in dated["thinking"]

        # Resuming the same checkpoint must not re-query the server.
        assert harness.main(argv) == 0
        assert len(state.requests) == first_requests
        assert json.loads(summary_path.read_text())["overall_f1"] == 75.0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    output = capsys.readouterr().out
    assert "overall F1: 75.00" in output
    assert "comparison (overall F1, 0-100)" in output
    assert "resume: 4 question ids already in checkpoint" in output


def test_checkpoint_cli_retries_error_rows_and_rejects_mismatched_config(tmp_path, monkeypatch):
    (tmp_path / "locomo10.json").write_text(json.dumps(DATASET))
    path = tmp_path / "checkpoint.jsonl"
    argv = [
        "--data-dir", str(tmp_path), "--out", str(path),
        "--summary-out", str(tmp_path / "summary.json"), "--concurrency", "1",
        "--stratified-limit", "4", "--presence-penalty", "1.0",
    ]
    questions = []

    def complete(messages, **kwargs):
        assert kwargs["presence_penalty"] == 1.0
        prompt = messages[-1]["content"]
        text = prompt.rsplit("Question:", 1)[-1]
        questions.append(text)
        if "Where does Caroline live?" in text and questions.count(text) == 1:
            return []
        message, finish_reason = _reply(prompt)
        return {"choices": [{"message": message, "finish_reason": finish_reason}]}

    monkeypatch.setattr(harness, "chat_complete", complete)
    assert harness.main(argv) == 0
    assert len(questions) == 4
    failed, = [row for row in harness.load_checkpoint(path).values() if row.error is not None]
    assert "expected a JSON object" in failed.error
    fingerprint = failed.config_fingerprint
    assert fingerprint["presence_penalty"] == 1.0
    assert fingerprint["budget"] == 2500
    assert len(fingerprint["prompt_sha256"]) == 64

    with path.open("ab") as handle:
        handle.write(b'{"question_id": "interrupted\xe3')
    assert harness.main(argv) == 0
    assert len(questions) == 5 and "Where does Caroline live?" in questions[-1]
    assert harness.load_checkpoint(path)[failed.question_id].error is None

    changed = [*argv[:-1], "0.0"]
    with pytest.raises(ValueError, match="checkpoint config mismatch.*presence_penalty"):
        harness.main(changed)
    assert harness.main([*changed, "--ignore-config-mismatch"]) == 0
    assert len(questions) == 5


def test_checkpoint_and_summary_redact_base_url_credentials(tmp_path, monkeypatch):
    (tmp_path / "locomo10.json").write_text(json.dumps(DATASET))
    checkpoint = tmp_path / "checkpoint.jsonl"
    summary_path = tmp_path / "summary.json"
    argv = [
        "--data-dir", str(tmp_path), "--out", str(checkpoint),
        "--summary-out", str(summary_path), "--concurrency", "1",
        "--base-url", "http://user:secret@127.0.0.1:18432/v1",
    ]

    def complete(messages, **kwargs):
        message, finish_reason = _reply(messages[-1]["content"])
        return {"choices": [{"message": message, "finish_reason": finish_reason}]}

    monkeypatch.setattr(harness, "chat_complete", complete)
    assert harness.main(argv) == 0

    checkpoint_text = checkpoint.read_text()
    summary_text = summary_path.read_text()
    for persisted in (checkpoint_text, summary_text):
        assert "user" not in persisted
        assert "secret" not in persisted

    rows = [json.loads(line) for line in checkpoint_text.splitlines()]
    assert rows
    assert {row["config_fingerprint"]["base_url"] for row in rows} == {"http://127.0.0.1:18432/v1"}
    assert json.loads(summary_text)["base_url"] == "http://127.0.0.1:18432/v1"


def test_presence_penalty_is_sent_when_nonzero():
    payload = harness.build_chat_payload(
        [], model="Qwen3", max_tokens=32, temperature=0.6, top_p=0.95, top_k=20,
        min_p=0.0, seed=42, presence_penalty=1.0,
    )
    assert payload["presence_penalty"] == 1.0

    zero = harness.build_chat_payload(
        [], model="Qwen3", max_tokens=32, temperature=0.6, top_p=0.95, top_k=20,
        min_p=0.0, seed=42, presence_penalty=0.0,
    )
    assert "presence_penalty" not in zero


def test_chat_complete_falls_back_when_server_rejects_thinking_flag():
    seen: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            seen.append(body)
            if "chat_template_kwargs" in body:
                payload = json.dumps({"error": {"message": "unknown field chat_template_kwargs"}}).encode()
                self.send_response(400)
            else:
                payload = json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}).encode()
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        response = harness.chat_complete(
            [{"role": "user", "content": "hi"}],
            base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
            model="Qwen3-4B-Q4_K_M",
            max_tokens=8,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            min_p=0.0,
            seed=42,
            timeout=5.0,
            retries=0,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert response["choices"][0]["message"]["content"] == "ok"
    assert len(seen) == 2
    assert "chat_template_kwargs" in seen[0] and "chat_template_kwargs" not in seen[1]


def test_parse_args_defaults_match_qwen3_recommendation():
    args = harness.parse_args([])
    assert args.base_url == "http://127.0.0.1:18432/v1"
    assert args.model == "Qwen3-4B-Q4_K_M"
    assert (args.temperature, args.top_p, args.top_k, args.min_p) == (0.6, 0.95, 20, 0.0)
    assert (args.concurrency, args.max_tokens, args.seed) == (4, 1600, 42)
    assert args.presence_penalty == 1.0
    assert args.stratified_limit is None
    assert args.any_budget is None
    assert args.engine == "chrono" and args.unit == "turn" and args.budget == 2500


def test_any_budget_rejects_nonpositive_values():
    with pytest.raises(SystemExit):
        harness.parse_args(["--any-budget", "0"])
    with pytest.raises(SystemExit):
        harness.parse_args(["--any-budget", "-12"])
    assert harness.parse_args(["--any-budget", "1"]).any_budget == 1


def test_checkpoint_fingerprint_normalizes_and_isolates_base_url():
    first = harness.checkpoint_fingerprint(_config(base_url="HTTP://LOCALHOST:18432/v1/"), "o200k")
    same = harness.checkpoint_fingerprint(_config(base_url="http://localhost:18432/v1"), "o200k")
    other = harness.checkpoint_fingerprint(_config(base_url="http://localhost:18433/v1"), "o200k")
    assert first == same
    assert first["base_url"] == "http://localhost:18432/v1"
    assert first != other
    assert first["base_url"] != other["base_url"]


def test_checkpoint_fingerprint_preserves_base_url_query_tenant():
    one = harness.checkpoint_fingerprint(_config(base_url="http://localhost:18432/v1?tenant=one"), "o200k")
    two = harness.checkpoint_fingerprint(_config(base_url="http://localhost:18432/v1?tenant=two"), "o200k")
    assert one != two
    assert one["base_url"] == "http://localhost:18432/v1?tenant=one"
    assert two["base_url"] == "http://localhost:18432/v1?tenant=two"
