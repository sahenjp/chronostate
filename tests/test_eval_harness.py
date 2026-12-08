from __future__ import annotations

import json

import pytest

from memsearch.eval.bm25_baseline import BM25BaselineRetriever
from memsearch.engine.packer import format_context
from memsearch.eval.datasets import iter_longmemeval_streaming, load_locomo, locomo_conversation, longmemeval_example
from memsearch.eval.metrics import (
    TokenCounter,
    any_hit_recall,
    f1_score,
    locomo_f1,
    mean_turn_recall,
    normalize_answer,
    session_all_recall,
    strict_all_recall,
)
from memsearch.eval.runner import eval_one, load_benchmark, summarize


def test_recall_definitions():
    gold = {"a", "b"}
    assert strict_all_recall(gold, {"a", "b", "c"}) == 1.0
    assert strict_all_recall(gold, {"a"}) == 0.0
    assert mean_turn_recall(gold, {"a"}) == 0.5
    assert any_hit_recall(gold, {"a"}) == 1.0
    assert any_hit_recall(gold, {"c"}) == 0.0
    assert strict_all_recall(set(), {"a"}) is None
    assert mean_turn_recall(set(), {"a"}) is None
    assert any_hit_recall(set(), {"a"}) is None
    assert session_all_recall({"S1", "S2"}, {"S1", "S2", "S3"}) == 1.0
    assert session_all_recall({"S1", "S2"}, {"S1"}) == 0.0
    assert session_all_recall(set(), {"S1"}) is None


def test_official_locomo_f1_normalization_and_stemming():
    assert normalize_answer("The cats, and dogs!") == "cats dogs"
    # Porter stemming makes plural inflections match after normalization.
    assert f1_score("the cats", "cat") == 1.0
    assert f1_score("cat dog", "cat") == 2 * (0.5 * 1.0) / 1.5
    # Category 1 averages the best F1 for each comma-separated gold subanswer.
    assert locomo_f1("red, blue", "red, green", 1) == 0.5
    assert locomo_f1("7 May 2023", "7 May 2023", 2) == 1.0
    # Category 3 strips world-knowledge alternatives after semicolons.
    assert locomo_f1("Psychology", "Psychology; sociology", 3) == 1.0


def test_locomo_loader_schema_and_categories(tmp_path):
    payload = [{
        "sample_id": "conv-test",
        "qa": [
            {"question": "When?", "answer": "today", "evidence": ["D1:1"], "category": 2},
            {"question": "Direct?", "answer": "yes", "evidence": ["D1:2"], "category": 4},
            {"question": "False premise?", "evidence": ["D1:1"], "category": 5},
        ],
        "conversation": {
            "speaker_a": "A", "speaker_b": "B",
            "session_1_date_time": "1:00 pm on 1 May, 2023",
            "session_1": [
                {"speaker": "A", "dia_id": "D1:1", "text": "today"},
                {"speaker": "B", "dia_id": "D1:2", "text": "yes"},
            ],
        },
    }]
    path = tmp_path / "locomo10.json"
    path.write_text(json.dumps(payload))
    examples = load_locomo(path)
    assert len(examples) == 2
    assert examples[0].question.category == "Temp"
    assert examples[1].question.category == "SH"
    assert examples[0].question.evidence_turn_ids == ("D1:1",)
    turn = examples[0].conversation.sessions[0].turns[0]
    assert (turn.id, turn.speaker, turn.text, turn.session_id) == ("D1:1", "A", "today", "S1")

    assert [e.question.category for e in load_benchmark("locomo", tmp_path)["locomo"]] == ["Temp", "SH"]
    all_examples = load_benchmark("locomo", tmp_path, include_adversarial=True)["locomo"]
    assert [e.question.category for e in all_examples] == ["Temp", "SH", "ADV"]
    row = eval_one((all_examples[-1], "bm25", "session", 1.5, 0.75, 500))
    assert row["gold_session_ids"] == ["S1"]
    assert row["session_all_recall"] == 1.0
    assert summarize([row], "locomo")["categories"]["ADV"]["session_all_recall"]["mean"] == 1.0


def test_locomo_conversation_includes_blip_caption_in_turn_text():
    raw = {
        "sample_id": "conv-caption",
        "conversation": {
            "speaker_a": "A",
            "speaker_b": "B",
            "session_1_date_time": "1:00 pm on 1 May, 2023",
            "session_1": [
                {
                    "speaker": "A",
                    "dia_id": "D1:1",
                    "text": "Look at this",
                    "blip_caption": "a photo of a cat.",
                },
                {"speaker": "B", "dia_id": "D1:2", "text": "No photo"},
                {
                    "speaker": "A",
                    "dia_id": "D1:3",
                    "text": "  ",
                    "blip_caption": " a sunset. ",
                },
            ],
        },
    }
    turns = locomo_conversation(raw).sessions[0].turns
    assert turns[0].text == "Look at this [shared a photo of a cat]"
    assert turns[1].text == "No photo"
    assert turns[2].text == "[shared a sunset]"


def test_longmemeval_loader_preserves_has_answer_and_abstention():
    row = {
        "question_id": "abc_abs",
        "question_type": "single-session-user",
        "question": "What pet?",
        "question_date": "2023/05/30 (Tue) 23:40",
        "answer": "not mentioned",
        "answer_session_ids": ["answer_x_abs"],
        "haystack_dates": ["2023/05/20 (Sat) 02:21"],
        "haystack_session_ids": ["s1"],
        "haystack_sessions": [[
            {"role": "user", "content": "I have a cat", "has_answer": False},
            {"role": "assistant", "content": "Nice cat", "has_answer": True},
        ]],
    }
    example = longmemeval_example(row)
    assert example.question.category == "SSU"
    assert example.question.is_abstention is True
    turns = example.conversation.sessions[0].turns
    assert turns[0].has_answer is False
    assert turns[1].has_answer is True
    assert example.question.evidence_turn_ids == ("s1:2",)


def test_bm25_turn_retrieval_and_budgeting():
    row = {
        "question_id": "q1",
        "question_type": "single-session-user",
        "question": "What degree did I graduate with?",
        "question_date": "2023/05/30",
        "answer": "Business Administration",
        "answer_session_ids": ["answer_s"],
        "haystack_dates": ["d1", "d2"],
        "haystack_session_ids": ["noise", "answer_s"],
        "haystack_sessions": [
            [{"role": "user", "content": "cooking pasta recipes"}],
            [{"role": "user", "content": "I graduated with a Business Administration degree", "has_answer": True}],
        ],
    }
    example = longmemeval_example(row)
    counter = TokenCounter(prefer_qwen3=False)
    retriever = BM25BaselineRetriever(unit="turn", k1=1.5, b=0.75)
    result = retriever.retrieve(example.conversation, example.question, 10_000, counter)
    assert "answer_s:1" in result.retrieved_turn_ids
    assert strict_all_recall(example.question.evidence_turn_ids, result.retrieved_turn_ids) == 1.0

    tiny = retriever.retrieve(example.conversation, example.question, 1, counter)
    assert tiny.used_tokens <= 1
    assert len(tiny.retrieved) <= 1


def test_bm25_session_retrieval_flattens_turns():
    row = {
        "question_id": "q1",
        "question_type": "single-session-user",
        "question": "degree graduate",
        "question_date": "d",
        "answer": "x",
        "answer_session_ids": ["s"],
        "haystack_dates": ["d"],
        "haystack_session_ids": ["s"],
        "haystack_sessions": [[
            {"role": "user", "content": "I graduate soon", "has_answer": True},
            {"role": "assistant", "content": "congratulations"},
        ]],
    }
    example = longmemeval_example(row)
    result = BM25BaselineRetriever(unit="session").retrieve(
        example.conversation, example.question, 10_000, TokenCounter(prefer_qwen3=False)
    )
    assert result.retrieved_turn_ids == {"s:1", "s:2"}
    assert all(item.unit == "session" for item in result.retrieved)


def test_token_counter_positive_and_backend_documented():
    counter = TokenCounter(prefer_qwen3=False)
    assert counter.count("hello world") > 0
    assert counter.backend.startswith(("tiktoken", "regex", "qwen3"))


def test_bm25_budgets_ordinal_headers_and_gap_markers():
    example = longmemeval_example({
        "question_id": "q1", "question_type": "single-session-user", "question": "keyword",
        "haystack_dates": ["2024-01-02"], "haystack_session_ids": ["answer_hidden"],
        "haystack_sessions": [[
            {"role": "user", "content": "keyword first"},
            {"role": "assistant", "content": "omitted " * 100},
            {"role": "user", "content": "keyword last"},
        ]],
    })
    counter = TokenCounter(prefer_qwen3=False)
    expected = "[Session 1 | 2024-01-02]\nuser: keyword first\n...\nuser: keyword last"
    budget = counter.count(expected)
    turn_engine = BM25BaselineRetriever(unit="turn")
    result = turn_engine.retrieve(example.conversation, example.question, budget, counter)
    assert format_context(result) == expected
    assert result.used_tokens == budget
    lower = turn_engine.retrieve(example.conversation, example.question, budget - 1, counter)
    assert len(lower.retrieved) == 1 and counter.count(format_context(lower)) == lower.used_tokens <= budget - 1

    session_engine = BM25BaselineRetriever(unit="session")
    session = example.conversation.sessions[0]
    result = session_engine.retrieve(example.conversation, example.question, counter.count(session.text), counter)
    assert not result.retrieved and result.used_tokens == 0 and format_context(result) == ""


def test_runner_rejects_nonpositive_any_budget(capsys):
    from memsearch.eval import runner

    for value in ("0", "-8"):
        try:
            runner.main(["--any-budget", value])
        except SystemExit as error:
            assert error.code != 0
        else:  # pragma: no cover - defensive assertion path
            raise AssertionError("runner accepted a non-positive --any-budget")
    captured = capsys.readouterr()
    assert "--any-budget must be a positive token count" in captured.err


def test_native_session_recall_includes_sessions_without_annotated_turns():
    example = longmemeval_example({
        "question_id": "session-native",
        "question_type": "multi-session",
        "question": "Tell me about the park and museum visits",
        "haystack_session_ids": ["park", "museum"],
        "haystack_dates": ["2023-04-01", "2023-04-05"],
        "haystack_sessions": [
            [{"role": "user", "content": "The woodland park was beautiful.", "has_answer": True}],
            [{"role": "user", "content": "I saw textile exhibits at the museum."}],
        ],
        "answer_session_ids": ["park", "museum"],
    })
    row = eval_one((example, "bm25", "session", 1.5, 0.75, 4500))
    assert row["gold_turn_ids"] == ["park:1"]
    assert row["gold_session_ids"] == ["museum", "park"]
    assert row["session_all_recall"] == 1.0


def test_iter_longmemeval_streaming_reads_multichunk_nested_unicode_rows(tmp_path):
    payload = [
        {
            "question_id": "escaped",
            "text": "He said \\\"multi-chunk\\\" then smiled ☃",
            "nested": {"items": [1, {"inner": "} ] \\"}, None]},
        },
        {"question_id": "unicode-雪", "nested": [{"a": "[{\\"}]},
    ]
    path = tmp_path / "longmemeval_m_cleaned.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    assert list(iter_longmemeval_streaming(path, chunk_size=17)) == payload


def test_iter_longmemeval_streaming_handles_empty_and_whitespace_arrays(tmp_path):
    path = tmp_path / "empty.json"
    path.write_text("  \n [ \n ]  \n", encoding="utf-8")
    assert list(iter_longmemeval_streaming(path, chunk_size=3)) == []


@pytest.mark.parametrize("whitespace", ["\u00a0", "\u000b"])
@pytest.mark.parametrize("chunk_size", [None, 1, 4])
def test_iter_longmemeval_streaming_rejects_non_json_whitespace(tmp_path, whitespace, chunk_size):
    path = tmp_path / "bad-whitespace.json"
    path.write_text("[]" + whitespace, encoding="utf-8")
    kwargs = {} if chunk_size is None else {"chunk_size": chunk_size}
    with pytest.raises(ValueError, match="trailing data"):
        list(iter_longmemeval_streaming(path, **kwargs))


@pytest.mark.parametrize("whitespace", ["\u00a0", "\u000b"])
@pytest.mark.parametrize("chunk_size", [None, 1, 4])
def test_iter_longmemeval_streaming_rejects_non_json_whitespace_inside_array(tmp_path, whitespace, chunk_size):
    path = tmp_path / "bad-inner-whitespace.json"
    path.write_text("[{}" + whitespace + "{}]", encoding="utf-8")
    kwargs = {} if chunk_size is None else {"chunk_size": chunk_size}
    with pytest.raises(ValueError):
        list(iter_longmemeval_streaming(path, **kwargs))


def test_metric_summary_reports_elapsed_ms_percentiles():
    base = {
        "category": "x",
        "strict_all_recall": 1.0,
        "mean_turn_recall": 1.0,
        "any_hit_recall": 1.0,
        "session_all_recall": 1.0,
        "used_tokens": 1,
        "retrieved_turns": 1,
        "gold_turns": 1,
        "is_abstention": False,
    }
    rows = [dict(base, elapsed_ms=float(ms)) for ms in range(1, 101)]
    latency = summarize(rows, "longmemeval_m")["overall"]["elapsed_ms"]
    assert latency["mean_ms"] == 50.5
    assert latency["p50_ms"] == 50.0
    assert latency["p95_ms"] == 95.0


def test_longmemeval_m_examples_stream_with_benchmark_identity(tmp_path):
    payload = [{
        "question_id": "m-1",
        "question_type": "multi-session",
        "question": "What changed?",
        "question_date": "2023/05/30 (Tue) 23:40",
        "answer": "the job",
        "answer_session_ids": ["s1"],
        "haystack_dates": ["2023/05/20 (Sat) 02:21"],
        "haystack_session_ids": ["s1"],
        "haystack_sessions": [[{"role": "user", "content": "I changed jobs", "has_answer": True}]],
    }]
    path = tmp_path / "longmemeval_m_cleaned.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    from memsearch.eval.datasets import iter_longmemeval_examples

    examples = iter_longmemeval_examples(path, chunk_size=11)
    first = next(examples)
    assert first.question.benchmark == "longmemeval_m"
    assert first.conversation.metadata["benchmark"] == "longmemeval_m"
    assert first.question.evidence_turn_ids == ("s1:1",)


def test_longmemeval_m_workers_are_capped_for_memory_bounded_evaluation():
    from memsearch.eval.runner import memory_bounded_workers

    assert memory_bounded_workers("longmemeval_m", 16) <= 2
    assert memory_bounded_workers("longmemeval_m", 1) == 1
    assert memory_bounded_workers("longmemeval_s", 16) == 16


def test_evaluate_streaming_examples_accepts_one_pass_iterator_and_preserves_order():
    from memsearch.eval.runner import evaluate_streaming_examples

    def make_row(qid):
        return {
            "question_id": qid,
            "question_type": "single-session-user",
            "question": "keyword",
            "haystack_dates": ["d"],
            "haystack_session_ids": [f"s-{qid}"],
            "haystack_sessions": [[{"role": "user", "content": "keyword evidence", "has_answer": True}]],
        }

    examples = (longmemeval_example(make_row(f"q{i}")) for i in range(3))
    rows = evaluate_streaming_examples(
        examples,
        engine="bm25",
        unit="session",
        k1=1.5,
        b=0.75,
        budget=500,
        workers=1,
        tokenizer="o200k",
    )
    assert [row["question_id"] for row in rows] == ["q0", "q1", "q2"]
    assert all(row["strict_all_recall"] == 1.0 for row in rows)


def test_runner_longmemeval_m_streams_and_writes_summary(tmp_path):
    payload = []
    for idx in range(2):
        payload.append({
            "question_id": f"m-{idx}",
            "question_type": "single-session-user",
            "question": "keyword",
            "question_date": "2023/05/30",
            "answer": "evidence",
            "answer_session_ids": [f"s{idx}"],
            "haystack_dates": ["2023/05/20"],
            "haystack_session_ids": [f"s{idx}"],
            "haystack_sessions": [[{"role": "user", "content": "keyword evidence", "has_answer": True}]],
        })
    (tmp_path / "longmemeval_m_cleaned.json").write_text(json.dumps(payload), encoding="utf-8")
    results_dir = tmp_path / "results"

    from memsearch.eval import runner

    rc = runner.main([
        "--benchmark", "longmemeval_m",
        "--engine", "bm25",
        "--unit", "session",
        "--workers", "1",
        "--any-budget", "500",
        "--data-dir", str(tmp_path),
        "--results-dir", str(results_dir),
    ])
    assert rc == 0
    files = list(results_dir.glob("bm25_longmemeval_m_session_500tok_*.json"))
    assert len(files) == 1
    output = json.loads(files[0].read_text())
    summary = output["benchmarks"]["longmemeval_m"]
    assert output["dataset_stats"]["longmemeval_m"]["questions"] == 2
    assert summary["n"] == 2
    assert summary["overall"]["strict_all_recall"]["mean"] == 1.0
    assert summary["overall"]["elapsed_ms"]["mean_ms"] >= 0.0
    assert len(summary["rows"]) == 2


def test_iter_longmemeval_streaming_rejects_trailing_comma_and_garbage(tmp_path):
    valid = tmp_path / "valid.json"
    valid.write_text('[{"a": 1}, {"b": [2, {"c": 3}]}]', encoding="utf-8")
    assert list(iter_longmemeval_streaming(valid, chunk_size=4)) == [{"a": 1}, {"b": [2, {"c": 3}]}]

    trailing_comma = tmp_path / "trailing-comma.json"
    trailing_comma.write_text('[{"a": 1},]', encoding="utf-8")
    for chunk_size in (4, 1024):
        try:
            list(iter_longmemeval_streaming(trailing_comma, chunk_size=chunk_size))
        except ValueError as error:
            assert "trailing comma" in str(error)
        else:
            raise AssertionError("trailing comma was accepted")

    trailing_garbage = tmp_path / "trailing-garbage.json"
    trailing_garbage.write_text('[{"a": 1}] extra', encoding="utf-8")
    for chunk_size in (4, 1024):
        try:
            list(iter_longmemeval_streaming(trailing_garbage, chunk_size=chunk_size))
        except ValueError as error:
            assert "trailing data" in str(error)
        else:
            raise AssertionError("trailing garbage was accepted")
