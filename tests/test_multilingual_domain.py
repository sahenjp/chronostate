from dataclasses import replace
from statistics import mean

import pytest

from memsearch.engine.chrono_resonance import ChronoResonanceRetriever, ConversationIndexCache
from memsearch.engine.features import extract_features
from memsearch.engine.temporal import annotate_relative_dates, resolve_calendar_atoms
from memsearch.engine.wavefront import score_wavefront
from memsearch.eval.bm25_baseline import BM25BaselineRetriever
from memsearch.eval.metrics import TokenCounter, strict_all_recall
from memsearch.types import Conversation, EvalQuestion, Session, Turn


def conversation(name, rows):
    sessions = []
    for pos, (timestamp, turns) in enumerate(rows):
        session_id = f"session-{pos}"
        sessions.append(Session(session_id, tuple(
            Turn(key, speaker, text, session_id, i)
            for i, (key, speaker, text) in enumerate(turns, 1)
        ), timestamp))
    return Conversation(name, tuple(sessions))


def question(query, evidence, as_of="2025-03-12"):
    return EvalQuestion("probe", query, "", "", tuple(evidence.split()), "", metadata={"question_date": as_of})


@pytest.fixture(scope="module")
def counter():
    counter = TokenCounter()
    if counter.backend == "regex-unicode-fallback":
        pytest.skip("the probe budgets use the o200k tokenizer")
    return counter


def compare(conv, probes, counter, budget=270):
    chrono, bm25 = ChronoResonanceRetriever(), BM25BaselineRetriever()
    recall = [[], []]
    for query, evidence, required_text in probes:
        q = question(query, evidence)
        for i, engine in enumerate((chrono, bm25)):
            result = engine.retrieve(conv, q, budget, counter)
            assert counter.count(result.rendered_context) == result.used_tokens <= budget
            recall[i].append(strict_all_recall(q.evidence_turn_ids, result.retrieved_turn_ids))
            if i == 0:
                assert required_text in result.rendered_context, (query, result.rendered_context)
    scores = tuple(mean(values) for values in recall)
    print(f"{conv.id}: Chrono {sum(recall[0]):g}/{len(probes)}, BM25 {sum(recall[1]):g}/{len(probes)}")
    assert scores[0] == 1.0 and scores[0] > scores[1]


def test_japanese_calendar_preferences_and_changed_address(counter):
    conv = conversation("Japanese conversation", (
        ("2025-02-19", (
            ("old", "真帆", "配送先は大阪の事務所です。平日は午後に受け取れます。"),
            ("delivery", "玲", "集荷の日付は出荷が確定した時点で案内します。受け取りに必要な伝票は受付に預けておきます。"),
        )),
        ("2025-03-02", (
            ("taste", "真帆", "無糖のジャスミン茶が好き。砂糖入りの飲み物は苦手です。"),
            ("bottles", "玲", "茶葉は涼しい場所に保管できます。容器は旅行に持っていくなら軽量なものが便利です。"),
        )),
        ("2025-03-08", (
            ("theatre", "真帆", "昨日、北浜で映画の試写会に参加した。会場は水上劇場だった。"),
            ("tickets", "玲", "前売り券は窓口だけで販売していました。招待券の引き換えには申込時の番号が必要です。"),
        )),
        ("2025-03-10", (
            ("recent", "真帆", "先週、在庫を西館へ移した。台帳は青いファイルに入れた。"),
            ("new", "真帆", "配送先は京都の倉庫に変更しました。入口は通りに面しています。"),
            ("next", "玲", "来月は陶芸教室を再開します。釉薬の準備は当日の朝に行い、作品は一週間後に窯から出す予定です。"),
        )),
        ("2025-03-11", (
            ("distractor", "真帆", "昨日の上映会は予約しなかった。劇場前の広場で屋台を見て帰った。"),
            ("inventory", "玲", "東館の棚卸しは今週行います。作業記録は緑のファイルにまとめます。"),
        )),
    ))
    compare(conv, (
        ("2025年3月7日に参加した映画試写会の会場はどこ？", "theatre", "水上劇場"),
        ("2025年3月の先週に西館へ在庫を移したとき、台帳をどこに入れた？", "recent", "青いファイル"),
        ("2025年4月に再開予定の陶芸教室は何月と話していた？", "next", "来月 [2025-04]"),
        ("私の飲み物の好みは？", "taste", "無糖のジャスミン茶"),
        ("以前と現在の配送先を比較して。", "old new", "京都の倉庫"),
    ), counter)


def test_mixed_japanese_english_code_lookup(counter):
    conv = conversation("JA/EN engineering notes", (
        ("2025-03-01", (
            ("http", "Akira", "HTTP 504 showed up in the gateway dashboard. The in-flight request was cancelled by the proxy."),
            ("render", "Mina", "SSR の変更は別のパッチにする。テンプレート側の session_cookie を先に確認した。"),
        )),
        ("2025-03-03", (
            ("config", "Mina", "retry_budget の読み込みは src/worker/dispatch.py。上限を超えたジョブは隔離キューに送る。"),
            ("flag", "Akira", "featureFlag を有効にしてもレプリカ間のキャッシュは共有されない。手順は運用手順書に書いた。"),
        )),
        ("2025-03-05", (
            ("checksum", "Mina", "validate_checksum が短い入力で E204 を返す。原因はドキュメントにない空バッファの分岐。"),
            ("ui", "Akira", "E204 on the integration dashboard is a synthetic UI status. It is expected during a dry run."),
        )),
        ("2025-03-10", (
            ("frontend", "Mina", "src/client/dispatch.py は別の実装。画面のイベントを受け取り、処理待ち一覧に入力時刻を記録する。"),
            ("tests", "Akira", "The gateway contract tests were moved from smoke to integration. CI skips the synthetic endpoint when the flag is disabled."),
        )),
    ))
    compare(conv, (
        ("retryBudgetの設定はどのソースファイルで読む？", "config", "src/worker/dispatch.py"),
        ("feature_flag を有効にするとキャッシュは共有される？", "flag", "共有されない"),
        ("validateChecksumでE204になるのはどの分岐？", "checksum", "空バッファ"),
        ("src/client/dispatch.pyでは何の時刻を記録する？", "frontend", "入力時刻"),
    ), counter, budget=150)


def test_non_dialogue_documents_and_logs(counter):
    conv = conversation("Operations records", (
        ("2025-03-04", (
            ("tier", "doc", "The database runs on the storage tier tagged Aurora. Nightly snapshots use the default policy."),
            ("old", "log", "sync_window = 30 min"),
            ("legacy", "doc", "The former sync window for the inventory pipeline was booked for every half hour, with a maintenance exception."),
        )),
        ("2025-03-06", (
            ("queue", "system", "The ingestion queue reached its maximum threshold during the nightly snapshot. A second worker resumed loading at dawn."),
            ("network", "log", "availability_zone = north-2. Network routing for the inventory pipeline was moved during the storage migration."),
        )),
        ("2025-03-07", (
            ("warning", "doc", "For the inventory pipeline, the primary log shows the old sync window whenever the read-only replica is queried."),
            ("topic", "system", "The status topic uses compact retention. Stale checkpoints are archived before each storage migration."),
        )),
        ("2025-03-09", (
            ("new", "log", "sync_window = 5 min"),
            ("storage", "doc", "The storage migration completed at midnight. The Aurora tier was retained and the cache index was rebuilt."),
        )),
    ))
    compare(conv, (
        ("What is the current sync window for the inventory pipeline?", "new", "sync_window = 5 min"),
        ("Compare the previous and current syncWindow values.", "old new", "sync_window = 30 min"),
    ), counter, budget=150)


@pytest.mark.parametrize(("phrase", "atom", "annotation"), (
    ("昨日", "ymd:2025-03-09", "2025-03-09"),
    ("先週", "week:2025-10", "2025-03-03〜2025-03-09"),
    ("来月", "ym:2025-04", "2025-04"),
))
def test_japanese_calendar_uses_precision_and_session_anchor(phrase, atom, annotation):
    timestamp = "2025年3月10日"
    text = f"{phrase}に切り替えました。"
    assert atom in resolve_calendar_atoms(text, timestamp)
    assert not resolve_calendar_atoms(text, None)
    annotated = f"{phrase} [{annotation}]に切り替えました。"
    assert annotate_relative_dates(text, timestamp) == annotated
    assert annotate_relative_dates(annotated, timestamp) == annotated
    assert "ym:2025-03" in resolve_calendar_atoms("２０２５年３月", None)


def test_universal_tokens_keep_script_boundaries_and_source_offsets():
    text = "Cafe\u0301, Küche, Αθήνα, हिन्दी, 昨日カタカナひらがな漢字retryBudgetとretry_budget、E204、src/worker/dispatch.py、１２．５"
    fs = extract_features(text)
    assert {"lex:café", "lex:küche", "lex:αθήνα", "lex:हिन्दी", "g2:昨日", "g3:カタカ", "g3:ひらが",
            "g2:漢字", "id:retry_budget", "id:e204", "path:src/worker/dispatch.py", "num:12.5"} <= fs.atoms.keys()
    assert fs.atoms["id:retry_budget"] == 2
    assert text[fs.offsets[fs.positions["g3:カタカ"][0]]:].startswith("カタカ")


def test_state_chain_uses_timestamps_and_walks_from_values_to_related_turns():
    conv = conversation("state-chain", (
        ("2025-03-10", (("third", "log", "replica_region = Dublin"),)),
        ("2025-03-02", (("first", "doc", "replica_region = Montréal"),)),
        ("2025-03-06", (("second", "system", "replica_region = Oslo"),)),
        ("2025-03-08", (("other", "system", "backup_region = Montréal"),)),
    ))
    index = ConversationIndexCache().get(conv)
    chain, = index.state_chains
    assert [(index.records[row.turn_index].turn.id, row.value) for row in chain.observations] == [
        ("first", "montréal"), ("second", "oslo"), ("third", "dublin"),
    ]
    assert all(row.verbosity == 0 for row in index.records)
    without_chain = replace(index, state_postings={})
    for query, target, anchor in (
        ("Current replica_region?", 0, "2025-03-12"),
        ("Current replica_region?", 2, "2025-03-08"),
        ("Compare Montréal and Dublin", 2, "2025-03-12"),
        ("When was Oslo the replica_region?", 1, "2025-03-12"),
    ):
        with_graph = {item.index: item.score for item in score_wavefront(index, query, anchor).turns}
        plain = {item.index: item.score for item in score_wavefront(without_chain, query, anchor).turns}
        assert with_graph[target] > plain[target], query


def test_repeated_prose_frame_keeps_numeric_units_separate():
    conv = conversation("measurements", (
        ("2025-03-02", (("first", "doc", "Der Grenzwert für Nordlager beträgt 15 Sekunden."),)),
        ("2025-03-06", (("another_unit", "log", "Der Grenzwert für Nordlager beträgt 20 Minuten."),)),
        ("2025-03-10", (("second", "system", "Der Grenzwert für Nordlager beträgt 60 Sekunden."),)),
    ))
    index = ConversationIndexCache().get(conv)
    chain, = index.state_chains
    assert not chain.explicit
    assert [(index.records[row.turn_index].turn.id, row.value) for row in chain.observations] == [
        ("first", "15"), ("second", "60"),
    ]


def test_a_resolved_lookback_activates_temporal_packing():
    conv = conversation("lookback", (("2025-03-05", (("meeting", "doc", "Budget approval was signed."),)),))
    index = ConversationIndexCache().get(conv)
    wave = score_wavefront(index, "What was signed a week ago?", "2025-03-12")
    assert wave.temporal_query
    assert "ymd:2025-03-05" in wave.query_temporal_atoms


def test_speaker_profile_invariant_under_renaming(counter):
    conv = conversation("profile", (
        ("2025-03-01", (
            ("q1", "user", "My cello case is cobalt."),
            ("r1", "assistant", "A sturdy shell protects the instrument in transit. It is worth checking the hinges and buckles before bringing the instrument on a train, especially if the case is old."),
        )),
        ("2025-03-04", (
            ("q2", "user", "I practice near the kitchen."),
            ("r2", "assistant", "Using a stand with a wide base can help keep sheet music organized. Storing the instrument dry after each practice session is important, and you can keep the cleaning cloth in a separate pocket."),
        )),
    ))
    renames = {"user": "keeper", "assistant": "scribe"}
    renamed = replace(conv, sessions=tuple(replace(session, id=f"別 {i}", turns=tuple(
        replace(turn, speaker=renames[turn.speaker], session_id=f"別 {i}") for turn in session.turns
    )) for i, session in enumerate(conv.sessions)))
    retriever = ChronoResonanceRetriever()
    q = question("What color is my cello case?", "q1")
    result = retriever.retrieve(conv, q, 225, counter)
    alternative = retriever.retrieve(renamed, q, 225, counter)
    for variant in (conv, renamed):
        assert [record.verbosity for record in retriever.cache.get(variant).records] == [-1, 1, -1, 1]
    assert [(row.turn.id, row.rank, row.score) for row in result.retrieved] == [
        (row.turn.id, row.rank, row.score) for row in alternative.retrieved
    ]
