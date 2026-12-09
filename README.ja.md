# ChronoResonance

[English](README.md)

ChronoResonance は、複数回に分かれた長い対話向けの決定論的な検索エンジンです。Python の検索コアは CPU 上で Python 標準ライブラリだけで動きます。内部で LLM を呼ばず、密ベクトル、BM25、TF-IDF cosine、RRF、MMR、PageRank も使いません。

このリポジトリには、下の測定に使った評価コードも入っています。公開ベンチマークを取得し、トークン数を数え、検索再現率と LoCoMo の回答モデル F1 を採点します。

## ベンチマーク結果

![4500トークンでの検索再現率と回答モデルF1](docs/assets/comparison_4500tok.png)

### Python 版の 4,500 トークンにおける TURN 再現率

TURN は、正解の証拠ターンをすべて取り出した場合だけ 1 になる厳密な再現率です。MEAN は証拠ターン単位の平均再現率、SESSION は正解セッションをすべて取り出した場合だけ 1 になる厳密な再現率です。ChronoResonance の列は `qwen3-exact` と `o200k_base` の順です。どちらのトークン計測でも予算超過は 0 件でした。BM25 と neveremem の列は引用した参照値で、この表のために再実行した値ではありません。

| ベンチマーク | カテゴリ | qwen3-exact | o200k_base | BM25 参照値 | neveremem 参照値 |
|---|---:|---:|---:|---:|---:|
| LoCoMo | MH | 0.584 | 0.594 | 0.36 | 0.46 |
| LoCoMo | Temp | 0.925 | 0.925 | 0.87 | 0.91 |
| LoCoMo | OD | 0.573 | 0.573 | 0.48 | 0.51 |
| LoCoMo | SH | 0.988 | 0.988 | 0.94 | 0.97 |
| LongMemEval-S | SSU | 0.984 | 0.984 | 0.97 | 0.95 |
| LongMemEval-S | SSA | 1.000 | 1.000 | 1.00 | 0.93 |
| LongMemEval-S | SSP | 0.867 | 0.833 | 0.47 | 0.73 |
| LongMemEval-S | Multi | 0.872 | 0.880 | 0.06 | 0.79 |
| LongMemEval-S | Temp | 0.955 | 0.962 | 0.15 | 0.86 |
| LongMemEval-S | KU | 1.000 | 1.000 | 0.01 | 0.97 |

| ベンチマーク | トークンカウンタ | TURN | MEAN | SESSION |
|---|---|---:|---:|---:|
| LoCoMo | qwen3-exact | 0.877 | 0.921 | 0.936 |
| LoCoMo | o200k_base | 0.879 | 0.922 | 0.938 |
| LongMemEval-S | qwen3-exact | 0.944 | 0.968 | 0.962 |
| LongMemEval-S | o200k_base | 0.946 | 0.968 | 0.964 |

LoCoMo はカテゴリ 1-4 の 1,540 問です。LongMemEval-S は 500 問です。

### LoCoMo の回答モデル F1

全 1,540 問を対象にした測定です。回答モデルは `Qwen3-4B-Q4_K_M` で、thinking モードを有効にしました。トークンは `qwen3-exact` で数え、LoCoMo 公式のトークン F1 正規化で採点しました。

| システム | 全体 F1 | MH | Temp | OD | SH | 切り捨て | エラー |
|---|---:|---:|---:|---:|---:|---:|---:|
| ChronoResonance 2500tok | 59.59 | 45.19 | 66.24 | 27.36 | 65.55 | 0 | 0 |
| ChronoResonance 4500tok | 59.82 | 44.30 | 68.06 | 30.65 | 65.20 | 4 | 0 |
| neveremem 2500tok ref | 59.77 |  |  |  |  |  |  |
| neveremem 4500tok ref | 54.39 |  |  |  |  |  |  |
| BM25 2500tok ref | 58.39 |  |  |  |  |  |  |
| BM25 4500tok ref | 55.73 |  |  |  |  |  |  |
| Mem-T GRPO ref | 58.65 |  |  |  |  |  |  |

ChronoResonance は、トークン予算内で相対日付の後ろに解決済み日付（例: [10 May 2023]）を補ってコンテキストに入れます。neveremem、Mem-T GRPO、公開 BM25 の数値は引用した参照値で、ローカルで実行した結果ではありません。

### Python 版の 500 トークンの狭い予算における再現率

![500トークンでの検索再現率](docs/assets/comparison_500tok.png)

ChronoResonance の列は `o200k_base` と `qwen3-exact` の順です。どちらのトークン計測でも予算超過は 0 件でした。

| ベンチマーク | 指標 | o200k_base | qwen3-exact | neveremem ref |
|---|---:|---:|---:|---:|
| LoCoMo | TURN | 0.848 | 0.843 | 0.841 |
| LoCoMo | MEAN | 0.894 | 0.891 | 0.891 |
| LoCoMo | SESSION | 0.909 | 0.906 | 0.860 |
| LongMemEval-S | TURN | 0.942 | 0.933 | 0.754 |
| LongMemEval-S | MEAN | 0.964 | 0.958 | 0.829 |
| LongMemEval-S | SESSION | 0.960 | 0.956 | 0.680 |
| LongMemEval-S | SSA | 1.000 | 1.000 | 0.790 |
| LongMemEval-S | SSU | 0.984 | 0.984 | 0.970 |
| LongMemEval-S | KU | 1.000 | 0.986 | 0.890 |
| LongMemEval-S | Temp | 0.947 | 0.924 | 0.720 |
| LongMemEval-S | SSP | 0.833 | 0.833 | 0.600 |
| LongMemEval-S | Multi | 0.880 | 0.880 | 0.620 |

LongMemEval-S は 500 問です。500 トークン制約の LoCoMo 測定はカテゴリ 1-5 の 1,986 問です。

### Rust 版の日英バイリンガルコア

`rust/` には、Python 版とは別の実装である `chronostate-core` が入っています。依存クレートは `serde` と `serde_json` だけで、`append_turn` による追記型の索引付けに対応しています。測定したベンチマークではクエリは 1 ms 未満でした。予算は正確な BPE ではなく、Rust 内蔵の保守的なトークン推定器で数えます。このため Rust の表は推定トークン数として示しています。

日本語と英語を混ぜた検証セットは、相対日付と言語またぎの概念を尋ねる 7 問で構成されています。7/7 問に合格し、クエリ時間は p50 が 0.025 ms、p95 が 0.046 ms、最大 RSS は 6.1 MiB でした。

| ベンチマーク | 予算 | 問題数 | 厳密 TURN | クエリ p50 | 最大 RSS |
|---|---:|---:|---:|---:|---:|
| LoCoMo | 4,500 推定トークン | 1,540 | 83.34% | 0.209 ms | 9.6 MiB |
| LoCoMo | 500 推定トークン | 1,986 | 82.20% | 0.242 ms | 9.6 MiB |
| LongMemEval-S | 4,500 推定トークン | 500 | 93.53% | 0.347 ms | 23.4 MiB |
| LongMemEval-S | 500 推定トークン | 500 | 93.53% | 0.424 ms | 23.4 MiB |

LongMemEval-M は全 500 問で測定しました。中央値では 1 問あたり 476 セッション、約 161 万推定トークンです。入力は 2.74 GB のファイルからストリーミングで読み込みました。実行時の最大 RSS は 74.4 MiB でした。LoCoMo と LongMemEval-S の最大 RSS は、2 つの予算をまとめた各測定実行の値です。

| 予算 | 厳密 TURN | 平均 TURN | 厳密 SESSION | クエリ p50 | クエリ p95 |
|---|---:|---:|---:|---:|---:|
| 4,500 推定トークン | 82.46% | 87.96% | 82.80% | 0.710 ms | 0.834 ms |
| 500 推定トークン | 81.63% | 87.40% | 82.20% | 0.484 ms | 0.640 ms |

Python のストリーミング評価器（`--benchmark longmemeval_m`）は、同じ 2.74 GB ファイルの先頭 100 問分で、メモリを一定範囲に抑えて読み込めることを確認済みです。Rust コアより 1 問あたりの処理は大幅に遅くなります。

## 仕組み

- `field.py`: セッション単位とターン単位の 2 つの時間スケールで語句のシャノン自己情報量を計算し、ポアソン型の飽和ビット量で同じ証拠の重複による伸びを抑えます。
- `wavefront.py`: 隣接する発話交換を結び付け、セッション内の一次元のターン順に沿って活性を広げます。第 2 パルスでは、質問と証拠をつなぐ橋渡し語を集めます。
- `anticipation.py`: 連想、好み、推論を尋ねる質問向けに、日常的な英語概念の小さな決定論的トリガー集合を追加します。この経路は、明示的な手がかりがあるか、直接の語彙カバー率が低い場合だけ有効になります。
- `cooccur.py`: 索引対象の会話だけから、疎な点相互情報量（PMI）の近傍フィールドを測定します。事前学習済みの重みや外部コーパス統計は使わず、連想パルスの総量は直接一致した質問の重みに対して制限されます。
- `temporal.py` は相対日付をセッション日時から暦日付へ解決し、`stance.py` は人物ごとの好みや状態変化の手がかりを追跡します。
- `state_ledger.py`: 因果関係のある会話内状態の項目を、発話に紐づけて決定論的に作ります。セッションをまたぐ更新列は、トークン上限つきの `[State Updates]` カードとしてコンテキストに入れられます。
- `packer.py`: トークン数で正規化したセッション飽和度を使い、測定予算内にコンテキストを詰めます。予算が狭い条件では、`micro_extract.py` がターン全体ではなく原文から短い抜粋を切り出します。
- 評価ハーネスには、LongMemEval-M を上位 JSON 値 1 件ずつ、一定量ずつ読み込むストリーミング処理があります。評価スクリプトはこのベンチマークの並列実行数を制限してメモリ使用量を抑えます。
- Rust コアは別のバイリンガル実装です。追加されたターンを増分的に索引し、英語と日本語の相対日付を解決し、因果関係のある状態更新を作り、保守的なトークン推定器で予算を守ります。

## 使い方

```bash
git clone https://github.com/sahenjp/chronoresonance.git
cd chronoresonance
python3 -m pip install --target .deps pytest regex nltk tiktoken
python3 scripts/download_datasets.py
python3 -m pytest -q
PYTHONPATH=src python3 -m memsearch.eval.runner --engine chrono --benchmark all --budget 4500
```

この手順では、外部パッケージを gitignore 対象の `.deps/` に入れます。データセットは gitignore 対象の `data/` に保存し、評価結果の JSON は gitignore 対象の `results/` に書き出します。

既定のトークンカウンタは `tiktoken` の `o200k_base` です。`tiktoken` がない場合は、決定論的な Unicode ベースのフォールバックを使います。Qwen3 の正確なトークン数を測るには、`tokenizers` と `transformers` を入れ、Qwen3 の `tokenizer.json` をローカルに置いてください。その後 `--tokenizer qwen3` を渡すか、`MEMSEARCH_QWEN3_TOKENIZER` にそのファイルを指定します。

### Rust コア

データセットを取得した後、Rust のテストとベンチマークハーネスは次のコマンドで実行できます。

```bash
cd rust && cargo test --release && cargo run --release --bin chronostate_bench -- ../data
```

### LoCoMo の回答モデル F1

回答モデル F1 の評価には、別途起動したローカルの OpenAI 互換サーバーが必要です。サーバーを起動してから、次を実行します。

```bash
PYTHONPATH=src python3 -m memsearch.eval.locomo_f1 \
  --engine chrono --budget 2500 \
  --base-url http://127.0.0.1:18432/v1 \
  --model Qwen3-4B-Q4_K_M
```

結果行は JSONL 形式の途中結果ファイルに追加されます。同じコマンドを再実行すると、完了した質問 ID を飛ばし、失敗した問題だけを再試行します。

### Python から使う

ソースツリーから実行する場合は `PYTHONPATH=src` を付けてください。先にプロジェクトを自分の環境へインストールした場合は不要です。

```python
from memsearch.engine import ChronoResonanceRetriever
from memsearch.eval.metrics import TokenCounter
from memsearch.types import Conversation, EvalQuestion, Session, Turn

turn = Turn("t1", "Alice", "I moved to Oslo in March 2024.", "s1", 0, "2024-03-12")
conversation = Conversation("demo", (Session("s1", (turn,), "2024-03-12", 1),))
question = EvalQuestion("q1", "Where did Alice move?", "Oslo", "demo", ("t1",), "demo")
result = ChronoResonanceRetriever().retrieve(conversation, question, 500, TokenCounter())
print(result.used_tokens)
print(result.rendered_context)
```

Python からのインポート名は memsearch です。

## 既知の制限

- Python コアのルールは英語向けのままです。語根への正規化、相対日付、概念トリガー、状態の手がかりが含まれます。日本語と英語の両対応は、別実装の `rust/` にあります。
- 語彙と構造だけの照合では、共有語や橋渡しとなる固有名詞がない限り、語彙がまったく重ならない言い換えはつなげません。
- Python の LongMemEval-M ストリーミング評価器は先頭 100 問分で確認済みです。ここに載せた全 500 問の LongMemEval-M 測定値は Rust コアのものです。
- Rust の予算は正確な BPE ではなく、内蔵の保守的なトークン推定器で数えています。また Rust は別実装なので、再現率の傾向を Python の表とそのまま入れ替えられるわけではありません。
- 回答モデル F1 は `Qwen3-4B-Q4_K_M` を使って LoCoMo で測定した値です。ほかの回答モデルやベンチマークでは測っていません。

## ライセンス

MIT License です。[LICENSE](LICENSE) をご覧ください。
