# ChronoResonance

[English](README.md)

ChronoResonance は、長い複数セッション対話向けの決定論的な検索エンジンです。検索コアは CPU 上で Python 標準ライブラリだけで動きます。内部で LLM を呼ばず、密ベクトル、BM25、TF-IDF cosine、RRF、MMR、PageRank も使いません。

このリポジトリには、下の測定に使った評価コードも入っています。公開ベンチマークを取得し、トークン数を数え、検索 recall と LoCoMo reader F1 を採点します。

## ベンチマーク結果

![4500トークンでの検索recallとreader F1](docs/assets/comparison_4500tok.png)

### 4,500 トークンの TURN recall

TURN recall は、正解の証拠ターンをすべて取り出した場合だけ 1 になる厳密な指標です。ChronoResonance の列は `qwen3-exact` と `o200k_base` の順です。どちらのトークン計測でも予算超過は 0 件でした。BM25 と neveremem の列は引用した参照値で、この表のために再実行した値ではありません。

| Benchmark | Category | qwen3-exact | o200k_base | BM25 ref | neveremem ref |
|---|---:|---:|---:|---:|---:|
| LoCoMo | MH | 0.534 | 0.544 | 0.36 | 0.46 |
| LoCoMo | Temp | 0.925 | 0.928 | 0.87 | 0.91 |
| LoCoMo | OD | 0.539 | 0.539 | 0.48 | 0.51 |
| LoCoMo | SH | 0.988 | 0.989 | 0.94 | 0.97 |
| LongMemEval-S | SSU | 0.984 | 0.984 | 0.97 | 0.95 |
| LongMemEval-S | SSA | 1.000 | 1.000 | 1.00 | 0.93 |
| LongMemEval-S | SSP | 0.833 | 0.833 | 0.47 | 0.73 |
| LongMemEval-S | Multi | 0.896 | 0.904 | 0.06 | 0.79 |
| LongMemEval-S | Temp | 0.947 | 0.955 | 0.15 | 0.86 |
| LongMemEval-S | KU | 1.000 | 1.000 | 0.01 | 0.97 |

LoCoMo はカテゴリ 1-4 の 1,540 問です。LongMemEval-S は 500 問です。

### LoCoMo reader F1

全 1,540 問を対象にした測定です。回答モデルは `Qwen3-4B-Q4_K_M` で、thinking モードを有効にしました。トークンは `qwen3-exact` で数え、LoCoMo 公式の token F1 正規化で採点しました。

| System | Overall F1 | MH | Temp | OD | SH |
|---|---:|---:|---:|---:|---:|
| ChronoResonance 2500tok | 59.39 | 44.06 | 65.94 | 27.22 | 65.71 |
| ChronoResonance 4500tok | 59.12 | 42.94 | 65.98 | 29.77 | 65.27 |
| neveremem 2500tok ref | 59.77 |  |  |  |  |
| neveremem 4500tok ref | 54.39 |  |  |  |  |
| BM25 2500tok ref | 58.39 |  |  |  |  |
| BM25 4500tok ref | 55.73 |  |  |  |  |
| Mem-T GRPO ref | 58.65 |  |  |  |  |

ChronoResonance は、トークン予算内で相対日付の後ろに解決済み日付（例: [10 May 2023]）を補ってコンテキストに入れます。neveremem、Mem-T GRPO、公開 BM25 の数値は引用した参照値で、ローカルで実行した結果ではありません。

### 500 トークン制約の recall

![500トークンでの検索recall](docs/assets/comparison_500tok.png)

ChronoResonance の列は `o200k_base` と `qwen3-exact` の順です。

| Benchmark | Metric | o200k_base | qwen3-exact | neveremem ref |
|---|---:|---:|---:|---:|
| LongMemEval-S | TURN | 0.864 | 0.860 | 0.754 |
| LongMemEval-S | MEAN | 0.918 | 0.917 | 0.829 |
| LongMemEval-S | SESSION | 0.902 | 0.890 | 0.680 |
| LongMemEval-S | SSA | 1.000 | 1.000 | 0.790 |
| LongMemEval-S | SSU | 0.984 | 0.984 | 0.970 |
| LongMemEval-S | KU | 0.972 | 0.972 | 0.890 |
| LongMemEval-S | Temp | 0.886 | 0.856 | 0.720 |
| LongMemEval-S | SSP | 0.733 | 0.733 | 0.600 |
| LongMemEval-S | Multi | 0.688 | 0.704 | 0.620 |
| LoCoMo | TURN | 0.779 | 0.774 | 0.841 |
| LoCoMo | MEAN | 0.830 | 0.823 | 0.891 |
| LoCoMo | SESSION | 0.866 | 0.858 | 0.860 |

LongMemEval-S は 500 問です。500 トークン制約の LoCoMo 測定はカテゴリ 1-5 の 1,986 問です。

## 仕組み

- `field.py`: セッション単位とターン単位の 2 つのスケールで語句の希少度（自己情報量）を計算し、ポアソン型の飽和関数で同じ語の連呼によるスコア暴走を抑えます。
- `wavefront.py`: 前後の発話ペアを結び付け、セッション内の並び順に沿って隣接ターンへスコアを拡散させます。また、1 段目で反応した発話から橋渡し語を拾って 2 段目の探索を行います。
- `temporal.py`・`stance.py`: セッション日時から相対日付を暦日付へ解決し、人物ごとの好みや状態変化を示す発話に重みを付けます。
- `packer.py`・`micro_extract.py`: セッションごとの消費トークン数に応じて枠の偏りを抑えながら、予算内に収まるよう時系列順で詰めます。予算が狭い条件では、ターン全体ではなく原文から短い抜粋を切り出します。

## Quickstart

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

### LoCoMo reader F1

reader F1 の評価には、別途起動したローカルの OpenAI 互換サーバーが必要です。サーバーを起動してから、次を実行します。

```bash
PYTHONPATH=src python3 -m memsearch.eval.locomo_f1 \
  --engine chrono --budget 2500 \
  --base-url http://127.0.0.1:18432/v1 \
  --model Qwen3-4B-Q4_K_M
```

結果行は JSONL checkpoint に追加されます。同じコマンドを再実行すると、完了した question ID を飛ばし、失敗した問題だけを再試行します。

### Python API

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

- Unicode の語彙特徴と同じ項目に対する状態の変化は、複数の文字体系で扱えます。相対日付と談話のルールは英語と日本語に対応しています。
- 語彙と構造だけの照合では、共有語や橋渡しとなる固有名詞がない限り、語彙がまったく重ならない言い換えはつなげません。
- 全件評価の対象は LoCoMo と LongMemEval-S です。日本語対話、日英混在の技術メモ、運用ログは小規模なテストで評価しています。LongMemEval-M は未評価です。

## License

MIT License です。[LICENSE](LICENSE) をご覧ください。
