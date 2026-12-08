#!/usr/bin/env python3
"""Download benchmark datasets and print schema/provenance details."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

URLS = {
    "locomo10.json": "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json",
    "longmemeval_s_cleaned.json": "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json",
}

OFFICIAL_EVAL_URLS = {
    "locomo_evaluation.py": "https://raw.githubusercontent.com/snap-research/locomo/main/task_eval/evaluation.py",
    "locomo_evaluation_stats.py": "https://raw.githubusercontent.com/snap-research/locomo/main/task_eval/evaluation_stats.py",
}


def fetch(url: str, dest: Path, force: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        print(f"exists: {dest} ({dest.stat().st_size:,} bytes)")
        return
    print(f"download: {url} -> {dest}")
    with urllib.request.urlopen(url, timeout=300) as response:
        payload = response.read()
    dest.write_bytes(payload)
    print(f"wrote: {dest} ({len(payload):,} bytes)")


def inspect_schemas() -> None:
    locomo_path = DATA / "locomo10.json"
    lme_path = DATA / "longmemeval_s_cleaned.json"
    if locomo_path.exists():
        locomo = json.loads(locomo_path.read_text())
        first = locomo[0]
        print("LoCoMo: conversations=", len(locomo), "top-level keys=", sorted(first))
        print("LoCoMo: first qa keys=", sorted(first["qa"][0]), "first turn keys=", sorted(first["conversation"]["session_1"][0]))
    if lme_path.exists():
        lme = json.loads(lme_path.read_text())
        first = lme[0]
        turn_keys = sorted({key for row in lme[:10] for session in row["haystack_sessions"] for turn in session for key in turn})
        print("LongMemEval-S: questions=", len(lme), "top-level keys=", sorted(first))
        print("LongMemEval-S: union turn keys in first 10 rows=", turn_keys)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--keep-official-eval", action="store_true", help="also vendor Snap's evaluation files under reference/ for inspection")
    args = parser.parse_args()

    for filename, url in URLS.items():
        fetch(url, DATA / filename, force=args.force)
    if args.keep_official_eval:
        for filename, url in OFFICIAL_EVAL_URLS.items():
            fetch(url, ROOT / "reference" / filename, force=args.force)
    inspect_schemas()
    return 0


if __name__ == "__main__":
    sys.exit(main())
