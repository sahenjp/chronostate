#!/usr/bin/env python3
"""Plot full 500-token retrieval runs against the supplied neveremem reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from plot_comparison import AXIS, BACKGROUND, CHRONO, INK, MUTED, SERIES_COLORS, Svg, rasterize, value_axis

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 1360, 866
SERIES = ("BM25", "neveremem", CHRONO)
OVERALL = (
    ("TURN", "strict_all_recall"),
    ("MEAN", "mean_turn_recall"),
    ("SESSION", "session_all_recall"),
)
# Values from the supplied 500-token comparison. That reference did not
# identify its tokenizer, and its LoCoMo evidence denominator differs by one.
REFERENCE = {
    "locomo": {
        "overall": (0.841, 0.891, 0.860),
        "category": {"MH": 0.40, "Temp": 0.89, "OD": 0.49, "SH": 0.95, "ADV": 0.95},
    },
    "longmemeval_s": {
        "overall": (0.754, 0.829, 0.680),
        "category": {"SSU": 0.97, "SSA": 0.79, "SSP": 0.60, "Multi": 0.62, "Temp": 0.72, "KU": 0.89},
    },
}
CATEGORY_LABELS = {"locomo": ("C1 MH", "C2 Temp", "C3 OD", "C4 SH", "C5 ADV")}
DISPLAY_NAMES = {"locomo": "LoCoMo", "longmemeval_s": "LongMemEval-S"}


def read_run(path: Path, engine: str, unit: str) -> dict:
    run = json.loads(path.read_text())
    if (
        run.get("budget_tokens") != 500 or run.get("engine") != engine
        or run.get("unit") != unit or not run.get("include_adversarial")
    ):
        raise ValueError(f"{path.name} must be a 500-token {engine} {unit} run with LoCoMo C1–C5")
    for benchmark, reference in REFERENCE.items():
        stats = run.get("benchmarks", {}).get(benchmark, {})
        if stats.get("n") != {"locomo": 1986, "longmemeval_s": 500}[benchmark]:
            raise ValueError(f"{path.name} is missing the full {benchmark} split")
        if not reference["category"].keys() <= stats.get("categories", {}).keys():
            raise ValueError(f"{path.name} has incomplete {benchmark} categories")
    return run


def panel_groups(benchmark: str, bm25: dict, chrono: dict, *, overall: bool):
    reference = REFERENCE[benchmark]
    if overall:
        return [
            (label, (bm25["overall"][metric]["mean"], ref, chrono["overall"][metric]["mean"]))
            for (label, metric), ref in zip(OVERALL, reference["overall"])
        ]
    labels = CATEGORY_LABELS.get(benchmark, tuple(reference["category"]))
    metric = "strict_all_recall"
    return [
        (label, (bm25["categories"][category][metric]["mean"], ref, chrono["categories"][category][metric]["mean"]))
        for label, (category, ref) in zip(labels, reference["category"].items())
    ]


def draw_panel(svg: Svg, x: float, y: float, title: str, subtitle: str, groups) -> None:
    width, top, bottom = 584, y + 95, y + 288
    svg.text(x, y + 22, title, size=21, anchor="start", weight="700")
    svg.text(x, y + 48, subtitle, size=12, anchor="start", fill=MUTED)
    value_axis(svg, x, width, top, bottom)
    group_width = width / len(groups)
    for group_pos, (label, values) in enumerate(groups):
        center = x + (group_pos + 0.5) * group_width
        box = min(36, group_width * 0.30)
        for series_pos, (series, value) in enumerate(zip(SERIES, values)):
            bar_x = center + (series_pos - 1) * box
            height = (bottom - top) * value
            if height:
                svg.rect(bar_x - (box - 4) / 2, bottom - height, box - 4, height, SERIES_COLORS[series], rx=2)
            else:
                svg.line(bar_x - 6, bottom, bar_x + 6, bottom, AXIS, width=1.2)
            value_label = f"{100 * value:.1f}"
            label_y = bottom - height - 7
            label_width = 6.5 * len(value_label)
            svg.rect(bar_x - label_width / 2, label_y - 9, label_width, 12, BACKGROUND)
            svg.text(bar_x, label_y, value_label, size=10, weight="600")
        svg.text(center, bottom + 25, label, size=13, fill=INK, weight="600")


def make_chart(bm25: dict, chrono: dict) -> str:
    svg = Svg(WIDTH, HEIGHT)
    svg.rect(0, 0, WIDTH, HEIGHT, BACKGROUND)
    tokenizer = chrono["token_counter"].split(":")[0]
    if tokenizer == "tiktoken":
        tokenizer = chrono["token_counter"].split(":")[1]
    svg.text(66, 49, "Memory retrieval at 500 tokens", size=31, anchor="start", weight="700")
    svg.text(66, 78, f"Evidence recall (%)  ·  Measured with {tokenizer}  ·  Higher is better",
             size=13, anchor="start", fill=MUTED)
    for x, series in zip((66, 156, 280), SERIES):
        svg.rect(x, 104, 13, 13, SERIES_COLORS[series], rx=2.5)
        svg.text(x + 19, 115, series, size=12.5, anchor="start", fill=MUTED)
    for row, (benchmark, name) in enumerate(DISPLAY_NAMES.items()):
        a, b = (run["benchmarks"][benchmark] for run in (bm25, chrono))
        valid = b["overall"]["strict_all_recall"]["valid_n"]
        if valid != a["overall"]["strict_all_recall"]["valid_n"]:
            raise ValueError(f"evidence denominators differ between measured {benchmark} runs")
        draw_panel(svg, 66, 135 + row * 342, f"{name} overall",
                   f"{b['n']:,} questions  ·  {valid:,} with turn evidence",
                   panel_groups(benchmark, a, b, overall=True))
        draw_panel(svg, 730, 135 + row * 342, f"{name} by category",
                   "TURN recall requires every evidence turn",
                   panel_groups(benchmark, a, b, overall=False))
    svg.text(66, 827, "BM25 ranks complete sessions. ChronoResonance ranks turns and packs source excerpts.",
             size=12, anchor="start", fill=MUTED)
    svg.text(66, 848, "neveremem values are from the 500-token reference chart. Its tokenizer was unspecified.",
             size=12, anchor="start", fill=MUTED)
    return svg.render()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chrono", type=Path, required=True, help="full ChronoResonance evaluation JSON")
    parser.add_argument("--bm25", type=Path, required=True, help="full BM25 session evaluation JSON")
    parser.add_argument("--out", type=Path, default=ROOT / "results/comparison_500tok.svg")
    args = parser.parse_args()
    try:
        bm25 = read_run(args.bm25, "bm25", "session")
        chrono = read_run(args.chrono, "chrono", "turn")
        if bm25["token_counter"] != chrono["token_counter"]:
            raise ValueError("the measured runs must use the same tokenizer backend")
        svg = make_chart(bm25, chrono)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(svg)
    png = args.out.with_suffix(".png")
    if not rasterize(args.out, png, WIDTH, HEIGHT):
        parser.error("PNG output requires an SVG rasterizer such as rsvg-convert")
    print(args.out)
    print(png)


if __name__ == "__main__":
    main()
