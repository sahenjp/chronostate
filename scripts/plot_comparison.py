#!/usr/bin/env python3
"""Render the chronological-memory comparison chart from evaluation JSONs.

Three panels, one SVG, no plotting dependency:

1. LoCoMo turn recall @4500 tokens -- BM25 vs neveremem vs ChronoResonance
2. LongMemEval-S turn recall @4500 tokens -- same three engines
3. LoCoMo reader F1 (categories 1-4, thinking on) -- ChronoResonance at 2500
   and 4500 tokens against neveremem, BM25, and the Mem-T GRPO reference line

ChronoResonance bars come from measured runs in ``results/``: the newest
full-split recall JSON per engine/budget, and the newest
``locomo_f1_<engine>_<unit>_<budget>tok.summary.json`` reader summary.  BM25 and
neveremem recall bars are the published per-category baselines, averaged over
categories with each category weighted by its question count; the F1 baselines
are the published overall numbers.  A bar with no measured run is drawn as an
outline placeholder labelled ``n/a`` instead of being invented.

The SVG is written with the standard library only.  A 2x PNG is added when a
rasteriser (``rsvg-convert``, ``cairosvg``, or ImageMagick) is available.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from memsearch.eval.locomo_f1 import REFERENCE_TARGETS as F1_REFERENCE_TARGETS  # noqa: E402
from memsearch.eval.runner import CATEGORY_ORDER, REFERENCE_TARGETS as RECALL_REFERENCE_TARGETS  # noqa: E402

BENCHMARK_LABELS = {"locomo": "LoCoMo", "longmemeval_s": "LongMemEval-S"}

CHRONO = "ChronoResonance"
CHRONO_ENGINE = "chrono"
SERIES_COLORS = {"BM25": "#7f8c9b", "neveremem": "#c98a3c", CHRONO: "#1f8a70"}
SERIES_PLACEHOLDER = "#9aa4ae"
MEMT_COLOR = "#b03a48"

INK = "#1c2024"
MUTED = "#6b747d"
GRID = "#dfe3e8"
AXIS = "#b6bec6"
BACKGROUND = "#ffffff"

WIDTH = 1620
HEIGHT = 724
MARGIN_LEFT = 66
MARGIN_RIGHT = 34
MARGIN_TOP = 192
MARGIN_BOTTOM = 140
PANEL_GAP = 58


# --------------------------------------------------------------------------
# Reading evaluation JSONs
# --------------------------------------------------------------------------


@dataclass(slots=True)
class RecallRun:
    path: Path
    engine: str
    unit: str
    budget: int
    benchmarks: dict[str, Any]
    mtime: float

    def overall(self, benchmark: str) -> dict[str, Any] | None:
        entry = self.benchmarks.get(benchmark)
        if not isinstance(entry, dict):
            return None
        overall = entry.get("overall")
        return overall if isinstance(overall, dict) else None

    def question_count(self, benchmark: str) -> int:
        overall = self.overall(benchmark)
        return int(overall.get("n", 0) or 0) if overall else 0

    def turn_recall(self, benchmark: str) -> float | None:
        """Overall mean gold-turn recall for one benchmark, on the 0-100 scale."""
        overall = self.overall(benchmark)
        if not overall:
            return None
        recall = overall.get("mean_turn_recall")
        if not isinstance(recall, dict) or recall.get("mean") is None:
            return None
        return 100.0 * float(recall["mean"])


@dataclass(slots=True)
class F1Run:
    path: Path
    engine: str
    budget: int
    overall_f1: float
    n_evaluated: int
    mtime: float


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def recall_runs(results_dir: Path) -> list[RecallRun]:
    """Every ``results/*.json`` recall payload, newest last."""
    runs: list[RecallRun] = []
    for path in sorted(results_dir.glob("*.json")):
        if path.name.endswith(".summary.json") or path.name.startswith("comparison"):
            continue
        payload = read_json(path)
        if payload is None or not isinstance(payload.get("benchmarks"), dict):
            continue
        try:
            budget = int(payload.get("budget_tokens") or 0)
        except (TypeError, ValueError):
            continue
        runs.append(
            RecallRun(
                path=path,
                engine=str(payload.get("engine") or ""),
                unit=str(payload.get("unit") or ""),
                budget=budget,
                benchmarks=payload["benchmarks"],
                mtime=path.stat().st_mtime,
            )
        )
    return runs


def pick_recall_run(
    runs: Iterable[RecallRun], benchmark: str, budget: int, engine: str = CHRONO_ENGINE
) -> RecallRun | None:
    """Best measured run for one engine: widest coverage, turn granularity, newest.

    Sub-sample runs exist for the same engine and budget, so the winner is chosen
    by (question count for this benchmark, turn unit, benchmark count, mtime).
    That keeps a 5-question smoke run from standing in for the full split, and a
    BM25 run never answers for ChronoResonance.
    """
    candidates = [
        run for run in runs if run.engine == engine and run.budget == budget and run.overall(benchmark)
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda run: (run.question_count(benchmark), run.unit == "turn", len(run.benchmarks), run.mtime),
    )


def f1_runs(results_dir: Path) -> list[F1Run]:
    """Every reader summary in ``results/``, newest last."""
    runs: list[F1Run] = []
    for path in sorted(results_dir.glob("*.json")):
        if "summary" not in path.name:
            continue
        payload = read_json(path)
        if payload is None or payload.get("overall_f1") is None:
            continue
        try:
            runs.append(
                F1Run(
                    path=path,
                    engine=str(payload.get("engine") or ""),
                    budget=int(payload.get("budget_tokens") or 0),
                    overall_f1=float(payload["overall_f1"]),
                    n_evaluated=int(payload.get("n_evaluated") or 0),
                    mtime=path.stat().st_mtime,
                )
            )
        except (TypeError, ValueError):
            continue
    return runs


def pick_f1_run(runs: Iterable[F1Run], engine: str, budget: int) -> F1Run | None:
    candidates = [run for run in runs if run.engine == engine and run.budget == budget]
    if not candidates:
        return None
    return max(candidates, key=lambda run: (run.n_evaluated, run.mtime))


def weighted_reference(benchmark: str, method: str, runs: Sequence[RecallRun]) -> float | None:
    """Question-weighted mean of the published per-category recall targets.

    The published baselines are reported per category; weighting by the dataset's
    question counts yields the overall recall a full-split average would show.
    """
    targets = (RECALL_REFERENCE_TARGETS.get(benchmark) or {}).get(method)
    if not targets:
        return None
    counts: dict[str, Any] = {}
    source = next((run for run in runs if run.overall(benchmark)), None)
    if source is not None:
        payload = read_json(source.path) or {}
        stats = (payload.get("dataset_stats") or {}).get(benchmark) or {}
        counts = dict(stats.get("category_counts") or {})
    categories = [name for name in CATEGORY_ORDER.get(benchmark, []) if name in targets]
    weights = {name: int(counts.get(name, 0) or 0) for name in categories}
    if not any(weights.values()):
        # No dataset stats on disk: fall back to an unweighted mean.
        weights = {name: 1 for name in categories}
        categories = list(targets)
    total = sum(weights.get(name, 0) for name in categories if name in targets)
    if not total:
        return None
    weighted = sum(float(targets[name]) * weights.get(name, 0) for name in categories if name in targets)
    return 100.0 * weighted / total


# --------------------------------------------------------------------------
# Minimal SVG writer
# --------------------------------------------------------------------------


def esc(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


class Svg:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self._parts: list[str] = []

    def add(self, markup: str) -> None:
        self._parts.append(markup)

    def rect(self, x: float, y: float, w: float, h: float, fill: str, *, rx: float = 0.0, stroke: str | None = None, stroke_width: float = 1.0, opacity: float = 1.0, dash: str | None = None) -> None:
        attrs = [
            f'x="{x:.2f}"', f'y="{y:.2f}"', f'width="{max(w, 0.0):.2f}"', f'height="{max(h, 0.0):.2f}"',
            f'fill="{fill}"', f'fill-opacity="{opacity:.3f}"',
        ]
        if rx:
            attrs.append(f'rx="{rx:.2f}"')
        if stroke:
            attrs += [f'stroke="{stroke}"', f'stroke-width="{stroke_width:.2f}"']
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        self.add("<rect " + " ".join(attrs) + "/>")

    def line(self, x1: float, y1: float, x2: float, y2: float, stroke: str, *, width: float = 1.0, dash: str | None = None, opacity: float = 1.0) -> None:
        attrs = [
            f'x1="{x1:.2f}"', f'y1="{y1:.2f}"', f'x2="{x2:.2f}"', f'y2="{y2:.2f}"',
            f'stroke="{stroke}"', f'stroke-width="{width:.2f}"', f'stroke-opacity="{opacity:.3f}"',
        ]
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        self.add("<line " + " ".join(attrs) + "/>")

    def text(self, x: float, y: float, content: str, *, size: float = 13.0, anchor: str = "middle", weight: str = "normal", fill: str = INK, opacity: float = 1.0, family: str = "DejaVu Sans, Helvetica, Arial, sans-serif") -> None:
        self.add(
            f'<text x="{x:.2f}" y="{y:.2f}" font-family="{family}" font-size="{size:.2f}" '
            f'font-weight="{weight}" fill="{fill}" fill-opacity="{opacity:.3f}" '
            f'text-anchor="{anchor}">{esc(content)}</text>'
        )

    def lines(self, x: float, y: float, rows: Sequence[str], *, size: float = 12.0, anchor: str = "middle", fill: str = MUTED, weight: str = "normal", leading: float = 1.28) -> None:
        for index, row in enumerate(rows):
            self.text(x, y + index * size * leading, row, size=size, anchor=anchor, fill=fill, weight=weight)

    def render(self) -> str:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
            f'viewBox="0 0 {self.width} {self.height}" role="img">\n'
            + "\n".join(self._parts)
            + "\n</svg>\n"
        )


# --------------------------------------------------------------------------
# Chart geometry
# --------------------------------------------------------------------------


@dataclass(slots=True)
class Bar:
    value: float | None
    color: str
    label: Sequence[str]
    legend: str | None = None
    note: str = ""


@dataclass(slots=True)
class Panel:
    title: str
    subtitle: Sequence[str]
    bars: Sequence[Bar]
    reference: float | None = None


def value_axis(svg: Svg, x0: float, width: float, top: float, bottom: float) -> None:
    for tick in range(0, 101, 20):
        y = bottom - (bottom - top) * tick / 100.0
        svg.line(x0, y, x0 + width, y, GRID if tick else AXIS, width=1.0 if tick else 1.4)
        svg.text(x0 - 12, y + 4, f"{tick}", size=11, anchor="end", fill=MUTED)


def draw_panel(svg: Svg, panel: Panel, x0: float, width: float, top: float, bottom: float) -> None:
    value_axis(svg, x0, width, top, bottom)
    svg.text(x0, top - 44, panel.title, size=17, anchor="start", weight="600")
    svg.lines(x0, top - 22, panel.subtitle, size=12.5, anchor="start", fill=MUTED)

    count = max(len(panel.bars), 1)
    slot = width / count
    bar_width = min(slot * 0.58, 74.0)
    label_y = bottom + 22

    for index, bar in enumerate(panel.bars):
        center = x0 + slot * (index + 0.5)
        left = center - bar_width / 2
        if bar.value is None:
            svg.rect(left, top + 22, bar_width, bottom - top - 22, "none", rx=3, stroke=SERIES_PLACEHOLDER, stroke_width=1.2, dash="4 4")
            svg.text(center, top + 22 - 8, "n/a", size=12, weight="600", fill=MUTED)
        else:
            height = (bottom - top) * max(0.0, min(bar.value, 100.0)) / 100.0
            svg.rect(left, bottom - height, bar_width, height, bar.color, rx=3)
            svg.text(center, bottom - height - 9, f"{bar.value:.1f}", size=13, weight="600")
        svg.lines(center, label_y, bar.label, size=11.5, fill=INK)
        if bar.note:
            svg.text(center, label_y + 16 * len(bar.label) + 3, bar.note, size=10.5, fill=MUTED)

    if panel.reference is not None:
        y = bottom - (bottom - top) * panel.reference / 100.0
        svg.line(x0, y, x0 + width, y, MEMT_COLOR, width=2.0, dash="8 5")


def legend(svg: Svg, entries: Sequence[tuple[str, str]], x: float, y: float) -> None:
    cursor = x
    for label, color in entries:
        svg.rect(cursor, y - 9, 13, 13, color, rx=2.5)
        svg.text(cursor + 19, y + 1.5, label, size=12.5, anchor="start", fill=MUTED)
        cursor += 30 + 7.2 * len(label)


# --------------------------------------------------------------------------
# Building the three panels
# --------------------------------------------------------------------------


def recall_bars(
    benchmark: str,
    runs: Sequence[RecallRun],
    budget: int,
    measured: RecallRun | None,
) -> list[Bar]:
    bars: list[Bar] = []
    for method in ("BM25", "neveremem"):
        value = weighted_reference(benchmark, method, runs)
        bars.append(Bar(value=value, color=SERIES_COLORS[method], label=[method], note="published"))
    measured_value = measured.turn_recall(benchmark) if measured is not None else None
    note = "" if measured is not None else "run pending"
    bars.append(Bar(value=measured_value, color=SERIES_COLORS[CHRONO], label=["Chrono", "Resonance"], note=note))
    return bars


def f1_bars(f1: Sequence[F1Run], budget: int) -> list[Bar]:
    """Three engines at 2500 and ``budget`` tokens; measured only for ChronoResonance."""
    published = dict(F1_REFERENCE_TARGETS)
    bars: list[Bar] = []
    for method in ("BM25", "neveremem"):
        for tokens in (2500, budget):
            bars.append(
                Bar(
                    value=published.get(f"{method} {tokens}tok"),
                    color=SERIES_COLORS[method],
                    label=[method, f"{tokens} tok"],
                    note="published",
                )
            )
    for tokens in (2500, budget):
        run = pick_f1_run(f1, CHRONO_ENGINE, tokens)
        bars.append(
            Bar(
                value=run.overall_f1 if run is not None else None,
                color=SERIES_COLORS[CHRONO],
                label=["Chrono", f"{tokens} tok"],
                note="measured" if run is not None else "run pending",
            )
        )
    return bars


def build_panels(results_dir: Path, budget: int) -> tuple[list[Panel], dict[str, Any]]:
    runs = recall_runs(results_dir)
    f1 = f1_runs(results_dir)

    panels: list[Panel] = []
    sources: dict[str, Any] = {"recall": {}, "f1": {}}

    for benchmark in ("locomo", "longmemeval_s"):
        measured = pick_recall_run(runs, benchmark, budget)
        label = BENCHMARK_LABELS[benchmark]
        subtitle = [
            f"mean gold-turn recall @{budget} tok",
            "BM25 / neveremem: published targets, question-weighted"
            if measured is None
            else f"ChronoResonance: measured, n={measured.question_count(benchmark)}",
        ]
        panels.append(
            Panel(
                title=f"{label} - turn recall @{budget} tok",
                subtitle=subtitle,
                bars=recall_bars(benchmark, runs, budget, measured),
            )
        )
        if measured is not None:
            sources["recall"][benchmark] = measured.path.name

    memt = dict(F1_REFERENCE_TARGETS).get("Mem-T GRPO")
    chrono_runs = {tokens: pick_f1_run(f1, CHRONO_ENGINE, tokens) for tokens in (2500, budget)}
    available = {candidate: run for candidate, run in chrono_runs.items() if run is not None}
    subtitle = ["official token F1 x100, categories 1-4, thinking on"]
    if memt is not None:
        subtitle.append(f"dashed line: Mem-T GRPO {memt:.2f}")
    subtitle.append(
        "measured: " + " + ".join(f"{tokens} tok" for tokens in available)
        if available
        else "ChronoResonance: reader runs pending"
    )
    panels.append(
        Panel(
            title="LoCoMo - reader F1 (thinking on)",
            subtitle=subtitle,
            bars=f1_bars(f1, budget),
            reference=memt,
        )
    )
    for tokens, run in available.items():
        sources["f1"][f"chrono {tokens}tok"] = run.path.name

    summary = {
        "budget_tokens": budget,
        "sources": sources,
        "panels": [
            {
                "title": panel.title,
                "bars": [
                    {"label": " ".join(bar.label), "value": bar.value, "note": bar.note}
                    for bar in panel.bars
                ],
                "reference": panel.reference,
            }
            for panel in panels
        ],
    }
    return panels, summary


def render_chart(panels: Sequence[Panel], generated_at: str) -> str:
    svg = Svg(WIDTH, HEIGHT)
    svg.add(f'<rect x="0" y="0" width="{WIDTH}" height="{HEIGHT}" fill="{BACKGROUND}"/>')
    svg.text(MARGIN_LEFT, 50, "Chronological memory retrieval vs baselines", size=25, anchor="start", weight="600")
    svg.text(
        MARGIN_LEFT,
        78,
        "LoCoMo + LongMemEval-S, identical reader prompt and token budgets; higher is better",
        size=13.5,
        anchor="start",
        fill=MUTED,
    )
    svg.text(WIDTH - MARGIN_RIGHT, 50, generated_at, size=12, anchor="end", fill=MUTED)

    legend_entries = [
        ("BM25", SERIES_COLORS["BM25"]),
        ("neveremem", SERIES_COLORS["neveremem"]),
        (CHRONO, SERIES_COLORS[CHRONO]),
        ("Mem-T GRPO target", MEMT_COLOR),
    ]
    legend(svg, legend_entries, MARGIN_LEFT, 122)

    top = MARGIN_TOP
    bottom = HEIGHT - MARGIN_BOTTOM
    panel_width = (WIDTH - MARGIN_LEFT - MARGIN_RIGHT - PANEL_GAP * (len(panels) - 1)) / max(len(panels), 1)
    for index, panel in enumerate(panels):
        x0 = MARGIN_LEFT + index * (panel_width + PANEL_GAP)
        draw_panel(svg, panel, x0, panel_width, top, bottom)

    svg.text(
        MARGIN_LEFT,
        HEIGHT - 24,
        "Sources: results/ recall JSONs (measured) and published per-category targets (baselines); n/a bars have no run yet.",
        size=11.5,
        anchor="start",
        fill=MUTED,
    )
    return svg.render()


# --------------------------------------------------------------------------
# Rasterising
# --------------------------------------------------------------------------


def _clean_env() -> dict[str, str]:
    """Drop inherited loader overrides so rasterisers use the system C++ runtime.

    A harness that ships its own ``libstdc++`` through ``LD_LIBRARY_PATH`` makes
    ``rsvg-convert`` fail with a GLIBCXX version error; the PNG is optional, so
    the child process gets the plain environment instead.
    """
    return {key: value for key, value in os.environ.items() if key not in ("LD_LIBRARY_PATH", "LD_PRELOAD")}


def rasterize(svg_path: Path, png_path: Path, width: int, height: int) -> str | None:
    """Convert the SVG to a 2x PNG with whichever rasteriser is installed."""
    scale = 2
    if shutil.which("rsvg-convert"):
        try:
            subprocess.run(
                ["rsvg-convert", "-w", str(width * scale), "-h", str(height * scale), "-o", str(png_path), str(svg_path)],
                check=True,
                capture_output=True,
                env=_clean_env(),
            )
            return "rsvg-convert"
        except (subprocess.CalledProcessError, OSError):
            pass
    try:
        import cairosvg  # type: ignore[import-not-found]

        cairosvg.svg2png(url=str(svg_path), write_to=str(png_path), scale=scale)
        return "cairosvg"
    except Exception:  # noqa: BLE001 - any import or render failure falls through
        pass
    for binary in ("magick", "convert"):
        if shutil.which(binary):
            try:
                subprocess.run(
                    [binary, "-background", "white", "-density", "192", str(svg_path), str(png_path)],
                    check=True,
                    capture_output=True,
                    env=_clean_env(),
                )
                return binary
            except (subprocess.CalledProcessError, OSError):
                continue
    return None


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--budget", type=int, default=4500, help="token budget for the comparison panels")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "comparison_chart.svg")
    parser.add_argument("--no-png", action="store_true", help="skip the PNG rasterisation")
    parser.add_argument("--generated-at", default=None, help="override the caption timestamp (reproducible output)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    results_dir: Path = args.results
    if not results_dir.is_dir():
        print(f"error: no results directory at {results_dir}", file=sys.stderr)
        return 2

    panels, summary = build_panels(results_dir, args.budget)
    generated_at = args.generated_at or f"generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}"
    svg_text = render_chart(panels, generated_at)

    out: Path = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg_text, encoding="utf-8")
    print(f"wrote {out}")

    data_path = out.with_suffix(".json")
    data_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(f"wrote {data_path}")

    if not args.no_png:
        png_path = out.with_suffix(".png")
        backend = rasterize(out, png_path, WIDTH, HEIGHT)
        if backend:
            print(f"wrote {png_path} ({backend})")
        else:
            print("note: no SVG rasteriser found (rsvg-convert/cairosvg/magick); SVG only")

    print("\npanel values (0-100):")
    for panel in panels:
        print(f"  {panel.title}")
        for bar in panel.bars:
            rendered = "n/a" if bar.value is None else f"{bar.value:.2f}"
            print(f"    {' '.join(bar.label):<20} {rendered:>7}  {bar.note}")
        if panel.reference is not None:
            print(f"    {'reference line':<20} {panel.reference:>7.2f}  Mem-T GRPO target")

    missing = [panel.title for panel in panels if any(bar.value is None for bar in panel.bars)]
    if missing:
        print("\nnote: some bars have no measured run yet:")
        for title in missing:
            print(f"  - {title}")
        print("  produce them with: python3 -m memsearch.eval.locomo_f1 --engine chrono --budget 4500")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
