"""Generate dependency-free SVG figures from the reviewed result artifacts."""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = ROOT / "reports" / "cifar100-random-init-measured.summary.json"
DEFAULT_DECISION = ROOT / "reports" / "cifar100-random-init-report.json"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "figures"

BACKGROUND = "#ffffff"
PANEL = "#f8fafc"
INK = "#172033"
MUTED = "#5b6475"
GRID = "#d8dee9"
CNN = "#0072b2"
VIT = "#d55e00"


class Svg:
    def __init__(self, width: int, height: int, *, title: str, description: str) -> None:
        self.width = width
        self.height = height
        self.title = title
        self.description = description
        self.parts: list[str] = []

    def rect(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        *,
        fill: str,
        stroke: str = "none",
        stroke_width: float = 0,
        radius: float = 0,
        opacity: float = 1,
    ) -> None:
        self.parts.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" '
            f'height="{height:.2f}" rx="{radius:.2f}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{stroke_width:.2f}" opacity="{opacity:.3f}" />'
        )

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        stroke: str,
        width: float = 1,
        dash: str | None = None,
    ) -> None:
        dash_attribute = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{stroke}" stroke-width="{width:.2f}"{dash_attribute} />'
        )

    def circle(
        self,
        x: float,
        y: float,
        radius: float,
        *,
        fill: str,
        stroke: str = BACKGROUND,
        stroke_width: float = 2,
    ) -> None:
        self.parts.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.2f}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{stroke_width:.2f}" />'
        )

    def polyline(
        self,
        points: Iterable[tuple[float, float]],
        *,
        stroke: str,
        width: float = 3,
    ) -> None:
        serialized = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        self.parts.append(
            f'<polyline points="{serialized}" fill="none" stroke="{stroke}" '
            f'stroke-width="{width:.2f}" stroke-linecap="round" stroke-linejoin="round" />'
        )

    def text(
        self,
        x: float,
        y: float,
        value: str,
        *,
        size: int = 14,
        weight: int = 400,
        fill: str = INK,
        anchor: str = "start",
    ) -> None:
        self.parts.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}">{html.escape(value)}</text>'
        )

    def render(self) -> str:
        content = "\n  ".join(self.parts)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" '
            f'height="{self.height}" viewBox="0 0 {self.width} {self.height}" '
            'role="img" aria-labelledby="chart-title chart-description">\n'
            f'  <title id="chart-title">{html.escape(self.title)}</title>\n'
            f'  <desc id="chart-description">{html.escape(self.description)}</desc>\n'
            '  <style>text { font-family: Inter, ui-sans-serif, system-ui, -apple-system, '
            'BlinkMacSystemFont, "Segoe UI", sans-serif; }</style>\n'
            f'  <rect width="{self.width}" height="{self.height}" fill="{BACKGROUND}" />\n'
            f'  {content}\n'
            '</svg>\n'
        )


def _read_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def _candidate(summary: dict[str, object], name: str) -> dict[str, object]:
    candidates = summary.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("summary is missing candidates")
    for candidate in candidates:
        if isinstance(candidate, dict) and candidate.get("name") == name:
            return candidate
    raise ValueError(f"summary is missing candidate: {name}")


def _per_seed(candidate: dict[str, object]) -> list[dict[str, object]]:
    metrics = candidate.get("per_seed_metrics")
    if not isinstance(metrics, list) or len(metrics) < 2:
        raise ValueError("candidate is missing repeated per-seed metrics")
    if not all(isinstance(item, dict) for item in metrics):
        raise ValueError("per-seed metrics must contain JSON objects")
    return sorted(metrics, key=lambda item: int(item["seed"]))


def _mean_sd(values: Iterable[float]) -> tuple[float, float]:
    numbers = tuple(values)
    return mean(numbers), stdev(numbers)


def _validate_summary(
    summary: dict[str, object],
    cnn: dict[str, object],
    vit: dict[str, object],
) -> None:
    if summary.get("latency_comparable") is not True:
        raise ValueError("latency is not comparable across the recorded runs")

    cnn_runs = _per_seed(cnn)
    vit_runs = _per_seed(vit)
    cnn_seeds = {int(run["seed"]) for run in cnn_runs}
    vit_seeds = {int(run["seed"]) for run in vit_runs}
    if cnn_seeds != vit_seeds or cnn_seeds != {11, 29, 47}:
        raise ValueError("figures require the complete paired seed set {11, 29, 47}")

    for candidate, runs in ((cnn, cnn_runs), (vit, vit_runs)):
        comparisons = (
            (
                "accuracy",
                mean(float(run["test"]["top1_accuracy"]) for run in runs),
            ),
            (
                "accuracy_std",
                stdev(float(run["test"]["top1_accuracy"]) for run in runs),
            ),
            (
                "corruption_accuracy",
                mean(float(run["corruption"]["top1_accuracy"]) for run in runs),
            ),
            ("ece", mean(float(run["test"]["ece"]) for run in runs)),
            (
                "latency_ms",
                mean(float(run["latency"]["p50_ms"]) for run in runs),
            ),
            (
                "throughput_examples_per_second",
                mean(float(run["throughput"]["examples_per_second"]) for run in runs),
            ),
        )
        for field, recomputed in comparisons:
            recorded = float(candidate[field])
            if not math.isclose(recorded, recomputed, rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError(
                    f"candidate aggregate disagrees with per-seed {field}: "
                    f"{candidate['name']}"
                )


def scratch_study_outcomes(summary: dict[str, object]) -> str:
    cnn = _candidate(summary, "scratch-residual-cnn")
    vit = _candidate(summary, "scratch-compact-vit")
    _validate_summary(summary, cnn, vit)
    cnn_runs = _per_seed(cnn)
    vit_runs = _per_seed(vit)

    metrics = (
        (
            "Clean top-1 accuracy",
            "Higher is better",
            [float(run["test"]["top1_accuracy"]) for run in cnn_runs],
            [float(run["test"]["top1_accuracy"]) for run in vit_runs],
            (0.50, 0.65),
            (0.50, 0.55, 0.60, 0.65),
            lambda value: f"{value:.2%}",
        ),
        (
            "Gaussian-noise top-1",
            "Higher is better",
            [float(run["corruption"]["top1_accuracy"]) for run in cnn_runs],
            [float(run["corruption"]["top1_accuracy"]) for run in vit_runs],
            (0.0, 0.16),
            (0.0, 0.05, 0.10, 0.15),
            lambda value: f"{value:.2%}",
        ),
        (
            "Clean-test ECE",
            "Lower is better",
            [float(run["test"]["ece"]) for run in cnn_runs],
            [float(run["test"]["ece"]) for run in vit_runs],
            (0.10, 0.16),
            (0.10, 0.12, 0.14, 0.16),
            lambda value: f"{value:.4f}",
        ),
        (
            "Tesla T4 batch-one p50 latency",
            "Lower is better",
            [float(run["latency"]["p50_ms"]) for run in cnn_runs],
            [float(run["latency"]["p50_ms"]) for run in vit_runs],
            (0.0, 12.0),
            (0.0, 4.0, 8.0, 12.0),
            lambda value: f"{value:.3f} ms",
        ),
    )

    svg = Svg(
        1200,
        730,
        title="Three-seed CIFAR-100 scratch-study outcomes",
        description=(
            "The residual CNN has higher clean top-1 accuracy in every seed. "
            "It also has lower batch-one latency on a Tesla T4. The compact Vision Transformer "
            "has higher accuracy under the configured deterministic Gaussian-noise condition "
            "and lower clean-test expected calibration error."
        ),
    )
    svg.text(40, 42, "Three-seed outcome tradeoff", size=24, weight=500)
    svg.text(
        40,
        70,
        "Small marks show individual seeds; large marks and whiskers show mean ± sample SD.",
        size=14,
        fill=MUTED,
    )

    panel_positions = ((40.0, 95.0), (610.0, 95.0), (40.0, 380.0), (610.0, 380.0))
    for (title, direction, cnn_values, vit_values, domain, ticks, formatter), (
        panel_x,
        panel_y,
    ) in zip(metrics, panel_positions):
        svg.rect(panel_x, panel_y, 550, 260, fill=PANEL, stroke=GRID, stroke_width=1, radius=12)
        svg.text(panel_x + 22, panel_y + 32, title, size=17, weight=500)
        svg.text(panel_x + 528, panel_y + 32, direction, size=12, fill=MUTED, anchor="end")

        axis_x0, axis_x1 = panel_x + 145, panel_x + 515
        axis_y = panel_y + 222
        domain_min, domain_max = domain

        def x_position(value: float) -> float:
            return axis_x0 + (value - domain_min) / (domain_max - domain_min) * (
                axis_x1 - axis_x0
            )

        for tick in ticks:
            x = x_position(tick)
            svg.line(x, panel_y + 62, x, axis_y, stroke=GRID)
            svg.text(x, axis_y + 22, formatter(tick), size=11, fill=MUTED, anchor="middle")

        for row_index, (label, values, color, marker) in enumerate(
            (
                ("Residual CNN", cnn_values, CNN, "circle"),
                ("Compact ViT", vit_values, VIT, "square"),
            )
        ):
            row_y = panel_y + 102 + row_index * 72
            metric_mean, metric_sd = _mean_sd(values)
            mean_x = x_position(metric_mean)
            low_x = x_position(max(metric_mean - metric_sd, domain_min))
            high_x = x_position(min(metric_mean + metric_sd, domain_max))
            svg.text(panel_x + 22, row_y + 5, label, size=13, fill=INK)
            svg.line(low_x, row_y, high_x, row_y, stroke=INK, width=2)
            svg.line(low_x, row_y - 6, low_x, row_y + 6, stroke=INK, width=1.5)
            svg.line(high_x, row_y - 6, high_x, row_y + 6, stroke=INK, width=1.5)

            for seed_index, value in enumerate(values):
                seed_y = row_y + (-10 + seed_index * 10)
                seed_x = x_position(value)
                if marker == "circle":
                    svg.circle(seed_x, seed_y, 3.5, fill=color, stroke=color, stroke_width=0)
                else:
                    svg.rect(seed_x - 3.5, seed_y - 3.5, 7, 7, fill=color, radius=1)

            if marker == "circle":
                svg.circle(mean_x, row_y, 7, fill=color, stroke=BACKGROUND, stroke_width=2)
            else:
                svg.rect(
                    mean_x - 7,
                    row_y - 7,
                    14,
                    14,
                    fill=color,
                    stroke=BACKGROUND,
                    stroke_width=2,
                    radius=2,
                )

            label_on_left = mean_x > axis_x0 + 0.72 * (axis_x1 - axis_x0)
            label_x = mean_x - 12 if label_on_left else mean_x + 12
            svg.text(
                label_x,
                row_y - 13,
                formatter(metric_mean),
                size=12,
                weight=500,
                anchor="end" if label_on_left else "start",
            )

    svg.text(
        600,
        705,
        f"Seeds 11, 29, and 47 · training commit {str(summary['git_commit'])[:12]} · "
        "Gaussian noise pixel_std=0.15 on [0, 1].",
        size=12,
        fill=MUTED,
        anchor="middle",
    )
    return svg.render()


def score_decomposition(
    summary: dict[str, object],
    decision: dict[str, object],
) -> str:
    priorities = summary.get("ranking_priorities")
    scores = decision.get("scores")
    if not isinstance(priorities, dict) or not isinstance(scores, list):
        raise ValueError("result files are missing priorities or score components")
    score_by_name = {
        item["name"]: item for item in scores if isinstance(item, dict) and "name" in item
    }
    cnn = score_by_name["scratch-residual-cnn"]
    vit = score_by_name["scratch-compact-vit"]

    components = (
        ("Clean quality", "quality"),
        ("Gaussian-noise condition", "robustness"),
        ("Clean ECE", "calibration"),
        ("T4 latency", "latency"),
        ("Model size", "model_size"),
    )
    differences = [
        (
            label,
            float(priorities[key]) * (float(cnn[key]) - float(vit[key])),
        )
        for label, key in components
    ]
    total_margin = float(cnn["total"]) - float(vit["total"])
    latency_difference = next(value for label, value in differences if label == "T4 latency")
    latency_share = latency_difference / total_margin
    contribution_sum = sum(value for _label, value in differences)
    if not math.isclose(contribution_sum, total_margin, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError("score contributions do not sum to the reported score margin")
    non_latency_margin = total_margin - latency_difference

    svg = Svg(
        1000,
        510,
        title="Decision score margin decomposition",
        description=(
            "A diverging contribution chart shows that clean quality and Tesla T4 latency "
            "favor the residual CNN, while Gaussian-noise accuracy, clean calibration, and "
            "model size favor the compact Vision Transformer. T4 latency supplies about "
            f"{latency_share:.0%} of the net score margin."
        ),
    )
    svg.text(40, 42, "What drives the 0.0753 score margin", size=24, weight=500)
    svg.text(
        40,
        70,
        "Weighted contribution difference: residual CNN minus compact ViT.",
        size=14,
        fill=MUTED,
    )
    svg.text(960, 42, "CNN 0.6136 · ViT 0.5383", size=13, weight=500, anchor="end")

    svg.rect(40, 95, 920, 350, fill=PANEL, stroke=GRID, stroke_width=1, radius=12)
    zero_x = 560.0
    half_width = 340.0
    scale_max = 0.075
    svg.text(zero_x - half_width, 127, "ViT advantage", size=12, fill=MUTED)
    svg.text(zero_x + half_width, 127, "CNN advantage", size=12, fill=MUTED, anchor="end")
    svg.line(zero_x, 140, zero_x, 415, stroke=INK, width=1.4)

    for index, (label, difference) in enumerate(differences):
        y = 165 + index * 52
        svg.text(60, y + 18, label, size=13, fill=INK)
        bar_width = abs(difference) / scale_max * half_width
        if difference >= 0:
            x = zero_x
            color = CNN
            value_x = zero_x + bar_width + 9
            anchor = "start"
        else:
            x = zero_x - bar_width
            color = VIT
            value_x = zero_x - bar_width - 9
            anchor = "end"
        svg.rect(x, y, bar_width, 28, fill=color, radius=5)
        svg.text(
            value_x,
            y + 20,
            f"{difference:+.4f}",
            size=12,
            weight=500,
            anchor=anchor,
        )

    svg.text(
        500,
        482,
        f"T4 latency: {latency_difference:+.4f} of {total_margin:+.4f} net ({latency_share:.0%}) · "
        f"without that unrenormalized term: {non_latency_margin:+.4f} · "
        f"commit {str(summary['git_commit'])[:12]}",
        size=13,
        weight=500,
        anchor="middle",
    )
    return svg.render()


def generate(
    summary_path: Path,
    decision_path: Path,
    output_dir: Path,
    *,
    check: bool = False,
) -> tuple[Path, ...]:
    summary = _read_json(summary_path)
    decision = _read_json(decision_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "scratch-study-outcomes.svg": scratch_study_outcomes(summary),
        "selector-margin-decomposition.svg": score_decomposition(summary, decision),
    }
    outputs: list[Path] = []
    for name, content in figures.items():
        destination = output_dir / name
        if check:
            try:
                existing = destination.read_text(encoding="utf-8")
            except FileNotFoundError as exc:
                raise ValueError(f"generated figure is missing: {destination}") from exc
            if existing != content:
                raise ValueError(f"generated figure is stale: {destination}")
        else:
            destination.write_text(content, encoding="utf-8")
        outputs.append(destination)
    return tuple(outputs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--decision", type=Path, default=DEFAULT_DECISION)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify that committed figures match the checked-in result artifacts",
    )
    args = parser.parse_args()

    for output in generate(
        args.summary,
        args.decision,
        args.output_dir,
        check=args.check,
    ):
        print(f"{'Checked' if args.check else 'Wrote'} {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
