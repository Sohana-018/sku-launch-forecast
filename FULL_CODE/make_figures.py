"""Before/after calibration figures for the deck, built ONLY from artifacts/metrics_final.json.

Writes 1600x900 PNGs to artifacts/figures/:
  coverage_before_after.png        dev-holdout coverage before vs after calibration (target 0.80)
  interval_score_before_after.png  dev-holdout scaled interval score before vs after
  summary_vs_baseline.png          primary score: organisers' baseline vs ours before / after
                                   (skipped with a note if the baseline section is missing)

Usage (from FULL_CODE/):  python make_figures.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
DEFAULT_METRICS = ROOT / "artifacts" / "metrics_final.json"
DEFAULT_OUT_DIR = ROOT / "artifacts" / "figures"

# Colours: one blue hue, light for "before" and strong for "after"; neutral grey for the baseline.
BEFORE = "#84b9f3"
AFTER = "#1b64be"
BASELINE = "#a6a6a6"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

WIDTH_PX, HEIGHT_PX, DPI = 1600, 900, 100

plt.rcParams.update({
    "font.size": 22,
    "axes.titlesize": 34,
    "axes.labelsize": 24,
    "xtick.labelsize": 24,
    "ytick.labelsize": 20,
    "axes.edgecolor": TEXT_2,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT_2,
    "text.color": TEXT,
})


def _footnote(meta: dict) -> str:
    return f"{meta['n_dev_skus']} dev SKUs, {meta['n_rows']} SKU-weeks, source: metrics_final.json"


def _bar_chart(
    labels: list[str],
    values: list[float],
    colours: list[str],
    title: str,
    subtitle: str,
    ylabel: str,
    ylim: tuple[float, float],
    footnote: str,
    out: Path,
    target: float | None = None,
) -> Path:
    fig = plt.figure(figsize=(WIDTH_PX / DPI, HEIGHT_PX / DPI), dpi=DPI, facecolor="white")
    ax = fig.add_axes([0.12, 0.17, 0.84, 0.63])
    ax.set_facecolor("white")
    x = range(len(values))
    bars = ax.bar(x, values, width=0.5, color=colours, edgecolor="white", linewidth=2, zorder=2)
    ax.set_xticks(list(x), labels)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=12)

    # Value labels sit inside the top of each bar, so they never collide with a reference line.
    span = ylim[1] - ylim[0]
    for bar, val, colour in zip(bars, values, colours):
        ax.text(
            bar.get_x() + bar.get_width() / 2, val - 0.025 * span, f"{val:.4f}",
            ha="center", va="top", fontsize=30, fontweight="bold",
            color="white" if colour == AFTER else TEXT, zorder=4,
        )

    if target is not None:
        ax.axhline(target, color=TEXT_2, linewidth=2, linestyle=(0, (6, 4)), zorder=3)
        # label in the gap between the first two bars, above the line, inside the plot
        ax.text(
            0.5, target + 0.012 * span, f"target {target:.2f}",
            ha="center", va="bottom", fontsize=24, color=TEXT_2, zorder=4,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
        )

    fig.text(0.12, 0.93, title, fontsize=34, fontweight="bold", ha="left", va="center")
    fig.text(0.12, 0.865, subtitle, fontsize=24, color=TEXT_2, ha="left", va="center")
    fig.text(0.12, 0.035, footnote, fontsize=18, color=TEXT_2, ha="left", va="center")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, facecolor="white")
    plt.close(fig)
    return out


def make_figures(metrics_path: Path = DEFAULT_METRICS, out_dir: Path = DEFAULT_OUT_DIR) -> list[Path]:
    metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    dev = metrics["dev_holdout"]
    before, after = dev["holdout_before"], dev["holdout_after"]
    n_rows = int(dev["n_dev_skus"]) * 8
    note = _footnote({"n_dev_skus": dev["n_dev_skus"], "n_rows": n_rows})
    written: list[Path] = []

    cb, ca = before["coverage"], after["coverage"]
    written.append(_bar_chart(
        ["Before calibration", "After calibration"], [cb, ca], [BEFORE, AFTER],
        "Calibration moves coverage toward the 80% target",
        f"Calibration moved coverage {cb:.4f} -> {ca:.4f} (target 0.80)",
        "Share of actual weeks inside P10-P90", (0.6, 0.9), note,
        Path(out_dir) / "coverage_before_after.png", target=0.80,
    ))

    sb, sa = before["scaled_interval_score"], after["scaled_interval_score"]
    written.append(_bar_chart(
        ["Before calibration", "After calibration"], [sb, sa], [BEFORE, AFTER],
        "Wider range, slightly better interval score",
        f"Scaled interval score {sb:.4f} -> {sa:.4f} (lower is better)",
        "Scaled interval score (lower is better)", (0.0, 2.5), note,
        Path(out_dir) / "interval_score_before_after.png",
    ))

    base = metrics.get("organizers_baseline_dev")
    if not base or base.get("skipped") or "metrics" not in base:
        print("summary_vs_baseline.png SKIPPED: organizers_baseline_dev missing from metrics_final.json")
    else:
        pb, po_b, po_a = base["metrics"]["primary_score"], before["primary_score"], after["primary_score"]
        written.append(_bar_chart(
            ["Organisers' baseline", "Ours, before", "Ours, after"], [pb, po_b, po_a],
            [BASELINE, BEFORE, AFTER],
            "Primary score on the 107 dev SKUs",
            f"Organisers' baseline {pb:.4f} -> ours {po_a:.4f} after calibration (higher is better)",
            "Primary score (higher is better)", (0.0, 0.8), note,
            Path(out_dir) / "summary_vs_baseline.png",
        ))
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Make before/after calibration figures from metrics_final.json.")
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args(argv)
    try:
        paths = make_figures(Path(args.metrics), Path(args.out_dir))
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"ERROR: figures not written: {exc}", file=sys.stderr)
        return 1
    for p in paths:
        print(f"Wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
