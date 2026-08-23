"""Shared figure style: serif, no gridlines, every glyph pure black."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUMMARY = json.loads((Path(__file__).parent.parent / "results" / "summary.json").read_text())

LEGS = [
    ("rust", "vitali, Rust", "#000000", "o", "-"),
    ("python", "vitali, Python", "#1f4e79", "s", "-"),
    ("matlab_vitali_inprocess", "vitali, MATLAB in-process", "#2e7d32", "^", "-"),
    ("matlab_vitali_outofprocess", "vitali, MATLAB out-of-process", "#6a1b9a", "v", "--"),
    ("matlab_reference", "reference MATLAB", "#b00020", "D", "-"),
]

_HAS_LATEX = shutil.which("latex") is not None


def apply() -> None:
    plt.rcParams.update(
        {
            "text.usetex": _HAS_LATEX,
            "font.family": "serif",
            "font.serif": ["Libertinus Serif", "Linux Libertine O", "DejaVu Serif"],
            "font.size": 9,
            "axes.grid": False,
            "axes.edgecolor": "#000000",
            "axes.labelcolor": "#000000",
            "axes.titlecolor": "#000000",
            "text.color": "#000000",
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "xtick.labelcolor": "#000000",
            "ytick.labelcolor": "#000000",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def series(case: str, leg: str) -> tuple[list[int], list[float]]:
    block = SUMMARY["cases"][case]
    times = block["times"].get(leg, {})
    sizes = [n for n in block["sizes"] if str(n) in times]
    return sizes, [times[str(n)] for n in sizes]


def exponent(case: str, leg: str) -> float | None:
    return SUMMARY["exponents"].get(case, {}).get(leg)
