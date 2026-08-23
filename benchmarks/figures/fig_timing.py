"""Wall clock against problem size, both constructions, every leg."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

import style

style.apply()

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))

panels = [
    ("diffusion_wavelets", "Diffusion wavelets", "operator size $N$", [256, 512, 1024, 2048]),
    ("gmra", "Geometric multi-resolution analysis", "points $N$", [1000, 2000, 4000, 8000, 16000]),
]

handles: list = []
labels: list[str] = []

for ax, (case, title, xlabel, ticks) in zip(axes, panels):
    fits: list[tuple[str, float, str]] = []
    for leg, label, colour, marker, linestyle in style.LEGS:
        sizes, times = style.series(case, leg)
        if not sizes:
            continue
        exp = style.exponent(case, leg)
        line, = ax.plot(sizes, times, marker=marker, linestyle=linestyle, color=colour,
                        markersize=3.6, linewidth=1.1, label=label)
        if case == "diffusion_wavelets":
            handles.append(line)
            labels.append(label)
        # The three vitali curves sit almost on top of one another, so a slope
        # label beside each one collides with its neighbours. They go in a block
        # in the free corner instead, one line per leg, in the leg's own colour.
        fits.append((label, exp, colour))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=9)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(ticks[0] * 0.82, ticks[-1] * 1.55)

    ax.text(0.985, 0.03, "fitted slope", transform=ax.transAxes, fontsize=6.4,
            ha="right", va="bottom", style="italic")
    for row, (label, exp, colour) in enumerate(reversed(fits)):
        ax.text(0.985, 0.03 + 0.072 * (row + 1), f"$N^{{{exp:.2f}}}$",
                transform=ax.transAxes, fontsize=6.6, ha="right", va="bottom",
                color=colour)

axes[0].set_ylabel("wall clock (s)")

fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.2,
           handlelength=2.0, columnspacing=1.6, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=(0, 0.10, 1, 1))
fig.savefig(Path(__file__).parent / "timing.pdf")
fig.savefig(Path(__file__).parent / "timing.png")
