"""Where the reference stands against vitali, and what each boundary costs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

import style

style.apply()

fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 3.0))

# ---- speed ratio, reference against vitali in Rust ------------------------
cases = [
    ("diffusion_wavelets", "diffusion wavelets", "#b00020", "D", "-"),
    ("gmra", "GMRA", "#1f4e79", "s", "-"),
]
for case, label, colour, marker, linestyle in cases:
    ref_n, ref_t = style.series(case, "matlab_reference")
    rust = dict(zip(*style.series(case, "rust")))
    sizes = [n for n in ref_n if n in rust]
    ratios = [ref_t[ref_n.index(n)] / rust[n] for n in sizes]
    left.plot(sizes, ratios, marker=marker, linestyle=linestyle, color=colour,
              markersize=4.0, linewidth=1.2, label=label)
    for n, r in zip(sizes, ratios):
        left.annotate(f"{r:.0f}", xy=(n, r), xytext=(0, 6), textcoords="offset points",
                      fontsize=6.4, ha="center", color=colour)

left.axhline(1.0, color="#000000", linewidth=0.7, linestyle=":")
left.annotate("parity", xy=(0.02, 1.0), xycoords=("axes fraction", "data"),
              xytext=(0, 4), textcoords="offset points", fontsize=6.4, ha="left")
left.set_xscale("log")
left.set_yscale("log")
left.set_xlabel("problem size $N$")
left.set_ylabel(r"reference $\div$ vitali (Rust)")
left.set_title("How far ahead vitali is", fontsize=9)
left.xaxis.set_major_locator(FixedLocator([256, 1024, 4000, 16000]))
left.xaxis.set_major_formatter(ScalarFormatter())
left.xaxis.set_minor_formatter(NullFormatter())
left.set_ylim(0.6, 260)
left.legend(loc="lower right", fontsize=7.2, handlelength=2.0)

# ---- per-call overhead ----------------------------------------------------
overhead = style.SUMMARY["overhead"]
base = overhead["rust"]
bars = [(label, (overhead[leg] - base) * 1e3, colour)
        for leg, label, colour, _, _ in style.LEGS
        if leg in overhead and leg != "rust" and leg != "matlab_reference"]

positions = range(len(bars))
right.bar(list(positions), [v for _, v, _ in bars],
          color=[c for _, _, c in bars], width=0.54)
for x, (_, v, _) in zip(positions, bars):
    right.annotate(f"{v:.2f} ms", xy=(x, v), xytext=(0, 3), textcoords="offset points",
                   fontsize=7.0, ha="center")
right.set_xticks(list(positions))
right.set_xticklabels([lab.replace("vitali, ", "").replace("MATLAB ", "MATLAB\n")
                       for lab, _, _ in bars], fontsize=7.0)
right.set_ylabel("added over Rust, per call (ms)")
right.set_title("What each boundary costs", fontsize=9)
right.set_ylim(0, max(v for _, v, _ in bars) * 1.28)

fig.tight_layout()
fig.savefig(Path(__file__).parent / "ratio_overhead.pdf")
fig.savefig(Path(__file__).parent / "ratio_overhead.png")
