"""Collate every leg's results into one table, with fitted scaling exponents.

An exponent is the slope of log(time) against log(N), fitted by least squares
over the sizes a leg actually ran. It is an empirical statement about this
machine and these sizes, and it is the only complexity claim in the note that
comes from measurement rather than from reading the source.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

RESULTS = Path(__file__).parent / "results"

LEGS = {
    "rust": "vitali, Rust",
    "python": "vitali, Python",
    "matlab_vitali_inprocess": "vitali, MATLAB in-process",
    "matlab_vitali_outofprocess": "vitali, MATLAB out-of-process",
    "matlab_reference": "reference MATLAB",
}


def load() -> dict[tuple[str, str, int], dict]:
    rows: dict[tuple[str, str, int], dict] = {}
    for path in sorted(RESULTS.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            rows[(d["leg"], d["case"], d["n"])] = d
    return rows


def fit_exponent(points: list[tuple[int, float]]) -> float | None:
    """Least-squares slope of log(t) against log(N)."""
    pts = [(math.log(n), math.log(t)) for n, t in points if n > 0 and t > 0]
    if len(pts) < 2:
        return None
    mx = sum(x for x, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    num = sum((x - mx) * (y - my) for x, y in pts)
    den = sum((x - mx) ** 2 for x, _ in pts)
    return num / den if den else None


def main() -> None:
    rows = load()
    summary: dict = {"cases": {}, "exponents": {}, "overhead": {}}

    for case in ("diffusion_wavelets", "gmra"):
        sizes = sorted({n for (_, c, n) in rows if c == case})
        table = {}
        for leg in LEGS:
            series = [(n, rows[(leg, case, n)]["min_s"]) for n in sizes if (leg, case, n) in rows]
            if not series:
                continue
            table[leg] = {str(n): t for n, t in series}
            exp = fit_exponent(series)
            if exp is not None:
                summary["exponents"].setdefault(case, {})[leg] = round(exp, 3)
        summary["cases"][case] = {"sizes": sizes, "times": table}

    for leg in LEGS:
        key = (leg, "overhead_probe", 1000)
        if key in rows:
            summary["overhead"][leg] = rows[key]["min_s"]

    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # ---- human-readable ---------------------------------------------------
    for case in ("diffusion_wavelets", "gmra"):
        block = summary["cases"][case]
        print(f"\n=== {case} (seconds, best of the reps) ===")
        head = f"{'leg':32s}" + "".join(f"{n:>12d}" for n in block["sizes"]) + f"{'exponent':>11s}"
        print(head)
        for leg, label in LEGS.items():
            if leg not in block["times"]:
                continue
            cells = ""
            for n in block["sizes"]:
                t = block["times"][leg].get(str(n))
                cells += f"{t:12.4f}" if t is not None else f"{'-':>12s}"
            exp = summary["exponents"].get(case, {}).get(leg)
            print(f"{label:32s}{cells}{(f'{exp:11.2f}' if exp else '          -')}")

        ref = block["times"].get("matlab_reference", {})
        rust = block["times"].get("rust", {})
        if ref and rust:
            ratios = [
                f"{n}: {ref[str(n)] / rust[str(n)]:.0f}x"
                for n in block["sizes"]
                if str(n) in ref and str(n) in rust
            ]
            print(f"{'reference / vitali-Rust':32s}" + "   ".join(ratios))

    print("\n=== per-call overhead, gmra on 1000 points (ms) ===")
    base = summary["overhead"].get("rust")
    for leg, label in LEGS.items():
        if leg not in summary["overhead"]:
            continue
        t = summary["overhead"][leg]
        extra = f"  (+{(t - base) * 1e3:.2f} ms against Rust)" if base and leg != "rust" else ""
        print(f"{label:32s}{t * 1e3:8.3f}{extra}")


if __name__ == "__main__":
    main()
