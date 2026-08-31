"""Python leg of the benchmark.

Reads the inputs `export_data.m` wrote, so this leg and every other leg run on
byte-identical data. Emits one JSON object per line on stdout.

The Python surface takes ``(n_points, n_features)`` and the files are ``D x N``
column-major, so the transpose happens once, outside every timed region, and
the array handed to the call is C-contiguous. The timer therefore spans what a Python
caller runs: the numpy-to-Rust marshalling plus the construction.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import vitali


def read_matrix(stem: Path) -> np.ndarray:
    header = json.loads(stem.with_suffix(".json").read_text())
    rows, cols = header["rows"], header["cols"]
    raw = np.fromfile(stem.with_suffix(".bin"), dtype="<f8")
    if raw.size != rows * cols:
        raise ValueError(f"{stem}: {raw.size} values against a {rows}x{cols} header")
    return raw.reshape((rows, cols), order="F")


def emit(case: str, n: int, times: list[float], check: str) -> None:
    print(
        json.dumps(
            {
                "leg": "python",
                "case": case,
                "n": n,
                "reps": len(times),
                "median_s": statistics.median(times),
                "min_s": min(times),
                "times": times,
                "check": check,
            }
        ),
        flush=True,
    )


def main() -> None:
    data = Path(sys.argv[1] if len(sys.argv) > 1 else "data")

    for n in (256, 512, 1024, 2048):
        stem = data / f"circle_{n}"
        if not stem.with_suffix(".bin").exists():
            continue
        operator = np.ascontiguousarray(read_matrix(stem))
        vitali.diffusion_wavelets(operator, levels=2)   # warm-up, untimed

        reps = 1 if n >= 2048 else 3
        times, dims = [], []
        for _ in range(reps):
            t0 = time.perf_counter()
            tree = vitali.diffusion_wavelets(
                operator, levels=10, precision=1e-8, op_threshold=0.0,
                stop_fcns=1, wavelets=True,
            )
            times.append(time.perf_counter() - t0)
            dims = tree.scaling_dimensions()
        emit("diffusion_wavelets", n, times, str(dims))

    # Per-call overhead: a cloud small enough that the construction is nearly
    # free, timed many times. What separates the legs here is the boundary.
    stem = data / "dsphere_1000"
    if stem.with_suffix(".bin").exists():
        small = np.ascontiguousarray(np.array(read_matrix(stem).T, order="C", copy=True))
        vitali.gmra(small, min_leaf_size=50, manifold_dimension=4)
        probe = []
        for _ in range(200):
            t0 = time.perf_counter()
            vitali.gmra(small, min_leaf_size=50, manifold_dimension=4)
            probe.append(time.perf_counter() - t0)
        emit("overhead_probe", 1000, probe, "gmra on 1000 points")

    for n in (1000, 2000, 4000, 8000, 16000):
        stem = data / f"dsphere_{n}"
        if not stem.with_suffix(".bin").exists():
            continue
        # An owned C-contiguous copy, which is what a Python user normally has.
        points = np.array(read_matrix(stem).T, order="C", copy=True)
        vitali.gmra(points, min_leaf_size=50, manifold_dimension=4)   # warm-up, untimed

        # Timed reps run back to back with nothing between them. The accuracy
        # check allocates, and allocation churn between reps lands inside the
        # next measurement, so it runs once afterwards.
        times = []
        for _ in range(11):
            t0 = time.perf_counter()
            tree = vitali.gmra(points, min_leaf_size=50, manifold_dimension=4)
            times.append(time.perf_counter() - t0)

        finest = tree.reconstruct_all_scales(points)[-1]
        err = np.linalg.norm(finest - points) / np.linalg.norm(points)
        check = f"nodes={tree.num_nodes} depth={tree.depth} err={err:.3e}"
        emit("gmra", n, times, check)


if __name__ == "__main__":
    main()
