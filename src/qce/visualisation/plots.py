"""Matplotlib figures for the experiments. Pure functions returning Figure objects.

Figures are created with matplotlib.figure.Figure directly (no pyplot), so there is no global
state and they work in scripts, tests and Streamlit alike.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd
from matplotlib.figure import Figure

__all__ = ["plot_outcome_histogram", "plot_scaling", "plot_shor_simulation_cost"]

_LABELS = {
    "trial_division": "Trial division",
    "pollards_rho": "Pollard's rho",
    "shor": "Shor (classical simulation)",
}
_STYLE = {
    "trial_division": ("o", "-"),
    "pollards_rho": ("^", "-"),
    "shor": ("s", "--"),
}


def plot_outcome_histogram(
    counts: Mapping[int, int],
    num_counting: int,
    period: int | None = None,
    title: str | None = None,
) -> Figure:
    """Histogram of measured counting-register outcomes k.

    If `period` r is given, dashed lines mark the ideal peaks k = s * 2^t / r, s = 0..r-1
    (where the QPE distribution concentrates).
    """
    if not counts:
        raise ValueError("counts must not be empty")
    if num_counting < 1:
        raise ValueError("num_counting must be >= 1")
    size = 2**num_counting
    if any(not 0 <= k < size for k in counts):
        raise ValueError(f"outcomes must lie in [0, {size})")

    fig = Figure(figsize=(8, 3.6), layout="constrained")
    ax = fig.subplots()
    ks = sorted(counts)
    ax.bar(ks, [counts[k] for k in ks], width=max(1.0, size / 256), color="#2a6fbb", label="measured")
    if period is not None:
        if period < 1:
            raise ValueError("period must be >= 1")
        for s in range(period):
            ax.axvline(s * size / period, color="#cc4125", linestyle="--", linewidth=0.8,
                       label="ideal peaks s*2^t/r" if s == 0 else None)
        ax.legend(loc="upper right")
    ax.set_xlim(-size * 0.01, size * 1.01)
    ax.set_xlabel(f"measured outcome k  (0 .. {size - 1})")
    ax.set_ylabel("shots")
    ax.set_title(title or f"Measured phase register (t = {num_counting} counting qubits)")
    return fig


def _require_columns(summary: pd.DataFrame, columns: list[str]) -> None:
    missing = set(columns) - set(summary.columns)
    if missing:
        raise ValueError(f"summary is missing columns: {sorted(missing)}")


def plot_scaling(summary: pd.DataFrame, metric: str = "work_median") -> Figure:
    """Cost vs input size (bits) on a log scale, one line per algorithm.

    metric = "work_median": machine-independent counters (divisions / iterations). Only the
        classical algorithms are drawn: their counters are not comparable with Shor's shots.
    metric = "time_median_s": wall-clock seconds for all algorithms. Shor's time is the cost of
        SIMULATING the circuit classically, not quantum-hardware time.
    """
    if metric not in ("work_median", "time_median_s"):
        raise ValueError("metric must be 'work_median' or 'time_median_s'")
    _require_columns(summary, ["algorithm", "kind", "bits", metric])
    data = summary if metric == "time_median_s" else summary[summary["kind"] == "classical"]
    if data.empty:
        raise ValueError("no rows to plot")

    fig = Figure(figsize=(8, 4.2), layout="constrained")
    ax = fig.subplots()
    for algo, grp in data.groupby("algorithm"):
        grp = grp.groupby("bits", as_index=False)[metric].median().sort_values("bits")
        marker, line = _STYLE.get(algo, ("o", "-"))
        ax.plot(grp["bits"], grp[metric], marker=marker, linestyle=line, label=_LABELS.get(algo, algo))
    ax.set_yscale("log")
    ax.set_xlabel("size of N (bits)")
    if metric == "work_median":
        ax.set_ylabel("median work (divisions / loop iterations)")
        ax.set_title("Classical work vs input size (counters are algorithm-specific)")
    else:
        ax.set_ylabel("median wall-clock time (s)")
        ax.set_title("Wall-clock time vs input size (Shor = classical simulation of the circuit)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    return fig


def plot_shor_simulation_cost(summary: pd.DataFrame) -> Figure:
    """Median wall-clock time of the Shor SIMULATION vs number of simulated qubits (log scale)."""
    _require_columns(summary, ["algorithm", "n", "qubits", "time_median_s"])
    shor = summary[summary["algorithm"] == "shor"].sort_values(["qubits", "n"])
    if shor.empty:
        raise ValueError("summary contains no Shor rows")

    fig = Figure(figsize=(8, 4.0), layout="constrained")
    ax = fig.subplots()
    ax.scatter(shor["qubits"], shor["time_median_s"], color="#2a6fbb", zorder=3)
    for _, row in shor.iterrows():
        ax.annotate(f"N={int(row['n'])}", (row["qubits"], row["time_median_s"]),
                    textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel("simulated qubits (counting + target register)")
    ax.set_ylabel("median wall-clock time (s)")
    ax.set_title("Cost of classically simulating the Shor circuit")
    ax.grid(True, which="both", alpha=0.3)
    return fig