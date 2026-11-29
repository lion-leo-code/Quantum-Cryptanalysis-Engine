"""Tests for qce.visualisation.plots (headless: figures are rendered to PNG bytes)."""

import io

import pandas as pd
import pytest
from matplotlib.figure import Figure

from qce.benchmarking.datasets import Semiprime
from qce.benchmarking.harness import run_benchmark
from qce.benchmarking.io import records_to_dataframe, summarise
from qce.visualisation.plots import plot_outcome_histogram, plot_scaling, plot_shor_simulation_cost


def _png(fig: Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return buf.getvalue()


@pytest.fixture(scope="module")
def summary() -> pd.DataFrame:
    insts = [Semiprime(15, 3, 5), Semiprime(21, 3, 7), Semiprime(1009 * 1013, 1009, 1013)]
    return summarise(records_to_dataframe(run_benchmark(insts, repeats=2, seed=1, shor_max_n=21)))


# ------------------------------- histogram --------------------------------- #
def test_histogram_bars_and_peak_markers():
    counts = {0: 10, 64: 25, 128: 30, 192: 35}
    fig = plot_outcome_histogram(counts, 8, period=4)
    ax = fig.axes[0]
    assert len(ax.patches) == 4
    assert len(ax.lines) == 4  # one dashed line per ideal peak s * 2^t / r
    xs = sorted(line.get_xdata()[0] for line in ax.lines)
    assert xs == [0, 64, 128, 192]
    assert _png(fig).startswith(b"\x89PNG")


def test_histogram_without_period_has_no_marker_lines():
    fig = plot_outcome_histogram({3: 1, 5: 2}, 4)
    assert len(fig.axes[0].lines) == 0 and len(fig.axes[0].patches) == 2


@pytest.mark.parametrize("args", [({}, 4), ({16: 1}, 4), ({1: 1}, 0)])
def test_histogram_validation(args):
    with pytest.raises(ValueError):
        plot_outcome_histogram(*args)


def test_histogram_rejects_bad_period():
    with pytest.raises(ValueError):
        plot_outcome_histogram({1: 1}, 4, period=0)


# -------------------------------- scaling ---------------------------------- #
def test_work_scaling_plots_only_classical_algorithms(summary):
    fig = plot_scaling(summary, "work_median")
    ax = fig.axes[0]
    labels = {t.get_text() for t in ax.get_legend().get_texts()}
    assert labels == {"Trial division", "Pollard's rho"}
    assert ax.get_yscale() == "log"
    assert "counters" in ax.get_title()
    assert _png(fig).startswith(b"\x89PNG")


def test_time_scaling_includes_shor_with_simulation_caveat(summary):
    fig = plot_scaling(summary, "time_median_s")
    ax = fig.axes[0]
    labels = {t.get_text() for t in ax.get_legend().get_texts()}
    assert "Shor (classical simulation)" in labels
    assert "simulation" in ax.get_title()


def test_scaling_validation(summary):
    with pytest.raises(ValueError):
        plot_scaling(summary, "bogus")
    with pytest.raises(ValueError):
        plot_scaling(summary.drop(columns=["bits"]))
    with pytest.raises(ValueError):
        plot_scaling(summary[summary["kind"] == "quantum_simulation"], "work_median")


# ----------------------------- shor simulation cost ------------------------ #
def test_shor_cost_plot(summary):
    fig = plot_shor_simulation_cost(summary)
    ax = fig.axes[0]
    assert ax.get_yscale() == "log"
    assert len(ax.collections[0].get_offsets()) == 2  # N = 15 and N = 21
    assert "simulating" in ax.get_title()
    assert _png(fig).startswith(b"\x89PNG")


def test_shor_cost_plot_needs_shor_rows(summary):
    with pytest.raises(ValueError):
        plot_shor_simulation_cost(summary[summary["algorithm"] != "shor"])