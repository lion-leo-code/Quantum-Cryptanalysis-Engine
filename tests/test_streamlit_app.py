"""Headless tests of the Streamlit front end using Streamlit's AppTest harness."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from qce.benchmarking.datasets import Semiprime  # noqa: E402
from qce.benchmarking.harness import run_benchmark  # noqa: E402
from qce.benchmarking.io import save_records_csv  # noqa: E402
from qce.shor.algorithm import shor_factor  # noqa: E402
from qce.visualisation.tables import attempts_to_dataframe  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def _app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=120).run()


def _texts(elements) -> str:
    return " ".join(el.value for el in elements)


# --------------------------------- tables ---------------------------------- #
def test_attempts_table_has_stage_by_stage_columns():
    res = shor_factor(21, seed=3, max_attempts=30)
    df = attempts_to_dataframe(res)
    assert list(df.columns)[:3] == ["attempt", "base", "outcome_k"]
    assert df["status"].iloc[-1] == "success" and res.success
    failures = df[df["status"] != "success"]
    assert (failures["reason"] != "").all()  # every failure is explained


# ----------------------------------- app ----------------------------------- #
def test_app_loads_with_simulation_disclaimer_and_three_tabs():
    at = _app()
    assert not at.exception
    assert "Quantum Cryptanalysis Engine" in at.title[0].value
    assert "Simulation, not hardware" in _texts(at.warning)
    assert [t.label for t in at.tabs] == ["Factor with Shor", "Break a toy RSA key", "Benchmarks"]


def test_factor_tab_factors_15():
    at = _app()
    at.number_input(key="shor_n").set_value(15)
    at.number_input(key="shor_seed").set_value(1)
    at.button(key="shor_run").click().run()
    assert not at.exception
    assert "N = 15 = 3 x 5" in _texts(at.success)
    assert at.dataframe  # attempts table rendered


def test_factor_tab_rejects_prime_power_and_prime():
    at = _app()
    at.number_input(key="shor_n").set_value(25)
    at.button(key="shor_run").click().run()
    assert "prime power" in _texts(at.error)
    at.number_input(key="shor_n").set_value(17)
    at.button(key="shor_run").click().run()
    assert "prime" in _texts(at.error)


def test_rsa_tab_breaks_toy_key():
    at = _app()
    at.number_input(key="rsa_p").set_value(5)
    at.number_input(key="rsa_q").set_value(7)
    at.number_input(key="rsa_m").set_value(11)
    at.button(key="rsa_run").click().run()
    assert not at.exception
    assert "Attack succeeded" in _texts(at.success)


def test_rsa_tab_rejects_equal_primes_and_oversized_modulus():
    at = _app()
    at.number_input(key="rsa_p").set_value(7)
    at.number_input(key="rsa_q").set_value(7)
    at.button(key="rsa_run").click().run()
    assert at.error
    at.number_input(key="rsa_p").set_value(11)
    at.number_input(key="rsa_q").set_value(13)  # n = 143 > 63
    at.button(key="rsa_run").click().run()
    assert "exceeds the current limit" in _texts(at.error)


def test_benchmark_tab_reports_missing_file():
    at = _app()
    at.text_input(key="bench_path").set_value("does/not/exist.csv").run()
    assert "No file at" in _texts(at.info)


def test_benchmark_tab_loads_saved_csv(tmp_path):
    records = run_benchmark([Semiprime(15, 3, 5), Semiprime(1009 * 1013, 1009, 1013)], repeats=1, shor_max_n=15)
    csv = save_records_csv(records, tmp_path / "bench.csv")
    at = _app()
    at.text_input(key="bench_path").set_value(str(csv)).run()
    assert not at.exception
    assert at.dataframe
    assert "0 trial(s) returned no valid factor" in " ".join(m.value for m in at.markdown)


def test_benchmark_tab_runs_new_benchmark():
    at = _app()
    at.radio(key="bench_source").set_value("Run a new benchmark").run()
    at.multiselect(key="bench_bits").set_value([16])
    at.slider(key="bench_repeats").set_value(1)
    at.button(key="bench_run").click().run()
    assert not at.exception
    assert at.dataframe