"""Tests for the benchmark datasets, harness and I/O (small, fast configurations)."""

import json

import pandas as pd
import pytest

from qce.benchmarking.datasets import Semiprime, classical_instances, shor_instances
from qce.benchmarking.harness import ALGORITHMS, BenchmarkRecord, run_benchmark
from qce.benchmarking.io import (
    COLUMNS,
    environment_info,
    load_records_csv,
    records_to_dataframe,
    save_metadata,
    save_records_csv,
    summarise,
)
from qce.classical.number_theory import is_prime


# --------------------------------- datasets -------------------------------- #
def test_shor_instances_default_range_is_exactly_the_odd_semiprimes_up_to_63():
    assert [s.n for s in shor_instances()] == [15, 21, 33, 35, 39, 51, 55, 57]


def test_shor_instances_are_valid_and_complete():
    for max_n in (35, 127, 255):
        inst = shor_instances(max_n)
        assert all(s.n == s.p * s.q and s.p < s.q and s.p % 2 and s.n <= max_n for s in inst)
        brute = {n for n in range(15, max_n + 1, 2)
                 if any(n % p == 0 and is_prime(p) and is_prime(n // p) and p != n // p for p in range(3, n))}
        assert {s.n for s in inst} == brute


@pytest.mark.parametrize("bad", [14, 256, 1000])
def test_shor_instances_rejects_out_of_range(bad):
    with pytest.raises(ValueError):
        shor_instances(bad)


def test_shor_instances_rejects_bad_type():
    with pytest.raises(TypeError):
        shor_instances(63.0)


@pytest.mark.parametrize("bits", [12, 13, 20, 31, 40, 64])
def test_classical_instances_have_exact_bit_length_and_prime_factors(bits):
    (s,) = classical_instances([bits], seed=1)
    assert s.n.bit_length() == bits == s.bits
    assert is_prime(s.p) and is_prime(s.q) and s.p < s.q and s.p * s.q == s.n


def test_classical_instances_are_reproducible_and_seed_dependent():
    assert classical_instances([20, 30], seed=5) == classical_instances([20, 30], seed=5)
    assert classical_instances([40], seed=5) != classical_instances([40], seed=6)


@pytest.mark.parametrize("bad", [[11], [129], [0]])
def test_classical_instances_rejects_bad_bits(bad):
    with pytest.raises(ValueError):
        classical_instances(bad)


def test_semiprime_validation():
    Semiprime(15, 3, 5)
    for args in [(16, 3, 5), (15, 5, 3), (20, 4, 5), (9, 3, 3)]:  # bad product, bad order, composite p, p == q
        with pytest.raises(ValueError):
            Semiprime(*args)


# --------------------------------- harness --------------------------------- #
SMALL = [Semiprime(15, 3, 5), Semiprime(21, 3, 7)]


def test_run_benchmark_all_algorithms_correct_and_labelled():
    records = run_benchmark(SMALL, repeats=2, seed=3)
    assert len(records) == len(SMALL) * len(ALGORITHMS) * 2
    for r in records:
        assert r.success and r.correct and r.n % r.factor == 0 and 1 < r.factor < r.n
        assert r.wall_time_s > 0 and r.work_units >= 0 and r.attempts >= 1
        assert r.kind == ("quantum_simulation" if r.algorithm == "shor" else "classical")
        assert (r.qubits > 0) == (r.algorithm == "shor")
    units = {r.algorithm: r.work_unit for r in records}
    assert units == {"trial_division": "divisions", "pollards_rho": "iterations", "shor": "shots"}


def test_shor_qubit_counts_match_the_circuit():
    records = run_benchmark(SMALL, algorithms=["shor"], repeats=1, seed=1)
    assert {r.n: r.qubits for r in records} == {15: 12, 21: 15}


def test_shor_respects_size_limit_and_skips_even_instances():
    insts = [Semiprime(15, 3, 5), Semiprime(35, 5, 7), Semiprime(22, 2, 11)]
    records = run_benchmark(insts, algorithms=["shor", "trial_division"], repeats=1, shor_max_n=20)
    shor_ns = {r.n for r in records if r.algorithm == "shor"}
    assert shor_ns == {15}
    assert {r.n for r in records if r.algorithm == "trial_division"} == {15, 35, 22}


def test_benchmark_is_reproducible_apart_from_timing():
    def key(rs):
        return [(r.algorithm, r.n, r.repeat, r.seed, r.factor, r.work_units, r.attempts) for r in rs]

    assert key(run_benchmark(SMALL, repeats=2, seed=9)) == key(run_benchmark(SMALL, repeats=2, seed=9))


def test_on_record_callback_called_once_per_trial():
    seen = []
    records = run_benchmark(SMALL, algorithms=["trial_division", "pollards_rho"], repeats=3, on_record=seen.append)
    assert seen == records


def test_trial_division_counts_match_theory_in_harness():
    (r,) = run_benchmark([Semiprime(1009 * 1013, 1009, 1013)], algorithms=["trial_division"], repeats=1)
    assert r.work_units == 1 + (1009 - 1) // 2 and r.factor == 1009


@pytest.mark.parametrize(
    "kwargs",
    [{"repeats": 0}, {"shor_max_n": 300}, {"algorithms": ["magic"]}, {"algorithms": []}],
)
def test_run_benchmark_rejects_bad_configuration(kwargs):
    with pytest.raises(ValueError):
        run_benchmark(SMALL, **kwargs)


def test_run_benchmark_rejects_empty_instances():
    with pytest.raises(ValueError):
        run_benchmark([])


# ----------------------------------- I/O ----------------------------------- #
def _records():
    return run_benchmark(SMALL, repeats=2, seed=4)


def test_dataframe_schema():
    df = records_to_dataframe(_records())
    assert list(df.columns) == COLUMNS and len(df) == 12


def test_csv_round_trip(tmp_path):
    recs = _records()
    path = save_records_csv(recs, tmp_path / "nested" / "results.csv")
    assert path.exists()
    loaded = load_records_csv(path)
    original = records_to_dataframe(recs)
    pd.testing.assert_frame_equal(loaded.reset_index(drop=True), original.reset_index(drop=True), check_dtype=False)
    assert loaded["success"].dtype == bool and loaded["correct"].dtype == bool


def test_load_rejects_missing_columns(tmp_path):
    pd.DataFrame({"n": [1]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="missing"):
        load_records_csv(tmp_path / "bad.csv")


def _synthetic(times, work, algorithm="pollards_rho"):
    return [
        BenchmarkRecord(algorithm, "classical", 15, 4, 3, 5, i, i, True, True, 3, t, w, "iterations", 1, 0)
        for i, (t, w) in enumerate(zip(times, work))
    ]


def test_summarise_statistics_on_known_data():
    df = records_to_dataframe(_synthetic([1.0, 2.0, 3.0, 10.0], [10, 20, 30, 40]))
    (row,) = summarise(df).to_dict("records")
    assert row["runs"] == 4 and row["success_rate"] == 1.0 and row["correct_rate"] == 1.0
    assert row["time_median_s"] == 2.5 and row["time_mean_s"] == 4.0
    assert row["time_std_s"] == pytest.approx(4.082482904638631)  # sample std of [1,2,3,10]
    assert row["work_median"] == 25 and row["work_mean"] == 25


def test_summarise_single_run_has_zero_std_and_groups_by_algorithm():
    df = records_to_dataframe(_synthetic([1.0], [5]) + _synthetic([2.0, 4.0], [1, 3], algorithm="trial_division"))
    out = summarise(df)
    assert set(out["algorithm"]) == {"pollards_rho", "trial_division"}
    assert out.loc[out["algorithm"] == "pollards_rho", "time_std_s"].iloc[0] == 0.0


def test_summarise_success_rate_with_failures():
    recs = _synthetic([1.0, 1.0], [1, 1])
    recs[1] = BenchmarkRecord("pollards_rho", "classical", 15, 4, 3, 5, 1, 1, False, False, 0, 1.0, 1, "iterations", 1, 0)
    (row,) = summarise(records_to_dataframe(recs)).to_dict("records")
    assert row["success_rate"] == 0.5 and row["correct_rate"] == 0.5


def test_environment_and_metadata(tmp_path):
    info = environment_info()
    assert {"python", "qiskit", "qiskit_aer", "numpy", "cpu_count", "simulator"} <= set(info)
    assert "noiseless" in info["simulator"]
    path = save_metadata(tmp_path / "meta" / "run.json", {"repeats": 3, "seed": 0})
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["config"] == {"repeats": 3, "seed": 0}
    assert data["environment"]["python"] and data["created_utc"].endswith("+00:00")