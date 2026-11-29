"""End-to-end tests of qce.shor.algorithm (genuine Aer simulation of the order-finding circuit)."""

import inspect

import pytest

import qce.shor.algorithm as shor_module
from qce.classical.shor_classical import FAILURE_EXPLANATIONS, analyse_outcome
from qce.shor.algorithm import shor_factor


# ------------------------------ real simulation ---------------------------- #
@pytest.mark.parametrize("n,expected", [(15, (3, 5)), (21, (3, 7)), (35, (5, 7))])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_factors_small_semiprimes(n, expected, seed):
    result = shor_factor(n, seed=seed, max_attempts=20)
    assert result.success
    assert result.factors == expected
    assert result.factors[0] * result.factors[1] == n
    assert result.num_attempts >= 1


@pytest.mark.parametrize("n", [15, 21, 35])
def test_successful_attempt_is_consistent_with_its_measurement(n):
    result = shor_factor(n, seed=7, max_attempts=20)
    last = result.attempts[-1]
    assert result.success and last.success
    assert sum(last.counts.values()) == last.shots
    winning = last.checks[-1]
    # Re-run the classical post-processing on the recorded measured outcome.
    redo = analyse_outcome(winning.order.outcome, last.num_counting, last.base, n)
    assert redo.period == result.period and pow(result.base, result.period, n) == 1
    assert winning.factor.factors == result.factors


def test_seed_makes_experiment_reproducible():
    a = shor_factor(35, seed=11, max_attempts=20)
    b = shor_factor(35, seed=11, max_attempts=20)
    assert [x.base for x in a.attempts] == [x.base for x in b.attempts]
    assert [x.counts for x in a.attempts] == [x.counts for x in b.attempts]
    assert a.factors == b.factors


def test_multiple_shots_per_attempt():
    result = shor_factor(15, seed=4, shots_per_attempt=64, bases=[7])
    att = result.attempts[0]
    assert att.shots == 64 and sum(att.counts.values()) == 64
    assert set(att.counts) <= {0, 64, 128, 192}
    assert result.success and result.factors == (3, 5)


def test_attempt_records_contain_failures_and_explanations():
    # Over many seeds at least one run must contain a failed attempt (s = 0 happens with probability 1/r).
    texts = []
    for seed in range(12):
        res = shor_factor(21, seed=seed, max_attempts=30)
        assert res.success
        if res.num_attempts > 1:
            texts.append(res.explain())
    assert texts, "expected at least one run with a failed attempt"
    assert any("FAILED" in t and "why:" in t for t in texts)


def test_result_metadata():
    res = shor_factor(15, seed=5, max_attempts=20)
    assert res.n == 15 and res.seed == 5 and res.shots_per_attempt == 1
    assert res.total_shots == res.num_attempts
    assert res.total_runtime_seconds > 0
    assert "Aer" in res.backend and "noiseless" in res.backend
    assert all(a.num_qubits == a.num_counting + 4 for a in res.attempts)


# ---------- measured data drives the answer (controlled outcomes) ---------- #
def _fake_counts(outcome: int, t: int):
    return lambda circuit, shots=1, seed=None, method="automatic": {format(outcome, f"0{t}b"): shots}


def test_factors_depend_on_measured_outcome_success(monkeypatch):
    monkeypatch.setattr(shor_module, "run_counts", _fake_counts(64, 8))  # phase 1/4 -> r = 4
    res = shor_factor(15, bases=[7])
    assert res.success and res.factors == (3, 5) and res.period == 4
    assert res.attempts[0].counts == {64: 1}


def test_zero_outcome_fails_with_explanation(monkeypatch):
    monkeypatch.setattr(shor_module, "run_counts", _fake_counts(0, 8))
    res = shor_factor(15, bases=[7, 2], max_attempts=2)
    assert not res.success and res.factors is None
    assert res.num_attempts == 2
    assert all(att.checks[0].failure == "zero_phase" for att in res.attempts)
    text = res.explain()
    assert FAILURE_EXPLANATIONS["zero_phase"] in text and "no factors found" in text


def test_odd_order_failure_reported(monkeypatch):
    # N = 21, a = 4 has order 3 (odd): outcome ~ 1024/3 -> r = 3 -> odd_order.
    monkeypatch.setattr(shor_module, "run_counts", _fake_counts(341, 10))
    res = shor_factor(21, bases=[4])
    assert not res.success
    assert res.attempts[0].checks[0].failure == "odd_order"
    assert FAILURE_EXPLANATIONS["odd_order"] in res.explain()


def test_minus_one_failure_reported(monkeypatch):
    # N = 65 = 5*13, a = 8: 8^2 = 64 = -1 (mod 65), so the order is 4 and a^(r/2) = -1.
    # Measured phase 1/4 (t = 14, k = 4096) recovers r = 4, but the gcds are trivial.
    monkeypatch.setattr(shor_module, "run_counts", _fake_counts(4096, 14))
    res = shor_factor(65, bases=[8])
    check = res.attempts[0].checks[0]
    assert not res.success
    assert check.order.period == 4 and check.factor.half_power == 64
    assert check.failure == "root_is_minus_one"
    assert FAILURE_EXPLANATIONS["root_is_minus_one"] in res.explain()


# ------------------------------- validation -------------------------------- #
@pytest.mark.parametrize("n,match", [(16, "even"), (17, "prime"), (25, "prime power"), (9, None)])
def test_rejects_invalid_targets(n, match):
    with pytest.raises(ValueError, match=match):
        shor_factor(n)


@pytest.mark.parametrize("kwargs", [{"shots_per_attempt": 0}, {"max_attempts": 0}, {"seed": -1}, {"num_counting": 0}])
def test_rejects_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        shor_factor(15, **kwargs)


def test_rejects_bad_types():
    with pytest.raises(TypeError):
        shor_factor(15.0)
    with pytest.raises(TypeError):
        shor_factor(15, shots_per_attempt=1.5)


@pytest.mark.parametrize("bases", [[3], [5], [1], [14], [15], []])
def test_rejects_invalid_bases(bases):
    with pytest.raises(ValueError):
        shor_factor(15, bases=bases)


# ---------------------- no classical factoring in the module --------------- #
def test_module_does_not_use_classical_factoring_routines():
    source = inspect.getsource(shor_module)
    for forbidden in ("trial_division", "pollard", "sympy", "factorint", "isqrt"):
        assert forbidden not in source