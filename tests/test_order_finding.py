"""Tests for qce.quantum.order_finding: the QPE circuit for modular multiplication."""

import math

import numpy as np
import pytest
from qiskit.quantum_info import Operator, Statevector

from qce.quantum.modular_arithmetic import controlled_modular_power_gate, register_size
from qce.quantum.order_finding import (
    build_order_finding_circuit,
    controlled_modular_power_unitary,
    counting_qubits_for,
)
from qce.quantum.qpe import counts_to_outcomes
from qce.simulation.executor import run_counts


def true_order(a: int, n: int) -> int:
    """Brute-force order: used ONLY inside tests as ground truth."""
    return next(c for c in range(1, n + 1) if pow(a, c, n) == 1)


def theoretical_distribution(a: int, n: int, t: int) -> np.ndarray:
    """P(k) = (1/r) sum_s |(1/M) sum_y exp(2*pi*i*(s/r - k/M)*y)|^2  (QPE on |1> = sum_s |u_s>/sqrt(r))."""
    r = true_order(a, n)
    big_m = 2**t
    y = np.arange(big_m)
    probs = np.zeros(big_m)
    for s in range(r):
        for k in range(big_m):
            probs[k] += abs(np.exp(2j * np.pi * (s / r - k / big_m) * y).sum() / big_m) ** 2
    return probs / r


# ------------------------------- parameters -------------------------------- #
@pytest.mark.parametrize("n,t", [(15, 8), (21, 10), (35, 12)])
def test_counting_qubits_satisfy_continued_fraction_condition(n, t):
    assert counting_qubits_for(n) == t
    assert 2**t >= n**2


# ------------------------ unitary matches the tested gate ------------------ #
@pytest.mark.parametrize("a,n,j", [(7, 15, 0), (7, 15, 1), (2, 15, 3), (2, 21, 2), (4, 21, 1)])
def test_dense_controlled_unitary_equals_tested_controlled_gate(a, n, j):
    dense = Operator(controlled_modular_power_unitary(a, n, j)).data
    reference = Operator(controlled_modular_power_gate(a, n, j)).data
    assert np.allclose(dense, reference)


def test_dense_controlled_unitary_is_unitary():
    mat = Operator(controlled_modular_power_unitary(7, 15, 2)).data
    assert np.allclose(mat.conj().T @ mat, np.eye(mat.shape[0]))


# ------------------------------ circuit structure -------------------------- #
def test_circuit_layout():
    qc = build_order_finding_circuit(7, 15)
    t, n = 8, register_size(15)
    assert qc.num_qubits == t + n
    assert qc.num_clbits == t
    assert [r.name for r in qc.qregs] == ["count", "target"]


def test_target_register_initialised_to_one():
    # Without counting-register effects: measure=False, the controlled gates act trivially
    # when counting qubits are |0>, so the very first instruction must be X on target qubit 0.
    qc = build_order_finding_circuit(7, 15, measure=False)
    first = qc.data[0]
    assert first.operation.name == "x"
    assert qc.find_bit(first.qubits[0]).registers[0][0].name == "target"
    assert qc.find_bit(first.qubits[0]).registers[0][1] == 0


@pytest.mark.parametrize("a,n", [(5, 15), (15, 15), (0, 15), (3, 21)])
def test_rejects_invalid_base(a, n):
    with pytest.raises(ValueError):
        build_order_finding_circuit(a, n)


# ------------------ whole pipeline vs theoretical distribution ------------- #
@pytest.mark.parametrize("a,n,t", [(7, 15, 6), (2, 15, 6), (2, 21, 8), (4, 21, 7), (3, 35, 7)])
def test_exact_outcome_distribution_matches_theory(a, n, t):
    qc = build_order_finding_circuit(a, n, num_counting=t, measure=False)
    simulated = Statevector(qc).probabilities(qargs=list(range(t)))
    assert np.allclose(simulated, theoretical_distribution(a, n, t), atol=1e-9)


def test_n15_a7_peaks_are_exactly_multiples_of_64():
    # r = 4 divides 2^8, so QPE is exact: only k in {0, 64, 128, 192}, each with probability 1/4.
    qc = build_order_finding_circuit(7, 15)
    counts = counts_to_outcomes(run_counts(qc, shots=4000, seed=2024))
    assert set(counts) <= {0, 64, 128, 192}
    for k in (0, 64, 128, 192):
        assert counts[k] / 4000 == pytest.approx(0.25, abs=0.04)


@pytest.mark.parametrize("a,n", [(2, 21), (3, 35)])
def test_most_probability_mass_sits_near_multiples_of_M_over_r(a, n):
    t = counting_qubits_for(n)
    r = true_order(a, n)
    big_m = 2**t
    qc = build_order_finding_circuit(a, n, measure=False)
    probs = Statevector(qc).probabilities(qargs=list(range(t)))
    near = sum(
        probs[k] for k in range(big_m)
        if min(abs(k - s * big_m / r) for s in range(r + 1)) <= 1
    )
    assert near > 0.8  # theory: >= 8/pi^2 ~ 0.81 within +-1 of a peak