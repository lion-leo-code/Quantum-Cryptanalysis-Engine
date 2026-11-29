"""Tests for qce.simulation.executor (Aer)."""

import pytest
from qiskit import QuantumCircuit

from qce.simulation.executor import MAX_SIMULATED_QUBITS, run_counts


def _bell():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


def test_bell_state_only_correlated_outcomes():
    counts = run_counts(_bell(), shots=2000, seed=1)
    assert sum(counts.values()) == 2000
    assert set(counts) <= {"00", "11"}
    assert abs(counts["00"] / 2000 - 0.5) < 0.05


def test_seed_makes_runs_reproducible():
    assert run_counts(_bell(), shots=500, seed=42) == run_counts(_bell(), shots=500, seed=42)


def test_bitstring_ordering_rightmost_is_clbit_zero():
    qc = QuantumCircuit(3, 3)
    qc.x(0)  # qubit 0 -> classical bit 0
    qc.measure(range(3), range(3))
    assert run_counts(qc, shots=10, seed=1) == {"001": 10}


def test_deterministic_circuit_all_shots_same_outcome():
    qc = QuantumCircuit(1, 1)
    qc.x(0)
    qc.measure(0, 0)
    assert run_counts(qc, shots=100, seed=3) == {"1": 100}


@pytest.mark.parametrize("shots", [0, -5])
def test_rejects_bad_shots(shots):
    with pytest.raises(ValueError):
        run_counts(_bell(), shots=shots)


@pytest.mark.parametrize("shots", [1.5, "10", True])
def test_rejects_non_int_shots(shots):
    with pytest.raises(TypeError):
        run_counts(_bell(), shots=shots)


def test_rejects_non_circuit():
    with pytest.raises(TypeError):
        run_counts("not a circuit")


def test_rejects_circuit_without_measurement():
    qc = QuantumCircuit(1)
    qc.h(0)
    with pytest.raises(ValueError, match="classical"):
        run_counts(qc)


def test_rejects_too_many_qubits():
    qc = QuantumCircuit(MAX_SIMULATED_QUBITS + 1, 1)
    qc.measure(0, 0)
    with pytest.raises(ValueError, match="qubits"):
        run_counts(qc)