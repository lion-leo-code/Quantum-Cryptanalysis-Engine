"""Tests for qce.quantum.qft: QFT and inverse QFT, independent of phase estimation."""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate
from qiskit.quantum_info import Operator, Statevector

from qce.quantum.qft import dft_matrix, qft_circuit, qft_gate

SIZES = [1, 2, 3, 4, 5]


# ------------------------------ reference matrix --------------------------- #
@pytest.mark.parametrize("n", SIZES)
def test_dft_matrix_is_unitary(n):
    f = dft_matrix(n)
    assert np.allclose(f.conj().T @ f, np.eye(2**n))


@pytest.mark.parametrize("n", SIZES)
def test_inverse_dft_is_conjugate_transpose(n):
    assert np.allclose(dft_matrix(n, inverse=True), dft_matrix(n).conj().T)


def test_dft_matrix_matches_formula_for_2_qubits():
    # M = 4, omega = i:  F[y, x] = i^(x*y) / 2
    expected = np.array(
        [[1, 1, 1, 1], [1, 1j, -1, -1j], [1, -1, 1, -1], [1, -1j, -1, 1j]]
    ) / 2
    assert np.allclose(dft_matrix(2), expected)


# --------------------------------- circuit --------------------------------- #
@pytest.mark.parametrize("n", SIZES)
def test_qft_circuit_equals_dft_matrix(n):
    assert np.allclose(Operator(qft_circuit(n)).data, dft_matrix(n))


@pytest.mark.parametrize("n", SIZES)
def test_inverse_qft_circuit_equals_inverse_dft_matrix(n):
    assert np.allclose(Operator(qft_circuit(n, inverse=True)).data, dft_matrix(n, inverse=True))


@pytest.mark.parametrize("n", SIZES)
def test_qft_then_inverse_is_identity(n):
    qc = QuantumCircuit(n)
    qc.compose(qft_circuit(n), inplace=True)
    qc.compose(qft_circuit(n, inverse=True), inplace=True)
    assert np.allclose(Operator(qc).data, np.eye(2**n))


@pytest.mark.parametrize("n", SIZES)
def test_inverse_then_qft_is_identity(n):
    qc = QuantumCircuit(n)
    qc.compose(qft_circuit(n, inverse=True), inplace=True)
    qc.compose(qft_circuit(n), inplace=True)
    assert np.allclose(Operator(qc).data, np.eye(2**n))


@pytest.mark.parametrize("n", SIZES)
def test_matches_qiskit_qftgate(n):
    # Cross-check against Qiskit 2.x's own implementation (exact, with swaps).
    qc = QuantumCircuit(n)
    qc.append(QFTGate(n), range(n))
    assert np.allclose(Operator(qft_circuit(n)).data, Operator(qc).data)
    qc_inv = QuantumCircuit(n)
    qc_inv.append(QFTGate(n).inverse(), range(n))
    assert np.allclose(Operator(qft_circuit(n, inverse=True)).data, Operator(qc_inv).data)


def test_qft_gate_wrapper_matches_circuit():
    n = 4
    qc = QuantumCircuit(n)
    qc.append(qft_gate(n), range(n))
    assert np.allclose(Operator(qc).data, dft_matrix(n))
    qc_inv = QuantumCircuit(n)
    qc_inv.append(qft_gate(n, inverse=True), range(n))
    assert np.allclose(Operator(qc_inv).data, dft_matrix(n, inverse=True))


# ----------------------- action on states / endianness --------------------- #
@pytest.mark.parametrize("n", [3, 4])
def test_qft_of_basis_state_has_correct_amplitudes(n):
    size = 2**n
    for x in range(size):
        state = Statevector.from_int(x, size).evolve(qft_circuit(n))
        expected = np.exp(2j * np.pi * x * np.arange(size) / size) / np.sqrt(size)
        assert np.allclose(state.data, expected)


def test_qft_of_zero_is_uniform_superposition():
    n = 4
    state = Statevector.from_int(0, 2**n).evolve(qft_circuit(n))
    assert np.allclose(state.data, np.full(2**n, 1 / 4))


def test_qft_of_uniform_superposition_is_zero():
    n = 4
    plus = Statevector(np.full(2**n, 1 / 4, dtype=complex))
    out = plus.evolve(qft_circuit(n))
    assert out.probabilities()[0] == pytest.approx(1.0)


def test_qft_of_one_qubit_flip_detects_least_significant_bit():
    # |1> on qubit 0 is x = 1: the QFT must give phases exp(2*pi*i*y/M), NOT those of x = M/2.
    n = 3
    state = Statevector.from_int(1, 2**n).evolve(qft_circuit(n))
    assert state.data[1] == pytest.approx(np.exp(2j * np.pi / 8) / np.sqrt(8))


@pytest.mark.parametrize("period,offset", [(2, 0), (4, 0), (4, 1), (8, 3)])
def test_qft_of_periodic_state_peaks_at_multiples_of_M_over_period(period, offset):
    # sum_k |offset + k*period> -> probability mass only on multiples of M/period.
    n = 5
    size = 2**n
    amps = np.zeros(size, dtype=complex)
    amps[offset::period] = 1
    amps /= np.linalg.norm(amps)
    probs = Statevector(amps).evolve(qft_circuit(n)).probabilities()
    peaks = np.arange(0, size, size // period)
    assert probs[peaks].sum() == pytest.approx(1.0)
    assert np.allclose(probs[peaks], 1 / period)


def test_inverse_qft_recovers_fraction_encoded_in_phase():
    # IQFT |phase state of k/M> = |k>: the property phase estimation relies on.
    n = 4
    size = 2**n
    for k in range(size):
        phase_state = Statevector(np.exp(2j * np.pi * k * np.arange(size) / size) / np.sqrt(size))
        out = phase_state.evolve(qft_circuit(n, inverse=True))
        assert out.probabilities()[k] == pytest.approx(1.0)


# ------------------------------- validation -------------------------------- #
@pytest.mark.parametrize("bad", [0, -1])
def test_rejects_bad_sizes(bad):
    for fn in (dft_matrix, qft_circuit, qft_gate):
        with pytest.raises(ValueError):
            fn(bad)


@pytest.mark.parametrize("bad", [2.0, "3", None, True])
def test_rejects_non_int_sizes(bad):
    for fn in (dft_matrix, qft_circuit, qft_gate):
        with pytest.raises(TypeError):
            fn(bad)