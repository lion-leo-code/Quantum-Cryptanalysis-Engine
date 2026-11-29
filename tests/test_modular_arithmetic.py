"""Tests for qce.quantum.modular_arithmetic."""

import math

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator, Statevector

from qce.quantum.modular_arithmetic import (
    MAX_REGISTER_QUBITS,
    controlled_modular_power_gate,
    is_unitary,
    modular_multiplication_gate,
    permutation_map,
    permutation_matrix,
    power_multiplier,
    register_size,
)

# (a, N) pairs with gcd(a, N) = 1, including a non-power-of-two and a power-of-two N.
COPRIME_CASES = [
    (a, N)
    for N in (3, 4, 5, 7, 8, 15, 21)
    for a in range(1, N)
    if math.gcd(a, N) == 1
]


def _basis_index_after(circuit: QuantumCircuit, start_index: int) -> int:
    """Evolve |start_index> and return the (unique) basis state with probability 1."""
    state = Statevector.from_int(start_index, 2**circuit.num_qubits).evolve(circuit)
    probs = state.probabilities()
    out = int(np.argmax(probs))
    assert probs[out] == pytest.approx(1.0)
    return out


# ------------------------------- register size ----------------------------- #
@pytest.mark.parametrize("N,n", [(2, 1), (3, 2), (4, 2), (5, 3), (8, 3), (15, 4), (16, 4), (17, 5), (21, 5), (35, 6)])
def test_register_size(N, n):
    assert register_size(N) == n
    assert 2**n >= N  # every residue 0..N-1 fits


# ------------------------------ permutation map ---------------------------- #
@pytest.mark.parametrize("a,N", COPRIME_CASES)
def test_map_is_bijection_with_correct_action(a, N):
    mapping = permutation_map(a, N)
    dim = 2 ** register_size(N)
    assert len(mapping) == dim
    assert sorted(mapping) == list(range(dim))  # bijection: no collisions, no gaps
    for y in range(N):
        assert mapping[y] == (a * y) % N  # genuine modular multiplication
    for y in range(N, dim):
        assert mapping[y] == y  # padding states fixed


def test_map_fixes_zero():
    assert permutation_map(7, 15)[0] == 0


def test_known_values_n15_a7():
    mapping = permutation_map(7, 15)
    assert mapping[1] == 7 and mapping[2] == 14 and mapping[3] == 6 and mapping[15] == 15


# ------------------------------- the matrix -------------------------------- #
@pytest.mark.parametrize("a,N", COPRIME_CASES)
def test_matrix_is_unitary_permutation(a, N):
    m = permutation_matrix(a, N)
    dim = 2 ** register_size(N)
    assert m.shape == (dim, dim)
    assert is_unitary(m)
    assert np.allclose(m.conj().T @ m, np.eye(dim))  # U^dagger U = I
    assert set(np.unique(m.real)) <= {0.0, 1.0}
    assert np.all(m.sum(axis=0) == 1) and np.all(m.sum(axis=1) == 1)  # one 1 per row/col


def test_matrix_acts_on_basis_vectors():
    N, a = 15, 7
    m = permutation_matrix(a, N)
    for y in range(N):
        e_y = np.zeros(16)
        e_y[y] = 1
        out = m @ e_y
        assert np.argmax(out.real) == (a * y) % N


def test_is_unitary_rejects_non_unitary():
    assert not is_unitary(np.array([[1, 1], [0, 1]]))
    assert not is_unitary(np.ones((2, 3)))
    assert not is_unitary(np.zeros((4, 4)))


# ------------------------------ input validation --------------------------- #
@pytest.mark.parametrize("a,N", [(3, 15), (5, 15), (6, 15), (2, 8), (4, 8), (7, 21), (9, 15)])
def test_rejects_non_coprime(a, N):
    with pytest.raises(ValueError, match="gcd"):
        permutation_matrix(a, N)
    with pytest.raises(ValueError):
        modular_multiplication_gate(a, N)


@pytest.mark.parametrize("a,N", [(0, 15), (-2, 15), (15, 15), (16, 15), (2, 1), (2, 0), (2, -7)])
def test_rejects_out_of_range(a, N):
    with pytest.raises(ValueError):
        permutation_map(a, N)


@pytest.mark.parametrize("a,N", [(2.0, 15), (2, 15.0), ("2", 15), (True, 15), (2, None)])
def test_rejects_non_ints(a, N):
    with pytest.raises(TypeError):
        permutation_map(a, N)


def test_rejects_oversized_modulus():
    N = 2**MAX_REGISTER_QUBITS + 1  # needs n + 1 qubits
    with pytest.raises(ValueError, match="qubits"):
        permutation_matrix(2, N)


def test_power_rejects_bad_exponent():
    with pytest.raises(ValueError):
        power_multiplier(7, 15, -1)
    with pytest.raises(TypeError):
        power_multiplier(7, 15, 1.5)


# --------------------------- powers U_a^(2^j) ------------------------------ #
@pytest.mark.parametrize("a,N", [(7, 15), (2, 15), (4, 21), (2, 21), (3, 7)])
def test_matrix_power_equals_modular_exponent(a, N):
    base = permutation_matrix(a, N)
    for j in range(5):
        expected = permutation_matrix(power_multiplier(a, N, j), N)
        actual = np.linalg.matrix_power(base, 2**j)
        assert np.allclose(actual, expected)


def test_power_multiplier_values():
    assert [power_multiplier(7, 15, j) for j in range(4)] == [7, 4, 1, 1]  # 7,49=4,16=1,...
    assert power_multiplier(2, 15, 2) == 1  # 2^4 = 16 = 1 mod 15


def test_order_reflected_in_matrix():
    # ord_15(7) = 4  =>  U_7^4 = I but U_7^2 != I
    m = permutation_matrix(7, 15)
    assert np.allclose(np.linalg.matrix_power(m, 4), np.eye(16))
    assert not np.allclose(np.linalg.matrix_power(m, 2), np.eye(16))


# ------------------------------ Qiskit gates ------------------------------- #
@pytest.mark.parametrize("a,N", [(7, 15), (2, 15), (4, 21), (3, 5)])
def test_gate_operator_matches_matrix(a, N):
    gate = modular_multiplication_gate(a, N)
    assert gate.num_qubits == register_size(N)
    assert np.allclose(Operator(gate).data, permutation_matrix(a, N))


@pytest.mark.parametrize("a,N", [(7, 15), (4, 21), (2, 5)])
def test_gate_maps_every_basis_state(a, N):
    n = register_size(N)
    qc = QuantumCircuit(n)
    qc.append(modular_multiplication_gate(a, N), range(n))
    for y in range(2**n):
        expected = (a * y) % N if y < N else y
        assert _basis_index_after(qc, y) == expected


@pytest.mark.parametrize("a,N,j", [(7, 15, 0), (7, 15, 1), (2, 15, 2), (4, 21, 1), (3, 7, 2)])
def test_controlled_power_truth_table(a, N, j):
    n = register_size(N)
    gate = controlled_modular_power_gate(a, N, j)
    assert gate.num_qubits == n + 1
    mult = pow(a, 2**j, N)
    qc = QuantumCircuit(n + 1)
    qc.append(gate, range(n + 1))  # qubit 0 = control, qubits 1..n = register
    for y in range(2**n):
        f_y = (mult * y) % N if y < N else y
        assert _basis_index_after(qc, (y << 1) | 0) == (y << 1) | 0  # control off: unchanged
        assert _basis_index_after(qc, (y << 1) | 1) == (f_y << 1) | 1  # control on: U applied


def test_controlled_gate_is_unitary_block_matrix():
    a, N, j = 7, 15, 1
    op = Operator(controlled_modular_power_gate(a, N, j)).data
    assert is_unitary(op)
    u = permutation_matrix(power_multiplier(a, N, j), N)
    # Control = qubit 0 (LSB) -> operator acts as U on odd indices, identity on even ones.
    dim = 2 ** register_size(N)
    expected = np.zeros((2 * dim, 2 * dim), dtype=complex)
    for r in range(dim):
        expected[2 * r, 2 * r] = 1  # control 0: identity
        for c in range(dim):
            expected[2 * r + 1, 2 * c + 1] = u[r, c]  # control 1: U
    assert np.allclose(op, expected)


def test_controlled_power_equals_repeated_application():
    # C-U_a^(2^j) must equal applying C-U_a exactly 2^j times.
    a, N, j = 7, 15, 2
    n = register_size(N)
    once = controlled_modular_power_gate(a, N, 0)
    repeated = QuantumCircuit(n + 1)
    for _ in range(2**j):
        repeated.append(once, range(n + 1))
    single = QuantumCircuit(n + 1)
    single.append(controlled_modular_power_gate(a, N, j), range(n + 1))
    assert Operator(repeated).equiv(Operator(single))


def test_gate_transpiles_to_basic_gates_and_stays_equivalent():
    # Confirms the gate is synthesisable (needed for Aer later) and unchanged by it.
    a, N = 2, 5
    n = register_size(N)
    qc = QuantumCircuit(n + 1)
    qc.append(controlled_modular_power_gate(a, N, 1), range(n + 1))
    compiled = transpile(qc, basis_gates=["u", "cx"], optimization_level=1)
    assert set(compiled.count_ops()) <= {"u", "cx"}
    assert Operator(compiled).equiv(Operator(qc))