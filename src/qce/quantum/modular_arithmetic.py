"""Modular multiplication as a permutation unitary on the computational basis.

Defines U_a |y> = |a*y mod N> for 0 <= y < N, extended by the identity on the
"padding" states N <= y < 2^n, so that U_a is a bijection (hence unitary) on the
full n-qubit space. See docs/quantum_design.md.

This is a *black-box oracle* construction: the 2^n x 2^n permutation matrix is
built classically and wrapped in a Qiskit ``UnitaryGate``. It is exact and
ideal for small N (N < 2^MAX_REGISTER_QUBITS) but its cost grows exponentially,
so it is NOT a scalable gate-level circuit (that is the later Beauregard backend).

Conventions (Qiskit is little-endian):
    * Basis state |y> is the integer y with qubit 0 as the least significant bit.
    * The matrix column y is the image of |y>:  M[f(y), y] = 1.
    * In a controlled gate the control is qubit 0 and the target register is
      qubits 1..n, so a joint basis index is (y << 1) | control_bit.
"""

from __future__ import annotations

import math

import numpy as np
from qiskit.circuit import Gate
from qiskit.circuit.library import UnitaryGate

__all__ = [
    "MAX_REGISTER_QUBITS",
    "register_size",
    "permutation_map",
    "permutation_matrix",
    "is_unitary",
    "power_multiplier",
    "modular_multiplication_gate",
    "controlled_modular_power_gate",
]

# Dense matrices have 4^n entries; n = 8 is 65,536 complex numbers (1 MB),
# n = 12 would already be ~268 MB. Cap the oracle at 8 qubits (N <= 255).
MAX_REGISTER_QUBITS = 8


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def _require_int(name: str, value: object, minimum: int) -> int:
    """Return value if it is a genuine int (bool rejected) and >= minimum."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def register_size(modulus: int) -> int:
    """Number of qubits n = ceil(log2 N) needed to hold every residue 0..N-1.

    Computed exactly with integers as (N - 1).bit_length(), avoiding float log2.
    Example: N = 15 -> 4 qubits; N = 16 -> 4 qubits; N = 17 -> 5 qubits.
    """
    _require_int("modulus", modulus, 2)
    return (modulus - 1).bit_length()


def _validate(a: int, modulus: int) -> int:
    """Check the inputs of U_a and return the register size n."""
    _require_int("modulus", modulus, 2)
    _require_int("a", a, 1)
    if a >= modulus:
        raise ValueError(f"a must satisfy 1 <= a < N = {modulus}, got {a}")
    if math.gcd(a, modulus) != 1:
        raise ValueError(
            f"gcd(a, N) = gcd({a}, {modulus}) = {math.gcd(a, modulus)} != 1: "
            "multiplication by a is not invertible mod N, so U_a would not be unitary"
        )
    n = register_size(modulus)
    if n > MAX_REGISTER_QUBITS:
        raise ValueError(
            f"N = {modulus} needs {n} qubits; the dense-matrix oracle is limited to "
            f"{MAX_REGISTER_QUBITS} qubits (N <= {2**MAX_REGISTER_QUBITS - 1})"
        )
    return n


# --------------------------------------------------------------------------- #
# Classical permutation and its matrix
# --------------------------------------------------------------------------- #
def permutation_map(a: int, modulus: int) -> tuple[int, ...]:
    """The map f on {0, ..., 2^n - 1}: f(y) = a*y mod N if y < N, else f(y) = y.

    Returns a tuple whose y-th entry is f(y). The result is verified to be a
    bijection, i.e. every output appears exactly once (no collisions).
    """
    n = _validate(a, modulus)
    dim = 1 << n
    mapping = tuple((a * y) % modulus if y < modulus else y for y in range(dim))
    if len(set(mapping)) != dim:  # defensive: cannot trigger once gcd(a, N) = 1
        raise AssertionError("internal error: permutation has collisions")
    return mapping


def permutation_matrix(a: int, modulus: int) -> np.ndarray:
    """Dense 2^n x 2^n permutation matrix of U_a, with M[f(y), y] = 1."""
    mapping = permutation_map(a, modulus)
    dim = len(mapping)
    matrix = np.zeros((dim, dim), dtype=np.complex128)
    matrix[list(mapping), np.arange(dim)] = 1.0
    return matrix


def is_unitary(matrix: np.ndarray, atol: float = 1e-12) -> bool:
    """True iff U^dagger U = I and U U^dagger = I (up to atol)."""
    arr = np.asarray(matrix)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        return False
    identity = np.eye(arr.shape[0])
    return bool(
        np.allclose(arr.conj().T @ arr, identity, atol=atol)
        and np.allclose(arr @ arr.conj().T, identity, atol=atol)
    )


# --------------------------------------------------------------------------- #
# Powers and Qiskit gates
# --------------------------------------------------------------------------- #
def power_multiplier(a: int, modulus: int, j: int) -> int:
    """a^(2^j) mod N, computed classically by fast modular exponentiation.

    Because U_a U_b = U_{ab mod N} on the residues (and both are the identity
    on the padding states), (U_a)^(2^j) = U_{a^(2^j) mod N} exactly. We therefore
    build ONE gate for the combined multiplier instead of repeating U_a 2^j times.
    """
    _validate(a, modulus)
    _require_int("j", j, 0)
    return pow(a, 1 << j, modulus)


def modular_multiplication_gate(a: int, modulus: int) -> Gate:
    """Qiskit gate on n qubits implementing U_a |y> = |a*y mod N>."""
    matrix = permutation_matrix(a, modulus)
    return UnitaryGate(matrix, label=f"U[{a} mod {modulus}]")


def controlled_modular_power_gate(a: int, modulus: int, j: int) -> Gate:
    """Singly-controlled U_a^(2^j) on n + 1 qubits.

    Qubit 0 is the control; qubits 1..n hold |y>. If the control is |1> the
    register is mapped y -> a^(2^j) * y mod N, otherwise it is left unchanged.
    """
    multiplier = power_multiplier(a, modulus, j)
    base = modular_multiplication_gate(multiplier, modulus)
    controlled = base.control(1)
    controlled.label = f"C-U[{a}^(2^{j}) mod {modulus}]"
    return controlled