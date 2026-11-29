"""Quantum Fourier transform (QFT) and its inverse, built from H and CP gates.

Mathematics (see docs/mathematics.md). For M = 2^n the QFT is the unitary

    F |x> = (1/sqrt(M)) * sum_{y=0}^{M-1} exp(2*pi*i*x*y / M) |y>,

i.e. the matrix F[y, x] = omega^(x*y) / sqrt(M) with omega = exp(2*pi*i / M).
The inverse is the conjugate transpose, F^dagger[y, x] = omega^(-x*y) / sqrt(M).

Endianness: |x> is the integer x with qubit 0 as the least significant bit
(Qiskit convention), and the circuit below reproduces F in exactly that basis,
including the final bit-reversal swaps.

Circuit (qubit n-1 is the most significant bit):
    for target m = n-1, ..., 0:
        H on m
        for each lower qubit q < m:  controlled-phase(pi / 2^(m-q)) with control q, target m
    then reverse the qubit order with SWAPs.
"""

from __future__ import annotations

import math

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate

__all__ = ["dft_matrix", "qft_circuit", "qft_gate"]


def _validate_qubits(num_qubits: object) -> int:
    if isinstance(num_qubits, bool) or not isinstance(num_qubits, int):
        raise TypeError(f"num_qubits must be an int, got {type(num_qubits).__name__}")
    if num_qubits < 1:
        raise ValueError(f"num_qubits must be >= 1, got {num_qubits}")
    return num_qubits


def dft_matrix(num_qubits: int, inverse: bool = False) -> np.ndarray:
    """Reference 2^n x 2^n (inverse) DFT matrix, computed directly from the formula."""
    n = _validate_qubits(num_qubits)
    size = 1 << n
    idx = np.arange(size)
    # Use (x*y mod M) so the exponent stays exact for large indices.
    exponent = np.outer(idx, idx) % size
    sign = -1.0 if inverse else 1.0
    return np.exp(sign * 2j * np.pi * exponent / size) / math.sqrt(size)


def qft_circuit(num_qubits: int, inverse: bool = False) -> QuantumCircuit:
    """Build the QFT (or its inverse) as a QuantumCircuit on `num_qubits` qubits."""
    n = _validate_qubits(num_qubits)
    circuit = QuantumCircuit(n, name="IQFT" if inverse else "QFT")
    for target in range(n - 1, -1, -1):
        circuit.h(target)
        for control in range(target):
            circuit.cp(math.pi / 2 ** (target - control), control, target)
    for q in range(n // 2):
        circuit.swap(q, n - 1 - q)
    return circuit.inverse() if inverse else circuit


def qft_gate(num_qubits: int, inverse: bool = False) -> Gate:
    """The QFT (or inverse) wrapped as a single gate, for composing into larger circuits."""
    return qft_circuit(num_qubits, inverse=inverse).to_gate()