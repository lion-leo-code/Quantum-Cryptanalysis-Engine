"""Quantum order finding: the QPE circuit for U_a |y> = |a*y mod N>.

The order r of a mod N is the smallest r >= 1 with a^r = 1 (mod N). U_a acts on the
target register as the permutation of qce.quantum.modular_arithmetic. Its eigenstates are

    |u_s> = (1/sqrt(r)) sum_{k=0}^{r-1} exp(-2*pi*i*s*k/r) |a^k mod N>,   U_a|u_s> = exp(2*pi*i*s/r)|u_s>,

for s = 0, ..., r-1, and the target start state |1> equals (1/sqrt(r)) sum_s |u_s>.
Running QPE on |1> therefore measures the phase s/r for a uniformly random s, from
which the classical post-processing recovers r (see qce.classical.shor_classical).

Circuit: t = 2n counting qubits (n = ceil(log2 N), so 2^t >= N^2), n target qubits
initialised to |1> (qubit 0 of the target set to 1: |y> is little-endian), then
qpe.build_qpe_circuit with controlled-U_a^(2^j) on counting qubit j.

Important honesty note: each controlled-U_a^(2^j) is applied as one dense unitary built
from the permutation matrix (a black-box oracle). The circuit is therefore exact, but its
gate count does NOT reflect the cost of a real gate-level modular exponentiation.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import UnitaryGate

from qce.quantum.modular_arithmetic import permutation_map, power_multiplier, register_size
from qce.quantum.qpe import build_qpe_circuit

__all__ = [
    "counting_qubits_for",
    "controlled_modular_power_unitary",
    "build_order_finding_circuit",
]


def counting_qubits_for(modulus: int) -> int:
    """t = 2n counting qubits, giving 2^t >= N^2 as required for continued fractions."""
    return 2 * register_size(modulus)


def controlled_modular_power_unitary(a: int, modulus: int, j: int) -> Gate:
    """Controlled U_a^(2^j) as ONE dense unitary on n + 1 qubits.

    Qubit 0 is the control, qubits 1..n the register, so the joint basis index is
    (y << 1) | c. The matrix is the permutation  (y, 0) -> (y, 0)  and
    (y, 1) -> (a^(2^j) * y mod N, 1). It equals the matrix of
    modular_arithmetic.controlled_modular_power_gate, but is handed to the simulator as a
    single unitary instead of being synthesised into thousands of elementary gates.
    """
    multiplier = power_multiplier(a, modulus, j)
    f = permutation_map(multiplier, modulus)
    dim = len(f)
    image = np.empty(2 * dim, dtype=np.int64)
    for y in range(dim):
        image[(y << 1) | 0] = (y << 1) | 0
        image[(y << 1) | 1] = (f[y] << 1) | 1
    matrix = np.zeros((2 * dim, 2 * dim), dtype=np.complex128)
    matrix[image, np.arange(2 * dim)] = 1.0
    return UnitaryGate(matrix, label=f"C-U[{a}^(2^{j}) mod {modulus}]")


def build_order_finding_circuit(
    a: int,
    modulus: int,
    num_counting: int | None = None,
    measure: bool = True,
) -> QuantumCircuit:
    """QPE circuit whose measured integer k satisfies k / 2^t ~ s / r.

    Args:
        a: base, 1 < a < N, gcd(a, N) = 1 (validated by the modular-arithmetic layer).
        modulus: N.
        num_counting: t (default 2n).
        measure: False omits measurements (exact statevector analysis).
    """
    n = register_size(modulus)
    t = counting_qubits_for(modulus) if num_counting is None else num_counting
    power_multiplier(a, modulus, 0)  # validates a and N (coprime, range, size limit)

    start = QuantumCircuit(n)
    start.x(0)  # target register = |1> (little-endian: qubit 0 is the least significant bit)

    circuit = build_qpe_circuit(
        t,
        n,
        lambda j: controlled_modular_power_unitary(a, modulus, j),
        initial_state=start,
        measure=measure,
    )
    circuit.name = f"order_finding_a{a}_N{modulus}"
    return circuit