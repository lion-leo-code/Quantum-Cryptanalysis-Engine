"""Quantum phase estimation (QPE) for an arbitrary controlled-unitary family.

Mathematics (see docs/mathematics.md). Let U|psi> = exp(2*pi*i*phi)|psi>, 0 <= phi < 1,
and M = 2^t. QPE uses t counting qubits and a target register holding |psi>:

    1. H on every counting qubit:      (1/sqrt(M)) sum_y |y> |psi>
    2. counting qubit j controls U^(2^j):
                                       (1/sqrt(M)) sum_y exp(2*pi*i*phi*y) |y> |psi>
       (because y = sum_j y_j 2^j, the phases of the individual qubits add up)
    3. inverse QFT on the counting register -> |k>, with k ~ phi*M.
       If phi = k/M exactly the outcome is k with probability 1; otherwise the most
       likely outcome is the nearest integer to phi*M with probability >= 4/pi^2.
    4. measure counting qubit i into classical bit i, so int(bitstring, 2) = k
       and the phase estimate is k / 2^t.

If the target is a superposition of eigenstates, each run collapses onto one
eigenphase; Shor's algorithm exploits this with |psi> = |1>.

Register layout (important for endianness):
    qubits 0 .. t-1      counting register  (qubit j controls U^(2^j))
    qubits t .. t+m-1    target register
    classical bits 0..t-1  "phase" (bit i <- counting qubit i)
A controlled gate must take the control as its FIRST qubit, then the target qubits.

This module builds circuits and interprets results only; running them on Aer is
done by qce.simulation.executor.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from fractions import Fraction

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Gate

from qce.quantum.qft import qft_gate

__all__ = ["ControlledPower", "build_qpe_circuit", "counts_to_outcomes", "outcome_to_phase"]

# controlled_power(j) -> a gate on (1 + num_target) qubits applying U^(2^j) when the
# first qubit (the control) is |1>.
ControlledPower = Callable[[int], Gate]


def _require_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def build_qpe_circuit(
    num_counting: int,
    num_target: int,
    controlled_power: ControlledPower,
    initial_state: QuantumCircuit | None = None,
    measure: bool = True,
) -> QuantumCircuit:
    """Assemble the QPE circuit described in the module docstring.

    Args:
        num_counting: t, the number of counting qubits (precision 2^-t).
        num_target: m, the number of target qubits.
        controlled_power: factory returning the controlled U^(2^j) gate for each j.
        initial_state: optional circuit on `num_target` qubits preparing |psi>
            (default: target left in |0...0>).
        measure: if False, omit the classical register and measurements
            (useful for exact statevector analysis).
    """
    t = _require_positive_int("num_counting", num_counting)
    m = _require_positive_int("num_target", num_target)
    if not callable(controlled_power):
        raise TypeError("controlled_power must be callable: j -> Gate")
    if initial_state is not None:
        if not isinstance(initial_state, QuantumCircuit):
            raise TypeError("initial_state must be a QuantumCircuit or None")
        if initial_state.num_qubits != m:
            raise ValueError(
                f"initial_state acts on {initial_state.num_qubits} qubits, expected {m}"
            )

    counting = QuantumRegister(t, "count")
    target = QuantumRegister(m, "target")
    registers: list = [counting, target]
    phase_bits = ClassicalRegister(t, "phase") if measure else None
    if phase_bits is not None:
        registers.append(phase_bits)
    circuit = QuantumCircuit(*registers, name="QPE")

    if initial_state is not None:
        circuit.compose(initial_state, qubits=list(target), inplace=True)
    circuit.h(counting)
    for j in range(t):
        gate = controlled_power(j)
        if not isinstance(gate, Gate):
            raise TypeError(f"controlled_power({j}) must return a Gate, got {type(gate).__name__}")
        if gate.num_qubits != m + 1:
            raise ValueError(
                f"controlled_power({j}) acts on {gate.num_qubits} qubits, expected {m + 1} "
                "(1 control + target register)"
            )
        circuit.append(gate, [counting[j], *target])  # control first, then target
    circuit.append(qft_gate(t, inverse=True), list(counting))
    if phase_bits is not None:
        circuit.measure(counting, phase_bits)
    return circuit


def counts_to_outcomes(counts: Mapping[str, int]) -> dict[int, int]:
    """Convert Qiskit counts {bitstring: n} into {integer outcome k: n}.

    Whitespace (register separators) is removed; the rightmost bit is classical
    bit 0, so int(bits, 2) is exactly the integer k that QPE measured.
    """
    outcomes: dict[int, int] = {}
    width: int | None = None
    for key, n in counts.items():
        bits = key.replace(" ", "")
        if not bits or set(bits) - {"0", "1"}:
            raise ValueError(f"invalid bitstring {key!r}")
        if width is None:
            width = len(bits)
        elif len(bits) != width:
            raise ValueError("bitstrings have inconsistent lengths")
        if n < 0:
            raise ValueError(f"negative count for {key!r}")
        k = int(bits, 2)
        outcomes[k] = outcomes.get(k, 0) + n
    return outcomes


def outcome_to_phase(outcome: int, num_counting: int) -> Fraction:
    """The phase estimate k / 2^t as an exact fraction in [0, 1)."""
    t = _require_positive_int("num_counting", num_counting)
    if isinstance(outcome, bool) or not isinstance(outcome, int):
        raise TypeError(f"outcome must be an int, got {type(outcome).__name__}")
    if not 0 <= outcome < 2**t:
        raise ValueError(f"outcome must satisfy 0 <= k < 2^{t} = {2**t}, got {outcome}")
    return Fraction(outcome, 2**t)