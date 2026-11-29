"""Run a measured QuantumCircuit on Qiskit Aer and return raw bitstring counts.

This module knows nothing about Shor or phase estimation: it only executes
circuits. Uses the Qiskit 2.x / Aer 0.17+ API (``AerSimulator.run`` after
``transpile``; the old ``execute`` function no longer exists).

Bitstring convention (Qiskit): in a counts key the LEFTMOST character is the
highest-index classical bit, the RIGHTMOST is classical bit 0. For a single
classical register of width t, ``int(key, 2)`` is therefore the integer whose
bit i is classical bit i.
"""

from __future__ import annotations

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

__all__ = ["MAX_SIMULATED_QUBITS", "run_counts"]

# A statevector on q qubits needs 16 * 2^q bytes: 24 qubits is 256 MiB.
MAX_SIMULATED_QUBITS = 24


def run_counts(
    circuit: QuantumCircuit,
    shots: int = 1024,
    seed: int | None = None,
    method: str = "automatic",
) -> dict[str, int]:
    """Execute `circuit` on AerSimulator and return {bitstring: count}.

    Args:
        circuit: must contain at least one measurement.
        shots: number of repetitions (>= 1).
        seed: optional simulator seed for reproducible sampling.
        method: Aer simulation method (default "automatic").

    Raises:
        TypeError / ValueError: for invalid arguments.
        RuntimeError: if Aer reports a failed job.
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(f"circuit must be a QuantumCircuit, got {type(circuit).__name__}")
    if isinstance(shots, bool) or not isinstance(shots, int):
        raise TypeError(f"shots must be an int, got {type(shots).__name__}")
    if shots < 1:
        raise ValueError(f"shots must be >= 1, got {shots}")
    if circuit.num_clbits == 0:
        raise ValueError("circuit has no classical bits; add measurements before running")
    if circuit.num_qubits > MAX_SIMULATED_QUBITS:
        raise ValueError(
            f"circuit has {circuit.num_qubits} qubits; the limit is {MAX_SIMULATED_QUBITS}"
        )

    backend = AerSimulator(method=method)
    compiled = transpile(circuit, backend, optimization_level=0)
    options = {"shots": shots}
    if seed is not None:
        options["seed_simulator"] = seed
    result = backend.run(compiled, **options).result()
    if not result.success:
        raise RuntimeError(f"Aer job failed: {result.status}")
    return dict(result.get_counts())