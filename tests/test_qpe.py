"""Tests for qce.quantum.qpe using a KNOWN unitary with a KNOWN eigenphase.

Test unitary: the phase gate P(2*pi*phi) = diag(1, exp(2*pi*i*phi)).
Its eigenstate |1> has eigenphase exactly phi, and U^(2^j) = P(2*pi*phi*2^j), so
the controlled power is a controlled-phase gate with angle 2*pi*phi*2^j.
"""

from fractions import Fraction

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import CPhaseGate
from qiskit.quantum_info import Statevector

from qce.quantum.qpe import build_qpe_circuit, counts_to_outcomes, outcome_to_phase
from qce.simulation.executor import run_counts


def phase_gate_power(phi: float):
    """Factory j -> controlled U^(2^j) for U = P(2*pi*phi)."""
    return lambda j: CPhaseGate(2 * np.pi * phi * 2**j)


def eigenstate_one() -> QuantumCircuit:
    qc = QuantumCircuit(1)
    qc.x(0)
    return qc


def exact_distribution(phi: float, t: int) -> np.ndarray:
    """Closed-form QPE outcome law: P(k) = |(1/M) sum_y exp(2*pi*i*(phi - k/M)*y)|^2."""
    M = 2**t
    y = np.arange(M)
    return np.array(
        [abs(np.exp(2j * np.pi * (phi - k / M) * y).sum() / M) ** 2 for k in range(M)]
    )


def counting_probabilities(phi: float, t: int, initial=None) -> np.ndarray:
    """Exact (no sampling) distribution of the counting register, via Statevector."""
    init = eigenstate_one() if initial is None else initial
    qc = build_qpe_circuit(t, 1, phase_gate_power(phi), init, measure=False)
    return Statevector(qc).probabilities(qargs=list(range(t)))  # qubit 0 = LSB -> index k


# --------------------------- exact eigenphases ---------------------------- #
@pytest.mark.parametrize("t", [3, 4])
def test_exact_phase_gives_certain_outcome_for_every_k(t):
    M = 2**t
    for k in range(M):  # includes k = 1 vs M/2: would expose reversed qubit order
        probs = counting_probabilities(k / M, t)
        assert probs[k] == pytest.approx(1.0), f"phi = {k}/{M}"


def test_phase_zero_on_target_zero_state():
    # |0> is an eigenstate of P with eigenphase 0.
    probs = counting_probabilities(0.3, 4, initial=QuantumCircuit(1))
    assert probs[0] == pytest.approx(1.0)


# ------------------------- non-dyadic eigenphases -------------------------- #
@pytest.mark.parametrize("phi,t", [(1 / 3, 5), (0.7, 6), (0.123, 5), (1 / 7, 4)])
def test_distribution_matches_closed_form(phi, t):
    assert np.allclose(counting_probabilities(phi, t), exact_distribution(phi, t), atol=1e-10)


@pytest.mark.parametrize("phi,t", [(1 / 3, 5), (0.7, 6), (0.123, 5), (1 / 7, 4)])
def test_best_outcome_is_nearest_integer_with_probability_at_least_4_over_pi_squared(phi, t):
    probs = counting_probabilities(phi, t)
    best = int(np.argmax(probs))
    assert best == round(phi * 2**t) % 2**t
    assert probs[best] >= 4 / np.pi**2 - 1e-12


def test_more_counting_qubits_improve_precision():
    phi = 1 / 3
    errors = []
    for t in (3, 5, 7):
        k = int(np.argmax(counting_probabilities(phi, t)))
        errors.append(abs(phi - k / 2**t))
    assert errors[0] > errors[1] > errors[2]


# ------------------------ superposition of eigenstates --------------------- #
def test_superposition_target_yields_each_eigenphase_half_the_time():
    # |+> = (|0> + |1>)/sqrt(2): eigenphases 0 and phi = 1/4  ->  outcomes 0 and 2 (t = 3).
    plus = QuantumCircuit(1)
    plus.h(0)
    probs = counting_probabilities(0.25, 3, initial=plus)
    assert probs[0] == pytest.approx(0.5)
    assert probs[2] == pytest.approx(0.5)


# -------------------- Aer execution and measurement mapping ---------------- #
def test_aer_exact_phase_single_outcome():
    t = 3
    qc = build_qpe_circuit(t, 1, phase_gate_power(3 / 8), eigenstate_one())
    counts = run_counts(qc, shots=500, seed=11)
    assert counts == {"011": 500}  # k = 3, rightmost char = clbit 0
    assert counts_to_outcomes(counts) == {3: 500}


def test_aer_measurement_mapping_not_bit_reversed():
    # phi = 1/8, t = 3 -> k = 1 = '001'. A reversed mapping would show '100' (k = 4).
    qc = build_qpe_circuit(3, 1, phase_gate_power(1 / 8), eigenstate_one())
    assert run_counts(qc, shots=200, seed=5) == {"001": 200}


def test_aer_sampling_matches_exact_distribution():
    phi, t, shots = 1 / 3, 4, 8000
    qc = build_qpe_circuit(t, 1, phase_gate_power(phi), eigenstate_one())
    outcomes = counts_to_outcomes(run_counts(qc, shots=shots, seed=7))
    expected = exact_distribution(phi, t)
    for k in range(2**t):
        assert outcomes.get(k, 0) / shots == pytest.approx(expected[k], abs=0.03)
    best = max(outcomes, key=outcomes.get)
    assert outcome_to_phase(best, t) == Fraction(best, 16)
    assert abs(float(outcome_to_phase(best, t)) - phi) <= 1 / 2**t


# --------------------------- circuit structure ----------------------------- #
def test_register_layout_and_gate_count():
    t, m = 4, 2
    qc = build_qpe_circuit(t, m, lambda j: CPhaseGate(0.1).control(m - 1) if m > 1 else CPhaseGate(0.1))
    assert qc.num_qubits == t + m
    assert qc.num_clbits == t
    assert [r.name for r in qc.qregs] == ["count", "target"]
    assert qc.cregs[0].name == "phase"
    ops = qc.count_ops()
    assert ops["h"] == t and ops["measure"] == t


def test_measure_false_has_no_classical_bits():
    qc = build_qpe_circuit(3, 1, phase_gate_power(0.25), measure=False)
    assert qc.num_clbits == 0 and "measure" not in qc.count_ops()


# ------------------------------ interpretation ----------------------------- #
def test_counts_to_outcomes_merges_and_strips_spaces():
    assert counts_to_outcomes({"0101": 3, "01 01": 2, "1111": 1}) == {5: 5, 15: 1}


@pytest.mark.parametrize("bad", [{"01a": 1}, {"": 1}, {"01": 1, "011": 1}, {"01": -1}])
def test_counts_to_outcomes_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        counts_to_outcomes(bad)


def test_outcome_to_phase_exact_fraction():
    assert outcome_to_phase(5, 4) == Fraction(5, 16)
    assert outcome_to_phase(0, 3) == 0
    assert outcome_to_phase(255, 8) == Fraction(255, 256)


@pytest.mark.parametrize("k,t", [(-1, 3), (8, 3), (16, 4)])
def test_outcome_to_phase_range_checks(k, t):
    with pytest.raises(ValueError):
        outcome_to_phase(k, t)


def test_outcome_to_phase_type_checks():
    with pytest.raises(TypeError):
        outcome_to_phase(1.0, 3)
    with pytest.raises(TypeError):
        outcome_to_phase(True, 3)


# -------------------------------- validation ------------------------------- #
def test_rejects_bad_sizes():
    for t, m in [(0, 1), (3, 0), (-1, 1)]:
        with pytest.raises(ValueError):
            build_qpe_circuit(t, m, phase_gate_power(0.1))
    with pytest.raises(TypeError):
        build_qpe_circuit(3.0, 1, phase_gate_power(0.1))


def test_rejects_wrong_gate_width():
    with pytest.raises(ValueError, match="expected 2"):
        build_qpe_circuit(3, 1, lambda j: QuantumCircuit(3).to_gate())


def test_rejects_non_gate_factory_output():
    with pytest.raises(TypeError):
        build_qpe_circuit(3, 1, lambda j: "not a gate")


def test_rejects_non_callable_factory():
    with pytest.raises(TypeError):
        build_qpe_circuit(3, 1, "not callable")


def test_rejects_wrong_initial_state_size():
    with pytest.raises(ValueError):
        build_qpe_circuit(3, 1, phase_gate_power(0.1), initial_state=QuantumCircuit(2))
    with pytest.raises(TypeError):
        build_qpe_circuit(3, 1, phase_gate_power(0.1), initial_state="x")