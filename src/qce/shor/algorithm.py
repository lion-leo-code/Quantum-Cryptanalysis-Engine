"""Shor's factoring algorithm: orchestration of quantum order finding and classical post-processing.

Workflow (see docs/mathematics.md):
    1. Classical pre-checks: N odd, composite, not a prime power.
    2. Choose a base a coprime to N.
    3. QUANTUM: build and run the order-finding QPE circuit on Aer; measure integers k.
    4. Classical: k / 2^t -> continued-fraction convergent -> verified period r (a^r = 1 mod N).
    5. Classical: if r is even and a^(r/2) != +-1 (mod N), the gcds of a^(r/2) +- 1 with N
       are factors. Otherwise record WHY it failed and retry with the next base.

The factors returned are computed ONLY from measured circuit outcomes. No classical
factoring routine (trial division, Pollard rho, ...) is used anywhere in this module.
The simulator is ideal and noiseless (Aer statevector); nothing here is a statement about
the performance of real quantum hardware.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from qce.classical.shor_classical import (
    FAILURE_EXPLANATIONS,
    FactorAnalysis,
    OrderAnalysis,
    analyse_outcome,
    check_shor_preconditions,
    coprime_bases,
    factors_from_order,
)
from qce.quantum.order_finding import build_order_finding_circuit, counting_qubits_for
from qce.quantum.qpe import counts_to_outcomes
from qce.simulation.executor import run_counts

__all__ = ["OutcomeCheck", "AttemptRecord", "ShorResult", "shor_factor"]


@dataclass(frozen=True)
class OutcomeCheck:
    """Post-processing of one distinct measured outcome."""

    count: int  # how many shots produced this outcome
    order: OrderAnalysis  # phase -> convergent -> period (or failure code)
    factor: FactorAnalysis | None  # None if no period was found

    @property
    def failure(self) -> str | None:
        """Failure code of the first stage that failed, or None if this outcome succeeded."""
        if self.order.failure is not None:
            return self.order.failure
        return None if self.factor is None else self.factor.failure


@dataclass(frozen=True)
class AttemptRecord:
    """One run of the order-finding circuit for one base."""

    attempt: int  # 1-based
    base: int
    num_counting: int
    num_qubits: int
    shots: int
    counts: dict[int, int]  # measured integer k -> frequency
    checks: tuple[OutcomeCheck, ...]  # outcomes examined, most frequent first
    success: bool
    runtime_seconds: float


@dataclass(frozen=True)
class ShorResult:
    """Structured record of a complete factoring experiment."""

    n: int
    success: bool
    factors: tuple[int, int] | None
    base: int | None  # base of the successful attempt
    period: int | None  # verified period (a^r = 1 mod N) of the successful attempt
    attempts: tuple[AttemptRecord, ...]
    shots_per_attempt: int
    seed: int | None
    total_runtime_seconds: float
    backend: str = field(default="Qiskit Aer statevector simulator (ideal, noiseless)")

    @property
    def num_attempts(self) -> int:
        return len(self.attempts)

    @property
    def total_shots(self) -> int:
        return sum(a.shots for a in self.attempts)

    def explain(self) -> str:
        """Human-readable account of every attempt, with the mathematical reason for each failure."""
        lines = [f"Shor factorisation of N = {self.n} on {self.backend}"]
        for att in self.attempts:
            lines.append(
                f"Attempt {att.attempt}: base a = {att.base}, t = {att.num_counting} counting qubits, "
                f"{att.num_qubits} qubits total, {att.shots} shot(s)"
            )
            for chk in att.checks:
                o = chk.order
                head = (
                    f"  outcome k = {o.outcome} (x{chk.count}): phase {o.phase} -> "
                    f"convergent {o.convergent}"
                )
                if chk.failure is None:
                    lines.append(
                        f"{head} -> period r = {o.period} -> a^(r/2) = {chk.factor.half_power} "
                        f"-> factors {chk.factor.factors}"
                    )
                else:
                    period = f" -> period r = {o.period}" if o.period is not None else ""
                    lines.append(f"{head}{period} -> FAILED [{chk.failure}]")
                    lines.append(f"      why: {FAILURE_EXPLANATIONS[chk.failure]}")
        if self.success:
            p, q = self.factors
            lines.append(f"Result: {self.n} = {p} x {q} (base {self.base}, period {self.period}, "
                         f"{self.num_attempts} attempt(s)).")
        else:
            lines.append(f"Result: no factors found after {self.num_attempts} attempt(s).")
        return "\n".join(lines)


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def shor_factor(
    n: int,
    *,
    shots_per_attempt: int = 1,
    max_attempts: int = 12,
    seed: int | None = None,
    bases: Sequence[int] | None = None,
    num_counting: int | None = None,
) -> ShorResult:
    """Factor N with Shor's algorithm, simulating the quantum order-finding step on Aer.

    Args:
        n: odd composite, not a prime power (checked).
        shots_per_attempt: measurements per circuit run. 1 reproduces the textbook
            "run, post-process, retry" loop; larger values let us post-process the most
            frequent outcomes of one run.
        max_attempts: maximum number of bases (circuit runs) to try.
        seed: seeds base selection and the simulator, making the experiment reproducible.
        bases: optional explicit list of bases (for tests and demos); must be coprime to N.
        num_counting: counting qubits t (default 2*ceil(log2 N)).

    Returns:
        A ShorResult; result.success is False if every attempt failed.
    """
    check_shor_preconditions(n)
    _require_int("shots_per_attempt", shots_per_attempt, 1)
    _require_int("max_attempts", max_attempts, 1)
    if seed is not None:
        _require_int("seed", seed, 0)
    t = counting_qubits_for(n) if num_counting is None else _require_int("num_counting", num_counting, 1)

    rng = random.Random(seed)
    if bases is None:
        candidates = coprime_bases(n, rng)
    else:
        candidates = list(bases)
        for a in candidates:
            _require_int("base", a, 2)
            if a > n - 2 or math.gcd(a, n) != 1:
                raise ValueError(f"base {a} must satisfy 2 <= a <= N-2 and gcd(a, N) = 1")
        if not candidates:
            raise ValueError("bases must not be empty")

    attempts: list[AttemptRecord] = []
    start_all = time.perf_counter()
    for attempt, a in enumerate(candidates[:max_attempts], start=1):
        start = time.perf_counter()
        circuit = build_order_finding_circuit(a, n, num_counting=t)
        sim_seed = None if seed is None else seed * 1000 + attempt
        counts = counts_to_outcomes(run_counts(circuit, shots=shots_per_attempt, seed=sim_seed))

        checks: list[OutcomeCheck] = []
        found: tuple[int, int] | None = None
        found_period: int | None = None
        for outcome in sorted(counts, key=lambda k: (-counts[k], k)):
            order = analyse_outcome(outcome, t, a, n)
            factor = None if order.period is None else factors_from_order(a, order.period, n)
            checks.append(OutcomeCheck(counts[outcome], order, factor))
            if factor is not None and factor.factors is not None:
                found, found_period = factor.factors, order.period
                break

        attempts.append(
            AttemptRecord(
                attempt=attempt,
                base=a,
                num_counting=t,
                num_qubits=circuit.num_qubits,
                shots=shots_per_attempt,
                counts=dict(counts),
                checks=tuple(checks),
                success=found is not None,
                runtime_seconds=time.perf_counter() - start,
            )
        )
        if found is not None:
            return ShorResult(n, True, found, a, found_period, tuple(attempts),
                              shots_per_attempt, seed, time.perf_counter() - start_all)

    return ShorResult(n, False, None, None, None, tuple(attempts),
                      shots_per_attempt, seed, time.perf_counter() - start_all)