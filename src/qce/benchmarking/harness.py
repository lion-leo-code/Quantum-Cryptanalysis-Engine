"""Benchmark harness: Shor (simulated) vs trial division vs Pollard's rho.

Methodology (see docs/benchmarking.md)
--------------------------------------
For every instance N = p*q and every algorithm, run `repeats` independent trials and record:
  * wall-clock time (time.perf_counter) of the complete call, and
  * a machine-independent work counter (divisions / loop iterations / circuit shots).
Every returned factor is verified against N, and failures are recorded, not hidden.

IMPORTANT - what the numbers mean:
  * trial_division and pollards_rho are classical algorithms running natively.
  * "shor" runs Shor's algorithm with the quantum step SIMULATED classically on Qiskit Aer
    (ideal, noiseless statevector). Its wall time is the cost of simulating the circuit on a
    classical computer, which grows exponentially with the qubit count. It says nothing about
    the running time of Shor's algorithm on quantum hardware, whose advantage is asymptotic
    (polynomial vs sub-exponential/exponential) and only appears for sizes far beyond any
    simulator. Work units of different algorithms are NOT comparable with each other.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from qce.benchmarking.datasets import SHOR_ORACLE_LIMIT, Semiprime
from qce.classical.pollards_rho import pollards_rho
from qce.classical.trial_division import trial_division
from qce.shor.algorithm import shor_factor

__all__ = ["ALGORITHMS", "BenchmarkRecord", "run_benchmark"]

TRIAL = "trial_division"
RHO = "pollards_rho"
SHOR = "shor"
ALGORITHMS: tuple[str, ...] = (TRIAL, RHO, SHOR)

_KIND = {TRIAL: "classical", RHO: "classical", SHOR: "quantum_simulation"}


@dataclass(frozen=True)
class BenchmarkRecord:
    """One trial of one algorithm on one instance (one CSV row)."""

    algorithm: str
    kind: str  # "classical" or "quantum_simulation"
    n: int
    bits: int
    p: int
    q: int
    repeat: int
    seed: int
    success: bool  # the algorithm returned a factor
    correct: bool  # that factor is a non-trivial divisor of N (verified)
    factor: int  # returned factor, or 0 if none
    wall_time_s: float
    work_units: int  # trial: divisions | rho: loop iterations | shor: total shots
    work_unit: str
    attempts: int  # trial: 1 | rho: restarts | shor: bases tried
    qubits: int  # simulated qubits (0 for classical algorithms)


def _verified(n: int, factor: int | None) -> bool:
    return factor is not None and 1 < factor < n and n % factor == 0


def _validate(instances, algorithms, repeats, shor_max_n) -> None:
    if not instances:
        raise ValueError("instances must not be empty")
    unknown = set(algorithms) - set(ALGORITHMS)
    if unknown or not algorithms:
        raise ValueError(f"algorithms must be a non-empty subset of {ALGORITHMS}, got {tuple(algorithms)}")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError(f"repeats must be an int >= 1, got {repeats!r}")
    if isinstance(shor_max_n, bool) or not isinstance(shor_max_n, int) or not 15 <= shor_max_n <= SHOR_ORACLE_LIMIT:
        raise ValueError(f"shor_max_n must be an int in [15, {SHOR_ORACLE_LIMIT}], got {shor_max_n!r}")


def run_benchmark(
    instances: Sequence[Semiprime],
    algorithms: Sequence[str] = ALGORITHMS,
    repeats: int = 3,
    seed: int = 0,
    shor_max_n: int = 63,
    shor_shots: int = 1,
    shor_max_attempts: int = 30,
    rho_max_attempts: int = 50,
    on_record: Callable[[BenchmarkRecord], None] | None = None,
) -> list[BenchmarkRecord]:
    """Run the benchmark and return one record per (algorithm, instance, repeat).

    Shor is only run on instances that are odd and satisfy N <= shor_max_n (the simulator
    cost explodes with N; the oracle limit is 255). Other instances simply get no Shor rows.

    Args:
        on_record: optional callback invoked after each trial (e.g. to drive a progress bar).
    """
    algorithms = tuple(algorithms)
    _validate(instances, algorithms, repeats, shor_max_n)
    records: list[BenchmarkRecord] = []

    for inst in instances:
        for algo in algorithms:
            if algo == SHOR and (inst.n > shor_max_n or inst.n % 2 == 0):
                continue
            for rep in range(repeats):
                run_seed = seed * 100_000 + rep
                start = time.perf_counter()
                if algo == TRIAL:
                    res = trial_division(inst.n)
                    elapsed = time.perf_counter() - start
                    factor, work, unit, attempts, qubits = res.factor, res.divisions, "divisions", 1, 0
                elif algo == RHO:
                    res = pollards_rho(inst.n, seed=run_seed, max_attempts=rho_max_attempts)
                    elapsed = time.perf_counter() - start
                    factor, work, unit, attempts, qubits = res.factor, res.iterations, "iterations", res.attempts, 0
                else:
                    res = shor_factor(
                        inst.n, seed=run_seed, shots_per_attempt=shor_shots, max_attempts=shor_max_attempts
                    )
                    elapsed = time.perf_counter() - start
                    factor = res.factors[0] if res.factors else None
                    work, unit, attempts = res.total_shots, "shots", res.num_attempts
                    qubits = res.attempts[0].num_qubits
                record = BenchmarkRecord(
                    algorithm=algo,
                    kind=_KIND[algo],
                    n=inst.n,
                    bits=inst.bits,
                    p=inst.p,
                    q=inst.q,
                    repeat=rep,
                    seed=run_seed,
                    success=factor is not None,
                    correct=_verified(inst.n, factor),
                    factor=factor or 0,
                    wall_time_s=elapsed,
                    work_units=work,
                    work_unit=unit,
                    attempts=attempts,
                    qubits=qubits,
                )
                records.append(record)
                if on_record is not None:
                    on_record(record)
    return records