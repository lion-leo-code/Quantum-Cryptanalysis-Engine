"""Deterministic benchmark inputs: semiprimes N = p*q with known factors.

Knowing p and q lets the harness verify every factor an algorithm returns. Generating the
primes uses a primality test and random sampling; it is not a factoring routine.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from qce.classical.number_theory import is_prime

__all__ = ["Semiprime", "shor_instances", "classical_instances"]

# Largest N the dense-matrix quantum oracle supports (n = 8 register qubits).
SHOR_ORACLE_LIMIT = 255


@dataclass(frozen=True)
class Semiprime:
    """N = p*q with p < q prime; `bits` = N.bit_length()."""

    n: int
    p: int
    q: int

    def __post_init__(self) -> None:
        if not (is_prime(self.p) and is_prime(self.q)):
            raise ValueError(f"p = {self.p} and q = {self.q} must both be prime")
        if not self.p < self.q:
            raise ValueError("p must be smaller than q")
        if self.n != self.p * self.q:
            raise ValueError(f"n = {self.n} != p*q = {self.p * self.q}")

    @property
    def bits(self) -> int:
        return self.n.bit_length()


def shor_instances(max_n: int = 63) -> list[Semiprime]:
    """All N = p*q <= max_n with p < q distinct ODD primes (valid Shor targets), ascending.

    The default 63 keeps the simulation at <= 18 qubits (seconds per run); the oracle limit is 255.
    """
    if isinstance(max_n, bool) or not isinstance(max_n, int):
        raise TypeError(f"max_n must be an int, got {type(max_n).__name__}")
    if not 15 <= max_n <= SHOR_ORACLE_LIMIT:
        raise ValueError(f"max_n must satisfy 15 <= max_n <= {SHOR_ORACLE_LIMIT}, got {max_n}")
    odd_primes = [p for p in range(3, max_n // 3 + 1) if is_prime(p)]
    result = [
        Semiprime(p * q, p, q)
        for i, p in enumerate(odd_primes)
        for q in odd_primes[i + 1 :]
        if p * q <= max_n
    ]
    return sorted(result, key=lambda s: s.n)


def _random_prime(bits: int, rng: random.Random) -> int:
    """Random prime with exactly `bits` bits whose top two bits are set (so products have a known length)."""
    low = 3 << (bits - 2)  # 11 000...0
    high = 1 << bits  # exclusive
    while True:
        candidate = rng.randrange(low, high) | 1
        if candidate < high and is_prime(candidate):
            return candidate


def classical_instances(bit_lengths: Sequence[int], seed: int = 0) -> list[Semiprime]:
    """One balanced semiprime per requested bit length (12 <= bits <= 128), reproducible from `seed`.

    p has floor(b/2) bits and q has ceil(b/2) bits, both with their two top bits set, so
    N = p*q has exactly b bits. These are the hard cases for trial division and Pollard's rho.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an int")
    instances: list[Semiprime] = []
    for b in bit_lengths:
        if isinstance(b, bool) or not isinstance(b, int):
            raise TypeError(f"bit lengths must be ints, got {type(b).__name__}")
        if not 12 <= b <= 128:
            raise ValueError(f"bit length must satisfy 12 <= b <= 128, got {b}")
        rng = random.Random(seed * 1000 + b)
        k1, k2 = b // 2, b - b // 2
        p = _random_prime(k1, rng)
        q = _random_prime(k2, rng)
        while q == p:
            q = _random_prime(k2, rng)
        p, q = min(p, q), max(p, q)
        instances.append(Semiprime(p * q, p, q))
    return instances