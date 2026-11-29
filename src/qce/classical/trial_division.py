"""Trial division: the simplest classical factoring baseline.

Mathematics (see docs/benchmarking.md)
--------------------------------------
If n is composite, n = a*b with 1 < a <= b, hence a^2 <= a*b = n, so n has a divisor
a <= sqrt(n). Therefore it is enough to test candidate divisors d = 2, then the odd
numbers 3, 5, 7, ... while d*d <= n. The first d that divides n is the smallest prime factor
(any smaller divisor would have been found first, and a smallest divisor > 1 is prime).
If no d divides n, then n is prime.

Cost: about sqrt(n)/2 divisions in the worst case, i.e. O(2^(b/2)) for a b-bit n:
exponential in the input length. For a semiprime n = p*q with p < q the search stops
after about p/2 divisions, so the hardest inputs are products of two similar primes -
exactly the shape of RSA moduli.

The result records the number of divisions performed. This is a machine-independent cost
measure, useful in benchmarks next to wall-clock time.

This is a purely classical algorithm; it involves no quantum computation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["TrialDivisionResult", "trial_division", "prime_factorisation"]


@dataclass(frozen=True)
class TrialDivisionResult:
    """Outcome of searching for the smallest prime factor of n."""

    n: int
    factor: int | None  # smallest prime factor, or None if n is prime
    cofactor: int | None  # n // factor, or None if n is prime
    divisions: int  # number of remainder computations n % d performed

    @property
    def is_prime(self) -> bool:
        return self.factor is None


def _validate(n: object) -> int:
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"n must be an int, got {type(n).__name__}")
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    return n


def trial_division(n: int) -> TrialDivisionResult:
    """Find the smallest prime factor of n by trial division.

    Args:
        n: integer >= 2.

    Returns:
        A TrialDivisionResult. If n is prime, factor and cofactor are None.

    Raises:
        TypeError: if n is not an int (bool is rejected).
        ValueError: if n < 2.
    """
    _validate(n)
    if n < 4:  # 2 and 3 are prime
        return TrialDivisionResult(n, None, None, 0)

    divisions = 1
    if n % 2 == 0:
        return TrialDivisionResult(n, 2, n // 2, divisions)

    d = 3
    while d * d <= n:
        divisions += 1
        if n % d == 0:
            return TrialDivisionResult(n, d, n // d, divisions)
        d += 2
    return TrialDivisionResult(n, None, None, divisions)


def prime_factorisation(n: int) -> dict[int, int]:
    """Complete prime factorisation of n >= 2 as {prime: exponent}, by repeated trial division."""
    _validate(n)
    factors: dict[int, int] = {}
    remaining = n
    d = 2
    while d * d <= remaining:
        while remaining % d == 0:
            factors[d] = factors.get(d, 0) + 1
            remaining //= d
        d += 1 if d == 2 else 2
    if remaining > 1:
        factors[remaining] = factors.get(remaining, 0) + 1
    assert math.prod(p**e for p, e in factors.items()) == n  # internal consistency check
    return factors