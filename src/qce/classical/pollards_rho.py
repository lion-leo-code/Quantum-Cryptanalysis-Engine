"""Pollard's rho factoring algorithm (Floyd cycle detection).

Mathematics (see docs/benchmarking.md)
--------------------------------------
Iterate the pseudo-random map f(x) = x^2 + c (mod n) from a random start x_0. Let p be a
prime factor of n. Reduced modulo p the same sequence lives in a set of only p values, so by
the birthday paradox two terms collide mod p after about sqrt(pi*p/2) steps, long before
they collide mod n. The sequence mod p is eventually periodic (a "rho" shape: a tail leading
into a cycle). Floyd's method advances a tortoise x_i = f^i(x_0) and a hare y_i = x_{2i} and
looks for i with x_i = y_i (mod p). Then p divides x_i - y_i, so

    d = gcd(|x_i - y_i|, n)

is a multiple of p, hence a non-trivial divisor of n unless d = n.

Failure mode: d = n happens when the sequence collides modulo EVERY prime factor at the same
step. The attempt is then discarded and repeated with a new constant c and start x_0, which
is why the algorithm is probabilistic. c = 0 and c = n - 2 are excluded because x^2 and
x^2 - 2 behave badly as pseudo-random maps.

Cost: about O(sqrt(p)) = O(n^(1/4)) iterations for the smallest prime factor p <= sqrt(n),
versus O(sqrt(n)) for trial division, but it is still exponential in the bit-length of n.
Each loop iteration performs 3 evaluations of f and one gcd. The result returns a non-trivial
divisor, which for a semiprime is one of its two primes.

This is a purely classical algorithm; it involves no quantum computation.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from qce.classical.number_theory import is_prime

__all__ = ["PollardRhoResult", "pollards_rho"]


@dataclass(frozen=True)
class PollardRhoResult:
    """Outcome of Pollard's rho on n, with machine-independent cost counters."""

    n: int
    factor: int | None  # a non-trivial divisor of n, or None
    cofactor: int | None  # n // factor
    is_prime: bool  # True if n was identified as prime (nothing to factor)
    iterations: int  # total Floyd loop iterations across all attempts
    gcd_calls: int  # total gcd computations
    attempts: int  # number of (c, x_0) choices tried

    @property
    def found(self) -> bool:
        return self.factor is not None


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def pollards_rho(
    n: int,
    *,
    seed: int | None = None,
    max_attempts: int = 50,
    max_iterations: int = 10_000_000,
) -> PollardRhoResult:
    """Find a non-trivial factor of n with Pollard's rho.

    Args:
        n: integer >= 2.
        seed: seeds the choice of (c, x_0), making the run reproducible.
        max_attempts: maximum number of restarts (new c and x_0) after a d = n failure.
        max_iterations: total iteration budget; the run stops (unsuccessfully) beyond it.

    Returns:
        PollardRhoResult. If n is prime, is_prime is True and factor is None. If the budget
        is exhausted, factor is None and is_prime is False.

    Raises:
        TypeError / ValueError: for invalid arguments.
    """
    _require_int("n", n, 2)
    _require_int("max_attempts", max_attempts, 1)
    _require_int("max_iterations", max_iterations, 1)
    if seed is not None:
        _require_int("seed", seed, 0)

    if n == 2 or is_prime(n):
        return PollardRhoResult(n, None, None, True, 0, 0, 0)
    if n % 2 == 0:
        return PollardRhoResult(n, 2, n // 2, False, 0, 0, 0)

    rng = random.Random(seed)
    iterations = 0
    gcd_calls = 0
    for attempt in range(1, max_attempts + 1):
        c = rng.randrange(1, n - 2)  # 1 <= c <= n-3: excludes 0 and n-2
        x = y = rng.randrange(0, n)
        d = 1
        while d == 1:
            if iterations >= max_iterations:
                return PollardRhoResult(n, None, None, False, iterations, gcd_calls, attempt)
            x = (x * x + c) % n  # tortoise: one step
            y = (y * y + c) % n  # hare: two steps
            y = (y * y + c) % n
            d = math.gcd(abs(x - y), n)
            iterations += 1
            gcd_calls += 1
        if d != n:
            return PollardRhoResult(n, d, n // d, False, iterations, gcd_calls, attempt)
        # d == n: the cycle closed modulo every prime factor simultaneously -> restart.
    return PollardRhoResult(n, None, None, False, iterations, gcd_calls, max_attempts)