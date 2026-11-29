"""The classical halves of Shor's algorithm.

Shor's algorithm = classical pre-processing + QUANTUM order finding + classical
post-processing. This module holds the classical parts only:

    pre-processing : check that N is a valid target; choose bases a coprime to N
    post-processing: turn a measured phase k/2^t into a candidate order r
                     (continued fractions), then turn r into factors via gcds.

It never factors N by any classical search. The only modular arithmetic used is
what Shor's algorithm itself prescribes: verifying a^r = 1 (mod N) and computing
gcd(a^(r/2) +- 1, N).

Mathematics (see docs/mathematics.md)
-------------------------------------
Let r be the order of a mod N. QPE with t counting qubits (M = 2^t >= N^2) returns
k with |k/M - s/r| <= 1/(2M) for some integer s in [0, r). Two distinct fractions with
denominators <= N differ by at least 1/N^2 >= 1/M, so s/r is the CLOSEST fraction to
k/M with denominator <= N, i.e. Fraction(k, M).limit_denominator(N) recovers s/r.
It comes back reduced, so its denominator d = r / gcd(s, r) divides r; the true order
is then the smallest multiple of d with a^c = 1 (mod N).

Factor extraction: if r is even and x = a^(r/2) is not +-1 (mod N), then
x^2 = 1 (mod N) but x != +-1, so N divides (x-1)(x+1) without dividing either factor;
hence gcd(x-1, N) and gcd(x+1, N) are non-trivial factors of N.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from fractions import Fraction

from qce.classical.number_theory import is_prime, perfect_power

__all__ = [
    "FAILURE_EXPLANATIONS",
    "OrderAnalysis",
    "FactorAnalysis",
    "check_shor_preconditions",
    "coprime_bases",
    "analyse_outcome",
    "factors_from_order",
]

# Failure codes with their mathematical explanation.
FAIL_ZERO_PHASE = "zero_phase"
FAIL_NO_PERIOD = "no_period_found"
FAIL_ODD_ORDER = "odd_order"
FAIL_MINUS_ONE = "root_is_minus_one"
FAIL_PLUS_ONE = "root_is_plus_one"

FAILURE_EXPLANATIONS: dict[str, str] = {
    FAIL_ZERO_PHASE: (
        "The measured phase was 0 (or its best rational approximation is 0/1). This "
        "happens when the eigenphase index s = 0 (probability 1/r), which carries no "
        "information about r."
    ),
    FAIL_NO_PERIOD: (
        "The continued-fraction denominator d does not divide the true order r, so no "
        "multiple of d satisfies a^c = 1 (mod N). This comes from an outcome in the "
        "tails of the QPE distribution, where k/2^t is not within 1/(2*2^t) of s/r."
    ),
    FAIL_ODD_ORDER: (
        "The order r is odd, so a^(r/2) is not an integer and the difference-of-squares "
        "step (x-1)(x+1) = 0 (mod N) is unavailable. For a random coprime base this "
        "occurs with probability at most 1/2^(m-1) for N with m distinct odd prime factors."
    ),
    FAIL_MINUS_ONE: (
        "x = a^(r/2) = -1 (mod N). Then x + 1 = 0 (mod N) and gcd(x-1, N) = 1, "
        "gcd(x+1, N) = N: both gcds are trivial."
    ),
    FAIL_PLUS_ONE: (
        "x = a^(r/2) = +1 (mod N), so r/2 was already a period and r was not minimal "
        "(the continued-fraction ladder returned a multiple of the true order). Both "
        "gcds are trivial."
    ),
}


@dataclass(frozen=True)
class OrderAnalysis:
    """Result of interpreting one measured outcome k as an order candidate."""

    outcome: int  # measured integer k
    phase: Fraction  # k / 2^t exactly
    convergent: Fraction  # closest fraction to the phase with denominator <= N
    period: int | None  # smallest multiple c of convergent.denominator with a^c = 1 (mod N)
    multiplier: int | None  # period / convergent.denominator
    failure: str | None  # key of FAILURE_EXPLANATIONS, or None on success


@dataclass(frozen=True)
class FactorAnalysis:
    """Result of trying to extract factors from a verified period."""

    period: int
    half_power: int | None  # x = a^(r/2) mod N (None if r is odd)
    factors: tuple[int, int] | None  # (p, N/p) with 1 < p <= N/p < N
    failure: str | None


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #
def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _validate_base(a: int, n: int) -> None:
    _require_int("a", a)
    _require_int("n", n)
    if n < 3:
        raise ValueError(f"N must be >= 3, got {n}")
    if not 1 < a < n:
        raise ValueError(f"a must satisfy 1 < a < N = {n}, got {a}")
    if math.gcd(a, n) != 1:
        raise ValueError(f"gcd({a}, {n}) != 1: a must be coprime to N")


# --------------------------------------------------------------------------- #
# Pre-processing
# --------------------------------------------------------------------------- #
def check_shor_preconditions(n: int) -> None:
    """Raise ValueError unless N is an odd composite that is not a prime power.

    Shor's reduction needs N to have two distinct odd prime factors: even N has the
    trivial factor 2, a prime has no factors, and for N = p^k the order-finding
    reduction cannot separate the factors. These are classical *applicability* checks;
    they do not produce factors.
    """
    _require_int("N", n)
    if n % 2 == 0:
        raise ValueError(f"N = {n} is even; the factor 2 is trivial and out of scope")
    if n < 15:
        raise ValueError(f"N must be >= 15 (smallest odd composite non-prime-power), got {n}")
    if is_prime(n):
        raise ValueError(f"N = {n} is prime; there is nothing to factor")
    root = perfect_power(n)
    if root is not None:
        raise ValueError(f"N = {n} = {root[0]}^{root[1]} is a prime power; Shor's reduction does not apply")


def coprime_bases(n: int, rng: random.Random) -> list[int]:
    """All bases a with 2 <= a <= N-2 and gcd(a, N) = 1, in random order.

    a = 1 has order 1 and a = N-1 = -1 has order 2 with a^(r/2) = -1: both always
    fail, so they are excluded. Non-coprime a are excluded on purpose: textbook Shor
    would return gcd(a, N) as a lucky factor, but here every factor must come from
    the quantum circuit.
    """
    _require_int("N", n)
    if n < 3:
        raise ValueError(f"N must be >= 3, got {n}")
    if not isinstance(rng, random.Random):
        raise TypeError("rng must be a random.Random instance")
    bases = [a for a in range(2, n - 1) if math.gcd(a, n) == 1]
    rng.shuffle(bases)
    return bases


# --------------------------------------------------------------------------- #
# Post-processing
# --------------------------------------------------------------------------- #
def analyse_outcome(outcome: int, num_counting: int, a: int, n: int) -> OrderAnalysis:
    """Interpret a measured integer k as a candidate order of a mod N.

    Steps: phase = k / 2^t -> continued-fraction approximation s'/d with d <= N ->
    smallest multiple c = m*d (c < N) with a^c = 1 (mod N).
    """
    _validate_base(a, n)
    _require_int("outcome", outcome)
    _require_int("num_counting", num_counting)
    if num_counting < 1:
        raise ValueError("num_counting must be >= 1")
    if not 0 <= outcome < 2**num_counting:
        raise ValueError(f"outcome must satisfy 0 <= k < 2^{num_counting}, got {outcome}")

    phase = Fraction(outcome, 2**num_counting)
    convergent = phase.limit_denominator(n)
    if convergent == 0:
        return OrderAnalysis(outcome, phase, convergent, None, None, FAIL_ZERO_PHASE)

    d = convergent.denominator
    for m in range(1, n // d + 1):
        c = m * d
        if c >= n:
            break
        if pow(a, c, n) == 1:
            return OrderAnalysis(outcome, phase, convergent, c, m, None)
    return OrderAnalysis(outcome, phase, convergent, None, None, FAIL_NO_PERIOD)


def factors_from_order(a: int, period: int, n: int) -> FactorAnalysis:
    """Try to split N using a verified period r (a^r = 1 mod N).

    With x = a^(r/2): x^2 = 1 (mod N), so N | (x-1)(x+1). If x != +-1 (mod N), then
    gcd(x-1, N) is a non-trivial divisor.
    """
    _validate_base(a, n)
    _require_int("period", period)
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    if pow(a, period, n) != 1:
        raise ValueError(f"period {period} is not valid: a^r != 1 (mod N)")

    if period % 2 == 1:
        return FactorAnalysis(period, None, None, FAIL_ODD_ORDER)
    x = pow(a, period // 2, n)
    if x == n - 1:
        return FactorAnalysis(period, x, None, FAIL_MINUS_ONE)
    if x == 1:
        return FactorAnalysis(period, x, None, FAIL_PLUS_ONE)
    p = math.gcd(x - 1, n)
    if p == 1 or p == n:  # cannot happen when x != +-1, kept as a safety net
        p = math.gcd(x + 1, n)
    if not 1 < p < n or n % p != 0:
        raise AssertionError("internal error: gcd produced a trivial factor with x != +-1")
    q = n // p
    return FactorAnalysis(period, x, (min(p, q), max(p, q)), None)