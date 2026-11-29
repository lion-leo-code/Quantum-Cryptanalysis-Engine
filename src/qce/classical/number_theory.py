"""Elementary number theory used by the Shor workflow and the RSA demo.

Everything here is exact integer arithmetic (no floating point). Note that none
of these functions factors a number: they only decide *whether* Shor's algorithm
applies (primality, perfect powers).
"""

from __future__ import annotations

__all__ = ["is_prime", "integer_root", "perfect_power"]

# Miller-Rabin witnesses: deterministic for every n < 3,317,044,064,679,887,385,961,981.
_MR_BASES: tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin primality test (proven for n < 3.3e24).

    Write n - 1 = d * 2^s with d odd. For a witness base a, a prime n must satisfy
    a^d = 1 or a^(d*2^r) = -1 (mod n) for some 0 <= r < s; otherwise a proves n composite.
    """
    _require_int("n", n)
    if n < 2:
        return False
    for small in _MR_BASES:
        if n == small:
            return True
        if n % small == 0:
            return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in _MR_BASES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def integer_root(n: int, k: int) -> int:
    """Floor of the k-th root of n: the largest b with b**k <= n (exact, by bisection)."""
    _require_int("n", n)
    _require_int("k", k)
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if n < 2 or k == 1:
        return n
    lo, hi = 1, 1 << (n.bit_length() // k + 1)  # hi**k > n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid**k <= n:
            lo = mid
        else:
            hi = mid - 1
    return lo


def perfect_power(n: int) -> tuple[int, int] | None:
    """Return (b, k) with n = b**k, k >= 2 maximal (so b is minimal); None if n is not a perfect power."""
    _require_int("n", n)
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    for k in range(n.bit_length(), 1, -1):
        b = integer_root(n, k)
        if b > 1 and b**k == n:
            return b, k
    return None