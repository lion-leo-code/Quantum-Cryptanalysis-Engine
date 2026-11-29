"""Toy textbook RSA, built to demonstrate how factoring breaks it.

NOT SECURE: no padding, tiny keys, no side-channel protection. This module
exists only so that factoring algorithms have a concrete cryptosystem to attack.

Mathematics (see docs/rsa_attack.md):
    n = p*q,  lambda(n) = lcm(p-1, q-1),  e*d = 1 (mod lambda(n))
    encrypt: c = m^e mod n        decrypt: m = c^d mod n
Anyone who can factor n can recompute lambda(n) and hence d.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "PublicKey",
    "PrivateKey",
    "generate_keypair",
    "encrypt_int",
    "decrypt_int",
    "recover_private_key",
]

# Miller-Rabin witnesses: deterministic for every n < 3,317,044,064,679,887,385,961,981.
_MR_BASES: tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
_PREFERRED_E = 65537


@dataclass(frozen=True)
class PublicKey:
    """RSA public key (n, e)."""

    n: int
    e: int


@dataclass(frozen=True)
class PrivateKey:
    """RSA private key. p and q are kept so that demos can display them."""

    n: int
    d: int
    p: int
    q: int


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #
def _require_int(name: str, value: object, minimum: int | None = None) -> int:
    """Return value if it is a genuine int (bool is rejected) and >= minimum."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin primality test (valid for n < 3.3e24)."""
    if n < 2:
        return False
    for small in _MR_BASES:
        if n == small:
            return True
        if n % small == 0:
            return False
    # Write n - 1 = d * 2^s with d odd.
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
            return False  # a is a witness that n is composite
    return True


def _carmichael_lambda(p: int, q: int) -> int:
    """lambda(pq) = lcm(p-1, q-1) for distinct primes p, q."""
    return (p - 1) * (q - 1) // math.gcd(p - 1, q - 1)


def _choose_public_exponent(lam: int) -> int:
    """Pick e with 1 < e < lam and gcd(e, lam) = 1.

    Prefers the standard 65537; otherwise the smallest odd e >= 3 that works.
    """
    if _PREFERRED_E < lam and math.gcd(_PREFERRED_E, lam) == 1:
        return _PREFERRED_E
    for candidate in range(3, lam, 2):
        if math.gcd(candidate, lam) == 1:
            return candidate
    raise ValueError(f"no valid public exponent exists for lambda(n) = {lam}; choose larger primes")


def _derive_private_key(public: PublicKey, p: int, q: int) -> PrivateKey:
    """Compute d = e^{-1} mod lambda(n) from the factorisation n = p*q."""
    lam = _carmichael_lambda(p, q)
    try:
        d = pow(public.e, -1, lam)  # modular inverse (Python >= 3.8)
    except ValueError as exc:
        raise ValueError(f"e = {public.e} is not invertible modulo lambda(n) = {lam}") from exc
    return PrivateKey(n=public.n, d=d, p=min(p, q), q=max(p, q))


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def generate_keypair(p: int, q: int, e: int | None = None) -> tuple[PublicKey, PrivateKey]:
    """Build an RSA keypair from two distinct primes.

    Args:
        p, q: distinct primes.
        e: optional public exponent; must satisfy 1 < e < lambda(n) and
           gcd(e, lambda(n)) = 1. If omitted a valid one is chosen.

    Raises:
        TypeError: if an argument is not an int.
        ValueError: if p or q is not prime, p == q, or e is unusable.
    """
    _require_int("p", p, 2)
    _require_int("q", q, 2)
    if not _is_prime(p):
        raise ValueError(f"p = {p} is not prime")
    if not _is_prime(q):
        raise ValueError(f"q = {q} is not prime")
    if p == q:
        raise ValueError("p and q must be distinct (n = p^2 is trivially factorable)")

    lam = _carmichael_lambda(p, q)
    if e is None:
        e = _choose_public_exponent(lam)
    else:
        _require_int("e", e)
        if not 1 < e < lam:
            raise ValueError(f"e must satisfy 1 < e < lambda(n) = {lam}, got {e}")
        if math.gcd(e, lam) != 1:
            raise ValueError(f"e = {e} is not coprime to lambda(n) = {lam}")

    public = PublicKey(n=p * q, e=e)
    return public, _derive_private_key(public, p, q)


def encrypt_int(message: int, key: PublicKey) -> int:
    """Encrypt an integer message with 0 <= message < n: c = m^e mod n."""
    _require_int("message", message)
    if not 0 <= message < key.n:
        raise ValueError(f"message must satisfy 0 <= m < n = {key.n}, got {message}")
    return pow(message, key.e, key.n)


def decrypt_int(ciphertext: int, key: PrivateKey) -> int:
    """Decrypt an integer ciphertext with 0 <= ciphertext < n: m = c^d mod n."""
    _require_int("ciphertext", ciphertext)
    if not 0 <= ciphertext < key.n:
        raise ValueError(f"ciphertext must satisfy 0 <= c < n = {key.n}, got {ciphertext}")
    return pow(ciphertext, key.d, key.n)


def recover_private_key(public: PublicKey, factor: int) -> PrivateKey:
    """Break RSA: rebuild the private key from the public key and one factor of n.

    The factor may come from any algorithm (trial division, Pollard's rho, Shor).

    Raises:
        TypeError: if factor is not an int.
        ValueError: if factor is not a nontrivial divisor of n, or n is not a
                    product of two distinct primes.
    """
    _require_int("factor", factor)
    n = public.n
    if not 1 < factor < n:
        raise ValueError(f"factor must satisfy 1 < factor < n = {n}, got {factor}")
    if n % factor != 0:
        raise ValueError(f"{factor} does not divide n = {n}")
    other = n // factor
    if factor == other:
        raise ValueError("n is a perfect square; not a valid RSA modulus")
    if not (_is_prime(factor) and _is_prime(other)):
        raise ValueError(f"n = {factor} * {other} is not a product of two primes")
    return _derive_private_key(public, factor, other)