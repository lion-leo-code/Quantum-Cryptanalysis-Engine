"""End-to-end demonstration: breaking a TOY RSA key with the simulated Shor algorithm.

The attacker sees only the PUBLIC key (n, e) and the ciphertext. Shor's algorithm (quantum
order finding, simulated on Aer) factors n; the factor yields the private exponent via
qce.classical.rsa.recover_private_key; the ciphertext is then decrypted.

Scope: n = p*q must be a valid Shor target (odd, distinct primes) within the dense-oracle
limit (n <= 255). This says nothing about production RSA: real moduli have 2048+ bits, far
beyond this simulator and beyond today's quantum hardware.
"""

from __future__ import annotations

from dataclasses import dataclass

from qce.classical.rsa import (
    PrivateKey,
    PublicKey,
    decrypt_int,
    encrypt_int,
    generate_keypair,
    recover_private_key,
)
from qce.shor.algorithm import ShorResult, shor_factor

__all__ = ["RSAAttackResult", "break_toy_rsa"]


@dataclass(frozen=True)
class RSAAttackResult:
    """Everything that happened in one attack, for display and verification."""

    public: PublicKey
    private: PrivateKey  # the legitimate key, kept only to verify the attack
    message: int
    ciphertext: int
    shor: ShorResult
    recovered: PrivateKey | None  # key rebuilt by the attacker from the Shor factor
    decrypted: int | None  # ciphertext decrypted with the recovered key

    @property
    def success(self) -> bool:
        """True iff the attacker recovered the exact private key and the original message."""
        return self.recovered == self.private and self.decrypted == self.message


def break_toy_rsa(
    p: int,
    q: int,
    message: int,
    *,
    e: int | None = None,
    seed: int | None = None,
    shots_per_attempt: int = 1,
    max_attempts: int = 30,
) -> RSAAttackResult:
    """Generate a toy RSA keypair from primes p, q, encrypt `message`, and attack it with Shor.

    Raises ValueError/TypeError for invalid primes, exponent or message, or if n = p*q is not a
    valid Shor target (even, or too large for the simulator).
    """
    public, private = generate_keypair(p, q, e)
    ciphertext = encrypt_int(message, public)

    # --- attacker's view: only public.n (and e, ciphertext) are used from here on ---
    shor = shor_factor(
        public.n, seed=seed, shots_per_attempt=shots_per_attempt, max_attempts=max_attempts
    )
    recovered = None
    decrypted = None
    if shor.success:
        recovered = recover_private_key(public, shor.factors[0])
        decrypted = decrypt_int(ciphertext, recovered)
    return RSAAttackResult(public, private, message, ciphertext, shor, recovered, decrypted)