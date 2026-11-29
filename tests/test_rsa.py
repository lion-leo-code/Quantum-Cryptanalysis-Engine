"""Tests for qce.classical.rsa."""

import math

import pytest

from src.qce.classical.rsa import (
    PrivateKey,
    PublicKey,
    _is_prime,
    decrypt_int,
    encrypt_int,
    generate_keypair,
    recover_private_key,
)


def _sieve(limit: int) -> set[int]:
    flags = [True] * (limit + 1)
    flags[0] = flags[1] = False
    for i in range(2, int(limit**0.5) + 1):
        if flags[i]:
            for j in range(i * i, limit + 1, i):
                flags[j] = False
    return {i for i, f in enumerate(flags) if f}


# ---------------------------- primality helper ---------------------------- #
def test_is_prime_matches_sieve():
    primes = _sieve(5000)
    for n in range(-5, 5001):
        assert _is_prime(n) == (n in primes)


@pytest.mark.parametrize("n", [561, 1105, 1729, 3215031751])  # Carmichael / strong pseudoprime
def test_is_prime_rejects_pseudoprimes(n):
    assert not _is_prime(n)


def test_is_prime_large_mersenne():
    assert _is_prime(2**61 - 1)
    assert not _is_prime(2**61 + 1)


# ----------------------------- key generation ----------------------------- #
def test_textbook_example():
    # p=61, q=53: n=3233, lambda=780. e=17 -> d=413 since 17*413 = 9*780 + 1.
    pub, priv = generate_keypair(61, 53, e=17)
    assert pub == PublicKey(n=3233, e=17)
    assert priv == PrivateKey(n=3233, d=413, p=53, q=61)


@pytest.mark.parametrize("p,q", [(11, 13), (61, 53), (1000003, 1000033), (2, 7)])
def test_key_invariants(p, q):
    pub, priv = generate_keypair(p, q)
    lam = (p - 1) * (q - 1) // math.gcd(p - 1, q - 1)
    assert pub.n == priv.n == p * q
    assert 1 < pub.e < lam
    assert math.gcd(pub.e, lam) == 1
    assert (pub.e * priv.d) % lam == 1


def test_large_primes_use_standard_exponent():
    pub, _ = generate_keypair(1000003, 1000033)
    assert pub.e == 65537


def test_roundtrip_every_message():
    # Exhaustive: every m in [0, n) must survive, including multiples of p or q.
    pub, priv = generate_keypair(11, 13)
    for m in range(pub.n):
        assert decrypt_int(encrypt_int(m, pub), priv) == m


def test_roundtrip_large_key():
    pub, priv = generate_keypair(1000003, 1000033)
    for m in (0, 1, 2, 123456789, pub.n - 1):
        assert decrypt_int(encrypt_int(m, pub), priv) == m


@pytest.mark.parametrize(
    "p,q",
    [(7, 7), (9, 11), (11, 15), (1, 7), (0, 7), (-3, 7)],
)
def test_generate_rejects_bad_primes(p, q):
    with pytest.raises(ValueError):
        generate_keypair(p, q)


@pytest.mark.parametrize("p,q", [(7.0, 11), ("7", 11), (7, None), (True, 11)])
def test_generate_rejects_non_integers(p, q):
    with pytest.raises(TypeError):
        generate_keypair(p, q)


def test_generate_rejects_no_valid_exponent():
    with pytest.raises(ValueError):  # lambda(6) = 2: no e with 1 < e < 2
        generate_keypair(2, 3)


@pytest.mark.parametrize("e", [1, 0, -5, 780, 781, 6])  # lambda(3233) = 780; 6 not coprime
def test_generate_rejects_bad_exponent(e):
    with pytest.raises(ValueError):
        generate_keypair(61, 53, e=e)


def test_generate_rejects_non_int_exponent():
    with pytest.raises(TypeError):
        generate_keypair(61, 53, e=17.0)


# --------------------------- encrypt / decrypt ---------------------------- #
def test_encrypt_decrypt_range_checks():
    pub, priv = generate_keypair(61, 53, e=17)
    for bad in (-1, pub.n, pub.n + 1):
        with pytest.raises(ValueError):
            encrypt_int(bad, pub)
        with pytest.raises(ValueError):
            decrypt_int(bad, priv)
    with pytest.raises(TypeError):
        encrypt_int(1.5, pub)
    with pytest.raises(TypeError):
        decrypt_int("5", priv)


# --------------------------- key recovery attack -------------------------- #
@pytest.mark.parametrize("p,q", [(11, 13), (61, 53), (1000003, 1000033)])
def test_recover_from_either_factor(p, q):
    pub, priv = generate_keypair(p, q)
    assert recover_private_key(pub, p) == priv
    assert recover_private_key(pub, q) == priv


def test_recovered_key_decrypts_real_ciphertext():
    pub, priv = generate_keypair(1000003, 1000033)
    c = encrypt_int(424242, pub)
    stolen = recover_private_key(pub, 1000033)
    assert decrypt_int(c, stolen) == 424242


@pytest.mark.parametrize("factor", [-1, 0, 1, 3233, 3234, 7])  # 7 does not divide 3233
def test_recover_rejects_bad_factor(factor):
    pub, _ = generate_keypair(61, 53, e=17)
    with pytest.raises(ValueError):
        recover_private_key(pub, factor)


def test_recover_rejects_non_int_factor():
    pub, _ = generate_keypair(61, 53, e=17)
    with pytest.raises(TypeError):
        recover_private_key(pub, 61.0)


def test_recover_rejects_perfect_square_modulus():
    with pytest.raises(ValueError):
        recover_private_key(PublicKey(n=49, e=5), 7)


def test_recover_rejects_composite_cofactor():
    # n = 3*5*7 = 105, factor 7 -> cofactor 15 is composite
    with pytest.raises(ValueError):
        recover_private_key(PublicKey(n=105, e=5), 7)