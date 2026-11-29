"""Tests for qce.classical.trial_division."""

import math

import pytest

from qce.classical.rsa import generate_keypair, recover_private_key
from qce.classical.trial_division import prime_factorisation, trial_division


def _sieve(limit):
    flags = [True] * (limit + 1)
    flags[0] = flags[1] = False
    for i in range(2, int(limit**0.5) + 1):
        if flags[i]:
            for j in range(i * i, limit + 1, i):
                flags[j] = False
    return flags


PRIME_FLAGS = _sieve(5000)


def _smallest_prime_factor(n):  # independent reference using the sieve
    return next(p for p in range(2, n + 1) if PRIME_FLAGS[p] and n % p == 0)


# ------------------------------ correctness -------------------------------- #
def test_matches_sieve_for_every_n_up_to_5000():
    for n in range(2, 5001):
        res = trial_division(n)
        assert res.n == n
        if PRIME_FLAGS[n]:
            assert res.is_prime and res.factor is None and res.cofactor is None
        else:
            assert not res.is_prime
            assert res.factor == _smallest_prime_factor(n)
            assert res.factor * res.cofactor == n


@pytest.mark.parametrize("n,factor", [(4, 2), (9, 3), (15, 3), (21, 3), (35, 5), (49, 7), (91, 7), (1001, 7)])
def test_known_smallest_factors(n, factor):
    assert trial_division(n).factor == factor


@pytest.mark.parametrize("p", [2, 3, 5, 7, 97, 7919, 1000003])
def test_primes_are_reported_prime(p):
    assert trial_division(p).is_prime


def test_perfect_squares_and_prime_powers():
    assert trial_division(25).factor == 5
    assert trial_division(2**10).factor == 2
    assert trial_division(1009**2).factor == 1009


def test_large_semiprime():
    res = trial_division(1009 * 1013)
    assert res.factor == 1009 and res.cofactor == 1013


# ---------------------------- operation counting --------------------------- #
def test_even_numbers_cost_one_division():
    assert trial_division(1000).divisions == 1


def test_small_primes_cost_nothing():
    assert trial_division(2).divisions == 0 and trial_division(3).divisions == 0


@pytest.mark.parametrize("p", [5, 97, 7919, 1000003])
def test_prime_cost_matches_formula(p):
    # 1 test for 2, plus the odd d in [3, isqrt(p)].
    r = math.isqrt(p)
    odd_count = len(range(3, r + 1, 2))
    assert trial_division(p).divisions == 1 + odd_count


@pytest.mark.parametrize("p,q", [(1009, 1013), (101, 100003), (3, 1000003)])
def test_semiprime_cost_is_about_half_the_smaller_prime(p, q):
    # Divisors tried: 2, then 3, 5, ..., p  ->  1 + (p - 1)/2.
    assert trial_division(p * q).divisions == 1 + (p - 1) // 2


def test_cost_grows_with_square_root_of_n():
    small = trial_division(10007).divisions  # prime
    large = trial_division(1000003).divisions  # prime, ~100x bigger -> ~10x more divisions
    assert 8 < large / small < 12


# ------------------------- full factorisation ------------------------------ #
def test_prime_factorisation_reconstructs_n():
    for n in range(2, 3000):
        fac = prime_factorisation(n)
        assert math.prod(p**e for p, e in fac.items()) == n
        assert all(PRIME_FLAGS[p] for p in fac)


@pytest.mark.parametrize(
    "n,expected",
    [(2, {2: 1}), (12, {2: 2, 3: 1}), (360, {2: 3, 3: 2, 5: 1}), (97, {97: 1}), (1001, {7: 1, 11: 1, 13: 1}),
     (2**20, {2: 20}), (1009 * 1013, {1009: 1, 1013: 1})],
)
def test_prime_factorisation_known(n, expected):
    assert prime_factorisation(n) == expected


# --------------------------------- validation ------------------------------ #
@pytest.mark.parametrize("bad", [-7, 0, 1])
def test_rejects_small_values(bad):
    with pytest.raises(ValueError):
        trial_division(bad)
    with pytest.raises(ValueError):
        prime_factorisation(bad)


@pytest.mark.parametrize("bad", [15.0, "15", None, True])
def test_rejects_non_integers(bad):
    with pytest.raises(TypeError):
        trial_division(bad)
    with pytest.raises(TypeError):
        prime_factorisation(bad)


# --------------------------- breaking toy RSA ------------------------------ #
def test_trial_division_breaks_toy_rsa_key():
    # The same attack Shor's algorithm will perform, done classically at toy size.
    pub, priv = generate_keypair(1000003, 1000033)
    found = trial_division(pub.n)
    assert found.factor in (1000003, 1000033)
    stolen = recover_private_key(pub, found.factor)
    assert stolen == priv