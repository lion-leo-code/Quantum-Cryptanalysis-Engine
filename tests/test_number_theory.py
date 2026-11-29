"""Tests for qce.classical.number_theory."""

import pytest

from qce.classical.number_theory import integer_root, is_prime, perfect_power


def _sieve(limit):
    flags = [True] * (limit + 1)
    flags[0] = flags[1] = False
    for i in range(2, int(limit**0.5) + 1):
        if flags[i]:
            for j in range(i * i, limit + 1, i):
                flags[j] = False
    return {i for i, f in enumerate(flags) if f}


def test_is_prime_matches_sieve():
    primes = _sieve(5000)
    for n in range(-5, 5001):
        assert is_prime(n) == (n in primes)


@pytest.mark.parametrize("n", [561, 1105, 1729, 3215031751])
def test_is_prime_rejects_pseudoprimes(n):
    assert not is_prime(n)


def test_is_prime_large():
    assert is_prime(2**61 - 1)
    assert not is_prime(2**61 + 1)


@pytest.mark.parametrize("bad", [2.0, "7", None, True])
def test_is_prime_rejects_non_int(bad):
    with pytest.raises(TypeError):
        is_prime(bad)


def test_integer_root_exact_and_floor():
    for b in range(0, 40):
        assert integer_root(b, 1) == b  # k = 1 is the identity
    for k in range(2, 8):
        for b in range(1, 40):
            assert integer_root(b**k, k) == b  # exact powers
            assert integer_root(b**k + 1, k) == b  # just above: floor stays b
            assert integer_root(b**k - 1, k) == b - 1  # just below: floor drops
    assert integer_root(0, 3) == 0 and integer_root(1, 5) == 1


def test_integer_root_large_exact():
    big = 12345678901234567890**3
    assert integer_root(big, 3) == 12345678901234567890
    assert integer_root(big - 1, 3) == 12345678901234567889


def test_integer_root_validation():
    with pytest.raises(ValueError):
        integer_root(-1, 2)
    with pytest.raises(ValueError):
        integer_root(8, 0)
    with pytest.raises(TypeError):
        integer_root(8.0, 3)


@pytest.mark.parametrize("n,expected", [(4, (2, 2)), (8, (2, 3)), (9, (3, 2)), (64, (2, 6)),
                                        (1000, (10, 3)), (3**7, (3, 7)), (15**2, (15, 2))])
def test_perfect_power_detected(n, expected):
    b, k = perfect_power(n)
    assert (b, k) == expected and b**k == n


@pytest.mark.parametrize("n", [2, 3, 5, 6, 12, 15, 21, 35, 1001, 2**20 + 1])
def test_perfect_power_none_for_non_powers(n):
    assert perfect_power(n) is None


def test_perfect_power_validation():
    with pytest.raises(ValueError):
        perfect_power(1)
    with pytest.raises(TypeError):
        perfect_power(4.0)