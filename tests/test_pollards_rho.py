"""Tests for qce.classical.pollards_rho."""

import math
import statistics

import pytest

from qce.classical.number_theory import is_prime
from qce.classical.pollards_rho import pollards_rho
from qce.classical.rsa import generate_keypair, recover_private_key
from qce.classical.trial_division import trial_division

ODD_COMPOSITES = [n for n in range(9, 3001, 2) if not is_prime(n)]


# ------------------------------ correctness -------------------------------- #
def test_finds_a_valid_factor_of_every_odd_composite_up_to_3000():
    for n in ODD_COMPOSITES:
        res = pollards_rho(n, seed=0)
        assert res.found and not res.is_prime, n
        assert 1 < res.factor < n and n % res.factor == 0, n
        assert res.factor * res.cofactor == n


@pytest.mark.parametrize("p,q", [(83, 97), (101, 103), (1009, 1013), (10007, 10009), (1000003, 1000033)])
def test_semiprimes_split_into_their_two_primes(p, q):
    res = pollards_rho(p * q, seed=3)
    assert res.found
    assert {res.factor, res.cofactor} == {p, q}


@pytest.mark.parametrize("n", [9, 25, 49, 121, 1009**2])
def test_perfect_squares(n):
    res = pollards_rho(n, seed=1)
    assert res.found and n % res.factor == 0 and 1 < res.factor < n


@pytest.mark.parametrize("n", [3, 5, 97, 7919, 1000003])
def test_primes_are_reported_prime_without_iterating(n):
    res = pollards_rho(n)
    assert res.is_prime and not res.found and res.factor is None
    assert res.iterations == 0 and res.attempts == 0


def test_two_is_prime_and_even_numbers_split_off_a_two():
    assert pollards_rho(2).is_prime
    res = pollards_rho(1000)
    assert res.factor == 2 and res.cofactor == 500 and res.iterations == 0
    assert pollards_rho(4).factor == 2


# ------------------------------- randomness -------------------------------- #
def test_seed_makes_runs_reproducible():
    a = pollards_rho(1009 * 1013, seed=17)
    b = pollards_rho(1009 * 1013, seed=17)
    assert a == b


def test_different_seeds_explore_different_sequences():
    counts = {pollards_rho(1000003 * 1000033, seed=s).iterations for s in range(10)}
    assert len(counts) > 1


# ----------------------------- cost / scaling ------------------------------ #
def test_counters_are_consistent():
    res = pollards_rho(1009 * 1013, seed=5)
    assert res.gcd_calls == res.iterations >= 1
    assert res.attempts >= 1


def test_restarts_occur_when_gcd_equals_n():
    # d = n (collision modulo every prime factor at once) forces a restart with a new c.
    assert any(pollards_rho(n, seed=0).attempts > 1 for n in ODD_COMPOSITES[:60])


def test_iterations_are_far_below_trial_division_for_a_40_bit_semiprime():
    n = 1000003 * 1000033
    mean_iterations = statistics.mean(pollards_rho(n, seed=s).iterations for s in range(30))
    # Theory: ~ sqrt(pi*p/2) ~ 1.3e3 for p ~ 1e6; trial division needs ~ p/2 = 5e5 divisions.
    assert mean_iterations < 4000
    assert mean_iterations < trial_division(n).divisions / 50


def test_iterations_grow_roughly_like_sqrt_of_the_smaller_prime():
    small = statistics.mean(pollards_rho(1009 * 1013, seed=s).iterations for s in range(60))
    large = statistics.mean(pollards_rho(1000003 * 1000033, seed=s).iterations for s in range(60))
    # Prime size grows ~1000x -> expected iterations grow ~sqrt(1000) ~ 32x.
    assert 10 < large / small < 100


# ------------------------------ failure handling --------------------------- #
def test_iteration_budget_exhaustion_is_reported():
    res = pollards_rho(1000003 * 1000033, seed=0, max_iterations=5)
    assert not res.found and not res.is_prime
    assert res.iterations == 5 and res.factor is None


def test_attempt_limit_can_cause_reported_failure():
    # n = 15 collides modulo both primes often; with a single attempt some seeds must fail.
    results = [pollards_rho(15, seed=s, max_attempts=1) for s in range(60)]
    failures = [r for r in results if not r.found]
    assert failures
    assert all(not r.is_prime and r.attempts == 1 for r in failures)
    assert any(r.found for r in results)


# ------------------------------- validation -------------------------------- #
@pytest.mark.parametrize("bad", [-5, 0, 1])
def test_rejects_small_n(bad):
    with pytest.raises(ValueError):
        pollards_rho(bad)


@pytest.mark.parametrize("bad", [15.0, "15", None, True])
def test_rejects_non_int_n(bad):
    with pytest.raises(TypeError):
        pollards_rho(bad)


@pytest.mark.parametrize("kwargs", [{"max_attempts": 0}, {"max_iterations": 0}, {"seed": -1}])
def test_rejects_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        pollards_rho(15, **kwargs)


@pytest.mark.parametrize("kwargs", [{"max_attempts": 1.5}, {"seed": "1"}])
def test_rejects_bad_parameter_types(kwargs):
    with pytest.raises(TypeError):
        pollards_rho(15, **kwargs)


# --------------------------- breaking toy RSA ------------------------------ #
def test_rho_breaks_toy_rsa_key():
    pub, priv = generate_keypair(1000003, 1000033)
    res = pollards_rho(pub.n, seed=9)
    assert res.found
    assert recover_private_key(pub, res.factor) == priv