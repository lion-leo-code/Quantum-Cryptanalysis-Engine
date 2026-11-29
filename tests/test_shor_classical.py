"""Tests for qce.classical.shor_classical (pure Python, no quantum code)."""

import math
import random
from fractions import Fraction

import pytest

from qce.classical.shor_classical import (
    FAILURE_EXPLANATIONS,
    analyse_outcome,
    check_shor_preconditions,
    coprime_bases,
    factors_from_order,
)


# ------------------------------ preconditions ------------------------------ #
@pytest.mark.parametrize("n", [15, 21, 33, 35, 77, 91, 143, 221])
def test_preconditions_accept_valid_targets(n):
    check_shor_preconditions(n)


@pytest.mark.parametrize("n", [14, 16, 22, 100])  # even
def test_preconditions_reject_even(n):
    with pytest.raises(ValueError, match="even"):
        check_shor_preconditions(n)


@pytest.mark.parametrize("n", [17, 97, 101, 7919])
def test_preconditions_reject_primes(n):
    with pytest.raises(ValueError, match="prime"):
        check_shor_preconditions(n)


@pytest.mark.parametrize("n", [25, 27, 49, 125, 343])
def test_preconditions_reject_prime_powers(n):
    with pytest.raises(ValueError, match="prime power"):
        check_shor_preconditions(n)


@pytest.mark.parametrize("n", [-15, 0, 1, 3, 9, 13])
def test_preconditions_reject_small(n):
    with pytest.raises(ValueError):
        check_shor_preconditions(n)


@pytest.mark.parametrize("n", [15.0, "15", None, True])
def test_preconditions_reject_non_int(n):
    with pytest.raises(TypeError):
        check_shor_preconditions(n)


# ------------------------------- base selection ---------------------------- #
def test_coprime_bases_n15_exact_set():
    bases = coprime_bases(15, random.Random(0))
    assert sorted(bases) == [2, 4, 7, 8, 11, 13]  # coprime to 15, excluding 1 and 14 = N-1
    assert len(set(bases)) == len(bases)


@pytest.mark.parametrize("n", [15, 21, 35])
def test_coprime_bases_properties(n):
    bases = coprime_bases(n, random.Random(1))
    assert all(math.gcd(a, n) == 1 and 2 <= a <= n - 2 for a in bases)
    assert set(bases) == {a for a in range(2, n - 1) if math.gcd(a, n) == 1}


def test_coprime_bases_seed_reproducible_and_seed_dependent():
    assert coprime_bases(35, random.Random(5)) == coprime_bases(35, random.Random(5))
    assert coprime_bases(35, random.Random(5)) != coprime_bases(35, random.Random(6))


def test_coprime_bases_validation():
    with pytest.raises(TypeError):
        coprime_bases(15, 123)
    with pytest.raises(ValueError):
        coprime_bases(2, random.Random(0))


# ----------------------- phase -> order (continued fractions) -------------- #
@pytest.mark.parametrize("outcome,period,mult", [(64, 4, 1), (192, 4, 1), (128, 4, 2)])
def test_n15_a7_textbook_outcomes(outcome, period, mult):
    # N = 15, a = 7: order 4, t = 8, ideal peaks at 0, 64, 128, 192.
    res = analyse_outcome(outcome, 8, 7, 15)
    assert res.failure is None
    assert res.period == period and res.multiplier == mult
    assert res.phase == Fraction(outcome, 256)


def test_zero_outcome_fails_with_zero_phase():
    res = analyse_outcome(0, 8, 7, 15)
    assert res.period is None and res.failure == "zero_phase"


def test_noisy_outcome_still_recovers_via_closest_fraction():
    # 63/256 is not a peak, but its closest fraction with denominator <= 15 is 1/4.
    res = analyse_outcome(63, 8, 7, 15)
    assert res.convergent == Fraction(1, 4) and res.period == 4


def test_divisor_denominator_uses_multiple_ladder():
    # N = 21, a = 2 has order 6. Peak s = 2: 2/6 = 1/3, denominator 3 divides 6.
    res = analyse_outcome(1024 // 3 + 1, 10, 2, 21)  # ~ 1/3 of 1024
    assert res.convergent == Fraction(1, 3)
    assert res.period == 6 and res.multiplier == 2


def test_non_divisor_denominator_gives_no_period():
    # N = 21, a = 2 (order 6): 410/1024 ~ 2/5, d = 5 does not divide 6; 5, 10, 15, 20 all fail.
    res = analyse_outcome(410, 10, 2, 21)
    assert res.convergent == Fraction(2, 5)
    assert res.period is None and res.failure == "no_period_found"


def test_non_minimal_multiple_is_still_a_valid_period():
    # 85/256 ~ 1/3: d = 3 does not divide 4, but 12 = 3*4 gives 7^12 = 1 (mod 15).
    res = analyse_outcome(85, 8, 7, 15)
    assert res.period == 12 and pow(7, 12, 15) == 1


def test_analyse_outcome_validation():
    with pytest.raises(ValueError):
        analyse_outcome(256, 8, 7, 15)  # outcome out of range
    with pytest.raises(ValueError):
        analyse_outcome(10, 8, 5, 15)  # gcd(5, 15) != 1
    with pytest.raises(ValueError):
        analyse_outcome(10, 8, 15, 15)
    with pytest.raises(TypeError):
        analyse_outcome(10.0, 8, 7, 15)


# --------------------------- period -> factors ----------------------------- #
@pytest.mark.parametrize(
    "a,r,n,expected",
    [(7, 4, 15, (3, 5)), (2, 6, 21, (3, 7)), (8, 2, 21, (3, 7)), (6, 2, 35, (5, 7)), (4, 2, 15, (3, 5))],
)
def test_factors_from_even_period(a, r, n, expected):
    res = factors_from_order(a, r, n)
    assert res.failure is None and res.factors == expected
    assert res.factors[0] * res.factors[1] == n


def test_non_minimal_even_period_can_still_factor():
    res = factors_from_order(7, 12, 15)  # x = 7^6 = 4 (mod 15)
    assert res.factors == (3, 5)


def test_odd_order_fails():
    res = factors_from_order(4, 3, 21)  # 4^3 = 64 = 1 (mod 21), r odd
    assert res.factors is None and res.failure == "odd_order" and res.half_power is None


@pytest.mark.parametrize("a,r,n", [(14, 2, 15), (20, 2, 21), (34, 2, 35)])
def test_minus_one_root_fails(a, r, n):
    res = factors_from_order(a, r, n)
    assert res.failure == "root_is_minus_one" and res.half_power == n - 1


def test_plus_one_root_fails_for_non_minimal_period():
    res = factors_from_order(7, 8, 15)  # 7^8 = 1 and 7^4 = 1: r/2 already a period
    assert res.failure == "root_is_plus_one" and res.half_power == 1


def test_factors_from_order_validation():
    with pytest.raises(ValueError, match="not valid"):
        factors_from_order(7, 3, 15)
    with pytest.raises(ValueError):
        factors_from_order(5, 2, 15)
    with pytest.raises(ValueError):
        factors_from_order(7, 0, 15)
    with pytest.raises(TypeError):
        factors_from_order(7, 4.0, 15)


def test_every_failure_code_has_an_explanation():
    for code in ("zero_phase", "no_period_found", "odd_order", "root_is_minus_one", "root_is_plus_one"):
        assert FAILURE_EXPLANATIONS[code]


# --------------------- exhaustive consistency over all bases --------------- #
@pytest.mark.parametrize("n", [15, 21, 35])
def test_ideal_peaks_always_give_valid_period_and_consistent_factor_outcome(n):
    # For every coprime base, feed the IDEAL outcomes k = round(s*M/r), s = 1..r-1 and check
    # the classical pipeline never returns a wrong factor.
    t = 2 * (n - 1).bit_length()
    big_m = 2**t
    for a in coprime_bases(n, random.Random(0)):
        r = next(c for c in range(1, n) if pow(a, c, n) == 1)  # test oracle only
        for s in range(1, r):
            k = round(s * big_m / r) % big_m
            order = analyse_outcome(k, t, a, n)
            assert order.failure is None
            assert pow(a, order.period, n) == 1 and order.period % r == 0
            fa = factors_from_order(a, order.period, n)
            if fa.factors is not None:
                assert n % fa.factors[0] == 0 and 1 < fa.factors[0] < n