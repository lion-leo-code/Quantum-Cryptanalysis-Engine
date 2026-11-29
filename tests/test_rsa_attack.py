"""Tests for qce.shor.rsa_attack (toy RSA broken by simulated Shor)."""

import pytest

import qce.shor.rsa_attack as attack_module
from qce.classical.rsa import generate_keypair
from qce.shor.rsa_attack import break_toy_rsa


@pytest.mark.parametrize("p,q,m", [(3, 5, 7), (5, 7, 20), (5, 11, 42), (3, 19, 56)])
def test_attack_recovers_private_key_and_message(p, q, m):
    res = break_toy_rsa(p, q, m, seed=1)
    assert res.success
    assert res.recovered == res.private
    assert res.decrypted == m
    assert res.shor.success and set(res.shor.factors) == {p, q}
    assert res.public.n == p * q


def test_every_message_for_n15_is_recovered():
    for m in range(15):
        assert break_toy_rsa(3, 5, m, seed=m).decrypted == m


def test_attacker_only_uses_public_information(monkeypatch):
    seen = {}
    real = attack_module.shor_factor

    def spy(*args, **kwargs):
        seen["args"], seen["kwargs"] = args, kwargs
        return real(*args, **kwargs)

    monkeypatch.setattr(attack_module, "shor_factor", spy)
    res = break_toy_rsa(5, 7, 11, seed=2)
    assert seen["args"] == (35,)  # only the public modulus
    assert set(seen["kwargs"]) <= {"seed", "shots_per_attempt", "max_attempts"}
    assert res.success


def test_ciphertext_differs_from_message_and_matches_textbook_rsa():
    res = break_toy_rsa(5, 7, 11, seed=3)
    assert res.ciphertext == pow(11, res.public.e, 35)
    assert res.ciphertext != 11


def test_explicit_exponent_is_used():
    # lambda(5*11) = 20 -> e = 3 is coprime
    res = break_toy_rsa(5, 11, 9, e=3, seed=4)
    assert res.public.e == 3 and res.success


def test_failed_shor_gives_unsuccessful_attack(monkeypatch):
    from qce.shor.algorithm import ShorResult

    failed = lambda n, **kw: ShorResult(n, False, None, None, None, (), 1, None, 0.0)  # noqa: E731
    monkeypatch.setattr(attack_module, "shor_factor", failed)
    res = break_toy_rsa(5, 7, 3, seed=0)
    assert not res.success
    assert res.recovered is None and res.decrypted is None
    assert res.private == generate_keypair(5, 7)[1]  # legitimate key untouched, never leaked to the result


@pytest.mark.parametrize(
    "p,q,m,exc",
    [(5, 5, 1, ValueError), (5, 9, 1, ValueError), (2, 7, 1, ValueError), (5, 7, 35, ValueError),
     (5, 7, -1, ValueError), (17, 19, 5, ValueError), (5.0, 7, 1, TypeError), (5, 7, 1.5, TypeError)],
)
def test_invalid_inputs_are_rejected(p, q, m, exc):
    with pytest.raises(exc):
        break_toy_rsa(p, q, m)