import pytest

from debtapp.payoff import months_to_payoff


def test_zero_apr():
    assert months_to_payoff(1200, 0, 100) == (12, 0.0)


def test_known_case():
    months, interest = months_to_payoff(5000, 21.2, 150)
    assert months == 51
    # $150 x 51 months minus the smaller last payment = $7,613.91 paid in total.
    assert interest == pytest.approx(2613.91, abs=0.01)


def test_payment_too_small_returns_none():
    # First month's interest is about $88, so $80 never pays it down.
    assert months_to_payoff(5000, 21.2, 80) is None


def test_zero_balance():
    assert months_to_payoff(0, 21.2, 100) == (0, 0.0)


def test_payment_just_above_interest_is_slow():
    # Covers interest by one cent: 45 years and about 8.6x the balance in interest.
    months, interest = months_to_payoff(5000, 21.2, 88.34)
    assert months == 543
    assert interest > 40_000
