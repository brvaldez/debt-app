"""Credit card payoff math for the "Where do you stand?" page."""

MAX_MONTHS = 1_200  # 100 years: beyond this we call it "never"


def months_to_payoff(
    balance: float, apr_pct: float, monthly_payment: float
) -> tuple[int, float] | None:
    """Months to clear a card balance at a fixed payment, and total interest paid.

    Interest compounds monthly at apr_pct / 12. Returns None when the
    payment does not cover the first month's interest or payoff would
    take longer than MAX_MONTHS.
    """
    if balance <= 0:
        return 0, 0.0
    rate = apr_pct / 100 / 12
    if monthly_payment <= balance * rate:
        return None

    months, interest = 0, 0.0
    while balance > 0:
        if months >= MAX_MONTHS:
            return None
        charge = balance * rate
        interest += charge
        balance += charge - monthly_payment
        months += 1
    # The last payment is partial; balance is now the overpayment (<= 0).
    return months, round(interest, 2)
