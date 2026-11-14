"""Debt payoff plans for the "Where do you stand?" page.

All the arithmetic lives here; the LLM only explains the result.
Each month: interest is added first, every debt gets its minimum, and
whatever is left of the budget goes to the target debt (then the next,
once the target is paid off), so freed-up payments roll over.
"""

import re
from dataclasses import dataclass, field

import pandas as pd

MAX_MONTHS = 1_200  # 100 years: beyond this we call it "never"
STRATEGIES = ("avalanche", "snowball", "minimums")


@dataclass(frozen=True)
class Debt:
    name: str
    kind: str
    balance: float
    apr: float  # percent per year
    minimum: float  # required monthly payment


@dataclass
class PayoffResult:
    strategy: str
    budget: float
    months: int | None  # None: not paid off within MAX_MONTHS
    total_interest: float
    payoff_month: dict[str, int | None]
    order: list[str]  # debts in the order they reach zero
    first_month: dict[str, float]  # payment to each debt in month 1
    balances: pd.DataFrame  # row = month (0 = today), column = debt
    # Debts in the order the extra money targets them (empty for "minimums").
    # Not the same as `order`: a debt low on this list can still finish early
    # on its minimum payment alone.
    target_order: list[str] = field(default_factory=list)


@dataclass
class Comparison:
    debts: list[Debt]
    avalanche: PayoffResult
    snowball: PayoffResult
    minimums: PayoffResult
    plus_100: PayoffResult
    best: str  # "avalanche" or "snowball"

    @property
    def plan(self) -> PayoffResult:
        """The cheapest plan: least total interest."""
        return self.avalanche if self.best == "avalanche" else self.snowball

    @property
    def same_plan(self) -> bool:
        """True when avalanche and snowball give the same result: every debt
        is gone in the same month and the interest is the same to the cent."""
        a, s = self.avalanche, self.snowball
        return a.payoff_month == s.payoff_month and abs(a.total_interest - s.total_interest) < 0.01


def clean_name(raw: str, kind: str, max_len: int = 30) -> str:
    """A debt label safe to show and to send to the LLM.

    Keeps letters, digits, spaces and a few plain marks; drops markdown and
    control characters; caps the length. A label with no letter (blank, or
    just "9000") gets the debt type in front so it never reads as a number.
    """
    name = re.sub(r"[^\w .,&'/+-]|_", "", str(raw))
    name = re.sub(r"\s+", " ", name).strip()[:max_len].strip()
    if not re.search(r"[^\W\d]", name):
        name = f"{kind} {name}".strip()
    return name


def interest_only_gap(d: Debt) -> float:
    """How far the minimum payment falls short of one month's interest (0 if it covers it)."""
    return max(0.0, round(d.balance * d.apr / 1200 - d.minimum, 2))


def first_win(r: PayoffResult) -> int | None:
    """Month the first debt reaches zero (None if none ever does)."""
    months = [m for m in r.payoff_month.values() if m]
    return min(months) if months else None


def _priority(debts: list[Debt], strategy: str) -> list[str]:
    if strategy == "avalanche":
        ranked = sorted(debts, key=lambda d: (-d.apr, d.balance))
    else:  # snowball; unused for "minimums"
        ranked = sorted(debts, key=lambda d: (d.balance, -d.apr))
    return [d.name for d in ranked]


def simulate(debts: list[Debt], budget: float, strategy: str) -> PayoffResult:
    """Month-by-month payoff. strategy: avalanche, snowball or minimums
    (minimums pays each debt its own minimum and ignores the budget)."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")
    bal = {d.name: float(d.balance) for d in debts}
    by_name = {d.name: d for d in debts}
    priority = _priority(debts, strategy)
    payoff_month: dict[str, int | None] = {d.name: (0 if d.balance <= 0 else None) for d in debts}
    order: list[str] = []
    first_month: dict[str, float] = {}
    rows = [dict(bal)]
    interest = 0.0
    month = 0

    while any(b > 0.005 for b in bal.values()) and month < MAX_MONTHS:
        month += 1
        for name, b in bal.items():
            if b > 0:
                charge = b * by_name[name].apr / 1200
                bal[name] = b + charge
                interest += charge
        pay = {n: min(b, by_name[n].minimum) if b > 0 else 0.0 for n, b in bal.items()}
        if strategy != "minimums":
            left = budget - sum(pay.values())
            for name in priority:
                if left <= 0:
                    break
                extra = min(left, bal[name] - pay[name])
                if extra > 0:
                    pay[name] += extra
                    left -= extra
        for name, p in pay.items():
            bal[name] -= p
            if bal[name] <= 0.005 and payoff_month[name] is None:
                bal[name] = 0.0
                payoff_month[name] = month
                order.append(name)
        if month == 1:
            first_month = {n: round(p, 2) for n, p in pay.items()}
        rows.append(dict(bal))

    finished = all(b <= 0.005 for b in bal.values())
    return PayoffResult(
        strategy=strategy,
        budget=budget,
        months=month if finished else None,
        total_interest=round(interest, 2),
        payoff_month=payoff_month,
        order=order,
        first_month=first_month,
        balances=pd.DataFrame(rows).round(2),
        target_order=[] if strategy == "minimums" else priority,
    )


def check_inputs(debts: list[Debt], budget: float) -> list[str]:
    """Problems that stop a plan from being computed; empty list means OK."""
    if not debts:
        return ["Add at least one debt with a balance above $0."]
    problems = [f"{d.name}: enter the minimum monthly payment." for d in debts if d.minimum <= 0]
    total_min = sum(d.minimum for d in debts)
    if budget < total_min:
        problems.append(
            f"Your monthly budget (${budget:,.0f}) is below the sum of your minimum payments "
            f"(${total_min:,.0f}). Raise it to at least ${total_min:,.0f}."
        )
    return problems


def _rank(r: PayoffResult) -> tuple:
    return (r.months is None, r.total_interest, r.months or MAX_MONTHS)


def compare(debts: list[Debt], budget: float, extra: float = 100) -> Comparison:
    """Avalanche, snowball, minimums only, and the better plan with `extra` more a month."""
    a = simulate(debts, budget, "avalanche")
    s = simulate(debts, budget, "snowball")
    best = "avalanche" if _rank(a) <= _rank(s) else "snowball"
    return Comparison(
        debts=list(debts),
        avalanche=a,
        snowball=s,
        minimums=simulate(debts, 0, "minimums"),
        plus_100=simulate(debts, budget + extra, best),
        best=best,
    )
