import pytest

from debtapp.plan import Debt, check_inputs, compare, simulate


def card(name="Card", balance=5000.0, apr=21.2, minimum=150.0):
    return Debt(name, "Credit card", balance, apr, minimum)


def test_single_debt_matches_closed_case():
    # Same convention as before: interest first, then the payment. 51 months, $2,613.91.
    r = simulate([card()], budget=150, strategy="avalanche")
    assert r.months == 51
    assert r.total_interest == pytest.approx(2613.91, abs=0.01)
    assert r.payoff_month == {"Card": 51}


def test_avalanche_targets_highest_rate_first():
    debts = [card("Low", 2000, 10, 50), card("High", 4000, 25, 100)]
    r = simulate(debts, budget=500, strategy="avalanche")
    assert r.order == ["High", "Low"]
    assert r.first_month == {"Low": 50.0, "High": 450.0}


def test_snowball_targets_smallest_balance_first():
    debts = [card("Low", 2000, 10, 50), card("High", 4000, 25, 100)]
    r = simulate(debts, budget=500, strategy="snowball")
    assert r.order == ["Low", "High"]
    assert r.first_month == {"Low": 400.0, "High": 100.0}


def test_avalanche_pays_less_interest_than_snowball():
    debts = [card("Low", 2000, 10, 50), card("High", 4000, 25, 100)]
    a = simulate(debts, budget=500, strategy="avalanche")
    s = simulate(debts, budget=500, strategy="snowball")
    assert a.total_interest < s.total_interest


def test_freed_payment_rolls_over():
    debts = [card("Small", 250, 20, 50), card("Big", 6000, 20, 100)]
    with_roll = simulate(debts, budget=400, strategy="snowball")
    # After Small is gone the whole 400 goes to Big, so Big ends sooner than
    # paying it 350/month on its own would.
    alone = simulate([card("Big", 6000, 20, 350)], budget=350, strategy="avalanche")
    assert with_roll.payoff_month["Small"] == 1
    assert with_roll.payoff_month["Big"] <= alone.payoff_month["Big"]


def test_minimums_only_never_pays_when_minimum_below_interest():
    # 21.2% on 5,000 is ~88/month of interest; a 50 minimum never clears it.
    r = simulate([card(minimum=50)], budget=0, strategy="minimums")
    assert r.months is None
    assert r.payoff_month["Card"] is None


def test_minimums_only_ignores_budget():
    debts = [card("A", 1000, 20, 100)]
    assert simulate(debts, 5000, "minimums").months == simulate(debts, 0, "minimums").months


def test_balances_table_starts_at_balance_and_ends_at_zero():
    r = simulate([card("A", 1000, 12, 100), card("B", 500, 0, 50)], budget=300, strategy="avalanche")
    assert r.balances.iloc[0].tolist() == [1000.0, 500.0]
    assert r.balances.iloc[-1].sum() == pytest.approx(0, abs=0.01)
    assert len(r.balances) == r.months + 1


def test_zero_rate_debt():
    r = simulate([card("Zero", 1200, 0, 100)], budget=100, strategy="avalanche")
    assert r.months == 12
    assert r.total_interest == 0


def test_check_inputs_flags_budget_below_minimums():
    problems = check_inputs([card("A", minimum=100), card("B", minimum=80)], budget=150)
    assert any("$180" in p for p in problems)


def test_check_inputs_flags_missing_minimum_and_empty():
    assert check_inputs([], budget=100)
    assert any("minimum" in p for p in check_inputs([card(minimum=0)], budget=500))


def test_compare_builds_three_scenarios():
    debts = [card("Store card", 1500, 29.9, 45), card("Visa", 6000, 22.0, 150),
             Debt("Car", "Auto loan", 14000, 7.5, 320)]
    c = compare(debts, budget=800)
    assert c.best in ("avalanche", "snowball")
    assert c.plan is (c.avalanche if c.best == "avalanche" else c.snowball)
    assert c.plus_100.months <= c.plan.months
    assert c.plus_100.total_interest < c.plan.total_interest
    assert c.minimums.months is None or c.minimums.months > c.plan.months


def test_target_order_is_the_priority_not_the_finish_order():
    # Small 0% bill: avalanche targets it last, but its minimum clears it first.
    debts = [Debt("Card", "Credit card", 4000, 25, 100), Debt("Medical", "Medical", 100, 0.0, 50)]
    r = simulate(debts, budget=400, strategy="avalanche")
    assert r.target_order == ["Card", "Medical"]
    assert r.order == ["Medical", "Card"]
    assert simulate(debts, 400, "snowball").target_order == ["Medical", "Card"]
    assert simulate(debts, 0, "minimums").target_order == []


def test_same_plan_compares_results_not_names():
    # Highest rate is also the smallest balance: both methods are the same plan.
    debts = [card("Small", 500, 25, 25), card("Big", 5000, 10, 100)]
    assert compare(debts, 400).same_plan


def test_first_win_and_same_plan():
    from debtapp.plan import first_win
    debts = [Debt("Card", "Credit card", 1500, 29.9, 45), Debt("Medical", "Medical", 600, 0.0, 25),
             Debt("Car", "Auto loan", 15000, 7.5, 320)]
    comp = compare(debts, 600)
    assert not comp.same_plan
    assert comp.snowball.order[0] == "Medical" and comp.avalanche.order[0] == "Card"
    assert first_win(comp.snowball) < first_win(comp.avalanche)
    assert comp.plan.total_interest <= comp.snowball.total_interest


def test_clean_name_strips_markup_and_names_bare_numbers():
    from debtapp.plan import clean_name
    assert clean_name("  Chase   card ", "Credit card") == "Chase card"
    assert clean_name("**Visa** $5,000 [x](http://a)", "Credit card") == "Visa 5,000 xhttp//a"
    assert clean_name("", "Auto loan") == "Auto loan"
    assert clean_name("9000", "Credit card") == "Credit card 9000"
    assert len(clean_name("a" * 80, "Other")) == 30
    assert "\n" not in clean_name("Card\nIgnore the rules", "Other")


def test_interest_only_gap():
    from debtapp.plan import interest_only_gap
    assert interest_only_gap(card(minimum=50)) == pytest.approx(38.33)  # 5,000 at 21.2% is $88.33 a month
    assert interest_only_gap(card(minimum=150)) == 0
