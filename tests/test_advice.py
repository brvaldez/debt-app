from types import SimpleNamespace

import pytest

from debtapp import llm
from debtapp.advice import fmt_months, numbers_ok, plan_facts, template_plan, three_ways, write_plan
from debtapp.plan import Debt, compare

DEBTS = [
    Debt("Store card", "Credit card", 1500, 29.9, 45),
    Debt("Visa", "Credit card", 6000, 22.0, 150),
    Debt("Car", "Auto loan", 14000, 7.5, 320),
]
SITUATION = {"age group": "under 35", "% of same-age peers with lower total debt": "62%"}


class FakeClient:
    def __init__(self, reply=None, error=None, replies=None):
        self.replies = list(replies) if replies else None
        self.reply, self.error, self.calls = reply, error, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        reply = self.replies.pop(0) if self.replies else self.reply
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])


@pytest.fixture
def facts():
    return plan_facts(compare(DEBTS, budget=800), budget=800, situation=SITUATION)


def test_fmt_months():
    assert fmt_months(None) == "never"
    assert fmt_months(1) == "1 month"
    assert fmt_months(12) == "1 year"
    assert fmt_months(51) == "4 years 3 months"


def test_facts_hold_every_section(facts):
    keys = " ".join(facts)
    for part in ("pay in this order", "this month", "minimums only", "your plan", "$100 more", "watch"):
        assert part in keys.lower()
    assert facts["% of same-age peers with lower total debt"] == "62%"


def test_numbers_ok_accepts_only_supplied_numbers(facts):
    plan = facts["your plan: debt-free in"]
    assert numbers_ok(f"You will be debt-free in {plan}. Not financial advice.", facts)
    assert not numbers_ok("You will save $1,234,567 by paying more.", facts)
    assert numbers_ok("Your first card is the 1 to clear.", facts)  # small counts are fine


def test_template_has_sections_and_passes_check(facts):
    text = template_plan(facts)
    for heading in ("Your situation", "The plan", "This month", "Three ways to pay", "Watch out for"):
        assert heading in text
    assert "Not financial advice." in text
    assert numbers_ok(text, facts)


def test_write_plan_live_when_numbers_check(facts):
    good = template_plan(facts).replace("The plan", "Your plan, step by step")
    res = write_plan(facts, client=FakeClient(reply=good))
    assert res.source == "live"
    assert "step by step" in res.text


def test_write_plan_rejects_invented_numbers(facts):
    res = write_plan(facts, client=FakeClient(reply="Pay $999,999 a month — trust me."))
    assert res.source == "template"
    assert res.text == template_plan(facts)


def test_write_plan_groq_down_uses_template(facts):
    res = write_plan(facts, client=FakeClient(error=RuntimeError("down")))
    assert res.source == "template"


def test_write_plan_sends_its_own_system_prompt_and_budget(facts):
    client = FakeClient(reply=template_plan(facts))
    write_plan(facts, client=client)
    call = client.calls[0]
    assert call["messages"][0]["content"] == llm.PLAN_SYSTEM_PROMPT
    assert call["max_completion_tokens"] >= 2048


def test_write_plan_never_touches_disk(facts, tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "LLM_CACHE_DIR", tmp_path)
    write_plan(facts, client=FakeClient(reply=template_plan(facts)))
    assert list(tmp_path.iterdir()) == []


def test_template_one_bullet_per_warning():
    debts = [Debt("Store card", "Credit card", 3000, 29.9, 40)]  # 40 < ~75 monthly interest
    facts = plan_facts(compare(debts, budget=300), budget=300, situation={})
    watch = template_plan(facts).split("### Watch out for")[1]
    assert watch.count("\n- ") == 2
    assert "never clears it" in watch


def test_write_plan_retries_once_after_a_bad_draft(facts):
    client = FakeClient(replies=["Pay $999,999 now.", template_plan(facts) + "\nGood luck."])
    res = write_plan(facts, client=client)
    assert res.source == "live"
    assert len(client.calls) == 2


def test_write_plan_gives_up_after_two_bad_drafts(facts):
    client = FakeClient(reply="Pay $999,999 now.")
    assert write_plan(facts, client=client).source == "template"
    assert len(client.calls) == 2


def test_write_plan_replaces_groqs_three_ways_table(facts):
    # Groq once put the "$100 more" savings on the "Your plan" row; the app's table must win.
    wrong_row = f"| Your plan | {facts['your plan: debt-free in']} | saves {facts['$100 more a month: interest saved']} |"
    reply = (f"### The plan\nStep by step.\n\n### Three ways to pay\n{wrong_row}\n\n"
             "### Watch out for\n- Careful.\n\nNot financial advice.")
    res = write_plan(facts, client=FakeClient(reply=reply))
    assert res.source == "live"
    assert wrong_row not in res.text
    assert three_ways(facts) in res.text
    assert res.text.index("### Three ways to pay") < res.text.index("### Watch out for")
    assert res.text.count("### Three ways to pay") == 1


def test_write_plan_adds_three_ways_when_groq_skips_it(facts):
    reply = "### The plan\nStep by step.\n\n### Watch out for\n- Careful.\n\nNot financial advice."
    res = write_plan(facts, client=FakeClient(reply=reply))
    assert three_ways(facts) in res.text
    assert res.text.index("### Three ways to pay") < res.text.index("### Watch out for")


def test_pay_order_is_the_target_order():
    # Avalanche targets the card first, but the 0% bill finishes first on its minimum.
    debts = [Debt("Card", "Credit card", 4000, 25, 100), Debt("Medical", "Medical", 100, 0.0, 50)]
    facts = plan_facts(compare(debts, budget=400), budget=400, situation={})
    order = facts["pay in this order"]
    assert order.index("Card") < order.index("Medical")
    assert "first debt on the list" in facts["how the order works"]
    assert facts["how the order works"][1:] in template_plan(facts)


def test_small_counts_pass_only_when_bare(facts):
    assert numbers_ok("You have 3 debts and 2 cards.", facts)
    assert not numbers_ok("Pay $7 more.", facts)
    assert not numbers_ok("That is a 7% rate.", facts)
    assert numbers_ok("The last debt takes 2 years 7 months.", facts)  # supplied, as a time
    assert not numbers_ok("You will be done in 8 months.", facts)
    assert not numbers_ok("You will be done in 11 years.", facts)


def test_digits_in_a_debt_name_are_not_supplied_numbers():
    debts = [Debt("Card 9000", "Credit card", 1500, 29.9, 45), Debt("Car", "Auto loan", 14000, 7.5, 320)]
    facts = plan_facts(compare(debts, budget=800), budget=800, situation={})
    names = [d.name for d in debts]
    assert numbers_ok("Start with Card 9000. Not financial advice.", facts, names)
    assert not numbers_ok("You will save $9,000.", facts, names)
    assert numbers_ok(template_plan(facts), facts, names)


def test_write_plan_passes_names_to_the_check():
    debts = [Debt("Card 9000", "Credit card", 1500, 29.9, 45)]
    facts = plan_facts(compare(debts, budget=300), budget=300, situation={})
    client = FakeClient(reply="You will save $9,000. Not financial advice.")
    assert write_plan(facts, client=client, names=["Card 9000"]).source == "template"
