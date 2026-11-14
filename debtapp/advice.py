"""Turn a computed payoff comparison into the plan text.

plan.py does the math. This module formats the results as facts, asks
Groq to write the plan from them, and rejects a reply that contains a
number we did not compute. A rejected reply, or Groq being down, falls
back to a fixed template built from the same facts.

The check is on the numbers only. It cannot tell whether the sentence
around a number is right, which is why the page shows the Python-built
cards and table next to the text.
"""

import re

from debtapp import llm
from debtapp.plan import Comparison, PayoffResult

METHODS = {
    "avalanche": "avalanche method (extra money to the highest interest rate first)",
    "snowball": "snowball method (extra money to the smallest balance first)",
}
SMALL_COUNTS = set(range(13))  # "the 2 cards", "3 debts": fine without being a fact
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
# What follows a number decides what kind of claim it is: "$5", "5%" and "5 months"
# are three different statements, and "5" alone is only a count.
_UNIT_AFTER = re.compile(r"[\s\u2011-]*(%|percent|dollars?|months?|years?|yrs?|mos?)(?![a-z])", re.I)
HOW_ORDER_WORKS = ("every extra dollar goes to the first debt on the list that still has a balance; "
                   "a debt lower on the list can finish earlier on its minimum payment alone")


def fmt_money(x: float) -> str:
    return f"${x:,.0f}"


def fmt_months(m: int | None) -> str:
    if m is None:
        return "never"
    years, months = divmod(m, 12)
    parts = []
    if years:
        parts.append(f"{years} year" + ("s" if years > 1 else ""))
    if months or not years:
        parts.append(f"{months} month" + ("s" if months != 1 else ""))
    return " ".join(parts)


def _interest(r: PayoffResult) -> str:
    return fmt_money(r.total_interest) if r.months is not None else "never paid off"


def plan_facts(comp: Comparison, budget: float, situation: dict[str, str]) -> dict[str, str]:
    """Every number the plan text may use, already formatted."""
    plan, plus, mins = comp.plan, comp.plus_100, comp.minimums
    other = comp.snowball if comp.best == "avalanche" else comp.avalanche
    debts = {d.name: d.balance for d in comp.debts}
    rates = {d.name: d.apr for d in comp.debts}
    total_min = sum(d.minimum for d in comp.debts)

    facts = dict(situation)
    facts["total debt"] = fmt_money(sum(debts.values()))
    facts["number of debts"] = str(len(debts))
    facts["monthly budget for debt"] = fmt_money(budget)
    facts["sum of minimum payments"] = fmt_money(total_min)
    facts["recommended method"] = METHODS[comp.best]
    facts["pay in this order"] = "; ".join(
        f"{n} ({rates[n]:g}% rate, gone after {fmt_months(plan.payoff_month[n])})" for n in _order(plan, debts))
    facts["how the order works"] = HOW_ORDER_WORKS
    facts["this month"] = "; ".join(f"{n} {fmt_money(p)}" for n, p in plan.first_month.items())
    facts["minimums only: debt-free in"] = fmt_months(mins.months)
    facts["minimums only: total interest"] = _interest(mins)
    facts["your plan: debt-free in"] = fmt_months(plan.months)
    facts["your plan: total interest"] = _interest(plan)
    facts["with $100 more: monthly budget"] = fmt_money(budget + 100)
    facts["with $100 more: debt-free in"] = fmt_months(plus.months)
    facts["with $100 more: total interest"] = _interest(plus)
    if plan.months is not None and plus.months is not None:
        facts["$100 more a month: time saved"] = fmt_months(plan.months - plus.months)
        facts["$100 more a month: interest saved"] = fmt_money(plan.total_interest - plus.total_interest)
    if mins.months is not None and plan.months is not None:
        facts["your plan vs minimums only: interest saved"] = fmt_money(mins.total_interest - plan.total_interest)
    else:
        facts["your plan vs minimums only"] = "paying only the minimums never clears the debt"
    if other.months is not None and plan.months is not None:
        gap = other.total_interest - plan.total_interest
        other_name = "snowball" if comp.best == "avalanche" else "avalanche"
        facts["other method"] = (f"the {other_name} method would cost {fmt_money(gap)} more in interest"
                                 if gap >= 1 else "both methods cost about the same")
    facts["watch out for"] = "; ".join(_warnings(comp, debts, rates)) or "nothing unusual"
    return facts


def _order(plan: PayoffResult, debts: dict[str, float]) -> list[str]:
    """Debts in the order the extra money targets them, which is what 'pay in
    this order' means. (The order they finish in can differ.)"""
    first = plan.target_order or plan.order
    return first + [n for n in debts if n not in first]


def _warnings(comp: Comparison, debts: dict[str, float], rates: dict[str, float]) -> list[str]:
    out = []
    mins = {d.name: d.minimum for d in comp.debts}
    for name, bal in debts.items():
        if bal > 0 and mins[name] <= bal * rates[name] / 1200:
            out.append(f"the {name} minimum ({fmt_money(mins[name])}) does not cover its monthly interest, "
                       "so paying only the minimum never clears it")
    top = max(debts, key=lambda n: rates[n])
    if rates[top] >= 20:
        out.append(f"{top} charges {rates[top]:g}%, so avoid adding new charges to it while you pay it down")
    if comp.plan.months is None:
        out.append("at this budget the debt is never paid off, so the budget must grow")
    return out


def numbers_ok(text: str, facts: dict[str, str], names: tuple[str, ...] | list[str] = ()) -> bool:
    """True when every number in text is one we supplied, with the same unit.

    "7 months" in the facts does not make "$7" or "7%" acceptable: a number
    must match a supplied number of the same kind (dollars, percent, time or
    plain). The one exception is a plain count from 0 to 12 ("the 2 cards").

    names: the debt names. They are typed by the user, so digits inside them
    ("Card 9000") are removed first and never count as supplied numbers.
    """
    allowed = set()
    for item in list(facts) + list(facts.values()):
        allowed |= set(_numbers(_without(item, names)))
    return all(found in allowed or (found[1] == "plain" and found[0] in SMALL_COUNTS)
               for found in _numbers(_without(text, names)))


def _numbers(text: str):
    """(value, kind) for every number in text; kind is $, %, time or plain."""
    for m in NUMBER.finditer(text):
        unit = _UNIT_AFTER.match(text, m.end())
        word = unit.group(1).lower() if unit else ""
        if text[max(m.start() - 1, 0):m.start()] == "$" or word.startswith("dollar"):
            kind = "$"
        elif word in ("%", "percent"):
            kind = "%"
        else:
            kind = "time" if word else "plain"
        yield _num(m.group()), kind


def _without(text: str, names) -> str:
    """text with each debt name blanked out, longest first, whole names only."""
    for name in sorted(names, key=len, reverse=True):
        text = re.sub(r"(?<![\w$.,])" + re.escape(name) + r"(?![\w%.,]*\w)", " ", text)
    return text


def _num(token: str) -> float:
    return round(float(token.rstrip(",").replace(",", "")), 2)


def template_plan(facts: dict[str, str]) -> str:
    """The same plan without Groq: fixed wording, the same facts."""
    situation = [k for k in facts if k not in _PLAN_KEYS]
    lines = ["### Your situation"]
    lines += [f"- **{k[0].upper() + k[1:]}:** {facts[k]}" for k in situation]
    lines += [f"- **Total debt:** {facts['total debt']} across {facts['number of debts']} debts. "
              f"You can put {facts['monthly budget for debt']} a month toward it; the minimums add up to "
              f"{facts['sum of minimum payments']}.", ""]
    lines += ["### The plan", f"Use the {facts['recommended method']}. Pay in this order: {facts['pay in this order']}.",
              "", f"{HOW_ORDER_WORKS[0].upper() + HOW_ORDER_WORKS[1:]}."]
    if "other method" in facts:
        lines.append(f"For comparison, {facts['other method']}.")
    lines += ["", "### This month", facts["this month"] + ".", ""]
    lines += [three_ways(facts), ""]
    lines += ["### Watch out for"]
    lines += [f"- {w[0].upper() + w[1:]}." for w in facts["watch out for"].split("; ")]
    lines += ["", "Not financial advice."]
    return "\n".join(lines)


def three_ways(facts: dict[str, str]) -> str:
    """The 'Three ways to pay' section, always built here, never by Groq: the model kept
    putting the '$100 more' savings on the wrong row of its table."""
    lines = [
        "### Three ways to pay",
        "| Scenario | Debt-free in | Total interest |",
        "|---|---|---|",
        f"| Minimums only | {facts['minimums only: debt-free in']} | {facts['minimums only: total interest']} |",
        f"| Your plan ({facts['monthly budget for debt']}/month) | {facts['your plan: debt-free in']} | "
        f"{facts['your plan: total interest']} |",
        f"| $100 more ({facts['with $100 more: monthly budget']}/month) | {facts['with $100 more: debt-free in']} | "
        f"{facts['with $100 more: total interest']} |",
        "",
    ]
    if "your plan vs minimums only: interest saved" in facts:
        lines.append(f"Compared with paying only the minimums, your plan saves "
                     f"{facts['your plan vs minimums only: interest saved']} in interest.")
    else:
        lines.append(f"Careful: {facts['your plan vs minimums only']}.")
    if "$100 more a month: time saved" in facts:
        lines.append(f"Just $100 more a month: debt-free {facts['$100 more a month: time saved']} sooner and "
                     f"{facts['$100 more a month: interest saved']} less interest.")
    return "\n".join(lines)


_SECTION = re.compile(r"### Three ways to pay\b.*?(?=\n### |\nNot financial advice|\Z)", re.S)


def with_three_ways(text: str, facts: dict[str, str]) -> str:
    """Swap whatever Groq wrote under '### Three ways to pay' for the Python-built section."""
    section = three_ways(facts)
    if _SECTION.search(text):
        return _SECTION.sub(lambda _: section + "\n", text, count=1)
    if "### Watch out for" in text:
        return text.replace("### Watch out for", section + "\n\n### Watch out for", 1)
    return text.rstrip() + "\n\n" + section


_PLAN_KEYS = {
    "total debt", "number of debts", "monthly budget for debt", "sum of minimum payments", "recommended method",
    "pay in this order", "how the order works", "this month", "minimums only: debt-free in", "minimums only: total interest",
    "your plan: debt-free in", "your plan: total interest", "with $100 more: monthly budget",
    "with $100 more: debt-free in", "with $100 more: total interest", "$100 more a month: time saved",
    "$100 more a month: interest saved", "your plan vs minimums only: interest saved",
    "your plan vs minimums only", "other method", "watch out for",
}


ATTEMPTS = 2  # one retry: a second draft usually passes when the first slips


def write_plan(facts: dict[str, str], client=None, names: tuple[str, ...] | list[str] = ()) -> llm.LLMResult:
    """Groq's plan if every number checks out, else the template. Never cached.
    names: the debt names, so digits typed into a name are not treated as our numbers."""
    for _ in range(ATTEMPTS):
        res = llm.generate(llm.build_plan_prompt(facts), cache_key=None, client=client,
                           system=llm.PLAN_SYSTEM_PROMPT, max_tokens=4096)
        if res.source == "live" and numbers_ok(res.text, facts, names) and "Not financial advice" in res.text:
            return llm.LLMResult(with_three_ways(res.text, facts), "live")
    return llm.LLMResult(template_plan(facts), "template")
