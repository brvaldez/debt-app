"""Smoke tests: every page renders, with the API keys removed."""

import pytest
from streamlit.testing.v1 import AppTest

from debtapp import data, llm


@pytest.fixture(autouse=True)
def no_api_keys(monkeypatch):
    # No FRED or Groq calls from tests: pages must work from saved data.
    monkeypatch.setattr(llm, "get_secret", lambda name, default=None: default)
    data.get_fred.clear()


def run_page(path: str | None = None) -> AppTest:
    at = AppTest.from_file("../app.py", default_timeout=60)
    at.run()
    if path:
        at.switch_page(path)
        at.run()
    assert not at.exception, at.exception
    return at


def test_home_renders():
    at = run_page()
    assert len(at.metric) == 4
    assert any("Not financial advice" in i.value for i in at.info)
    assert not any("Data sources" in h.value for h in at.subheader)


def test_q1_renders():
    at = run_page("views/national_trends.py")
    assert len(at.metric) == 4


def test_q1_todays_dollars_flips_growth():
    at = run_page("views/national_trends.py")
    assert at.metric[0].delta.startswith("+")
    at.segmented_control(key="dollars").set_value("Today's dollars").run()
    assert not at.exception
    assert at.metric[0].delta.startswith("-")  # real debt is below 2007Q4
    assert "today's $" in at.metric[0].label


def test_q1_shows_debt_to_income():
    at = run_page("views/national_trends.py")
    assert any("of a year's disposable income" in c.value for c in at.caption)


def test_q1_late_start_reindexes():
    at = run_page("views/national_trends.py")
    at.select_slider[0].set_value((2015, 2026)).run()
    assert not at.exception
    assert any("Indexed to 2015Q1" in c.value for c in at.caption)


def test_q2_renders():
    at = run_page("views/falling_behind.py")
    assert len(at.metric) == 3
    assert any("Why they disagree" in m.value for m in at.markdown)


def test_q2_no_types_warns():
    at = run_page("views/falling_behind.py")
    at.multiselect[0].set_value([]).run()
    assert not at.exception
    assert len(at.warning) == 1


def test_q3_renders():
    at = run_page("views/what_drives.py")
    assert len(at.metric) == 3
    assert len(at.dataframe) >= 1
    assert any("Correlation, not cause" in c.value for c in at.caption)
    text = " ".join(m.value for m in at.markdown)
    assert "Example, 2026Q2" in text and "The actual rate was" in text
    assert any(c.value.startswith("delinquency (%) =") for c in at.code)


def test_q3_no_predictors_warns():
    at = run_page("views/what_drives.py")
    at.multiselect[0].set_value([]).run()
    assert not at.exception
    assert len(at.warning) == 1
    assert len(at.metric) == 0


def test_q4_renders():
    at = run_page("views/state_profiles.py")
    assert len(at.dataframe[0].value) == 4  # profile table, default k=4
    assert any("PR" in c.value for c in at.caption)  # dropped for missing data


def test_q4_reads_saved_names_without_calling_groq(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("Groq called from the States page")

    monkeypatch.setattr(llm, "generate", boom)
    at = run_page("views/state_profiles.py")
    assert at.selectbox[0].label == "Data year (NY Fed state snapshot)"
    assert at.selectbox[0].help
    assert any("highest-delinquency group in" in m.value for m in at.markdown)


def test_q4_silhouette_note_fits_a_year_with_a_clear_best_k():
    # 2009 scores 0.46 at k=2 and at most 0.28 elsewhere, so "no k is clearly best" would be false.
    at = run_page("views/state_profiles.py")
    at.selectbox[0].set_value(2009).run()
    assert not at.exception
    note = next(c.value for c in at.caption if "Silhouette runs from" in c.value)
    assert "k=2 scores highest" in note
    assert "no k is clearly best" not in note


def test_q4_k_slider_changes_clusters():
    at = run_page("views/state_profiles.py")
    at.slider[0].set_value(2).run()
    assert not at.exception
    assert len(at.dataframe[0].value) == 2


def submit(at: AppTest, **values) -> AppTest:
    for key, value in values.items():
        at.number_input(key=key).set_value(value)
    at.button(key="submit").click().run()
    assert not at.exception, at.exception
    return at


def test_personal_renders_form_only_until_submit():
    at = run_page("views/where_you_stand.py")
    assert len(at.info) == 0  # no banner: the plan itself ends with "Not financial advice."
    assert not any("Your payoff plan" in m.value for m in at.markdown)


def test_personal_always_shows_state_next_to_us():
    # The page promises this comparison, so it must not depend on what Groq writes.
    at = submit(run_page("views/where_you_stand.py"))
    assert any("In FL, 14.9% of card balances were 90+ days late in Q4 2025, compared with 12.4% for the US."
               in c.value for c in at.caption)


def test_personal_one_press_builds_whole_plan():
    at = submit(run_page("views/where_you_stand.py"))
    text = " ".join(m.value for m in at.markdown)
    assert "Your payoff plan" in text
    for heading in ("### Your situation", "### The plan", "### This month", "### Three ways to pay"):
        assert heading in text
    # The example debts make the two plans differ, so both cards show and each says why to pick it.
    assert "Two ways to pay it off" in text
    assert "Avalanche: highest rate first" in text and "Snowball: smallest balance first" in text
    assert text.count("Why pick it") == 2
    # Tests run without a Groq key, so the checked template is shown.
    assert any("template" in c.value for c in at.caption)


def test_personal_budget_below_minimums_errors():
    at = submit(run_page("views/where_you_stand.py"), budget=100)
    assert any("below the sum of your minimum payments" in e.value for e in at.error)
    assert not any("Your payoff plan" in m.value for m in at.markdown)


def test_personal_zero_income_message():
    at = submit(run_page("views/where_you_stand.py"), income=0)
    assert any("Enter an income above $0" in w.value for w in at.warning)
    assert any("Your payoff plan" in m.value for m in at.markdown)


@pytest.mark.parametrize("path", [
    "views/national_trends.py", "views/falling_behind.py",
    "views/what_drives.py", "views/state_profiles.py",
])
def test_analysis_pages_have_no_ai_summary(path):
    at = run_page(path)
    text = " ".join(m.value for m in at.markdown)
    assert "AI summary" not in text
    assert "What the groups mean" not in text
    assert not any(b.key and b.key.startswith("btn_") for b in at.button)


@pytest.mark.parametrize("path", [
    None, "views/national_trends.py", "views/falling_behind.py", "views/what_drives.py",
    "views/state_profiles.py", "views/where_you_stand.py",
])
def test_no_page_shows_data_as_of_footer(path):
    at = run_page(path)
    assert not any("Refresh with" in c.value for c in at.caption)
