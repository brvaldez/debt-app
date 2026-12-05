# US household debt, 2003 to 2026

A Streamlit app that explores US household debt with public data. It covers four questions, then lets
you enter your own debts and compare payoff plans.

Final project for Programming for Data Science, Applied Data Science MS, New College of Florida.
Individual project by Bruno Valdez.

| Page | What it shows |
|---|---|
| Home | Main numbers and four summary charts |
| 1. National trends | Debt in dollars, after inflation and against income |
| 2. Falling behind | Late payments by type of debt, outliers and correlations |
| 3. What moves with it | A regression of card delinquency on rates, unemployment and payments / income |
| 4. State profiles | K-Means groups of states, with a map |
| Where do you stand? | Your payoff plans, a plan written by an LLM, and how you compare with your age group |

**Built with:** Python, Streamlit, pandas, Plotly, statsmodels, scikit-learn and the Groq API.

**Report and slides:** [US household debt report.pdf](US%20household%20debt%20report.pdf) and
[US household debt slides.pptx](US%20household%20debt%20slides.pptx).

## Run the app

You need Python 3.13 and an internet connection. The data files are included.

```bash
git clone https://github.com/brvaldez/debt-app.git
cd debt-app
python3.13 -m venv .venv         # Windows: py -3.13 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Add your keys to `.streamlit/secrets.toml`, then start the app and open the URL it shows:

```bash
python -m streamlit run app.py
```

| Key | Used for | Get it at |
|---|---|---|
| `GROQ_API_KEY` | The written payoff plan and the state group names | https://console.groq.com |
| `FRED_API_KEY` | Updating the data | https://fred.stlouisfed.org/docs/api/api_key.html |

Git ignores `secrets.toml`. Never commit it.

## Data

| Source | Data | Format | Saved in |
|---|---|---|---|
| [FRED API](https://fred.stlouisfed.org/docs/api/fred/series_observations.html), St. Louis Fed | 10 series, such as card rates, unemployment, income and prices | JSON, saved as one CSV per series | `data/raw/fred/` |
| [NY Fed Household Debt and Credit](https://www.newyorkfed.org/microeconomics/hhdc), national | Debt and the share 90+ days late by type, quarterly, 2003Q1 to 2026Q2 | Excel | `data/raw/nyfed/` |
| NY Fed Household Debt and Credit, by state | Debt per person and the share 90+ days late, Q4 of each year, 2003 to 2025 | Excel | `data/raw/nyfed/` |
| [Survey of Consumer Finances](https://www.federalreserve.gov/econres/scfindex.htm) 2025 | Age, income, debts and late payments for 4,360 households | CSV in a ZIP, cut to 14 columns | `data/processed/` |

The files were downloaded on 2026-11-13. To update them, add your FRED key and run
`python scripts/fetch_data.py`.

The FRED API returns a JSON list of observations, each with a `date` and `value`. The survey file has
five rows per household, because missing answers are estimated five times. The app uses the survey
weights, so each household counts once.

## Methods

- **Cleaning:** monthly FRED series are averaged by quarter. Outliers (changes over 3 standard
  deviations) are flagged, not deleted. Pages 1 and 2 show descriptive statistics, gaps and outliers.
- **Correlation:** shown in levels and quarterly changes, because series that trend together can look
  related.
- **Regression:** OLS with Newey-West errors. With the default settings, R squared is 0.88 in levels but
  0.26 on quarterly changes, so the model describes past movement and does not show cause.
- **K-Means:** groups states on eight standardized measures of debt and late payments. In 2025, the
  silhouette scores are 0.21 to 0.27, so the groups are not clearly separated.
- **Payoff plans:** Python simulates avalanche, snowball, minimums only and $100 more a month, month by
  month.

## LLM

The app uses `openai/gpt-oss-120b` through the Groq API. Python does all the calculations.

1. **State group names:** `scripts/name_clusters.py` asks Groq to name each K-Means group and saves the
   names in `data/llm_cache/`.
2. **Payoff plan:** Groq writes the plan from the numbers Python calculates. The app checks every number
   Groq writes. If one does not match, it asks again once, then shows a built-in template.

The app sends Groq your figures, age group, state and debt labels. It does not save what you enter.

## Code and tests

- `app.py` starts the app, and `views/` has one file per page.
- `debtapp/` has the data loading, analysis, models and Groq code.
- `scripts/` downloads the data and names the state groups.

Run the 132 tests with `python -m pytest -q`. They do not call FRED or Groq.

## Limits

- The regression and correlations show how series moved together, not cause.
- Missed federal student loan payments were not reported from 2020Q2 to 2024Q4.
- The payoff plans keep minimum payments and rates fixed.
- This is an educational project, not financial advice.
