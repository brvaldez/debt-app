# Household debt: record high, real crisis?

A Streamlit app that asks whether record US household debt is actually a problem. It answers four
questions with public data, then lets you enter your own debts and get a payoff plan.

Final project for Programming for Data Science (Applied Data Science MS, New College of Florida).

| Page | Question | Method |
|---|---|---|
| Home | The story at a glance | Headline numbers and four summary charts |
| 1. National trends | How heavy is the debt? | Debt in dollars vs. inflation-adjusted dollars, debt against income, share of income spent on payments |
| 2. Falling behind | Are more people falling behind? | Delinquency by debt type, outlier flags, two card measures that disagree, correlations |
| 3. What drives it | What moves with card delinquency? | OLS regression with Newey-West errors, a lag slider, and a robustness check on quarterly changes |
| 4. State profiles | Which states are stretched? | K-Means on eight standardized features, elbow and silhouette diagnostics |
| Where do you stand? | What should I do about my own debt? | Month-by-month payoff simulation, peer percentiles, LLM-written plan |

## Run it

Python 3.13 was used. From the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. It reads saved data files, so it needs no API key and no
network to show every chart. Two things use the internet when it is available:

- The fonts (DM Sans, Manrope) load from Google Fonts. Offline, the browser falls back to a system font.
- The written payoff plan on "Where do you stand?" calls Groq. Without a key or a connection, the app
  shows a built-in template with the same numbers.

## API keys

Keys are optional for running the app and required only for the two scripts below.

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Then fill in `.streamlit/secrets.toml`:

- `FRED_API_KEY`: free from https://fred.stlouisfed.org/docs/api/api_key.html. Used by `scripts/fetch_data.py`.
- `GROQ_API_KEY`: free from https://console.groq.com. Used for the written payoff plan and by
  `scripts/name_clusters.py`.

`secrets.toml` is git-ignored. Never commit it.

## Data

| Source | What the app uses | Period | How it gets here |
|---|---|---|---|
| FRED API (St. Louis Fed) | 10 series: `TDSP`, `CDSP`, `DRCCLACBS`, `TERMCBCCALLNS`, `UNRATE`, `FEDFUNDS`, `CPIAUCSL`, `DSPI`, `POPTHM`, `REVOLSL` | Monthly or quarterly, through 2026 | `scripts/fetch_data.py` calls the API and saves one CSV per series in `data/raw/fred/` |
| NY Fed Household Debt and Credit Report | Debt balance by type (Page 3 Data) and share of balance 90+ days late by type (Page 12 Data) | Quarterly, 2003Q1 to 2026Q2 | Direct download to `data/raw/nyfed/hhd_c_report_2026q2.xlsx` |
| NY Fed state-level file | Debt per person with a credit report, and share 90+ days late, for each state | Q4 snapshot per year, 2003 to 2025 | Direct download to `data/raw/nyfed/area_report_by_year.xlsx` |
| Survey of Consumer Finances 2025 (Federal Reserve Board) | Income, debt, card balance and late-payment fields for 4,360 households (21,800 rows: 5 implicates each) | 2025 | Downloaded, then trimmed to 14 columns in `data/processed/scf2025_trim.csv` |

The sources end at different dates, so each page footer states them separately.

To refresh everything:

```bash
python scripts/fetch_data.py
```

The NY Fed national file name contains its quarter. To move to a newer report, change `NYFED_FILES` in
`scripts/fetch_data.py` and `NYFED_NATIONAL` in `debtapp/data.py`.

Monthly FRED series are averaged to quarters. A quarter with fewer than three months of data is left
blank instead of being reported from a partial average.

## How the LLM is used

1. **State group names (Question 4).** K-Means makes the groups. `scripts/name_clusters.py` asks Groq
   once for a short label per group, for every data year and every k from 2 to 8, and saves the answers
   in `data/llm_cache/`. The page reads those files and never calls Groq.

   ```bash
   python scripts/name_clusters.py
   ```

2. **Payoff plan ("Where do you stand?").** Python computes everything: both payoff methods, the
   month each debt is gone, total interest, and the effect of paying $100 more. Groq only writes the
   explanation from those numbers. Before the text is shown, the app checks every number in it against
   the numbers it computed, by value and by unit (dollars, percent, time). A draft with any other number
   is rejected and retried once; if that fails, the app shows its own template. The check covers numbers
   only, not the wording around them, so the two plan cards above the text are the reference.

Privacy: pressing the button sends the numbers you typed (no name) to Groq. Nothing you type is saved
to disk.

## Project layout

```
app.py                  entry point and page list
views/                  one file per page
debtapp/
  config.py             paths, FRED series list, secret lookup
  fred.py               FRED API client with CSV cache
  nyfed.py, scf.py      loaders for the NY Fed and SCF files
  data.py               cached loaders the pages call
  cleaning.py           quarterly resampling, missing-value report, outlier flags
  analysis.py           growth, peaks, indexing, inflation adjustment, correlations
  regression.py         OLS with Newey-West errors, robustness checks
  clustering.py         K-Means, elbow and silhouette, group history
  plan.py               payoff simulation (avalanche, snowball, minimums only)
  advice.py             facts for the plan, number check, template
  llm.py                Groq client, prompts, saved answers
  theme.py, ui.py       Plotly template and shared Streamlit components
scripts/                fetch_data.py, name_clusters.py
data/                   saved raw files, trimmed SCF extract, saved group names
tests/                  pytest suite
```

## Tests

```bash
python -m pytest -q
```

The suite runs without network access or API keys. It covers the calculations (payoff simulation,
percentiles, regression, clustering, cleaning), the number check on LLM text, the saved data files, and a
smoke test of every page.

## Limits

- The regression describes how series moved together. Its R squared in levels is inflated because the
  series trend together; the page reports the fit on quarterly changes next to it.
- The state groups are weakly separated (low silhouette scores for every k), so treat them as a
  description, not a classification. The default of four groups is a judgment call.
- The payoff simulation holds minimum payments fixed. Real card minimums shrink as the balance falls.
- SCF card balances are balances carried after the last payment, which differs from a statement balance.
- Educational project using public data. Not financial advice.
