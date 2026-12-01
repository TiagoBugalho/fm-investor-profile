# Investor profile: core + satellite strategy (Financial Modeling, Nova SBE)

**▶ App:** `https://fm-investor-profile-di.streamlit.app/` (Streamlit Community Cloud)
**📓 Backtest notebook:** [`Projeto_FM_notebook.ipynb`](Projeto_FM_notebook.ipynb)

Open-source Streamlit app that accompanies our Financial Modeling project. The user answers a 10-question
questionnaire, the app suggests a risk profile (conservative, moderate or aggressive), the user accepts it or picks
another one, and then sees how that profile's portfolio would have performed since 2011 against its benchmark.

## What the app shows

- **Questionnaire and suggested profile.** Each answer scores 1 to 4 points (in questions 6 and 7, safe option = 1 and
  risky option = 4). A total of 10-19 = conservative, 20-30 = moderate, 31-40 = aggressive. The final decision is
  always the user's. The questions are in [`risk_questionnaire.md`](risk_questionnaire.md).
- **Historical performance:** value of €1 invested, against the profile's benchmark (30/70, 60/40 or 80/20 of SPY/AGG)
  and the S&P 500 TR; drawdown and calendar-year returns.
- **Statistics:** annual return and volatility, Sharpe ratio, information ratio, alpha, beta, maximum drawdown and
  turnover, for 2011-2026, 2011-2018 and 2019-2026, with the fixed satellite (base case) or the adaptive one.
- **Current allocation:** core by ETF, satellite (and the stocks it holds) and T-bills, plus how the weights changed
  over time.
- **"What if I had invested?" simulator:** pick an amount and a starting month (from the start of the backtest to the
  last month with data) and the app shows what it would be worth today with the profile's strategy and with the
  benchmark, in € and in %, with a chart of the path. It only uses the historical returns in `data/returns.csv`,
  with no costs or taxes.
- **Comparison of the three profiles.**

## The strategy in brief

- **Core:** 8 ETFs (US, European and emerging-market equities, US real estate; Treasuries and corporate bonds; gold;
  commodities). Every month, the Markowitz tangency portfolio estimated on the previous 60 months (shrunk means,
  max 40% per ETF).
- **Profile:** each profile mixes the tangency portfolio with T-bills up to its benchmark's volatility (capital market
  line); the moderate profile can lever up to 1.2× and the aggressive one up to 1.5×.
- **Satellite (5%, 10%, 20%):** the 10 S&P 600 small caps with the strongest 6-1 momentum.

Details, formulas and limitations are in the notebook.

## How it works

The app **does not download data or run the backtest**: it reads the results that the notebook exports (section F.4)
to the `data/` folder. The metrics are computed in the app with the same formulas as the notebook (section E.3).

```
app.py                       # the app
requirements.txt             # dependencies
.streamlit/config.toml       # dark theme
data/                        # results exported by the notebook (section F.4)
  returns.csv                #   monthly log returns: strategies, benchmarks, S&P 500 TR, rf
  turnover.csv               #   monthly turnover of each strategy
  weights_history.csv        #   weights of the total portfolio in each month
  allocation.csv             #   proposed allocation for the month after the data ends
  meta.json                  #   dates, satellite stocks; "synthetic": true/false
tools/
  notebook_export_cell.py    # copy of notebook cell F.4
  make_synthetic_data.py     # generates SYNTHETIC test data in the same format
risk_questionnaire.md        # the 10 questions and the scoring
Projeto_FM_notebook.ipynb    # the backtest (add the final version)
LICENSE                      # MIT
```

All data used is public (Yahoo Finance, FRED and the iShares IJR holdings list). The repository contains no keys,
passwords or personal data.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

It opens at http://localhost:8501. Works with Streamlit 1.32 or newer (Anaconda included; if you get an error,
upgrade with `pip install -U streamlit plotly`).

## Update the data

1. Open the notebook in Google Colab and click *Runtime → Run all*.
2. Section **F.4** downloads `app_data.zip` (if the browser blocks it, it is in Colab's file panel).
3. Unzip it and copy the 5 files into `data/`, replacing the current ones.
4. Check that `data/meta.json` says `"synthetic": false`; the orange warning at the top of the app disappears.

---

## For the group: publishing and submitting (delete this section at the end if you like)

**1. Real data.** As long as `data/meta.json` says `"synthetic": true`, the app shows the test-data warning.
First do "Update the data" (above) and copy the final notebook into this folder.

**2. Public GitHub repository.**
1. At https://github.com/new: a name such as `fm-investor-profile`; **Public**; no README; *Create repository*.
2. Upload the whole folder in one of two ways:
   - **Browser:** *uploading an existing file*, then drag **the contents** of the folder (including `.streamlit`,
     `data`, `tools`, `LICENSE`, `.gitignore`); *Commit changes*. On a Mac the `.streamlit` folder is hidden: in
     Finder, `Cmd + Shift + .` shows it. Check that `.streamlit/config.toml` appears in the repository.
   - **Terminal:**
     ```bash
     cd app-folder
     git init -b main
     git add .
     git commit -m "Investor profile Streamlit app"
     git remote add origin https://github.com/<username>/fm-investor-profile.git
     git push -u origin main
     ```

**3. Deploy on Streamlit Community Cloud (free).**
1. https://share.streamlit.io → **Continue with GitHub** → authorise.
2. *Create app* → *Deploy a public app from GitHub*.
3. **Repository** `<username>/fm-investor-profile`, **Branch** `main`, **Main file path** `app.py`,
   **App URL** for example `fm-investor-profile`.
4. *Advanced settings* → Python 3.12 (no secrets needed). *Deploy*. It takes 1-3 minutes.
5. Every `git push` updates the app automatically.

**4. Before submitting.**
- Open both links in a **private/incognito window**: the repository must be public and the app visible to everyone
  (*Settings → Sharing → "This app is public"*).
- Go through the questionnaire to the end and check that the synthetic-data warning does not appear.
- Put both URLs in the prospectus, in the notebook (first cell) and at the top of this README (`FILL_IN_APP_URL`).
- Free apps go to sleep after a few days without visits: open the app the day before grading and, if asked,
  click *Yes, get this app back up*.

---

Past performance does not guarantee future results. This is an academic project, not financial advice.
[MIT](LICENSE) licence.
