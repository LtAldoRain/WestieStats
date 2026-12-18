# Westie Stats

West Coast Swing judging results: judge profiles, event results, judge pairs, dancer stats and side-by-side dataset comparisons,
read from the `event-results-prod.wcs_results` BigQuery dataset. The data is collected and
uploaded by the WCS_Data_Scraping pipeline.

## Credentials

The app needs a Google service account that can read the dataset (BigQuery Data Viewer and
BigQuery Job User). Also give it BigQuery Read Session User: the app copies the tables it needs
into a local DuckDB file when it starts (and again after each upload), and that role lets it use the
fast BigQuery Storage Read API for the copy (about 15 seconds instead of over a minute).

- **Streamlit Community Cloud:** paste the key into the app's Settings → Secrets as a
  `[gcp_service_account]` table. See `.streamlit/secrets.toml.example`.
- **Locally:** copy that example to `.streamlit/secrets.toml` and fill it in (it is ignored by
  git), or keep the WCS_Data_Scraping folder, with its key file, next to this one.

Never commit a key file or `secrets.toml`.

## Judge pages: Google sign-in

Judge data is private. Judge Profile and Judge Pairs ask viewers to sign in with Google, and
show nothing until they do. Admins see every judge. Each viewer sees only the judges listed for
their email: those judges' profiles and pairs, including the names of the judges they were paired
with. Everyone else sees "doesn't have access". The emails live only in the secrets, never in
this repository.

1. In Google Cloud (project `event-results-prod`), open APIs & Services → OAuth consent screen
   and set it up (External, with your email as support contact). Then Credentials → Create
   credentials → OAuth client ID → Web application, with these authorized redirect URIs:
   `https://westiestats.streamlit.app/oauth2callback` and, for running locally,
   `http://localhost:8501/oauth2callback`.
2. Add `[auth]` to the secrets with that client's ID and secret, the redirect URI, a long random
   `cookie_secret`, and Google's `server_metadata_url`. On Streamlit Cloud that's Settings →
   Secrets; locally `.streamlit/secrets.toml` (use the localhost redirect URI there).
3. Add `[judge_access]`: `admins` is a list of emails, and `[judge_access.viewers]` maps each
   email to the judges it may see. See `.streamlit/secrets.toml.example`.

Without `[auth]` the judge pages stay locked for everyone. Editing `[judge_access]` changes who
sees what without a redeploy (a viewer may need to reload the page).

## Run it on your own machine

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

or, with uv: `uv sync` then `uv run streamlit run streamlit_app.py`.

## Error intervals

Confidence intervals (90, 95 and 99%) for how far judges' marks are from the result, by several methods,
because the distances aren't normally distributed and marks in the same final aren't independent. They appear on
Judge Profile (with filters and a ranking against other judges), Compare (datasets A and B side by side) and,
as lighter context, Round Summary. About the Stats explains every stat. The math is in
`judge_intervals.py`; `tests/` checks it (`python -m pytest tests`).

- `analysis/coverage_simulation.py` simulates finals with a known truth and reports how often each method's
  interval covers it (`coverage_results.csv` holds a 500-run result). Rerun it after changing a method.
- `sql/judge_error_intervals.sql` computes per-judge intervals in the BigQuery console, including a round-level
  Poisson bootstrap.
