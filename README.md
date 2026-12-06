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

## Run it on your own machine

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

or, with uv: `uv sync` then `uv run streamlit run streamlit_app.py`.
