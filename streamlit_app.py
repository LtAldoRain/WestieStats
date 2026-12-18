"""WCS judging results, from BigQuery (event-results-prod.wcs_results).

Local:   streamlit run streamlit_app.py
         (uses .streamlit/secrets.toml, or the key file in the WCS_Data_Scraping folder beside this one)
Hosted:  Streamlit Community Cloud. Paste the service account key into the app's
         Settings -> Secrets as a [gcp_service_account] table (see .streamlit/secrets.toml.example).

Import mode: the first visit copies the tables the app reads from BigQuery into a local DuckDB file,
and every page queries that copy (milliseconds, not a BigQuery round trip each). The copy is made
again only after an upload changes the dataset. raw_results is read from BigQuery one round at a time.
"""
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from html import escape
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

import altair as alt
import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import streamlit as st
from google.api_core.exceptions import PermissionDenied
from google.cloud import bigquery, bigquery_storage
from google.oauth2 import service_account

import judge_intervals

PROJECT = "event-results-prod"
DATASET = f"{PROJECT}.wcs_results"
# Used only when running locally without secrets
LOCAL_KEY = next((Path(__file__).resolve().parent.parent / "WCS_Data_Scraping").glob("event-results-prod-*.json"),
                 Path("no-local-key"))

st.set_page_config(page_title="WCS Judging Results", page_icon="💃", layout="wide")


# ---------------------------------------------------------------- data access

@st.cache_resource
def credentials():
    try:
        return service_account.Credentials.from_service_account_info(dict(st.secrets["gcp_service_account"]))
    except Exception:   # no secrets file, or no [gcp_service_account] in it
        if not LOCAL_KEY.exists():
            st.error("No BigQuery credentials. Add [gcp_service_account] to the app's secrets.")
            st.stop()
        return service_account.Credentials.from_service_account_file(str(LOCAL_KEY))


@st.cache_resource
def client():
    return bigquery.Client(credentials=credentials(), project=PROJECT)


# The tables copied into the local database, and what to copy. The load columns are left out.
def _all_but_load(table):
    return f"SELECT * EXCEPT (source_file, loaded_at) FROM `{{ds}}.{table}`"


IMPORTED = {
    **{name: _all_but_load(name) for name in ("round_rp", "round_yn", "judge_rp", "judge_yn", "dancer_rp",
                                               "judge_pairs")},
    **{name: f"SELECT * FROM `{{ds}}.{name}`" for name in ("judges", "events", "divisions", "rounds")},
    "dancer_rounds": "SELECT * EXCEPT (location, bib, source_file, loaded_at) FROM `{ds}.dancer_rounds`",
    # RP/RW marks only: callback marks are read from BigQuery one round at a time (raw_results_table)
    "judge_marks": """SELECT full_code, scoring, entry_no, judge_no, judge_id, mark, distance FROM `{ds}.judge_marks`
                      WHERE scoring != 'YN'""",
    # What a round's RP/RW distances are a percent of (as in upload_results.py): the number of
    # entries for RP, the highest minus the lowest score any judge gave for RW
    "round_scale": """
        SELECT r.full_code, IF(r.scoring = 'RW', s.score_range, r.size) AS scale
        FROM `{ds}.round_rp` r
        LEFT JOIN (SELECT full_code, MAX(mark) - MIN(mark) AS score_range FROM `{ds}.judge_marks`
                   WHERE scoring = 'RW' GROUP BY full_code) s USING (full_code)""",
}
STAT_COLUMNS = ("mean", "sd", "max", "min", "q1", "q3", "median")
# The _pct versions, made locally the same way as the BigQuery _pct views
PERCENT_OF = {"dancer_rp": STAT_COLUMNS, "judge_rp": STAT_COLUMNS, "round_rp": STAT_COLUMNS,
              "judge_pairs": STAT_COLUMNS, "judge_marks": ("distance",), "dancer_rounds": STAT_COLUMNS}


def percent_view(name, columns):
    replaced = ", ".join(f"100 * t.{c} / NULLIF(s.scale, 0) AS {c}" for c in columns)
    if name == "dancer_rounds":   # keeps its callback rows, which have no scale
        join, where = "LEFT JOIN", "WHERE t.scoring = 'YN' OR s.scale IS NOT NULL"
    else:
        join, where = "JOIN", ""
    return (f"CREATE VIEW {name}_pct AS SELECT t.* REPLACE ({replaced}), s.scale "
            f"FROM {name} t {join} round_scale s USING (full_code) {where}")


@st.cache_data(ttl=600, show_spinner=False)
def data_version():
    """When the dataset last changed. Checked every 10 minutes; a new value makes a fresh copy."""
    return str(client().query(f"SELECT MAX(last_modified_time) FROM `{DATASET}.__TABLES__`")
               .to_dataframe(create_bqstorage_client=False).iloc[0, 0])


@st.cache_resource(max_entries=1, show_spinner="Loading the latest results (a few seconds after each update)…")
def database(version):
    """A local DuckDB copy of the IMPORTED tables, kept on disk so it uses little memory."""
    folder = Path(tempfile.gettempdir())
    for old in folder.glob("westiestats-*.duckdb*"):
        try:
            old.unlink()
        except OSError:       # still open somewhere
            pass
    path = folder / ("westiestats-" + re.sub(r"\W", "", version) + ".duckdb")
    db = duckdb.connect(str(path))
    db.execute("SET memory_limit = '400MB'")
    reader = bigquery_storage.BigQueryReadClient(credentials=credentials())

    def fetch(name):
        job = client().query(IMPORTED[name].replace("{ds}", DATASET))
        try:      # the Storage Read API is much faster, but needs the BigQuery Read Session User role
            return name, job.to_arrow(bqstorage_client=reader)
        except PermissionDenied:
            return name, job.to_arrow(create_bqstorage_client=False)

    with ThreadPoolExecutor(6) as pool:
        for job in as_completed([pool.submit(fetch, name) for name in IMPORTED]):
            name, data = job.result()
            db.register("incoming", data)
            db.execute(f"CREATE TABLE {name} AS SELECT * FROM incoming")
            db.unregister("incoming")
            del data
    for name, columns in PERCENT_OF.items():
        db.execute(percent_view(name, columns))
    return db


# DuckDB gives some numbers types pandas handles badly (SUM of integers is a 128-bit decimal);
# turn them into the types BigQuery gave, with nullable integers and booleans
def frame(table):
    for i, field in enumerate(table.schema):
        if pa.types.is_decimal(field.type) and field.type.scale == 0:
            table = table.set_column(i, field.name, table.column(i).cast(pa.int64()))
        elif pa.types.is_decimal(field.type) or pa.types.is_floating(field.type) and field.type != pa.float64():
            table = table.set_column(i, field.name, table.column(i).cast(pa.float64()))
        elif pa.types.is_integer(field.type) and field.type != pa.int64():
            table = table.set_column(i, field.name, table.column(i).cast(pa.int64(), safe=False))
    return table.to_pandas(types_mapper={pa.int64(): pd.Int64Dtype(), pa.bool_(): pd.BooleanDtype()}.get)


def query(sql, **params):
    """Run a query on the local copy. Params become $name parameters (ints, strings, or tuples of strings)."""
    return local_query(sql, data_version(), **params)


@st.cache_data(max_entries=500, show_spinner=False)
def local_query(sql, version, **params):
    cursor = database(version).cursor()   # one cursor per call: pages run in several threads
    try:
        values = {k: list(v) if isinstance(v, tuple) else v for k, v in params.items()}
        return frame(cursor.sql(sql, params=values or None).to_arrow_table())
    finally:
        cursor.close()


@st.cache_data(ttl=3600, show_spinner="Loading from BigQuery…")
def bigquery_query(sql, **params):
    """Run a query on BigQuery itself, for the tables too big to copy. Params become @name parameters."""
    kinds = {int: "INT64", str: "STRING"}
    config = bigquery.QueryJobConfig(query_parameters=[
        bigquery.ScalarQueryParameter(name, kinds[type(value)], value) for name, value in params.items()])
    return client().query(sql.replace("{ds}", DATASET), job_config=config).to_dataframe(create_bqstorage_client=False)


# Every result table with names joined in (the tables store IDs)
NAMES = """
  LEFT JOIN events e USING (event_id)
  LEFT JOIN divisions d USING (division_id)
  LEFT JOIN rounds ro USING (round_id)
"""


# RP/RW distances are shown as a percent of the round unless the sidebar switch is turned off. The _pct
# views hold the same columns with every distance divided by the round's scale, times 100: the number of
# entries for RP, the highest minus the lowest score any judge gave for RW.
PCT_KEY = "percent_stats"


def percent():
    return bool(st.session_state.get(PCT_KEY, True))


def t(name):
    """The table to read RP/RW distances from: dancer_rp, or dancer_rp_pct when showing percents."""
    return f"{name}_pct" if percent() else name


def unit(scoring):
    if percent():
        return "% of the entries" if scoring == "RP" else "% of the round's score range"
    return "places" if scoring == "RP" else "points"


def num(value):
    """A distance as text: 1.23, or 10.3% when showing percents."""
    return f"{value:.1f}%" if percent() else f"{value:.2f}"


def round_label(df):
    """JJ NO L PRELIM -> a readable label for tables."""
    role = df["role"].fillna("")
    return (df["comp_type"] + " " + df["division"].fillna("?") + " " + role + " " + df["round"].fillna("?")).str.replace("  ", " ")


ROUND_PAGE = "Round Summary"


def app_url():
    """The app's address without any ?query, so links work locally and on Streamlit Cloud."""
    try:
        url = urlsplit(st.context.url)
        path = url.path.split("/~/")[0].rstrip("/") + "/"   # Cloud serves the app under /~/+/
        return f"{url.scheme}://{url.netloc}{path}"
    except Exception:
        return "./"


def round_link(code):
    return f"{app_url()}?page={quote(ROUND_PAGE)}&code={quote(code)}" if isinstance(code, str) else None


# Shows the FullCode as the link text; clicking opens that round's summary in a new tab
LINK_COLUMN = st.column_config.LinkColumn(display_text=r"code=([^&]+)", help="Open this round's summary.")


def with_links(df, column="full_code"):
    """Turn a FullCode column into links to the Round summary page."""
    if column not in df.columns:
        return df
    start = f"{app_url()}?page={quote(ROUND_PAGE)}&code="   # the same for every row, so work it out once
    links = {code: start + quote(code) for code in df[column].dropna().unique() if isinstance(code, str)}
    return df.assign(**{column: df[column].map(links)})


# ---------------------------------------------------------------- pages

def overview():
    st.header("Overview")
    totals = query("""
        SELECT
          (SELECT COUNT(DISTINCT CONCAT(event_id, '-', year)) FROM round_rp) AS events,
          (SELECT COUNT(DISTINCT judge_id) FROM judge_rp) AS judges,
          (SELECT COUNT(*) FROM round_rp) + (SELECT COUNT(*) FROM round_yn) AS rounds,
          (SELECT COUNT(*) FROM dancer_rp) AS finalists
    """).iloc[0]
    cols = st.columns(4)
    metrics = [("Events", totals.events, "Events with at least one RP or RW final. Each year of an event "
                                         "counts once."),
               ("Judges", totals.judges, "Different judges who marked at least one RP or RW round."),
               ("Rounds Scored", totals.rounds, "Every round with judges' marks: RP, RW and YN, prelims "
                                                "through finals."),
               ("Finalist Placements", totals.finalists, "Placed entries in RP and RW rounds: one per couple "
                                                          "per round.")]
    for col, (label, value, help_text) in zip(cols, metrics):
        col.metric(label, f"{int(value):,}", help=help_text)

    by_year = query("""
        SELECT year, COUNT(DISTINCT event_id) AS events, COUNT(*) AS finals,
               ROUND(AVG(mean), 2) AS avg_distance
        FROM %s WHERE scoring = 'RP' GROUP BY year ORDER BY year
    """ % t("round_rp"))
    left, right = st.columns(2)
    chart = readable(by_year.assign(year=by_year.year.astype(str)))
    left.subheader("Events per Year", help="Events with at least one RP final that year.")
    vbar_chart(left, chart, "Year", "Events")
    right.subheader("Average Judge Distance from Final Placement" + (" (% of Entries)" if percent() else ""),
                    help="For every RP round that year: the average distance between each judge's placement "
                         f"and the final placement, in {unit('RP')}. The line is the average over those rounds.")
    right.caption("Lower means the judges agreed more with the final results.")
    line_chart(right, chart, "Year", "Avg Distance")

    callbacks = query("""
        SELECT year, ROUND(100 * SUM(correct) / SUM(total), 1) AS percent_correct
        FROM round_yn GROUP BY year ORDER BY year
    """)
    st.subheader("Callback Accuracy by Year",
                 help="All the yes marks given in YN rounds that year, and the share of them that went to "
                      "dancers who advanced.")
    st.caption("Share of judges' yes marks given to dancers who advanced.")
    line_chart(st, readable(callbacks.assign(year=callbacks.year.astype(str))), "Year", "Callback Accuracy")


# Judge pages: who may see which judges, from the app's secrets (see README.md). Example:
#   [judge_access]
#   admins = ["me@example.com"]                    # every judge
#   [judge_access.viewers]
#   "someone@example.com" = ["Jesse Lopez"]        # only these judges
ALL_JUDGES = "all"


def same_name(name):
    """Judge names compared without case or extra spaces: 'Jesse  lopez' matches 'JESSE LOPEZ'."""
    return " ".join(str(name).split()).lower()


def auth_ready():
    """True if Google sign-in is set up in the secrets ([auth])."""
    try:
        return "auth" in st.secrets
    except Exception:   # no secrets file at all
        return False


def viewer_access():
    """Which judges the viewer may see, without showing anything.

    Returns (access, problem). access is ALL_JUDGES, a set of names (see same_name), or None; when it is
    None, problem says why: "no_auth", "signed_out", "unverified" or "not_listed".
    """
    if not auth_ready():
        return None, "no_auth"
    if not st.user.is_logged_in:
        return None, "signed_out"
    if st.user.get("email_verified") is False:
        return None, "unverified"
    email = viewer_email()
    try:
        settings = st.secrets.get("judge_access", {})
        admins = {str(e).strip().lower() for e in settings.get("admins", [])}
        viewers = {str(e).strip().lower(): judges for e, judges in settings.get("viewers", {}).items()}
    except Exception:
        admins, viewers = set(), {}
    if email and email in admins:
        return ALL_JUDGES, None
    names = viewers.get(email) if email else None
    if not names:
        return None, "not_listed"
    return {same_name(n) for n in ([names] if isinstance(names, str) else names)}, None


def viewer_email():
    return str(st.user.get("email") or "").strip().lower()


def signed_in_sidebar():
    """Who's signed in, and a Sign out button, in the sidebar."""
    if auth_ready() and st.user.is_logged_in:
        st.sidebar.caption(f"Signed in as {viewer_email() or 'an account with no email'}")
        st.sidebar.button("Sign out", width="stretch", on_click=st.logout)


ACCESS_CONTACT = ("To get access to judge results, contact westie.stats@gmail.com "
                  "or the Westie Stats page on Facebook.")


def judge_access():
    """viewer_access() for the judge pages: shows the sign-in button or the reason there's no access.

    Nothing about the judges is read before this returns.
    """
    access, problem = viewer_access()
    signed_in_sidebar()
    if problem == "no_auth":
        st.info("This page is private, and sign-in hasn't been set up for it yet.")
    elif problem == "signed_out":
        st.info("Judge data is private. Sign in with the Google account you were given access with.")
        st.button("Sign in with Google", type="primary", on_click=st.login)
        st.caption(ACCESS_CONTACT)
    elif problem == "unverified":
        st.warning("Google hasn't verified this account's email address, so it can't be given access.")
    elif problem == "not_listed":
        st.warning(f"{viewer_email() or 'This account'} doesn't have access to judge data. {ACCESS_CONTACT}")
    return access


def allowed(judges, access):
    """Only the rows of a judges table (with a name column) that the viewer may see."""
    return judges if access == ALL_JUDGES else judges[judges.name.map(same_name).isin(access)]


def judge_profile():
    st.header("Judge Profile")
    access = judge_access()
    if access is None:
        return
    judges = allowed(query("""
        SELECT j.judge_id, j.name, COUNT(*) AS rounds
        FROM (SELECT judge_id FROM judge_rp UNION ALL SELECT judge_id FROM judge_yn)
        JOIN judges j USING (judge_id)
        WHERE NOT STARTS_WITH(j.name, 'JUDGE ')
        GROUP BY 1, 2 ORDER BY name
    """), access)
    if judges.empty:
        st.warning("None of the judges on your access list have results yet. Check the names are spelled "
                   "as they are on the results sheets.")
        return
    choice = st.selectbox("Judge", judges.name, index=None, placeholder="Type a name…")
    if not choice:
        st.info("Pick a judge to see their record.")
        return
    judge_id = int(judges.loc[judges.name == choice, "judge_id"].iloc[0])

    finals = query(f"""
        SELECT r.year, e.name AS event, r.comp_type, d.code AS division, r.role, ro.name AS round,
               r.scoring, r.size, r.mean, r.q1, r.q3, r.q3 - r.q1 AS iqr, r.min, r.max, r.full_code
        FROM {t("judge_rp")} r {NAMES}
        WHERE r.judge_id = $judge ORDER BY r.year DESC, event
    """, judge=judge_id)
    callbacks = query(f"""
        SELECT r.year, e.name AS event, r.comp_type, d.code AS division, r.role, ro.name AS round,
               r.correct, r.total, r.percent_correct, r.size, r.full_code
        FROM judge_yn r {NAMES}
        WHERE r.judge_id = $judge ORDER BY r.year DESC, event
    """, judge=judge_id)
    overall = query(f"""
        SELECT (SELECT AVG(mean) FROM {t("judge_rp")} WHERE scoring = 'RP') AS rp,
               (SELECT 100 * SUM(correct) / SUM(total) FROM judge_yn) AS yn
    """).iloc[0]
    by_year_rp = query(f"""SELECT year, AVG(mean) AS v FROM {t("judge_rp")} WHERE scoring = 'RP' GROUP BY year""")
    by_year_yn = query("SELECT year, 100 * SUM(correct) / SUM(total) AS v FROM judge_yn GROUP BY year")
    label = choice.title()

    rp = finals[finals.scoring == "RP"]
    cols = st.columns(4)
    cols[0].metric("Events Judged", pd.concat([finals, callbacks])[["event", "year"]].drop_duplicates().shape[0],
                   help="Events where they marked at least one round. Each year of an event counts once.")
    cols[1].metric("Rounds Judged", len(finals) + len(callbacks),
                   help="Every round they marked: RP, RW and YN.")
    if not rp.empty:
        gap = rp['mean'].mean() - overall.rp
        cols[2].metric("Avg Distance from Final", num(rp['mean'].mean()),
                       f"{'+' if gap >= 0 else '-'}{num(abs(gap))} vs all judges", delta_color="inverse",
                       help=f"Average gap between this judge's placement and the final placement, in {unit('RP')}, "
                            "over their RP rounds. Lower is closer. The change compares them with the average of "
                            "every judge's RP rounds; green means closer than average.")
    if callbacks.total.sum():
        pct = 100 * callbacks.correct.sum() / callbacks.total.sum()
        cols[3].metric("Callback Accuracy", f"{pct:.1f}%", f"{pct - overall.yn:+.1f} vs all judges",
                       help="Share of this judge's yes marks, over all their YN rounds, that went to dancers "
                            "who advanced. The change compares them with every judge's marks together.")

    left, right = st.columns(2)
    if not rp.empty:
        trend = rp.groupby("year")["mean"].mean()
        left.subheader("Distance from Final, by Year",
                       help=f"Their average distance from the final placement in each year's RP rounds, in "
                            f"{unit('RP')}. Lower is closer. The dashed gray line is every judge's RP rounds "
                            "that year.")
        trend_chart(left, trend, by_year_rp.set_index("year").v, label, "Avg Distance")
    if not callbacks.empty:
        trend = callbacks.groupby("year")[["correct", "total"]].sum()
        right.subheader("Callback Accuracy, by Year",
                        help="The share of their yes marks each year that went to dancers who advanced. The dashed "
                             "gray line is every judge's yes marks that year.")
        trend_chart(right, 100 * trend.correct / trend.total, by_year_yn.set_index("year").v, label,
                    "Callback Accuracy (%)", fmt=".1f")

    st.subheader("Finals", help="Every RP and RW round they marked, newest first, with their distance from the "
                                "final result over that round's finalists: the mean, quartiles and range.")
    picked = None
    if not finals.empty:
        st.caption("Pick an event below to chart their marks in one of its rounds.")
    show_table(finals.assign(round=round_label(finals)).drop(columns=["comp_type", "division", "role"]))
    if not finals.empty:
        picked = pick_round(finals, "judge_pick")
    if picked is not None:
        row = finals.loc[picked].copy()
        row["round"] = round_label(finals.loc[[picked]]).iloc[0]
        judge_round_chart(row, judge_id, label)
    st.subheader("Callback Rounds", help="Every YN round they marked, newest first.")
    show_table(callbacks.assign(round=round_label(callbacks)).drop(columns=["comp_type", "division", "role"]),
               help_text={"Correct": "Their yes marks that went to dancers who advanced.",
                          "Total": "Their yes marks in the round.",
                          "Callback Accuracy": "Correct ÷ Total: the share of their yes marks that went to "
                                               "dancers who advanced."})
    st.divider()
    judge_error_section(judge_id, choice)


def event_results():
    st.header("Event Results")
    signed_in_sidebar()
    events = query("""
        SELECT DISTINCT r.year, r.event_id, e.name FROM round_rp r
        JOIN events e USING (event_id) ORDER BY year DESC, name
    """)
    left, right = st.columns([1, 3])
    year = left.selectbox("Year", sorted(events.year.unique(), reverse=True))
    options = events[events.year == year]
    name = right.selectbox("Event", options.name)
    event_id = int(options.loc[options.name == name, "event_id"].iloc[0])

    finals = query(f"""
        SELECT r.full_code, r.comp_type, d.code AS division, r.role, ro.name AS round, r.scoring,
               r.mean, r.median, r.max, r.num_judges, r.size, r.tier
        FROM {t("round_rp")} r {NAMES}
        WHERE r.event_id = $event AND r.year = $year ORDER BY r.comp_type, division
    """, event=event_id, year=int(year))
    callbacks = query(f"""
        SELECT r.full_code, r.comp_type, d.code AS division, r.role, ro.name AS round,
               r.correct, r.total, r.percent_correct, r.num_judges, r.size, r.tier
        FROM round_yn r {NAMES}
        WHERE r.event_id = $event AND r.year = $year ORDER BY r.comp_type, division, r.round_id
    """, event=event_id, year=int(year))

    st.subheader("Finals", help="Every RP and RW round at this event. The stats describe all the judges' marks "
                                "in the round.")
    st.caption("Average distance between each judge's placement and the final placement. Lower means more agreement.")
    show_table(finals.assign(round=round_label(finals)).drop(columns=["comp_type", "division", "role"]))
    st.subheader("Callback Rounds", help="Every YN round at this event, with all the judges' marks together.")
    show_table(callbacks.assign(round=round_label(callbacks)).drop(columns=["comp_type", "division", "role"]),
               help_text={"Correct": "Yes marks, from all the judges, that went to dancers who advanced.",
                          "Total": "All the judges' yes marks in the round."})

    # Each judge in one round: shown to everyone
    codes = finals.full_code.tolist() + callbacks.full_code.tolist()
    code = st.selectbox("Judges in One Round", codes, index=None, placeholder="Pick a round…",
                        help="Chart each judge in one round. RP/RW: each judge's average distance from the "
                             "results (shorter bars are closer). YN: each judge's callback accuracy (longer bars "
                             "agreed more with who advanced).")
    if code:
        table, value = ("judge_yn", "percent_correct") if code.endswith("-YN") else (t("judge_rp"), "mean")
        judges = query(f"""
            SELECT j.name AS judge, r.{value}, r.size FROM {table} r
            JOIN judges j USING (judge_id) WHERE r.full_code = $code ORDER BY r.{value}
        """, code=code)
        chart = readable(judges)
        hbar_chart(st, chart, "Judge", chart.columns[1])


def judge_pairs():
    st.header("Judge Pairs")
    st.caption("How far apart two judges' placements were in the finals they judged together. Lower means they agreed more.")
    access = judge_access()
    if access is None:
        return
    judges = query("""
        SELECT j.judge_id, j.name FROM judges j
        WHERE judge_id IN (SELECT judge_1_id FROM judge_pairs UNION DISTINCT SELECT judge_2_id FROM judge_pairs)
          AND NOT STARTS_WITH(j.name, 'JUDGE ')
        ORDER BY name
    """)
    left, right = st.columns(2)
    mine = allowed(judges, access)
    if mine.empty:
        st.warning("None of the judges on your access list have judged a final with another judge yet.")
        return
    first = left.selectbox("Judge", mine.name, index=None if len(mine) > 1 else 0, placeholder="Type a name…")
    if not first:
        right.selectbox("Compared With (Optional)", [], index=None, placeholder="Pick a judge first", disabled=True)
        st.info("Pick a judge.")
        return
    a = int(judges.loc[judges.name == first, "judge_id"].iloc[0])
    # Only the judges who judged a final with the first one
    partners = query("""
        SELECT DISTINCT j.name FROM judge_pairs p
        JOIN judges j ON j.judge_id = IF(p.judge_1_id = $a, p.judge_2_id, p.judge_1_id)
        WHERE $a IN (p.judge_1_id, p.judge_2_id) AND NOT STARTS_WITH(j.name, 'JUDGE ')
        ORDER BY j.name
    """, a=a).name
    second = right.selectbox("Compared With (Optional)", partners, index=None, placeholder="Anyone",
                             help="Judges who judged at least one final with the first judge.")

    if second:
        b = int(judges.loc[judges.name == second, "judge_id"].iloc[0])
        rows = query(f"""
            SELECT p.year, e.name AS event, p.full_code, p.size, p.mean, p.median, p.max
            FROM {t("judge_pairs")} p LEFT JOIN events e USING (event_id)
            WHERE p.judge_1_id = LEAST($a, $b) AND p.judge_2_id = GREATEST($a, $b)
            ORDER BY p.year DESC
        """, a=a, b=b)
        if rows.empty:
            st.warning("These two haven't judged a final together.")
            return
        st.metric("Finals Together", len(rows), help="Finals both judges marked.")
        st.metric("Average Distance", num(rows['mean'].mean()),
                  help="Average of the Mean distance between their placements over those finals, in "
                       f"{unit('RP')} for RP finals. 0 would mean they placed every couple the same.")
        show_table(rows, help_text=PAIR_HELP)
        return

    minimum = st.slider("Minimum Finals Judged Together", 1, 20, 3,
                        help="Only list judges who judged at least this many finals with this judge.")
    similar = query(f"""
        SELECT j.name AS judge, COUNT(*) AS finals, ROUND(AVG(p.mean), 2) AS avg_distance
        FROM {t("judge_pairs")} p
        JOIN judges j ON j.judge_id = IF(p.judge_1_id = $a, p.judge_2_id, p.judge_1_id)
        WHERE $a IN (p.judge_1_id, p.judge_2_id) AND NOT STARTS_WITH(j.name, 'JUDGE ')
        GROUP BY judge HAVING finals >= $minimum ORDER BY avg_distance
    """, a=a, minimum=minimum)
    if similar.empty:
        st.warning("No judges meet that minimum.")
        return
    left, right = st.columns(2)
    with left:
        st.subheader("Agreed with Most", help="The 10 judges with the lowest average distance from this "
                                               "judge's placements.")
        show_table(similar.head(10), help_text=PAIR_HELP)
    with right:
        st.subheader("Agreed with Least", help="The 10 judges with the highest average distance from this "
                                                "judge's placements.")
        show_table(similar.tail(10).iloc[::-1], help_text=PAIR_HELP)


def round_summary():
    st.header("Round Summary")
    signed_in_sidebar()
    rounds = query(f"""
        SELECT r.full_code, r.year, e.name AS event, r.comp_type, d.code AS division, r.role, ro.name AS round,
               r.round_id, r.scoring
        FROM (SELECT full_code, year, event_id, comp_type, division_id, role, round_id, scoring FROM round_rp
              UNION ALL
              SELECT full_code, year, event_id, comp_type, division_id, role, round_id, 'YN' FROM round_yn) r
        {NAMES}
        ORDER BY r.year DESC, event, r.comp_type, division, r.round_id
    """)
    rounds["label"] = round_label(rounds) + "  ·  " + rounds.scoring

    # Start on the round named in the link (?code=...), if any
    wanted = rounds[rounds.full_code == st.query_params.get("code")]
    start = wanted.iloc[0] if len(wanted) else None
    years = sorted(rounds.year.unique(), reverse=True)
    left, middle, right = st.columns([1, 2, 2])
    year = left.selectbox("Year", years, index=years.index(start.year) if start is not None else 0)
    in_year = rounds[rounds.year == year]
    events = list(dict.fromkeys(in_year.event))
    event = middle.selectbox("Event", events,
                             index=events.index(start.event) if start is not None and start.event in events else 0)
    in_event = in_year[in_year.event == event]
    codes = in_event.full_code.tolist()
    code = right.selectbox("Round", codes, format_func=dict(zip(in_event.full_code, in_event.label)).get,
                           index=codes.index(start.full_code) if start is not None and start.full_code in codes else 0)
    st.query_params["code"] = code          # keep the address shareable
    info = in_event[in_event.full_code == code].iloc[0]
    scoring = info.scoring
    st.subheader(f"{info.event} {info.year} · {round_label(in_event[in_event.full_code == code]).iloc[0]}")
    st.caption(f"`{code}`  ·  scored {scoring}",
               help={"RP": "Relative placement: each judge ranks every couple, and places come from the majority "
                           "of the judges' rankings.",
                     "RW": "Average score: each judge scores every couple, and places come from the average.",
                     "YN": "Callbacks: each judge votes yes or no (or an alternate) on each dancer, and the "
                           "dancers with the most yeses advance."}.get(scoring))
    dancers = query("""
        SELECT entry_no, dancer, dancer_role, partner, placement, advanced, num_judges, yes_votes
        FROM dancer_rounds WHERE full_code = $code
    """, code=code)
    (callback_round if scoring == "YN" else placement_round)(code, scoring, int(info.round_id), dancers)
    raw_results_table(code)


def mark_text(value):
    """A judge's mark as the results sheet shows it: 10, 4.5, 3."""
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def raw_results_table(code):
    """The round exactly as the results sheet showed it: every original column, in order.

    raw_results holds the header (row 0) and every non-judge cell; the judges' marks come from
    judge_marks, where judge_no n is the n-th judge column and entry_no is the row.
    """
    # Both in one BigQuery trip: marks rows have no col_no
    both = bigquery_query("""
        SELECT row_no, col_no, `column`, value, NULL AS judge_no, NULL AS mark
        FROM `{ds}.raw_results` WHERE full_code = @code
        UNION ALL
        SELECT entry_no, NULL, NULL, NULL, judge_no, mark
        FROM `{ds}.judge_marks` WHERE full_code = @code AND mark IS NOT NULL
    """, code=code)
    cells = both[both.col_no.notna()].drop(columns=["judge_no", "mark"])
    if cells.empty:
        return
    marks = both.loc[both.col_no.isna(), ["row_no", "judge_no", "mark"]].rename(columns={"row_no": "entry_no"})
    header = cells[cells.row_no == 0].sort_values("col_no")
    judge_columns = header.loc[header.value == "judge", "col_no"].tolist()
    body = cells[cells.row_no > 0]
    grid = body.pivot(index="row_no", columns="col_no", values="value") if len(body) else pd.DataFrame()
    last = int(max(body.row_no.max() if len(body) else 0, marks.entry_no.max() if len(marks) else 0))
    grid = grid.reindex(index=range(1, last + 1), columns=header.col_no.tolist())
    if len(marks):
        marks = marks[marks.judge_no.between(1, len(judge_columns))]
        placed = pd.DataFrame({"row_no": marks.entry_no.astype(int),
                               "col_no": [judge_columns[int(n) - 1] for n in marks.judge_no],
                               "value": marks.mark.map(mark_text)})
        placed = placed.drop_duplicates(["row_no", "col_no"]).pivot(index="row_no", columns="col_no", values="value")
        grid = grid.combine_first(placed).reindex(index=grid.index, columns=grid.columns)
    # Blank headers come through as "Unnamed: 3"; show them blank (each one unique, so the table can show them)
    names, blanks = [], 0
    for name in header.column:
        if str(name).startswith("Unnamed"):
            blanks += 1
            name = " " * blanks
        names.append(name)
    grid.columns = names
    grid = grid.fillna("")
    judge_names = {name for name, col in zip(names, header.col_no) if col in judge_columns}
    raw_columns = {name: st.column_config.Column(
        help=f"{name.strip() or 'This judge'}'s mark for each entry, as the results sheet showed it."
        if name in judge_names else "Copied from the results sheet as it was.") for name in names if name.strip()}
    st.markdown("**Raw Results**", help="Straight from the results sheet. Nothing here is calculated.")
    st.caption("The round as the results sheet showed it, with every original column. "
               "Columns named after judges hold their marks.")
    render_table(grid, raw_columns)
    st.download_button("Download the raw results as CSV", grid.to_csv(index=False).encode("utf-8"),
                       file_name=f"{code}.csv", mime="text/csv", key="raw_csv")


def callback_round(code, scoring, round_id, dancers):
    stats = query("SELECT * FROM round_yn WHERE full_code = $code", code=code).iloc[0]
    overall = query("SELECT 100 * SUM(correct) / SUM(total) AS pct FROM round_yn WHERE round_id = $r",
                    r=round_id).iloc[0].pct
    cols = st.columns(5)
    cols[0].metric("Entries", int(stats["size"]), help=COLUMN_HELP["Entries"])
    cols[1].metric("Judges", int(stats.num_judges), help=COLUMN_HELP["Judges"])
    cols[2].metric("Advanced", int(dancers.advanced.sum()) if len(dancers) else "–",
                   help="Dancers called back to the next round.")
    cols[3].metric("Callback Accuracy", f"{stats.percent_correct:.1f}%", f"{stats.percent_correct - overall:+.1f}",
                   help=f"Share of the judges' yes marks that went to dancers who advanced. "
                        f"The change is against the average of every round of this type ({overall:.1f}%).")
    cols[4].metric("Tier", "–" if pd.isna(stats.tier) else int(stats.tier), help=COLUMN_HELP["Tier"])

    judges = query("""
        SELECT j.name AS judge, r.correct, r.total, r.percent_correct FROM judge_yn r
        JOIN judges j USING (judge_id) WHERE r.full_code = $code ORDER BY r.percent_correct DESC
    """, code=code)
    left, dancer_box = st.columns(2)
    left.markdown("**Judges**", help="Each judge's yes marks and how many went to dancers who advanced, "
                                     "most accurate first.")
    with left:
        show_table(judges, help_text={"Correct": "This judge's yes marks that went to dancers who advanced.",
                                      "Total": "This judge's yes marks in the round.",
                                      "Callback Accuracy": "Correct ÷ Total for this judge."})
    dancer_box.markdown("**Dancers**", help="Every dancer in the round: who advanced first, then by yes votes.")
    table = dancers.assign(result=dancers.advanced.map({True: "Advanced", False: "Out"}))
    table = table.sort_values(["advanced", "yes_votes", "dancer"], ascending=[False, False, True])
    with dancer_box:
        show_table(table[["dancer", "dancer_role", "partner", "yes_votes", "result"]])


def size_group(size):
    """The round-size group of SIZE_GROUP, for one size."""
    return "Small (6 or fewer)" if size <= 6 else "Medium (7-10)" if size <= 10 else "Large (11+)"


def round_context(scoring, round_id, stats, distances, units):
    """How this round's judging compares: exact share, 90th percentile, and its rank among similar rounds.

    One round is one unit of evidence, so it gets no confidence interval; these describe it instead.
    """
    d = distances.astype(float)
    group = size_group(int(stats["size"]))
    similar = query(f"""
        SELECT r.mean FROM {t("round_rp")} r
        WHERE r.scoring = $s AND r.round_id = $r AND {SIZE_GROUP} = $g AND r.mean IS NOT NULL
    """, s=scoring, r=round_id, g=group).astype(float)["mean"]
    cols = st.columns(3)
    cols[0].metric("Exact", f"{100 * (d == 0).mean():.0f}%", help="Share of the judges' marks that matched the "
                                                                    "result exactly.")
    cols[1].metric("90th Percentile", num(judge_intervals._quantile(d.to_numpy(), 0.9)),
                   help=f"9 in 10 of the judges' marks were this close to the result or closer, in {units}.")
    if len(similar) >= 5:
        beat = 100 * ((similar > stats["mean"]).sum() + 0.5 * (similar == stats["mean"]).sum() - 0.5) / (len(similar) - 1)
        cols[2].metric("Agreement Rank", f"Top {max(100 - beat, 1):.0f}%",
                       help=f"Where this round's mean distance ranks among {len(similar) - 1:,} other {scoring} "
                            f"rounds of the same type with {group.split(' (')[1][:-1]} entries. Top 10% means the "
                            "judges agreed with the result more than in 90% of those rounds.")
    about_link()


def placement_round(code, scoring, round_id, dancers):
    # Admins see every judge's rows in the Judges and Judge Pairs tables; signed-in viewers see only rows
    # for their own judges; everyone else sees neither table
    access = viewer_access()[0]
    stats = query(f"SELECT * FROM {t('round_rp')} WHERE full_code = $code", code=code).iloc[0]
    overall = query(f"SELECT AVG(mean) AS mean FROM {t('round_rp')} WHERE scoring = $s AND round_id = $r",
                    s=scoring, r=round_id).iloc[0]["mean"]
    units = unit(scoring)
    gap = stats["mean"] - overall
    cols = st.columns(6)
    cols[0].metric("Entries", int(stats["size"]), help=COLUMN_HELP["Entries"])
    cols[1].metric("Judges", int(stats.num_judges), help=COLUMN_HELP["Judges"])
    cols[2].metric("Mean", num(stats["mean"]), f"{'+' if gap >= 0 else '-'}{num(abs(gap))}", delta_color="inverse",
                   help=f"Average distance, in {units}, between each judge's mark and the result. Lower means more "
                        f"agreement. The change is against the average of every {scoring} round of this type "
                        f"({num(overall)}).")
    cols[3].metric("Median", num(stats["median"]),
                   help=f"The middle distance, in {units}: half the judges' marks were closer to the result, "
                        "half further.")
    cols[4].metric("IQR", num(stats.q3 - stats.q1),
                   help=f"Q3 ({num(stats.q3)}) minus Q1 ({num(stats.q1)}), in {units}: the spread of the middle "
                        "half of the judges' distances. Bigger means the judges disagreed more.")
    cols[5].metric("Tier", "–" if pd.isna(stats.tier) else int(stats.tier), help=COLUMN_HELP["Tier"])

    marks = query(f"""
        SELECT m.distance FROM {t("judge_marks")} m JOIN dancer_rp d USING (full_code, entry_no)
        WHERE m.full_code = $code AND d.placement IS NOT NULL AND m.distance IS NOT NULL
    """, code=code)
    if len(marks):
        st.markdown("**Distribution of Judge Distances**",
                    help=f"Every judge's mark for every finalist, as a distance from that finalist's result "
                         f"({units}). Bars further left mean the judges were closer to the results.")
        st.altair_chart(distance_chart(marks.distance, stats, scoring, as_percent=percent()), width="stretch")
        explain(DISTRIBUTION_EXPLAINED.format(unit=units))
        round_context(scoring, round_id, stats, marks.distance, units)

    # One row per finalist entry: "Leader & Follower", or "Am & Pro" in pro-am divisions
    results = query(f"""
        SELECT placement, entry_no, concat_ws(' & ', dancer1, dancer2)
                 AS dancers, mean, min, q1, q3, max
        FROM {t("dancer_rp")} WHERE full_code = $code ORDER BY placement IS NULL, placement, entry_no
    """, code=code)
    results["iqr"] = results.q3 - results.q1
    results["dancers"] = results.dancers.replace("", None).fillna("(names not available)")

    st.markdown("**Results**", help="One row per entry, in finishing order. The stats show how far the judges' "
                                    "marks for that entry were from its place.")
    st.caption(f"Mean, Min, Q1, Q3, Max and IQR: how far the judges' marks were from each result, in {units}.")
    show_table(results[["placement", "dancers", "mean", "min", "q1", "q3", "max", "iqr"]])
    judges = query(f"""
        SELECT j.name AS judge, r.mean, r.median, r.q1, r.q3, r.q3 - r.q1 AS iqr, r.min, r.max
        FROM {t("judge_rp")} r JOIN judges j USING (judge_id)
        WHERE r.full_code = $code ORDER BY r.mean
    """, code=code)
    mine = judges if access in (None, ALL_JUDGES) else judges[judges.judge.map(same_name).isin(access)]
    if access is not None and len(mine):   # admins: every judge; viewers: only their own judges
        st.markdown("**Judges**", help="One row per judge, closest to the results first. The stats are over that "
                                       "judge's marks for every finalist."
                                       + ("" if access == ALL_JUDGES else " Only your judges are shown."))
        st.caption(f"How far each judge's marks were from the results, in {units}. Lower means closer to the final result.")
        show_table(mine)
    if len(judges):   # the chart: everyone
        st.markdown("**Each Judge's Mean Distance**",
                    help=f"Each judge's average distance from the results over every finalist, in {units}. "
                         "Shorter bars mean closer to the final result.")
        hbar_chart(st, readable(judges), "Judge", "Mean")

    if access is not None:   # admins: every pair; viewers: only pairs with one of their judges
        pairs = query(f"""
            SELECT a.name AS judge_1, b.name AS judge_2, p.mean, p.median, p.max FROM {t("judge_pairs")} p
            JOIN judges a ON a.judge_id = p.judge_1_id JOIN judges b ON b.judge_id = p.judge_2_id
            WHERE p.full_code = $code ORDER BY p.mean
        """, code=code)
        if access != ALL_JUDGES:
            pairs = pairs[pairs.judge_1.map(same_name).isin(access) | pairs.judge_2.map(same_name).isin(access)]
        if len(pairs):
            st.markdown("**Judge Pairs**", help="Every pair of judges in this round, closest first."
                                                + ("" if access == ALL_JUDGES else " Only pairs with your judges."))
            st.caption("How far apart each pair of judges' placements were. Lower means they agreed more.")
            show_table(pairs, help_text=PAIR_HELP)


# Chart colors per theme: bars, curve, stat markers, label text, and datasets A and B on the Compare page
CHART_COLORS = {
    "light": {"bar": "#9dc8f7", "curve": "#1b64be", "marker": "#666666", "text": "#191919",
              "a": "#257de0", "b": "#f47230"},
    "dark": {"bar": "#2370cd", "curve": "#84b9f3", "marker": "#9c9c9c", "text": "#efefef",
             "a": "#338ced", "b": "#e76624"},
}


def chart_colors():
    """The colors for the theme the viewer is using (light or dark)."""
    try:
        theme = st.context.theme.type
    except Exception:
        theme = None
    return CHART_COLORS.get(theme or "dark", CHART_COLORS["dark"])


def distribution(d, scoring, top_value, whole=None):
    """Bars and a smoothed curve of the values in d, as shares (%) of all of them.

    RP distances are whole places, so there is one bar per place; anything else (RW points, or
    percents) is binned. whole overrides that: False bins RP distances shown as percents.
    """
    n = len(d)
    whole = scoring == "RP" if whole is None else whole
    if whole:             # whole places: one bar per distance
        counts = d.round().value_counts().sort_index()
        bars = pd.DataFrame({"start": counts.index - 0.4, "end": counts.index + 0.4, "count": counts.values,
                             "label": counts.index.map(lambda v: f"{v:g}")})
        bin_width, bandwidth_floor = 1.0, 0.45
    else:                 # averaged scores or percentages: equal-width bins
        edges = np.histogram_bin_edges(d, bins=min(20, max(5, int(np.sqrt(n)))))
        counts, edges = np.histogram(d, bins=edges)
        bars = pd.DataFrame({"start": edges[:-1], "end": edges[1:], "count": counts,
                             "label": [f"{a:.2f}–{b:.2f}" for a, b in zip(edges[:-1], edges[1:])]})
        bin_width, bandwidth_floor = float(edges[1] - edges[0]) or 1.0, 0.05 * top_value
    bars["percent"] = 100 * bars["count"] / n
    bars["zero"] = 0.0

    if whole:
        # Whole places: a smooth line through the top of every bar (0 where no judge landed)
        steps = np.arange(0, int(round(top_value)) + 1)
        shares = (d.round().value_counts() / n * 100).reindex(steps, fill_value=0)
        curve = pd.DataFrame({"distance": steps, "percent": shares.values})
    else:
        # A smoothed curve (Gaussian kernel) in the same units as the bars. Values can't be
        # negative, so the kernel is reflected at 0 to keep the curve from leaking below it.
        bandwidth = max(1.06 * d.std(ddof=1) * n ** -0.2 if n > 1 else 0, bandwidth_floor)
        xs = np.linspace(0, top_value * 1.05, 200)
        # Many values (every dancer's results): group them into 2,000 narrow bins first. The curve looks
        # the same and takes milliseconds instead of seconds.
        centers, weights = d.values.astype(float), np.ones(n)
        if n > 5000:
            weights, fine = np.histogram(centers, bins=2000)
            centers, weights = ((fine[:-1] + fine[1:]) / 2)[weights > 0], weights[weights > 0]
        kernel = lambda c: (np.exp(-0.5 * ((xs[:, None] - c[None, :]) / bandwidth) ** 2) * weights).sum(axis=1)
        density = (kernel(centers) + kernel(-centers)) / (n * bandwidth * np.sqrt(2 * np.pi)) * bin_width * 100
        curve = pd.DataFrame({"distance": xs, "percent": density})
    return bars, curve


def line_chart(where, df, x, y):
    """A line over the years, like st.line_chart but fixed in place: no zoom or pan, so on a phone a
    swipe across the chart scrolls the page instead of moving the chart."""
    chart = alt.Chart(df).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X(field=x, type="ordinal", axis=alt.Axis(labelAngle=0)), y=alt.Y(field=y, type="quantitative"),
        tooltip=[alt.Tooltip(field=x, type="ordinal"), alt.Tooltip(field=y, type="quantitative", format=",.2f")])
    where.altair_chart(chart, width="stretch")


def hbar_chart(where, df, x, y):
    """Horizontal bars in the table's order, like st.bar_chart(horizontal=True) but with no zoom or pan."""
    chart = alt.Chart(df).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
        y=alt.Y(field=x, type="nominal", sort=None, title=None, axis=alt.Axis(labelLimit=150, labelOverlap=False)),
        x=alt.X(field=y, type="quantitative"),
        tooltip=[alt.Tooltip(field=x, type="nominal"), alt.Tooltip(field=y, type="quantitative", format=",.2f")])
    where.altair_chart(chart.properties(height=alt.Step(30)), width="stretch")   # a 30px row per bar: every name shows


def vbar_chart(where, df, x, y):
    """Vertical bars over the years, like st.bar_chart but with no zoom or pan."""
    chart = alt.Chart(df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X(field=x, type="ordinal", axis=alt.Axis(labelAngle=0)), y=alt.Y(field=y, type="quantitative"),
        tooltip=[alt.Tooltip(field=x, type="ordinal"), alt.Tooltip(field=y, type="quantitative", format=",")])
    where.altair_chart(chart, width="stretch")


def trend_chart(where, mine, everyone, name, y, fmt=",.2f"):
    """A judge's yearly line next to the all-judges line (gray, dashed) for the same years.

    mine and everyone: Series indexed by year. No zoom or pan, like line_chart.
    """
    years = [str(y_) for y_ in mine.index]
    data = pd.concat([
        pd.DataFrame({"Year": years, y: mine.to_numpy(), "Who": name}),
        pd.DataFrame({"Year": years, y: everyone.reindex(mine.index).to_numpy(), "Who": "All judges"}),
    ])
    colors = chart_colors()
    who = alt.Color("Who:N", title=None, scale=alt.Scale(domain=[name, "All judges"], range=[colors["a"], colors["marker"]]),
                    legend=alt.Legend(orient="top"))
    chart = alt.Chart(data).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("Year:O", axis=alt.Axis(labelAngle=0)), y=alt.Y(field=y, type="quantitative"), color=who,
        strokeDash=alt.StrokeDash("Who:N", scale=alt.Scale(domain=[name, "All judges"], range=[[1, 0], [5, 4]]),
                                  legend=None),
        tooltip=[alt.Tooltip("Year:O"), alt.Tooltip("Who:N", title="Who"), alt.Tooltip(field=y, type="quantitative",
                                                                                      format=fmt)])
    where.altair_chart(chart, width="stretch")


ROUND_PICKS = [("event", "Event"), ("year", "Year"), ("comp_type", "Comp Type"), ("division", "Division"),
               ("role", "Role"), ("round", "Round")]


def pick_round(rounds, key):
    """Narrow rounds down one field at a time (event, year, comp type, division, role, round) and return the
    index of the round left, or None until there is one. A field with only one option left is filled in
    for the viewer instead of asked."""
    left = rounds.assign(role=rounds.role.fillna(""))
    cols = st.columns([3, 1, 1, 1, 1, 1])
    for (field, title), col in zip(ROUND_PICKS, cols):
        options = list(dict.fromkeys(left[field]))
        if field == "year":
            options.sort(reverse=True)
        if len(options) == 1:
            value = options[0]
            if value != "":   # show what was filled in; a blank role just means the division has none
                col.selectbox(title, options, disabled=True, key=f"{key}_{field}_only")
        else:
            value = col.selectbox(title, options, index=None, placeholder="Pick…", key=f"{key}_{field}")
            if value is None:
                return None
        left = left[left[field] == value]
    return left.index[0]


def judge_round_chart(row, judge_id, name):
    """The distribution chart for one judge's marks in one RP or RW round: how far each of their marks
    was from that finalist's result."""
    marks = query(f"""
        SELECT m.distance FROM {t("judge_marks")} m JOIN dancer_rp d USING (full_code, entry_no)
        WHERE m.full_code = $code AND m.judge_id = $judge AND d.placement IS NOT NULL AND m.distance IS NOT NULL
    """, code=row.full_code, judge=judge_id)
    stats = row[["min", "q1", "mean", "q3", "max"]].astype(float)
    if marks.empty or stats.isna().any():
        st.info("There are no marks from this judge for this round, so it can't be charted.")
        return
    units = unit(row.scoring)
    with st.container(border=True):
        st.markdown(f"**{name} · {row.event} {row.year} · {row['round']}**",
                    help=f"Each of their marks in this round as a distance from that finalist's result, in {units}. "
                         "Bars further left mean they were closer to the results. The lines mark their Min, Q1, "
                         "Mean, Q3 and Max for the round.")
        st.altair_chart(distance_chart(marks.distance, stats, row.scoring, y_title="Share of Their Marks (%)",
                                       as_percent=percent()), width="stretch")
        st.caption(f"{len(marks)} marks, one per finalist. Mean {num(stats['mean'])}, IQR "
                   f"{num(stats.q3 - stats.q1)} ({units}). [Open the round summary]({round_link(row.full_code)})")


def distance_chart(distances, stats, scoring, x_max=None, y_max=None, x_title=None, y_title=None,
                   count_title="Marks", value_title="Distance", as_percent=False):
    """Histogram and smoothed curve of every judge's distance from the result, with the stats marked.

    x_max and y_max fix the axes (so two charts can be compared); the titles relabel it for other values.
    as_percent: the distances are percents of the round (from the _pct views).
    """
    colors = chart_colors()
    d = distances.dropna().astype(float)
    top_value = x_max or max(float(d.max()), float(stats["max"]), 1.0)
    whole = scoring == "RP" and not as_percent
    bars, curve = distribution(d, scoring, top_value, whole)
    y_top = y_max or max(bars.percent.max(), curve.percent.max()) * 1.35

    # Stat markers. Stats with the same value share one label, and labels step down so they don't overlap.
    markers = [("Min", stats["min"]), ("Q1", stats.q1), ("Mean", stats["mean"]), ("Q3", stats.q3),
               ("Max", stats["max"])]
    groups = {}
    for name, value in markers:
        groups.setdefault(round(float(value), 2), []).append(name)
    rules = pd.DataFrame([{"value": v, "stat": " · ".join(names),
                           "text": f"{' · '.join(names)} {f'{v:.1f}%' if as_percent else f'{v:g}'}"}
                          for v, names in sorted(groups.items())])
    rules["y"] = [y_top * (0.97 - 0.09 * (i % 3)) for i in range(len(rules))]
    rules["dash"] = rules.stat.str.contains("Mean")

    units = unit(scoring) if as_percent else ("places" if scoring == "RP" else "points")
    x = alt.X("distance:Q", title=x_title or f"Distance from Result ({units})",
              scale=alt.Scale(domain=[-0.5, top_value + 0.5] if whole else [0, top_value * 1.05], nice=False),
              axis=alt.Axis(values=list(range(int(top_value) + 1)), format="d") if whole else alt.Axis())
    y_scale = alt.Scale(domain=[0, y_top], nice=False)
    y_axis = alt.Axis(title=y_title or "Share of Judges' Marks (%)")
    iqr = alt.Chart(pd.DataFrame({"start": [stats.q1], "end": [stats.q3]})).mark_rect(
        color=colors["marker"], opacity=0.15).encode(x="start:Q", x2="end:Q")
    hist = alt.Chart(bars).mark_bar(color=colors["bar"], cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("start:Q"), x2="end:Q",
        y=alt.Y("percent:Q", scale=y_scale, axis=y_axis), y2="zero:Q",
        tooltip=[alt.Tooltip("label:N", title=value_title), alt.Tooltip("count:Q", title=count_title),
                 alt.Tooltip("percent:Q", title="Share (%)", format=".1f")])
    line = alt.Chart(curve).mark_line(color=colors["curve"], strokeWidth=2, interpolate="monotone").encode(
        x=x, y=alt.Y("percent:Q", scale=y_scale, axis=y_axis))
    rule = alt.Chart(rules).mark_rule(color=colors["marker"], strokeWidth=1.5).encode(
        x="value:Q", strokeDash=alt.condition("datum.dash", alt.value([1, 0]), alt.value([4, 3])),
        tooltip=[alt.Tooltip("stat:N", title="Stat"), alt.Tooltip("value:Q", title="Value", format=".2f")])
    label = alt.Chart(rules).mark_text(align="left", dx=4, fontSize=12, fontWeight="bold", color=colors["text"]).encode(
        x="value:Q", y=alt.Y("y:Q", scale=y_scale, axis=y_axis), text="text:N")
    return alt.layer(iqr, hist, line, rule, label).properties(height=340)


COUPLE_EXPLAINED = """
Each bar is a share of this couple's {judges} judges' marks: how far each judge's mark was from where the couple
placed ({unit}). The markers are the couple's stats from the table: **Min / Max** (closest and furthest judge),
**Mean** (solid line), and **Q1 / Q3** with the **IQR** shaded between them.
[See every couple in this round]({link}).
"""

DISTRIBUTION_EXPLAINED = """
Every bar is a share of all the judges' marks in this round: for each finalist, how far each judge's mark was
from that finalist's result ({unit}). The blue line traces the shape of the bars.
- **Min / Max**: the closest and furthest any judge was.
- **Mean** (solid line): the average distance. **Q1 / Q3**: a quarter of the marks were closer than Q1,
  a quarter further than Q3. The shaded band between them is the **IQR**, the middle half of the marks.
"""


FINAL_ROUND = 4
WIN_HELP = ("A win is 1st place in a final (RP or RW scoring). Each partner of a winning couple gets the win. "
            "Placements in RP or RW prelims are not counted as wins.")
# Readable headers for the Dancer stats tables. Anything not listed becomes Title Case.
HEADERS = {"full_code": "Full Code", "dancer_role": "Role", "size": "Entries", "callback_rate": "Callback %",
           "win_rate": "Win %", "avg_field": "Avg Finalists", "avg_place": "Avg Place", "q1": "Q1", "q3": "Q3",
           "iqr": "IQR", "placement": "Place", "percent_correct": "Callback Accuracy", "num_judges": "Judges",
           "yes_votes": "Yeses", "judge_1": "Judge 1", "judge_2": "Judge 2"}
DISTANCE_HELP = ("Distance is how far a judge's mark was from the result: the final place for RP, "
                 "the average score for RW. 0 means the judge matched the result exactly.")
STAT_COLUMNS = {
    "Year": st.column_config.NumberColumn(format="%d"),
    "Full Code": LINK_COLUMN,
    "First Year": st.column_config.NumberColumn(format="%d"),
    "Last Year": st.column_config.NumberColumn(format="%d"),
    "Callback %": st.column_config.NumberColumn(format="%.0f%%"),
    "Win %": st.column_config.NumberColumn(format="%.0f%%"),
    "Callback Accuracy": st.column_config.NumberColumn(format="%.1f%%"),
    "Avg Finalists": st.column_config.NumberColumn(help="Average number of entries in the final."),
    "Avg Distance": st.column_config.NumberColumn(format="%.2f"),
    "Mean": st.column_config.NumberColumn(format="%.2f", help="Average distance from the result. " + DISTANCE_HELP),
    "Min": st.column_config.NumberColumn(format="%.2f", help="Smallest distance: the judge closest to the result."),
    "Max": st.column_config.NumberColumn(format="%.2f", help="Largest distance: the judge furthest from the result."),
    "Q1": st.column_config.NumberColumn(format="%.2f", help="25th percentile of the distances."),
    "Q3": st.column_config.NumberColumn(format="%.2f", help="75th percentile of the distances."),
    "IQR": st.column_config.NumberColumn(format="%.2f", help="Q3 minus Q1. Bigger means the judges disagreed more."),
    "Yeses": st.column_config.NumberColumn(help="How many judges voted yes."),
}


UNITS_HELP = (" In places for RP and points for RW, or as a percent of the round when the "
              "'RP/RW stats as % of the round' switch is on.")
# Tooltip for every column header a table can show (after readable() renames it)
COLUMN_HELP = {
    "Full Code": "The round's code: event, year, contest, division, role, round and scoring. Click to open "
                 "the round's summary.",
    "Year": "The year of the event.",
    "Event": "The event the round was danced at.",
    "Round": "Contest type, division, role and round: for example JJ NO L PRELIM is the Jack & Jill Novice "
             "leaders' prelim.",
    "Scoring": "How the round was scored. RP: relative placement, judges rank every couple. RW: judges give "
               "scores and places come from the average. YN: judges vote yes or no on who advances.",
    "Entries": "How many competitors (or couples) were in the round.",
    "Judges": "How many judges marked the round.",
    "Tier": "Jack & Jill size tier, from the number of entries in the division's prelim: 1 is 5–10, "
            "2 is 11–19, 3 is 20–39, 4 is 40–79, 5 is 80–129 and 6 is 130 or more.",
    "Judge": "The judge's name.",
    "Judge 1": "The first judge of the pair.",
    "Judge 2": "The second judge of the pair.",
    "Correct": "Yes marks that went to dancers who advanced.",
    "Total": "All the yes marks given.",
    "Callback Accuracy": "Correct ÷ Total: the share of the yes marks that went to dancers who advanced. "
                         "Higher means the judging agreed more with who was called back.",
    "Avg Distance": "Average distance between the judge's marks and the results. 0 means every mark matched "
                    "the result; lower means closer." + UNITS_HELP,
    "Mean": "Average distance between the judges' marks and the result. " + DISTANCE_HELP + UNITS_HELP,
    "Median": "The middle distance: half the judges' marks were closer to the result, half further."
              + UNITS_HELP,
    "Min": "Smallest distance: the mark closest to the result." + UNITS_HELP,
    "Max": "Largest distance: the mark furthest from the result." + UNITS_HELP,
    "Q1": "25th percentile of the distances: a quarter of the marks were closer than this." + UNITS_HELP,
    "Q3": "75th percentile of the distances: a quarter of the marks were further than this." + UNITS_HELP,
    "IQR": "Interquartile range, Q3 minus Q1: the spread of the middle half of the marks. Bigger means the "
           "judges disagreed more." + UNITS_HELP,
    "Place": "Where the entry finished in the round.",
    "Dancers": "The couple: leader & follower, or amateur & pro in pro-am divisions.",
    "Dancer": "The dancer's name as the results sheet spelled it.",
    "Name": "The dancer, under their most used spelling.",
    "Role": "Leader or follower.",
    "Partner": "Who they danced with in that round.",
    "Yeses": "How many judges voted yes for the dancer. Alternate marks (4.5, 4.3, …) count as no.",
    "Result": "Advanced if they were called back to the next round, Out if not.",
    "Rounds": "YN rounds danced.",
    "Advanced": "Rounds where they were called back to the next round.",
    "Prelims": "Prelim rounds danced.",
    "Quarters": "Quarterfinal rounds danced.",
    "Semis": "Semifinal rounds danced.",
    "Callback %": "Advanced ÷ Rounds: the share of YN rounds where they were called back.",
    "Finals": "Finals danced.",
    "Wins": "1st place finishes in finals.",
    "Podiums": "1st, 2nd or 3rd place finishes in finals.",
    "Best Place": "Their best place in a final.",
    "Avg Place": "Their average place in finals. Lower is better.",
    "Avg Finalists": "The average number of entries in those finals.",
    "Win %": "Wins ÷ Finals.",
    "Events": "Events with at least one scored round for them.",
    "First Year": "The first year they have a scored round.",
    "Last Year": "The most recent year they have a scored round.",
    "Scored Rounds": "Rounds they danced that have judges' marks: prelims, quarters, semis and finals.",
    "Divisions": "Every division they've danced in.",
}
# Pair tables measure judges against each other, not against the result
PAIR_HELP = {
    "Mean": "Average distance between the two judges' placements of the same couples. 0 means they "
            "placed every couple the same; lower means they agreed more." + UNITS_HELP,
    "Median": "The middle distance between the two judges' placements of the same couples." + UNITS_HELP,
    "Max": "The biggest gap between the two judges' placements of one couple." + UNITS_HELP,
    "Avg Distance": "Average of the Mean distance between the two judges over the finals they judged "
                    "together. Lower means they agreed more." + UNITS_HELP,
    "Finals": "Finals the two judges judged together.",
    "Entries": "How many couples were in the final.",
}


def readable(df):
    """Rename snake_case columns to readable headers: full_code -> Full Code."""
    return df.rename(columns=lambda c: HEADERS.get(c, c.replace("_", " ").title()))


DISTANCE_COLUMNS = ("Avg Distance", "Mean", "Median", "Min", "Max", "Q1", "Q3", "IQR", "Sd")


def stat_columns(as_percent, help_text=None):
    """Column formats and tooltips. With as_percent, every distance column reads 10.3%.

    help_text: tooltips that replace COLUMN_HELP's for this table.
    """
    columns = {}
    tips = {**COLUMN_HELP, **(help_text or {})}
    for name in set(STAT_COLUMNS) | set(tips):
        config = dict(STAT_COLUMNS.get(name) or st.column_config.Column())
        if as_percent and name in DISTANCE_COLUMNS:
            config = dict(st.column_config.NumberColumn(format="%.1f%%"))
        if name in tips:
            config["help"] = tips[name]
        columns[name] = config
    return columns


# ---------------------------------------------------------------- display settings (sidebar)

# Fonts a viewer can pick. Google fonts load from fonts.googleapis.com; "Default" is Streamlit's own.
FONTS = {
    "Default": None,
    "Inter": "'Inter', sans-serif",
    "Roboto": "'Roboto', sans-serif",
    "Open Sans": "'Open Sans', sans-serif",
    "Lato": "'Lato', sans-serif",
    "Atkinson Hyperlegible (easy to read)": "'Atkinson Hyperlegible', sans-serif",
    "Merriweather (serif)": "'Merriweather', serif",
    "Georgia (serif)": "Georgia, 'Times New Roman', serif",
    "Roboto Mono (monospace)": "'Roboto Mono', monospace",
}
GOOGLE_FONTS = {"Inter", "Roboto", "Open Sans", "Lato", "Atkinson Hyperlegible", "Merriweather", "Roboto Mono"}
TEXT_SIZES = {"Small": 14, "Normal": 16, "Large": 18, "Larger": 20, "Largest": 22}
# Table color schemes: (cell background, every other row, text), for the light and the dark theme
TABLE_COLORS = {
    "Default": None,
    "Gray stripes": {"light": ("#ffffff", "#f0f2f6", "#191919"), "dark": ("#0e1117", "#1f232c", "#efefef")},
    "Blue stripes": {"light": ("#ffffff", "#e3eefc", "#10233f"), "dark": ("#0e1117", "#142844", "#e3eefc")},
    "Green stripes": {"light": ("#ffffff", "#e3f4e8", "#123222"), "dark": ("#0e1117", "#143524", "#e3f4e8")},
    "Warm": {"light": ("#fffaf2", "#fbecd6", "#3a2512"), "dark": ("#17120c", "#2e2214", "#fbecd6")},
    "High contrast": {"light": ("#ffffff", "#ffffff", "#000000"), "dark": ("#000000", "#000000", "#ffffff")},
    "Custom": None,
}
DISPLAY_DEFAULTS = {"display_font": "Default", "display_size": "Normal", "display_table": "Default",
                    "display_bg": "#ffffff", "display_stripe": "#e3eefc", "display_text": "#191919"}
# Coloring every cell takes about a second per 40,000 cells, so bigger tables keep the default colors
MAX_STYLED_CELLS = 40_000


def theme_type():
    try:
        return st.context.theme.type or "dark"
    except Exception:
        return "dark"


def table_colors():
    """(background, stripe, text) for tables, or None to leave them as Streamlit draws them."""
    choice = st.session_state.get("display_table", "Default")
    if choice == "Custom":
        return tuple(st.session_state.get(k, DISPLAY_DEFAULTS[k]) for k in ("display_bg", "display_stripe", "display_text"))
    scheme = TABLE_COLORS.get(choice)
    return scheme[theme_type()] if scheme else None


def styled(df):
    """The table with the viewer's table colors, as a pandas Styler (or unchanged with the default colors)."""
    colors = table_colors()
    if colors is None or df.empty or df.size > MAX_STYLED_CELLS:
        return df
    background, stripe, text = colors
    rows = np.where(np.arange(len(df)) % 2 == 1, f"background-color: {stripe}", f"background-color: {background}")
    css = pd.DataFrame(np.repeat((pd.Series(rows) + f"; color: {text}").to_numpy()[:, None], df.shape[1], axis=1),
                       index=df.index, columns=df.columns)
    return df.style.apply(lambda _: css, axis=None)


def reset_display():
    for key, value in DISPLAY_DEFAULTS.items():
        st.session_state[key] = value


def display_settings():
    """Sidebar controls for the font, text size and table colors, and the CSS that applies them."""
    for key, value in DISPLAY_DEFAULTS.items():
        st.session_state.setdefault(key, value)
    with st.sidebar.expander("Display"):
        st.selectbox("Font", list(FONTS), key="display_font")
        st.select_slider("Text size", list(TEXT_SIZES), key="display_size")
        st.selectbox("Table colors", list(TABLE_COLORS), key="display_table",
                     help="Colors for the cells of every table. Header colors follow the light or dark theme, and "
                          "very big tables (over 40,000 cells) keep the default colors so they stay fast.")
        if st.session_state.display_table == "Custom":
            left, middle, right = st.columns(3)
            left.color_picker("Fill", key="display_bg")
            middle.color_picker("Stripe", key="display_stripe")
            right.color_picker("Text", key="display_text")
        st.button("Reset display", width="stretch", on_click=reset_display)
        st.caption("Tables and charts keep their own font and size.")

    css = [f"html {{ font-size: {TEXT_SIZES[st.session_state.display_size]}px; }}"]
    family = FONTS.get(st.session_state.display_font)
    if family:
        name = family.split(",")[0].strip("'")
        if name in GOOGLE_FONTS:
            css.insert(0, f"@import url('https://fonts.googleapis.com/css2?family={name.replace(' ', '+')}"
                          ":wght@400;600;700&display=swap');")
        # Streamlit sets the font on many elements itself, so this covers all of them except icons and code
        css.append(f".stApp, .stApp *:not([data-testid='stIconMaterial']):not(code):not(pre) "
                   f"{{ font-family: {family}; }}")
    st.html(f"<style>{' '.join(css)}</style>")


# ---------------------------------------------------------------- tables

# On phones, Streamlit's table (a drawn canvas) garbles while swiping sideways: columns redraw out of
# order and headers drift from their columns. Phones get a plain HTML table instead, which scrolls like
# the rest of the page. Phones lose sorting and the table toolbar; computers keep st.dataframe.
PHONE_AGENT = re.compile(r"Mobi|Android|iPhone|iPod", re.IGNORECASE)
PHONE_MAX_ROWS = 1000   # more than this would make the page slow on a phone


def on_phone():
    """True on a phone (by its browser's User-Agent), or with ?phone=1 in the address for testing.

    Off switch: phone_tables = false at the top of the app's secrets gives phones st.dataframe again.
    """
    try:
        if st.secrets.get("phone_tables", True) is False:
            return False
    except Exception:   # no secrets file at all
        pass
    if st.query_params.get("phone") == "1":
        return True
    try:
        return bool(PHONE_AGENT.search(st.context.headers.get("User-Agent") or ""))
    except Exception:
        return False


def cell_html(value, config):
    """One cell as HTML, formatted the way the column's st.column_config would show it."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA or value is pd.NaT:
        return ""
    kind = (config or {}).get("type_config", {})
    if kind.get("type") == "link" and isinstance(value, str):
        text = value
        if kind.get("display_text"):
            found = re.search(kind["display_text"], value)
            if found and found.groups():
                text = unquote(found.group(1))
        return f'<a href="{escape(value, quote=True)}" target="_self">{escape(text)}</a>'
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        if kind.get("format"):
            try:
                return escape(kind["format"] % value)
            except (TypeError, ValueError):
                pass
        if float(value).is_integer():
            return str(int(value))
        return f"{value:.2f}"
    return escape(str(value))


def phone_table(df, column_config=None):
    """A plain HTML table: scrolls natively in both directions, with the header kept in view."""
    config = column_config or {}
    shown = df.head(PHONE_MAX_ROWS)
    dark = theme_type() == "dark"
    head_bg, head_fg, line = ("#262730", "#fafafa", "#3a3c48") if dark else ("#f0f2f6", "#31333f", "#e1e4ea")
    colors = table_colors()
    numeric = {c: pd.api.types.is_numeric_dtype(shown[c]) for c in shown.columns}
    header = "".join(f'<th title="{escape(str((config.get(c) or {}).get("help") or ""), quote=True)}"'
                     f'{" class=num" if numeric[c] else ""}>{escape(str(c).strip())}</th>' for c in shown.columns)
    rows = []
    for i, values in enumerate(shown.itertuples(index=False, name=None)):
        style = ""
        if colors:
            background, stripe, text = colors
            style = f' style="background:{stripe if i % 2 else background};color:{text}"'
        cells = "".join(f'<td{" class=num" if numeric[c] else ""}>{cell_html(v, config.get(c))}</td>'
                        for c, v in zip(shown.columns, values))
        rows.append(f"<tr{style}>{cells}</tr>")
    note = (f'<p class="phone-note">Showing the first {PHONE_MAX_ROWS:,} of {len(df):,} rows.</p>'
            if len(df) > PHONE_MAX_ROWS else "")
    st.html(f"""<style>
.phone-table {{ max-height: 26rem; overflow: auto; border: 1px solid {line}; border-radius: 0.5rem; }}
.phone-table table {{ border-collapse: separate; border-spacing: 0; font-size: 0.8rem; width: 100%; }}
.phone-table th {{ position: sticky; top: 0; background: {head_bg}; color: {head_fg}; font-weight: 600; z-index: 1; }}
.phone-table th, .phone-table td {{ padding: 0.35rem 0.6rem; white-space: nowrap; text-align: left;
  border-bottom: 1px solid {line}; }}
.phone-table .num {{ text-align: right; }}
.phone-note {{ font-size: 0.75rem; opacity: 0.7; margin: 0.25rem 0 0; }}
</style><div class="phone-table"><table><thead><tr>{header}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>{note}""")


def render_table(df, column_config=None):
    """Show a table: st.dataframe on a computer, phone_table on a phone."""
    if on_phone():
        phone_table(df, column_config)
    else:
        st.dataframe(styled(df), hide_index=True, width="stretch", column_config=column_config)


def show_table(df, select_key=None, as_percent=None, help_text=None):
    """Show a table with readable headers. With select_key, one row can be selected; returns the selection.

    as_percent: format the distance columns as percents. Defaults to the sidebar switch; pass False for
    distances read from the plain tables (the Compare page).
    help_text: column tooltips that replace the usual ones, keyed by readable header.
    """
    columns = stat_columns(percent() if as_percent is None else as_percent, help_text)
    if select_key is None or on_phone():   # phones pick a row with a selectbox instead (see round_table)
        return render_table(readable(with_links(df)), columns)
    return st.dataframe(styled(readable(with_links(df))), hide_index=True, width="stretch", column_config=columns,
                        on_select="rerun", selection_mode="single-row", key=select_key)


# Parts of the FullCode a round table can be filtered by: (column, label)
CODE_PARTS = [("event", "Event"), ("year", "Year"), ("comp_type", "Comp Type"), ("division", "Division"),
              ("dancer_role", "Role"), ("round_name", "Round")]
BLANK = "(none)"
ROUND_COLUMNS = ["name", "year", "event", "full_code", "round", "dancer_role", "partner"]


def code_filters(rows, parts, key):
    """A row of multi-selects, one per part of the FullCode. Returns which rows match all of them."""
    blanks = {column: rows[column].fillna(BLANK) for column in ("dancer_role", "role", "division") if column in rows}
    values_of = rows.assign(**blanks)
    keep = pd.Series(True, index=rows.index)
    for box, (column, label) in zip(st.columns(len(parts)), parts):
        values = sorted(values_of[column].dropna().unique().tolist(), reverse=column == "year")
        picked = box.multiselect(label, values, key=f"{key}_{column}", placeholder="All")
        if picked:
            keep &= values_of[column].isin(picked)
    return keep


# Round tables of dancers' results: the distance stats describe the judges' marks for that one entry
DANCER_ROUND_HELP = {
    "Mean": "Average distance between the judges' marks for this entry and its place. " + DISTANCE_HELP
            + UNITS_HELP,
    "Min": "The judge whose mark was closest to this entry's result." + UNITS_HELP,
    "Max": "The judge whose mark was furthest from this entry's result." + UNITS_HELP,
    "Judges": "How many judges marked the round.",
}


def round_table(rows, scoring, columns):
    """Every round of one scoring type, with multi-select filters on the parts of the FullCode."""
    st.markdown(f"**Every {scoring} Round**", help="One row per round they danced. Narrow it with the filters; "
                                                   "each picks parts of the round's Full Code.")
    table = rows.loc[code_filters(rows, CODE_PARTS, f"filter_{scoring}"), columns]
    selectable = scoring in ("RP", "RW")
    phone = on_phone()
    st.caption(f"{len(table)} of {len(rows)} rounds" +
               (f"  ·  {'Pick a round below' if phone else 'Select a row'} to chart how far each judge was from "
                "that result." if selectable else ""))
    event = show_table(table, select_key=f"table_{scoring}" if selectable else None, help_text=DANCER_ROUND_HELP)
    st.download_button(f"Download these {scoring} rounds as CSV", readable(table).to_csv(index=False).encode("utf-8"),
                       file_name=f"dancer_rounds_{scoring}.csv", mime="text/csv", key=f"csv_{scoring}")
    if selectable and phone:   # a phone's table can't select rows, so pick the round here
        labels = [f"{r.year} {r.event} · {r.round}" if {"year", "event", "round"} <= set(table.columns) else r.full_code
                  for r in table.itertuples()]
        choice = st.selectbox("Chart a round", range(len(table)), format_func=labels.__getitem__, index=None,
                              placeholder="Pick a round…", key=f"pick_{scoring}")
        picked = [] if choice is None else [choice]
    else:
        picked = event.selection.rows if selectable and event is not None else []
    if picked and picked[0] < len(table):
        couple_chart(rows.loc[table.index[picked[0]]], scoring)


def couple_chart(row, scoring):
    """The distribution chart for one dancer's result in one RP or RW round."""
    title = f"**{row['name']} · {row.event} {row.year} · {row['round']} · Place {row.placement}**"
    marks = query(f"""
        SELECT distance FROM {t("judge_marks")}
        WHERE full_code = $code AND entry_no = $entry AND distance IS NOT NULL
    """, code=row.full_code, entry=int(row.entry_no)) if pd.notna(row.entry_no) and pd.notna(row.placement) else pd.DataFrame()
    stats = row[["min", "q1", "mean", "q3", "max"]].astype(float)
    if marks.empty or stats.isna().any():
        st.info("There are no judge marks for this result, so it can't be charted.")
        return
    with st.container(border=True):
        st.markdown(title)
        st.altair_chart(distance_chart(marks.distance, stats, scoring, as_percent=percent()), width="stretch")
        st.markdown(COUPLE_EXPLAINED.format(unit=unit(scoring),
                                            judges=len(marks), link=round_link(row.full_code)))


YN_EXPLAINED = """
**What the stats mean**
- **Rounds**: YN rounds danced. **Prelims / Quarters / Semis**: how many of each.
- **Advanced**: rounds where they were called back to the next round. **Callback %**: Advanced ÷ Rounds.
- **Judges**: how many judges marked that round.
- **Yeses**: how many of those judges voted yes for the dancer. Alternate marks (4.5, 4.3, …) count as no.
- **Result**: *Advanced* if they were called back, *Out* if not.
- **Entries**: how many competitors were in that round.
"""

PLACEMENT_EXPLAINED = """
**What the stats mean**
- **Finals**: finals danced. **Wins**: 1st place in a final. **Podiums**: 1st, 2nd or 3rd in a final.
- **Best Place / Avg Place**: their best and average place in finals. **Win %**: Wins ÷ Finals.
- **Avg Finalists**: the average number of entries in those finals.
- **Place**: where they finished in that round. **Judges**: how many judges marked it.
  **Entries**: how many competitors were in it.

The judge stats measure how far each judge's mark was from the dancer's result, in {unit}.
0 means the judge matched the result exactly.
- **Mean**: the average distance across the judges.
- **Min / Max**: the closest and furthest judge.
- **Q1 / Q3**: the 25th and 75th percentiles: a quarter of the judges were closer than Q1, a quarter further than Q3.
- **IQR**: Q3 − Q1, the spread of the middle half of the judges. Bigger means the judges disagreed more.
"""


def explain(text):
    with st.container(border=True):
        st.markdown(text)


def callback_section(rows):
    """Stats for YN rounds: judges vote yes/no, and the dancer either advances or is out."""
    st.subheader("Callback Rounds (YN)")
    st.caption("Judges vote yes or no on each dancer. Advanced means they were called back to the next round.")
    if rows.empty:
        st.info("No YN rounds for these dancers.")
        return
    cols = st.columns(3)
    cols[0].metric("Rounds", len(rows), help="YN rounds danced: prelims, quarters and semis.")
    cols[1].metric("Advanced", int(rows.advanced.sum()), help="Rounds where they were called back.")
    cols[2].metric("Callback Rate", f"{100 * rows.advanced.mean():.0f}%",
                   help="Share of YN rounds where they were called back.")
    table = rows.groupby("name").agg(
        rounds=("full_code", "size"), advanced=("advanced", "sum"),
        prelims=("round_id", lambda s: int((s == 1).sum())),
        quarters=("round_id", lambda s: int((s == 3).sum())),
        semis=("round_id", lambda s: int((s == 2).sum())),
    ).reset_index()
    table["callback_rate"] = (100 * table.advanced / table.rounds).round(0)
    explain(YN_EXPLAINED)
    show_table(table)
    round_table(rows, "YN", ROUND_COLUMNS + ["result", "num_judges", "yes_votes", "size"])


def placement_section(rows, title, explanation):
    """Stats for RP or RW rounds, where every dancer gets a place."""
    st.subheader(title)
    st.caption(explanation)
    if rows.empty:
        st.info(f"No {title.split('(')[-1].rstrip(')')} rounds for these dancers.")
        return
    finals = rows[rows.round_id == FINAL_ROUND]
    others = len(rows) - len(finals)
    cols = st.columns(4)
    cols[0].metric("Finals", len(finals), help="Finals danced with this scoring.")
    cols[1].metric("Wins", int((finals.placement == 1).sum()), help=WIN_HELP)
    cols[2].metric("Podiums", int((finals.placement <= 3).sum()), help="1st, 2nd or 3rd place in a final.")
    cols[3].metric("Average Place", f"{finals.placement.mean():.1f}" if len(finals) else "–",
                   help="Average place in finals. Lower is better.")
    if others:
        st.caption(f"Also {others} non-final rounds scored this way (placed but not counted as wins).")
    explain(PLACEMENT_EXPLAINED.format(unit=unit(rows.scoring.iloc[0])))
    if len(finals):
        table = finals.groupby("name").agg(
            finals=("full_code", "size"), wins=("placement", lambda s: int((s == 1).sum())),
            podiums=("placement", lambda s: int((s <= 3).sum())), best_place=("placement", "min"),
            avg_place=("placement", "mean"), avg_field=("size", "mean"),
        ).reset_index()
        table["win_rate"] = (100 * table.wins / table.finals).round(0)
        table[["avg_place", "avg_field"]] = table[["avg_place", "avg_field"]].round(1)
        show_table(table)
    round_table(rows, rows.scoring.iloc[0],
                ROUND_COLUMNS + ["placement", "num_judges", "size", "mean", "min", "q1", "q3", "max", "iqr"])


def dancer_stats():
    st.header("Dancer Stats")
    st.caption("Names are matched without case or accents, so Mcclure and McClure are the same dancer. "
               "Different spellings of a name count as different dancers.")
    dancers = query("""
        SELECT dancer_key, FIRST(dancer ORDER BY n DESC, dancer) AS name, SUM(n) AS rounds   -- most used spelling
        FROM (SELECT dancer_key, dancer, COUNT(*) AS n FROM dancer_rounds GROUP BY ALL)
        GROUP BY dancer_key ORDER BY name, dancer_key
    """)
    labels = dict(zip(dancers.name + "  (" + dancers.rounds.astype(str) + " rounds)", dancers.dancer_key))
    picked = st.multiselect("Dancers", list(labels), placeholder="Type names…")
    if not picked:
        st.info("Pick one or more dancers.")
        return
    keys = tuple(labels[p] for p in picked)
    rows = query(f"""
        SELECT r.dancer_key, r.dancer, r.year, e.name AS event, r.full_code, r.comp_type, d.code AS division,
               r.role, ro.name AS round, r.round_id, r.scoring, r.dancer_role, r.partner, r.placement,
               r.advanced, r.num_judges, r.yes_votes, r.size, r.entry_no,
               -- How far the judges were from this finalist's result (RP/RW rounds)
               r.mean, r.min, r.q1, r.q3, r.max, r.median, r.sd
        FROM {t("dancer_rounds")} r {NAMES}
        WHERE r.dancer_key IN (SELECT UNNEST($keys))
        ORDER BY r.year DESC, event, r.full_code
    """, keys=keys)
    names = dict(zip(dancers.dancer_key, dancers.name))
    rows["name"] = rows.dancer_key.map(names)
    finals = rows[(rows.round_id == FINAL_ROUND) & rows.placement.notna()]

    cols = st.columns(4)
    cols[0].metric("Events", rows[["event", "year"]].drop_duplicates().shape[0],
                   help="Events with at least one scored round for these dancers. Each year of an event counts "
                        "once.")
    cols[1].metric("Scored Rounds", len(rows), help=COLUMN_HELP["Scored Rounds"])
    cols[2].metric("Finals", len(finals), help="Finals scored by relative placement (RP) or average score (RW).")
    cols[3].metric("Wins", int((finals.placement == 1).sum()), help=WIN_HELP)

    st.subheader("By Dancer", help="One row per dancer you picked.")
    overview_table = rows.groupby("name").agg(
        events=("event", lambda s: rows.loc[s.index, ["event", "year"]].drop_duplicates().shape[0]),
        first_year=("year", "min"), last_year=("year", "max"), scored_rounds=("full_code", "size"),
        divisions=("division", lambda s: ", ".join(sorted(set(s.dropna())))),
    ).reset_index()
    show_table(overview_table)

    rows["round_name"] = rows["round"]
    rows["round"] = round_label(rows)
    rows["result"] = rows.advanced.map({True: "Advanced", False: "Out"})
    rows["iqr"] = rows.q3 - rows.q1

    st.divider()
    callback_section(rows[rows.scoring == "YN"])
    st.divider()
    placement_section(rows[rows.scoring == "RP"], "Relative Placement (RP)",
                      "Judges rank every couple; places come from the majority of judges' rankings.")
    st.divider()
    placement_section(rows[rows.scoring == "RW"], "Average Score (RW)",
                      "Judges give each couple a score; places come from the average score.")

    if len(keys) > 1:
        st.divider()
        shared = rows.groupby("full_code").filter(lambda g: g.dancer_key.nunique() > 1)
        if not shared.empty:
            st.subheader("Rounds They Shared", help="Rounds where two or more of the dancers you picked competed.")
            together = shared.groupby(["year", "event", "full_code"]).agg(
                dancers=("name", lambda s: ", ".join(sorted(set(s))))).reset_index()
            show_table(together.sort_values(["year", "event"], ascending=[False, True]),
                       help_text={"Dancers": "The dancers you picked who were in this round."})


# ---------------------------------------------------------------- compare two datasets

COMPARE_PAGE = "Compare"
SOURCES = ["Rounds", "Dancers"]
JUDGE_SOURCE = "Judges"   # only for signed-in viewers with judge access, and only their own judges
SCORINGS = {"RP": "Relative Placement (RP)", "RW": "Average Score (RW)", "YN": "Callbacks (YN)"}
# Table columns for each source; RP and RW rounds share theirs
COMPARE_COLUMNS = {
    ("Rounds", "YN"): ["year", "event", "full_code", "round", "num_judges", "size", "correct", "total",
                       "percent_correct"],
    ("Rounds", "RP"): ["year", "event", "full_code", "round", "num_judges", "size", "mean", "median", "min", "q1",
                       "q3", "max", "iqr"],
    ("Judges", "YN"): ["judge", "year", "event", "full_code", "round", "size", "correct", "total", "percent_correct"],
    ("Judges", "RP"): ["judge", "year", "event", "full_code", "round", "size", "mean", "median", "min", "q1", "q3",
                       "max", "iqr"],
    ("Dancers", "YN"): ROUND_COLUMNS + ["result", "num_judges", "yes_votes", "size"],
    ("Dancers", "RP"): ROUND_COLUMNS + ["placement", "num_judges", "size", "mean", "min", "q1", "q3", "max", "iqr"],
}
# What identifies the person in a row, so a dataset's contents can be told apart
PERSON_COLUMN = {"Judges": "judge_id", "Dancers": "dancer_key"}


def compare_people(source, access=None):
    """The judges or dancers a dataset can be built from: {label: id as text}.

    Judges: only those the viewer may see (access, from viewer_access); none without access.
    """
    if source == "Judges":
        if access is None:
            return {}
        judges = allowed(query("""
            SELECT j.judge_id, j.name
            FROM (SELECT judge_id FROM judge_rp UNION DISTINCT SELECT judge_id FROM judge_yn)
            JOIN judges j USING (judge_id)
            WHERE NOT STARTS_WITH(j.name, 'JUDGE ') ORDER BY name
        """), access)
        return dict(zip(judges.name, judges.judge_id.astype(str)))
    dancers = query("""
        SELECT dancer_key, FIRST(dancer ORDER BY n DESC, dancer) AS name, SUM(n) AS rounds   -- most used spelling
        FROM (SELECT dancer_key, dancer, COUNT(*) AS n FROM dancer_rounds GROUP BY ALL)
        GROUP BY dancer_key ORDER BY name, dancer_key
    """)
    return dict(zip(dancers.name + "  (" + dancers.rounds.astype(str) + " rounds)", dancers.dancer_key))


def compare_rows(source, scoring, people):
    """Every round of one scoring type for a source: all rounds, or those of the given judges or dancers."""
    order = "ORDER BY r.year DESC, event, r.full_code"
    if source == "Rounds" and scoring == "YN":
        rows = query(f"""
            SELECT r.full_code, r.year, e.name AS event, r.comp_type, d.code AS division, r.role, ro.name AS round,
                   r.round_id, r.num_judges, r.size, r.correct, r.total, r.percent_correct
            FROM round_yn r {NAMES} {order}
        """)
    elif source == "Rounds":
        rows = query(f"""
            SELECT r.full_code, r.year, e.name AS event, r.comp_type, d.code AS division, r.role, ro.name AS round,
                   r.round_id, r.num_judges, r.size, r.mean, r.median, r.min, r.q1, r.q3, r.max
            FROM {t("round_rp")} r {NAMES} WHERE r.scoring = $scoring {order}
        """, scoring=scoring)
    elif source == "Judges":
        stats = ("r.correct, r.total, r.percent_correct" if scoring == "YN"
                 else "r.mean, r.median, r.min, r.q1, r.q3, r.max")
        rows = query(f"""
            SELECT j.name AS judge, CAST(r.judge_id AS STRING) AS judge_id, r.full_code, r.year, e.name AS event,
                   r.comp_type, d.code AS division, r.role, ro.name AS round, r.round_id, r.size, {stats}
            FROM {'judge_yn' if scoring == 'YN' else t('judge_rp')} r {NAMES}
            JOIN judges j USING (judge_id)
            WHERE TRUE {'' if people is None else 'AND CAST(r.judge_id AS STRING) IN (SELECT UNNEST($people))'}
              {'' if scoring == 'YN' else 'AND r.scoring = $scoring'}
            {order}
        """, **({} if people is None else {"people": people}), **({} if scoring == "YN" else {"scoring": scoring}))
    else:
        rows = query(f"""
            SELECT r.dancer_key, r.dancer, r.year, e.name AS event, r.full_code, r.comp_type, d.code AS division,
                   r.role, ro.name AS round, r.round_id, r.scoring, r.dancer_role, r.partner, r.placement,
                   r.advanced, r.num_judges, r.yes_votes, r.size, r.entry_no,
                   r.mean, r.min, r.q1, r.q3, r.max, r.median
            FROM {t("dancer_rounds")} r {NAMES}
            WHERE r.scoring = $scoring {"" if people is None else "AND r.dancer_key IN (SELECT UNNEST($people))"}
            {order}
        """, scoring=scoring, **({} if people is None else {"people": people}))
        names = {key: label.rsplit("  (", 1)[0] for label, key in compare_people("Dancers").items()}
        rows["name"] = rows.dancer_key.map(names)
        rows["result"] = rows.advanced.map({True: "Advanced", False: "Out"})
    rows["round_name"] = rows["round"]
    rows["round"] = round_label(rows)
    if "q3" in rows:
        rows["iqr"] = rows.q3 - rows.q1
    return rows


def compare_dataset(side, source, scoring, access=None):
    """One dataset: its name, the judges or dancers in it, FullCode filters and its rounds.

    Returns (name, rows); rows is None until the dataset can be built.
    """
    with st.container(border=True):
        st.subheader(f"Dataset {side}")
        name = st.text_input("Name", f"Dataset {side}", key=f"cmp_name_{side}",
                             help="Shown on the charts and in the comparison table.").strip() or f"Dataset {side}"
        people = ()
        if source != "Rounds":
            options = compare_people(source, access)
            # Like Rounds: no names picked means every dancer, or every judge
            noun = source.lower()
            if source == "Judges" and access != ALL_JUDGES:
                tip = ("Leave empty for every judge's rounds, without their names. You can pick only your own "
                       "judges, to compare them with any set of rounds.")
                placeholder = "All judges (pick yours to narrow)"
            else:
                tip, placeholder = f"Leave empty for every {noun[:-1]}'s results.", f"All {noun} (type names to narrow)"
            picked = st.multiselect(source, list(options), key=f"cmp_{side}_{source}_people",
                                    placeholder=placeholder, help=tip)
            people = tuple(options[p] for p in picked) or None
        rows = compare_rows(source, scoring, people)
        parts = [(c if c != "dancer_role" or source == "Dancers" else "role", label) for c, label in CODE_PARTS]
        table = rows[code_filters(rows, parts, f"cmp_{side}_{source}_{scoring}")]
        st.caption(f"{len(table)} of {len(rows)} rounds")
        columns = COMPARE_COLUMNS[source, "YN" if scoring == "YN" else "RP"]
        if source == "Judges" and access != ALL_JUDGES:   # viewers never see other judges' names
            columns = [c for c in columns if c != "judge"]
        show_table(table[columns],
                   as_percent=percent() and scoring != "YN",
                   help_text=DANCER_ROUND_HELP if source == "Dancers" else
                   {"Correct": "This judge's yes marks that went to dancers who advanced.",
                    "Total": "This judge's yes marks in the round.",
                    "Callback Accuracy": "Correct ÷ Total for this judge in the round."} if source == "Judges"
                   else None)
        return name, table


@st.cache_data(ttl=3600, show_spinner=False)
def table_columns(table):
    """The column names of a table in the dataset (empty if they can't be read)."""
    try:
        return set(query("SELECT column_name FROM INFORMATION_SCHEMA.COLUMNS WHERE table_name = $t",
                         t=table).column_name)
    except Exception:
        return set()


def judge_distances(rows):
    """Every mark the judges in rows gave in their rounds, as a distance from the result.

    judge_marks numbers the judges by column (judge_no). Returns None if it can't be tied to a judge.
    """
    wanted = rows[["judge_id", "full_code"]].astype(str).drop_duplicates()
    codes = tuple(sorted(set(wanted.full_code)))
    if "judge_id" in table_columns("judge_marks"):
        judge, join = "m.judge_id", ""
    elif "judge_no" in table_columns("judge_rp") and "judge_no" in table_columns("judge_marks"):
        judge, join = "j.judge_id", "JOIN judge_rp j ON j.full_code = m.full_code AND j.judge_no = m.judge_no"
    else:
        return None
    try:
        # Every mark in those rounds, then only those by the dataset's judges (fast even for every judge)
        marks = query(f"""
            SELECT CAST({judge} AS STRING) AS judge_id, m.full_code, m.distance
            FROM {t("judge_marks")} m JOIN dancer_rp d USING (full_code, entry_no) {join}
            WHERE m.full_code IN (SELECT UNNEST($codes)) AND d.placement IS NOT NULL AND m.distance IS NOT NULL
        """, codes=codes)
        return marks.merge(wanted, on=["judge_id", "full_code"]).set_index("full_code").distance
    except Exception:
        return None


def compare_distances(source, rows):
    """The judges' distances from the result behind one RP or RW dataset (None if they can't be read).

    Indexed by FullCode, so the intervals can treat each round as one unit.
    """
    if source == "Judges":
        return judge_distances(rows)
    if source == "Rounds":
        return query(f"""
            SELECT m.full_code, m.distance FROM {t("judge_marks")} m JOIN dancer_rp d USING (full_code, entry_no)
            WHERE m.full_code IN (SELECT UNNEST($codes)) AND d.placement IS NOT NULL AND m.distance IS NOT NULL
        """, codes=tuple(sorted(set(rows.full_code)))).set_index("full_code").distance
    # Dancers: the marks for each of their placed entries (a couple in the dataset twice counts once)
    placed = rows[rows.entry_no.notna() & rows.placement.notna()]
    if placed.empty:
        return pd.Series(dtype=float)
    entries = placed[["full_code", "entry_no"]].astype({"entry_no": int}).drop_duplicates()
    marks = query(f"""
        SELECT full_code, entry_no, distance FROM {t("judge_marks")}
        WHERE full_code IN (SELECT UNNEST($codes)) AND distance IS NOT NULL
    """, codes=tuple(sorted(set(entries.full_code))))
    return marks.astype({"entry_no": int}).merge(entries, on=["full_code", "entry_no"]).set_index("full_code").distance


def summary(values):
    """Min, Q1, Median, Mean, Q3 and Max of some values, in the form distance_chart takes."""
    v = values.astype(float)
    return pd.Series({"min": v.min(), "q1": v.quantile(0.25), "median": v.median(), "mean": v.mean(),
                      "q3": v.quantile(0.75), "max": v.max()})


def compare_measure(source, scoring, datasets):
    """What gets charted for each dataset: the values, and how to label and explain them."""
    as_percent = percent() and scoring != "YN"
    units = unit(scoring) if as_percent else ("places" if scoring == "RP" else "points")
    if scoring == "YN":
        if source == "Dancers":
            values = [100 * rows.yes_votes / rows.num_judges for _, rows in datasets]
            return dict(values=values, kind="YN", x_max=100.0, x_title="Judges Voting Yes (%)", count="Rounds",
                        value="Yes Votes (%)", y_title="Share of Rounds (%)", text=COMPARE_YN_DANCERS)
        values = [rows.percent_correct for _, rows in datasets]
        return dict(values=values, kind="YN", x_max=100.0, x_title="Callback Accuracy per Round (%)", count="Rounds",
                    value="Accuracy (%)", y_title="Share of Rounds (%)",
                    text=COMPARE_YN_JUDGES if source == "Judges" else COMPARE_YN_ROUNDS)
    values = [compare_distances(source, rows) for _, rows in datasets]
    if any(v is None for v in values):   # judges' marks can't be told apart: chart each round's average
        values = [rows["mean"] for _, rows in datasets]
        return dict(values=values, kind="avg", x_max=None, x_title=f"Judge's Average Distance per Round ({units})",
                    count="Rounds", value="Avg Distance", y_title="Share of Rounds (%)",
                    text=COMPARE_JUDGE_AVERAGES.format(unit=units), percent=as_percent)
    return dict(values=values, kind="pct" if as_percent else scoring, x_max=None,
                x_title=f"Distance from Result ({units})", count="Marks", value="Distance",
                y_title="Share of Judges' Marks (%)", text=COMPARE_DISTANCES.format(unit=units), percent=as_percent)


COMPARE_DISTANCES = """
Each bar is a share of the dataset's judge marks: for every finalist in its rounds, how far each judge's mark was
from that finalist's result ({unit}). Both charts use the same axes, so their shapes can be compared directly.
- **Min / Max**: the closest and furthest any judge was. **Mean** (solid line): the average distance.
- **Q1 / Q3**: a quarter of the marks were closer than Q1, a quarter further than Q3. The shaded band between them
  is the **IQR**. A dataset with its bars further left had judges closer to the results.
"""
COMPARE_JUDGE_AVERAGES = """
Each bar is a share of the dataset's rounds: the judge's average distance from the results in that round ({unit}).
The judges' individual marks can't be matched to a judge yet, so this charts each round's average instead.
**Min / Max**, **Mean** (solid line) and **Q1 / Q3** (the shaded **IQR** between them) are taken over those rounds.
"""
COMPARE_YN_ROUNDS = """
Each bar is a share of the dataset's rounds: the round's callback accuracy, the share of all the judges' yes marks
that went to dancers who advanced. **Min / Max**, **Mean** (solid line) and **Q1 / Q3** (the shaded **IQR** between
them) are taken over the rounds. Further right means the judges agreed more with who advanced.
"""
COMPARE_YN_JUDGES = """
Each bar is a share of the dataset's rounds: the judge's callback accuracy in that round, the share of their yes
marks that went to dancers who advanced. **Min / Max**, **Mean** (solid line) and **Q1 / Q3** (the shaded **IQR**
between them) are taken over the rounds. **Overall Accuracy** in the table pools every mark.
"""
COMPARE_YN_DANCERS = """
Each bar is a share of the dataset's rounds: the share of that round's judges who voted yes for the dancer.
Alternate marks count as no. **Min / Max**, **Mean** (solid line) and **Q1 / Q3** (the shaded **IQR** between them)
are taken over the rounds. **Callback %** in the table is the share of rounds where they advanced.
"""


def overlay_chart(series, kind, x_max, x_title, y_title):
    """Both datasets' curves on one chart, in their own colors, with each dataset's mean marked."""
    colors = chart_colors()
    curves, means = [], []
    for name, values, stats in series:
        curve = distribution(values.dropna().astype(float), kind, x_max)[1].assign(dataset=name)
        curves.append(curve)
        means.append({"dataset": name, "value": float(stats["mean"])})
    names = [name for name, _, _ in series]
    color = alt.Color("dataset:N", scale=alt.Scale(domain=names, range=[colors["a"], colors["b"]]),
                      legend=alt.Legend(title=None, orient="top"))
    x = alt.X("distance:Q", title=x_title,
              scale=alt.Scale(domain=[-0.5, x_max + 0.5] if kind == "RP" else [0, x_max * 1.05], nice=False),
              axis=alt.Axis(values=list(range(int(x_max) + 1)), format="d") if kind == "RP" else alt.Axis())
    line = alt.Chart(pd.concat(curves)).mark_line(strokeWidth=2, interpolate="monotone", point=kind == "RP").encode(
        x=x, y=alt.Y("percent:Q", title=y_title), color=color,
        tooltip=[alt.Tooltip("dataset:N", title="Dataset"), alt.Tooltip("distance:Q", title="Value", format=".2f"),
                 alt.Tooltip("percent:Q", title="Share (%)", format=".1f")])
    rule = alt.Chart(pd.DataFrame(means)).mark_rule(strokeWidth=1.5, strokeDash=[4, 3]).encode(
        x="value:Q", color=color,
        tooltip=[alt.Tooltip("dataset:N", title="Dataset"), alt.Tooltip("value:Q", title="Mean", format=".2f")])
    return alt.layer(line, rule).properties(height=340)


def compare_table(source, scoring, datasets, measure):
    """One row of stats per dataset, and the difference between them."""
    rows_out = []
    for (name, rows), values in zip(datasets, measure["values"]):
        stats = summary(values)
        row = {"Dataset": name, "Rounds": len(rows)}
        if measure["count"] != "Rounds":
            row[measure["count"]] = len(values)
        if scoring == "YN" and source == "Dancers":
            row["Callback %"] = 100 * rows.advanced.mean()
        elif scoring == "YN":
            row["Overall Accuracy"] = 100 * rows.correct.sum() / rows.total.sum() if rows.total.sum() else np.nan
        elif source == "Dancers":
            finals = rows[(rows.round_id == FINAL_ROUND) & rows.placement.notna()]
            row.update({"Finals": len(finals), "Wins": int((finals.placement == 1).sum()),
                        "Avg Place": finals.placement.mean()})
        row.update({"Mean": stats["mean"], "Median": stats["median"], "Min": stats["min"], "Q1": stats.q1,
                    "Q3": stats.q3, "Max": stats["max"], "IQR": stats.q3 - stats.q1})
        rows_out.append(row)
    table = pd.DataFrame(rows_out)
    numbers = table.columns.drop("Dataset")
    difference = table[numbers].iloc[1] - table[numbers].iloc[0]
    table.loc[len(table)] = {"Dataset": f"{table.Dataset[1]} − {table.Dataset[0]}", **difference.to_dict()}
    percents = {"Callback %", "Overall Accuracy"} | ({"Mean", "Median", "Min", "Q1", "Q3", "Max", "IQR"}
                                                     if scoring == "YN" or measure.get("percent") else set())
    value = measure["value"].replace(" (%)", "").lower()
    tips = {
        "Rounds": "Rounds in the dataset.",
        "Marks": "Judge marks charted, each as a distance from the result: one per judge per placed entry.",
        "Callback %": "Share of the dataset's YN rounds where the dancers advanced.",
        "Overall Accuracy": "Every yes mark in the dataset pooled: the share that went to dancers who advanced. "
                            "Unlike Mean, big rounds count for more.",
        "Finals": "Finals in the dataset.",
        "Wins": "1st place finishes in those finals.",
        "Avg Place": "Average place in those finals. Lower is better.",
        "Mean": f"Average {value} over the charted values.",
        "Median": f"The middle {value}: half the values were lower, half higher.",
        "Min": f"The lowest {value}.",
        "Max": f"The highest {value}.",
        "Q1": f"25th percentile of {value}: a quarter of the values were lower.",
        "Q3": f"75th percentile of {value}: a quarter of the values were higher.",
        "IQR": "Q3 minus Q1: the spread of the middle half of the values.",
    }
    config = {c: st.column_config.NumberColumn(format="%.1f%%" if c in percents else
                                               "%d" if c in ("Rounds", "Marks", "Finals", "Wins") else "%.2f",
                                               help=tips.get(c))
              for c in numbers}
    config["Dataset"] = st.column_config.Column(help="Each dataset's stats. The last row is B minus A.")
    render_table(table, config)


def compare_intervals(names, values, x_title):
    """Each dataset's recommended 95% intervals, side by side, treating each round as one unit."""
    rows, tables = [], []
    for name, v in zip(names, values):
        if len(v) < 2:
            continue
        table, info = error_intervals(tuple(v.to_numpy()), tuple(v.index.astype(str)))
        best = recommended(table[table.level == 0.95], info["rounds"]).set_index("target")
        tables.append(best)
        mean, median = best.loc["Mean"], best.loc["Median"]
        upper = best.iloc[-1]
        rows.append({"Dataset": name, "Rounds": info["rounds"], "Mean": mean.estimate,
                     "Mean, 95% CI": interval_text(mean.low, mean.high),
                     "Median, 95% CI": interval_text(median.low, median.high),
                     "90% of Marks Under": interval_text(upper.low, upper.high)})
    if len(rows) < 2:
        return
    st.markdown("**Confidence Intervals**",
                help="95% intervals that treat each round, not each mark, as one independent unit, since marks in "
                     "the same round move together. Cluster-robust t for the mean under 30 rounds, BCa bootstrap "
                     "from 30 up; cluster bootstrap for the median; Wilks bound for a single mark.")
    render_table(pd.DataFrame(rows), {"Mean": st.column_config.NumberColumn(format="%.2f"),
                                      "Rounds": st.column_config.NumberColumn(format="%d")})
    a, b = (t_.loc["Mean"] for t_ in tables)
    apart = a.high < b.low or b.high < a.low
    st.caption(f"{x_title}. The mean intervals " + ("don't overlap, so the two datasets clearly differ."
                                                    if apart else "overlap, so the difference between the two "
                                                                  "datasets may be chance.")
               + " Overlap is a rough check, not a formal test.")
    about_link()


def compare_results(source, scoring, datasets):
    """The charts and stats for two datasets, on shared axes."""
    measure = compare_measure(source, scoring, datasets)
    # Two datasets with the same name would share a legend entry
    names = [name for name, _ in datasets]
    if names[0] == names[1]:
        names = [f"{name} ({side})" for name, side in zip(names, "AB")]
    datasets = [(name, rows) for name, (_, rows) in zip(names, datasets)]
    values = [v.dropna().astype(float) if v is not None else pd.Series(dtype=float) for v in measure["values"]]
    measure["values"] = values
    kind = measure["kind"]

    st.header("Comparison")
    if kind == "avg":
        st.caption("The judges' individual marks can't be matched to each judge, so these charts use each "
                   "round's average distance.")
    empty = [name for name, v in zip(names, values) if v.empty]
    if empty:
        st.warning(f"No judge marks to chart for {' and '.join(empty)}.")
        return
    x_max = measure["x_max"] or max(1.0, *(float(v.max()) for v in values))
    if kind == "RP":
        x_max = float(np.ceil(x_max))
    y_max = 1.35 * max(max(bars.percent.max(), curve.percent.max())
                       for bars, curve in (distribution(v, kind, x_max) for v in values))
    stats = [summary(v) for v in values]

    st.markdown("**Stats**", help="One row per dataset, over the values charted below, and the difference "
                                  "between them.")
    compare_table(source, scoring, datasets, measure)
    if kind not in ("YN", "avg"):
        compare_intervals(names, values, measure["x_title"])
    columns = st.columns(2)
    colors = chart_colors()
    for column, name, dot, v, s in zip(columns, names, (colors["a"], colors["b"]), values, stats):
        with column:
            # The dot matches the dataset's color in the chart of both datasets
            st.markdown(f'<span style="color:{dot}">●</span> **{escape(name)}**', unsafe_allow_html=True)
            st.altair_chart(distance_chart(v, s, kind, x_max=x_max, y_max=y_max, x_title=measure["x_title"],
                                           y_title=measure["y_title"], count_title=measure["count"],
                                           value_title=measure["value"], as_percent=measure.get("percent", False)),
                            width="stretch")
            st.caption(f"{len(v):,} {measure['count'].lower()}")
    st.markdown("**Both Datasets**", help="Hover a line to see its value and share.")
    st.caption("The curves from the two charts above on one chart. The dashed lines are each dataset's mean.")
    st.altair_chart(overlay_chart(list(zip(names, values, stats)), kind, x_max, measure["x_title"],
                                  measure["y_title"]), width="stretch")
    explain(measure["text"])


def compare_page():
    st.header("Compare")
    st.caption("Build two datasets from the same source by filtering the parts of the FullCode, then press "
               "Compare to chart them side by side.")
    access, problem = viewer_access()
    signed_in_sidebar()
    sources = SOURCES + ([JUDGE_SOURCE] if access is not None else [])
    if st.session_state.get("cmp_source") not in sources:   # e.g. Judges, after signing out
        st.session_state["cmp_source"] = SOURCES[0]
    left, right = st.columns(2)
    source = left.radio("Source", sources, horizontal=True, key="cmp_source",
                        help="Rounds: whole rounds. Dancers: those dancers' results."
                             + (" Judges: the rounds those judges marked." if access is not None else ""))
    if problem == "signed_out":
        left.button("Sign in to compare judges", on_click=st.login,
                    help="Judge data is private. Sign in with the Google account you were given access with.")
        left.caption(ACCESS_CONTACT)
    scoring = right.radio("Scoring", list(SCORINGS), format_func=SCORINGS.get, horizontal=True, key="cmp_scoring",
                          help="Both datasets use the same scoring, so their charts share units.")
    datasets = [compare_dataset(side, source, scoring, access) for side in "AB"]

    ready = all(rows is not None and len(rows) for _, rows in datasets)
    person = PERSON_COLUMN.get(source)
    as_percent = percent() and scoring != "YN"
    signature = (source, scoring, as_percent) + tuple(
        (name, tuple(rows.full_code), tuple(rows[person]) if person else ()) if rows is not None else (name,)
        for name, rows in datasets)
    if st.button("Compare", type="primary", disabled=not ready,
                 help=None if ready else "Both datasets need at least one round."):
        st.session_state["cmp_result"] = {"signature": signature, "source": source, "scoring": scoring,
                                          "datasets": [(name, rows.copy()) for name, rows in datasets]}
    result = st.session_state.get("cmp_result")
    if not result or (result["source"], result["scoring"]) != (source, scoring):
        return
    old = result["signature"]
    if ready and old[2] != as_percent and old[3:] == signature[3:]:
        # Only the percent switch changed: redo the comparison with the same datasets in the new units
        result = st.session_state["cmp_result"] = {"signature": signature, "source": source, "scoring": scoring,
                                                   "datasets": [(name, rows.copy()) for name, rows in datasets]}
    st.divider()
    if result["signature"] != signature:
        st.info("The datasets have changed since these charts were made. Press Compare to update them.")
    compare_results(source, scoring, result["datasets"])


# ---------------------------------------------------------------- error intervals

ABOUT_PAGE = "About the Stats"


@st.cache_data(max_entries=200, show_spinner="Working out the intervals…")
def error_intervals(values, clusters):
    """The intervals table and the descriptive stats for some distances (cached: the bootstrap takes a moment)."""
    return judge_intervals.intervals(values, clusters), judge_intervals.describe(values, clusters)


def interval_chart(table, x_title):
    """Each method's interval as a bar from low to high, one row per method, one shade per level."""
    levels = ["90%", "95%", "99%"]
    # One-sided bounds run from the estimate up to the bound
    data = table.assign(row=table.target + " · " + table.method, low=table.low.fillna(table.estimate),
                        level=[f"{v:.0%}" for v in table.level])
    order = data.row.drop_duplicates().tolist()
    y = alt.Y("row:N", sort=order, title=None, axis=alt.Axis(labelLimit=220))
    x = alt.X("low:Q", title=x_title, scale=alt.Scale(zero=False))
    color = alt.Color("level:N", title="Confidence", sort=levels,
                      scale=alt.Scale(domain=levels, range=["#9dc8f7", "#257de0", "#1b3f7a"]),
                      legend=alt.Legend(orient="top"))
    tips = [alt.Tooltip("row:N", title="Method"), alt.Tooltip("level:N", title="Confidence"),
            alt.Tooltip("low:Q", title="Low", format=".2f"), alt.Tooltip("high:Q", title="High", format=".2f"),
            alt.Tooltip("estimate:Q", title="Estimate", format=".2f")]
    bars = alt.Chart(data).mark_rule(strokeWidth=5).encode(
        x=x, x2="high:Q", y=y, yOffset=alt.YOffset("level:N", sort=levels),
        color=color, tooltip=tips)
    ticks = alt.Chart(data[data.level == "95%"]).mark_tick(color=chart_colors()["text"], thickness=2, size=22).encode(
        x="estimate:Q", y=y, tooltip=tips)
    return alt.layer(bars, ticks).properties(height=alt.Step(13))


STATS_GUIDE_INTRO = """
Every error stat in the app starts from one thing: a judge's **distance** from the result. For each
finalist, it is how far that judge's mark was from where the couple finished: |judge's place − final place| for
RP, |judge's score − the couple's average score| for RW. With the sidebar switch on (the default), it is shown as
a percent of the round, so finals of different sizes can be pooled: for RP, a percent of the number of entries
(2 places off in a 10-couple final is 20%); for RW, a percent of the range between the highest and lowest score
any judge gave in that round.

Three facts about these distances shape every method below:

- **They aren't normally distributed.** They can't go below 0, many are exactly 0 (about 27% of RP marks), and a
  few are far off, so the shape is a spike at 0 with a long tail to the right (skewness about 1.3).
- **They come in steps.** In a 5-couple final the only possible RP percents are 0, 20, 40, 60 and 80%.
- **Marks in the same final aren't independent.** They share the same couples and the same result, and an easy
  final is easy for every judge. So the page treats each **final**, not each mark, as one independent piece of
  evidence. Across all RP finals, 337,000 marks carry about as much information as 90,000 independent ones.

The example numbers below are from all RP finals in the dataset, in December 2026.
"""

# (name, what it represents, how it is calculated, how to read it)
SUMMARY_GUIDE = [
    ("Marks", "How many judge marks went in: one per judge per placed couple.",
     "A count of the marks that match the filters. Couples without a final place are left out.",
     "More marks narrows the intervals, but less than you'd think, because marks in one final move together."),
    ("Finals", "How many rounds the marks come from.",
     "A count of distinct FullCodes among the marks.",
     "The intervals treat finals as the independent units, so this is the real sample size. Under 30, read the "
     "intervals as rough. The median judge has only 8 RP finals; 331 of 1,379 judges have 30 or more."),
    ("Effective Marks", "How many independent marks the data is worth.",
     "Marks ÷ design effect (below).",
     "All RP finals: 337,000 marks ÷ a design effect of about 3.7 ≈ 90,000 effective marks."),
    ("Exact", "The share of marks that matched the result exactly.",
     "Marks with distance 0 ÷ all marks.",
     "About 27% for RP. Almost no RW marks are exact, because scores rarely equal an average to the decimal."),
    ("Mean", "The average distance.",
     "The sum of the distances ÷ the number of marks.",
     "17% for RP: on average a mark was off by about a sixth of the field. The far-off marks pull it up, so it "
     "sits above the median."),
    ("Median", "The middle distance: half the marks were closer, half further.",
     "Sort the distances; take the one in the middle.",
     "Not pulled by the far-off marks. Because distances come in steps, it often lands exactly on a step."),
    ("20% trimmed mean", "An average that ignores the extremes.",
     "Drop the lowest 20% and the highest 20% of the distances, and average the middle 60%.",
     "Between the median and the mean. If it is far below the mean, a few very bad marks are driving the mean."),
    ("IQR", "How spread out the middle half of the marks is.",
     "Q3 (75th percentile) − Q1 (25th percentile).",
     "Bigger means less consistent marks. Unlike the SD, a few extreme marks barely move it."),
    ("SD", "Standard deviation: the typical gap between a mark and the mean.",
     "The square root of the average squared gap from the mean (dividing by marks − 1).",
     "Inflated by the long tail. Read it beside the IQR and MAD rather than alone."),
    ("MAD (scaled)", "A spread that resists outliers, on the same scale as an SD.",
     "The median of |distance − median distance|, × 1.4826 (so it equals the SD for normal data).",
     "If the SD is much bigger than the MAD, the tail is doing the work."),
    ("90th / 95th percentile", "How far off the bad marks are.",
     "Sort the distances; take the one 90% (or 95%) of the way up.",
     "42% for RP: 1 in 10 marks was more than 42% of the field away from the result."),
    ("Skewness", "How lopsided the distances are.",
     "The average cubed gap from the mean ÷ SD³.",
     "0 is symmetric; above 1 is strongly skewed. RP is about 1.3, which is why the mean ± a margin can mislead."),
    ("Intraclass correlation (ICC)", "How much marks in the same final move together.",
     "One-way analysis of variance: the variance between finals' averages ÷ (between + within), adjusted for "
     "finals of different sizes.",
     "0 means finals don't matter; 1 means every mark in a final is the same. RP is about 0.05."),
    ("Design effect", "How much clustering in finals inflates the uncertainty.",
     "1 + (average marks per final − 1) × ICC (Kish's formula).",
     "About 3.7 for RP: an interval that treated every mark as independent would be about half (1 ÷ √3.7) "
     "as wide as it should be."),
]

INTERVALS_GUIDE = """
#### Two kinds of interval

- **Typical error (Mean, Median rows).** A range that, at the stated confidence, holds the true average (or
  median) distance: the value you would get with unlimited finals judged the same way. It gets narrower as
  finals are added. Use it to ask "is this judge more accurate than that one?"
- **One mark (90th percentile rows).** An upper bound that, at the stated confidence, at least 90% of all marks
  fall under. It does not shrink to 0 with more data; it settles at the true 90th percentile. Use it to ask
  "how far off should I expect a single mark to be?"

**Confidence level (90, 95, 99%).** If the same method were used on many datasets like this one, that share of
its intervals would contain the true value. Higher confidence gives a wider interval. It is not the chance that
this particular judge's true value is inside.

#### The methods

| Method | For | How it is calculated | Assumes |
| --- | --- | --- | --- |
| t-interval | Mean | mean ± t × SD ÷ √marks | Every mark is independent. Shown only as a baseline: it is far too narrow here. |
| Cluster-robust t | Mean | mean ± t × SE, where the SE comes from each final's total gap from the mean, and t uses finals − 1 degrees of freedom | Finals are independent; marks within a final may be related. Best choice under 30 finals. |
| Bootstrap, percentile | Mean, median | Draw the finals at random, with replacement, 2,000 times; work out the mean (or median) of each draw; the interval is the middle 90/95/99% of those 2,000 values | Finals are independent. Runs too narrow with few finals. |
| Bootstrap, BCa | Mean | The percentile bootstrap, shifted for bias and skew (bias-corrected and accelerated) | Finals are independent. Best choice from 30 finals up. |
| Order statistics | Median | The number of marks below the true median follows a Binomial(marks, ½) distribution, so the interval runs between the sorted marks at the ranks that cover the level | Every mark is independent; no assumption about shape. Fine for one judge, too narrow for pooled data. |
| Wilks tolerance bound | 90th percentile | The k-th smallest mark, for the smallest k where a Binomial(marks, 0.9) count is at most k − 1 with the stated confidence | Every mark is independent; no assumption about shape. Needs 29 marks at 95%, 44 at 99%; otherwise n/a. |
| Bootstrap upper bound | 90th percentile | The 90/95/99th percentile of the 2,000 bootstrap 90th percentiles | Finals are independent. |

**Which to read.** Fewer than 30 finals: the cluster-robust t for the mean. 30 or more: the BCa bootstrap. For a
single mark, the Wilks bound. When the cluster methods and the t-interval disagree, trust the cluster methods.

**How we know.** In a simulation of finals with a known truth, the plain t-interval held the true mean only 61%
of the time when it claimed 95%; the cluster-robust t and the cluster bootstrap held it 93-95% of the time.

#### Things to keep in mind

- **A judge's own mark helps make the result.** Each mark is one of the votes behind the final placement, so
  distances lean small, more so in small panels.
- **Chance level.** A judge placing couples at random would average about 33% of the field.
- **Many judges, many intervals.** With 95% intervals for 100 judges, about 5 will miss their true value by
  chance alone. Don't rank judges by whose interval sits lowest.
- **Round size changes the pattern.** In a 5-couple final each place off is a 20% jump and exact marks come
  easier; in a 15-couple final each step is under 7%. The Entries filter (Small: 6 or fewer, Medium: 7-10,
  Large: 11+) compares them apart, but every filter cuts the number of finals, so watch the Finals count.
- **Don't mix RP and RW.** Their percents are of different things: the field for RP, the score range for RW.
"""


def stats_guide():
    """What every error stat represents, and how it is calculated."""
    st.markdown(STATS_GUIDE_INTRO)
    st.markdown("#### The summary stats")
    # A markdown table, so the long cells wrap instead of scrolling
    rows = ["| Stat | What it represents | How it's calculated | How to read it |", "| --- | --- | --- | --- |"]
    rows += ["| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |" for row in SUMMARY_GUIDE]
    st.markdown("\n".join(rows))
    st.markdown(INTERVALS_GUIDE)


def about_page():
    st.header(ABOUT_PAGE)
    st.caption("What the error intervals and stats on Judge Profile, Round Summary and Compare represent, and how "
               "they are worked out.")
    signed_in_sidebar()
    stats_guide()


# The stats a judge is ranked on: (column, label, True if a lower value is better)
RANKED_STATS = [("mean", "Mean", True), ("median", "Median", True), ("p90", "90th Percentile", True),
                ("exact", "Exact", False)]


def judge_comparison(judge_id, name, codes, units):
    """Where one judge's stats rank among every judge with enough finals in the same rounds."""
    judges = query(f"""
        SELECT m.judge_id, COUNT(DISTINCT m.full_code) AS finals, AVG(m.distance) AS mean,
               QUANTILE_DISC(m.distance, 0.5) AS median, QUANTILE_DISC(m.distance, 0.9) AS p90,
               100 * AVG(CASE WHEN m.distance = 0 THEN 1 ELSE 0 END) AS exact
        FROM {t("judge_marks")} m JOIN dancer_rp d USING (full_code, entry_no) JOIN judges j USING (judge_id)
        WHERE m.full_code IN (SELECT UNNEST($codes)) AND d.placement IS NOT NULL AND m.distance IS NOT NULL
              AND NOT STARTS_WITH(j.name, 'JUDGE ')
        GROUP BY m.judge_id
    """, codes=codes)
    mine = judges[judges.judge_id == judge_id]
    if mine.empty:
        return
    mine = mine.iloc[0]
    st.subheader("Compared with Other Judges",
                 help="Where this judge's stats rank among other judges' stats, over the rounds the filters pick. "
                      "Only judges with at least the chosen number of finals are compared, so a judge with a few "
                      "lucky finals doesn't set the bar.")
    minimum = st.slider("Compare with judges who have at least this many finals", 1, 50, 20, key="ci_min_finals",
                        help="Fewer finals make a judge's stats noisy. 20 keeps the comparison group fair; lower it "
                             "to compare with more judges.")
    others = judges[(judges.finals >= minimum) & (judges.judge_id != judge_id)]
    if len(others) < 5:
        st.info(f"Only {len(others)} other judges have {minimum}+ finals in these rounds. Lower the minimum or "
                "widen the filters.")
        return
    rows = []
    for column, label, lower_better in RANKED_STATS:
        value, theirs = mine[column], others[column].astype(float)
        worse = (theirs > value) if lower_better else (theirs < value)
        beat = 100 * (worse.sum() + 0.5 * (theirs == value).sum()) / len(theirs)   # ties count half
        shown = f"{value:.1f}%" if column == "exact" else num(value)
        middle = f"{theirs.median():.1f}%" if column == "exact" else num(theirs.median())
        rows.append({"Stat": label, name.title(): shown, "Middle Judge": middle,
                     "Better Than": f"{beat:.0f}% of judges", "Rank": f"Top {max(100 - beat, 1):.0f}%"})
    st.caption(f"Against {len(others):,} other judges with {minimum}+ finals in these rounds. "
               f"{name.title()} has {int(mine.finals)} finals here" +
               (", fewer than the minimum, so read their ranks as rough." if mine.finals < minimum else "."))
    render_table(pd.DataFrame(rows), {
        "Middle Judge": st.column_config.TextColumn(help="The median of the compared judges' values."),
        "Better Than": st.column_config.TextColumn(help="The share of compared judges this judge beats: closer to "
                                                        "the result, or more often exact. Ties count half."),
        "Rank": st.column_config.TextColumn(help="Top 10% means only a tenth of compared judges did better.")})

    picked = st.selectbox("Chart", [label for _, label, _ in RANKED_STATS], index=2, key="ci_rank_stat")
    column = next(c for c, label, _ in RANKED_STATS if label == picked)
    colors = chart_colors()
    title = f"{picked} ({'% of marks' if column == 'exact' else units})"
    bars = alt.Chart(others).mark_bar(color=colors["bar"]).encode(
        x=alt.X(f"{column}:Q", bin=alt.Bin(maxbins=40), title=title),
        y=alt.Y("count():Q", title="Judges"),
        tooltip=[alt.Tooltip(f"{column}:Q", bin=alt.Bin(maxbins=40), title=picked),
                 alt.Tooltip("count():Q", title="Judges")])
    rule = alt.Chart(pd.DataFrame({"value": [float(mine[column])], "who": [name.title()]})).mark_rule(
        color=colors["b"], strokeWidth=3).encode(x="value:Q", tooltip=[alt.Tooltip("who:N", title="Judge"),
                                                                       alt.Tooltip("value:Q", title=picked,
                                                                                   format=".1f")])
    st.altair_chart(alt.layer(bars, rule).properties(height=260), width="stretch")
    st.caption(f"Each bar counts the compared judges with that {picked.lower()}; the orange line is "
               f"{name.title()}. A rank is noisy for judges with few finals: their own interval above shows how "
               "much their value could move.")


# Round size groups: percents put sizes on one scale, but small finals still behave differently (a place off in
# a 5-couple final is 20%, and exact marks are easier), so they can be looked at apart
SIZE_GROUP = ("CASE WHEN r.size <= 6 THEN 'Small (6 or fewer)' WHEN r.size <= 10 THEN 'Medium (7-10)' "
              "ELSE 'Large (11+)' END")
FILTER_PARTS = [("year", "Year"), ("comp_type", "Type"), ("division", "Division"), ("round", "Round"),
                ("size_group", "Entries")]


def distance_units(scoring):
    return unit(scoring) if percent() else ("places" if scoring == "RP" else "points")


def interval_text(low, high):
    """10.21 – 12.40, or ≤ 33.33 for a one-sided bound, or n/a."""
    return ("≤ " if np.isnan(low) else f"{low:.2f} – ") + ("n/a" if np.isnan(high) else f"{high:.2f}")


def recommended(table, finals):
    """The interval to read for each question: cluster-robust t for the mean under 30 finals and BCa from 30 up,
    the cluster bootstrap for the median, and Wilks for one mark."""
    return table[table.key.isin(["cluster_t" if finals < 30 else "boot_bca", "median_boot", "wilks"])]


def interval_rows(table):
    """One row per target and method, with a column per confidence level."""
    shown = table.drop_duplicates(["target", "method"])[["target", "method", "estimate", "assumes"]]
    shown = shown.reset_index(drop=True)
    for level, rows in table.groupby("level", sort=True):
        shown[f"{level:.0%}"] = [interval_text(lo, hi) for lo, hi in zip(rows.low, rows.high)]
    return shown.rename(columns={"target": "Stat", "method": "Method", "estimate": "Estimate",
                                 "assumes": "Assumes"})


def about_link(text="How these stats are worked out"):
    st.markdown(f"[{text}]({app_url()}?page={quote(ABOUT_PAGE)})")


def interval_summary(table, info, units):
    """The headline numbers, the recommended intervals, and every method in an expander."""
    cols = st.columns(5)
    cols[0].metric("Finals", f"{info['rounds']:,}", help="Rounds the marks come from. The intervals treat these, "
                                                          "not single marks, as the independent units.")
    cols[1].metric("Marks", f"{info['marks']:,}", help="Judge marks used: one per judge per placed entry.")
    effective = info["effective_marks"]
    cols[2].metric("Effective Marks", "–" if np.isnan(effective) else f"{effective:,.0f}",
                   help=f"Marks ÷ design effect ({info['design_effect']:.2f}). Marks in the same final move "
                        f"together (intraclass correlation {info['icc']:.2f}), so they carry as much information "
                        "as this many independent marks.")
    cols[3].metric("Exact", f"{100 * info['exact']:.0f}%", help="Share of marks with distance 0: the judge "
                                                                  "matched the result.")
    cols[4].metric("90th Percentile", num(info["p90"]), help=f"9 in 10 marks were this close or closer, in {units}.")
    if info["rounds"] < 30:
        st.caption(f"Only {info['rounds']} finals, so read these intervals as rough.")
    best = interval_rows(recommended(table, info["rounds"])).drop(columns="Assumes")
    best["Stat"] = best.Stat.replace({"Mean": "Mean (typical error)", "Median": "Median (typical error)"})
    best["Stat"] = best.Stat.str.replace(r"^(\d+)th percentile$", r"\1% of marks are under (one mark)", regex=True)
    render_table(best, {"Estimate": st.column_config.NumberColumn(format="%.2f", help="The value from the data.")})
    st.caption(f"In {units}. The mean and median rows are ranges that hold the true typical error at 90, 95 or 99% "
               "confidence; the last row is an upper bound for a single mark (≤).")

    with st.expander("Every method, and more stats"):
        st.markdown("**Every Method**", help=f"Each method's interval at 90, 95 and 99% confidence, in {units}. "
                                             "≤ marks a one-sided upper bound; n/a means too few marks for it.")
        shown = interval_rows(table)
        render_table(shown[[c for c in shown.columns if c != "Assumes"] + ["Assumes"]],
                     {"Estimate": st.column_config.NumberColumn(format="%.2f"),
                      "Assumes": st.column_config.TextColumn(width="large")})
        typical = table.target.isin(["Mean", "Median"])
        left, right = st.columns(2)
        left.markdown("**Typical Error**", help="Intervals for the mean and the median distance.")
        left.altair_chart(interval_chart(table[typical], f"Distance from Result ({units})"), width="stretch")
        right.markdown("**One Mark**", help="Upper bounds that at least 90% of marks fall under.")
        right.altair_chart(interval_chart(table[~typical], f"Distance from Result ({units})"), width="stretch")
        st.caption("Bars run from low to high; one-sided bounds run from the estimate up to the bound. "
                   "The tick is the estimate.")
        other_stats(info)
        about_link()


def picked_rows(rows, parts, key):
    """Which rows match the filter picks code_filters stored under key, without drawing the filters again."""
    keep = pd.Series(True, index=rows.index)
    for column, _ in parts:
        picked = st.session_state.get(f"{key}_{column}")
        if picked:
            keep &= rows[column].fillna(BLANK).isin(picked)
    return keep


def judge_error_section(judge_id, name):
    """Judge Profile's error intervals: how far off this judge's marks are, and how they rank."""
    st.subheader("Error Intervals", help="Confidence intervals for how far this judge's marks are from the results, "
                                         "worked out so that each final counts as one piece of evidence.")
    st.caption("How far off this judge's marks were, and how sure we can be. Filter to compare like with like.")
    scoring = st.radio("Scoring", ["RP", "RW"], format_func=SCORINGS.get, horizontal=True, key="jp_ci_scoring")
    rounds = query(f"""
        SELECT r.full_code, r.year, r.comp_type, d.code AS division, r.role, ro.name AS round,
               {SIZE_GROUP} AS size_group,
               r.full_code IN (SELECT full_code FROM judge_rp WHERE judge_id = $judge) AS judged
        FROM round_rp r {NAMES} WHERE r.scoring = $scoring
    """, scoring=scoring, judge=judge_id)
    if not rounds.judged.any():
        st.info(f"They haven't judged any {scoring} rounds.")
        return
    # The filters offer what this judge judged; the same picks choose every judge's rounds for the ranking
    keep = code_filters(rounds[rounds.judged], FILTER_PARTS, "jp_ci")
    codes = tuple(sorted(rounds[rounds.judged].full_code[keep].dropna()))
    every = tuple(sorted(rounds.full_code[picked_rows(rounds, FILTER_PARTS, "jp_ci")].dropna()))
    if not codes:
        st.warning("None of their rounds match these filters.")
        return
    marks = query(f"""
        SELECT m.full_code, m.distance FROM {t("judge_marks")} m JOIN dancer_rp d USING (full_code, entry_no)
        WHERE m.full_code IN (SELECT UNNEST($codes)) AND m.judge_id = $judge AND d.placement IS NOT NULL
              AND m.distance IS NOT NULL
    """, codes=codes, judge=judge_id)
    if len(marks) < 2:
        st.warning("Not enough marks to work out intervals.")
        return
    table, info = error_intervals(tuple(marks.distance.astype(float)), tuple(marks.full_code))
    units = distance_units(scoring)
    interval_summary(table, info, units)
    judge_comparison(judge_id, name, every, units)


def other_stats(info):
    st.markdown("**Other Stats**", help="What to read beside the intervals.")
    render_table(pd.DataFrame([
        ("Mean", num(info["mean"]), "Average distance. Pulled up by the few marks that are far off."),
        ("20% trimmed mean", num(info["trimmed_mean"]), "Average of the middle 60% of marks: robust to outliers."),
        ("Median", num(info["median"]), "Half the marks were closer."),
        ("IQR", num(info["iqr"]), "Spread of the middle half of the marks."),
        ("SD", num(info["sd"]), "Standard deviation. With skewed data, read it beside the IQR."),
        ("MAD (scaled)", num(info["mad"]), "Median absolute deviation × 1.4826: a spread that resists outliers."),
        ("95th percentile", num(info["p95"]), "19 in 20 marks were this close or closer."),
        ("Skewness", f"{info['skewness']:.2f}", "0 is symmetric; above 1 means a long tail of far-off marks."),
        ("Intraclass correlation", f"{info['icc']:.2f}", "Share of the variation that lies between finals."),
        ("Design effect", f"{info['design_effect']:.2f}", "How many times the naive variance of the mean "
                                                           "understates the real one."),
    ], columns=["Stat", "Value", "Meaning"]))


# The judge pages ask viewers to sign in, and show only the judges each one may see (judge_access).
PAGES = {"Overview": overview, "Judge Profile": judge_profile, "Event Results": event_results, ROUND_PAGE: round_summary,
         "Judge Pairs": judge_pairs, "Dancer Stats": dancer_stats,
         COMPARE_PAGE: compare_page, ABOUT_PAGE: about_page}
st.sidebar.title("WCS Judging Results")
# Links can open a page directly: ?page=Round+Summary&code=... (any capitalization)
names = list(PAGES)
linked = {n.lower(): n for n in names}.get(str(st.query_params.get("page", "")).lower())
page = st.sidebar.radio("Page", names, index=names.index(linked) if linked else 0)
if page != linked:
    st.query_params.clear()
    st.query_params["page"] = page
st.session_state.setdefault(PCT_KEY, True)  # percents unless the viewer switches them off
st.sidebar.toggle("RP/RW stats as % of the round", key=PCT_KEY,
                  help="Show every judge distance in RP and RW rounds as a percent: for RP, of the number of "
                       "entries (1.2 places among 12 entries is 10%); for RW, of the range between the highest and "
                       "lowest score any judge gave in the round.")
display_settings()
st.sidebar.caption("Data: event-results-prod · wcs_results")
PAGES[page]()
