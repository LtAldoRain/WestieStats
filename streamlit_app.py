"""WCS judging results, read from BigQuery (event-results-prod.wcs_results).

Local:   streamlit run streamlit_app.py
         (uses .streamlit/secrets.toml, or the key file in the WCS_Data_Scraping folder beside this one)
Hosted:  Streamlit Community Cloud. Paste the service account key into the app's
         Settings -> Secrets as a [gcp_service_account] table (see .streamlit/secrets.toml.example).
"""
from pathlib import Path
from urllib.parse import quote, urlsplit

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from google.cloud import bigquery
from google.oauth2 import service_account

PROJECT = "event-results-prod"
DATASET = f"{PROJECT}.wcs_results"
# Used only when running locally without secrets
LOCAL_KEY = next((Path(__file__).resolve().parent.parent / "WCS_Data_Scraping").glob("event-results-prod-*.json"),
                 Path("no-local-key"))

st.set_page_config(page_title="WCS Judging Results", page_icon="💃", layout="wide")


# ---------------------------------------------------------------- data access

@st.cache_resource
def client():
    try:
        info = dict(st.secrets["gcp_service_account"])
        credentials = service_account.Credentials.from_service_account_info(info)
    except Exception:   # no secrets file, or no [gcp_service_account] in it
        if not LOCAL_KEY.exists():
            st.error("No BigQuery credentials. Add [gcp_service_account] to the app's secrets.")
            st.stop()
        credentials = service_account.Credentials.from_service_account_file(str(LOCAL_KEY))
    return bigquery.Client(credentials=credentials, project=PROJECT)


@st.cache_data(ttl=3600, show_spinner="Loading from BigQuery…")
def query(sql, **params):
    """Run a query. Params become @name parameters (ints, strings, or tuples of strings)."""
    kinds = {int: "INT64", str: "STRING"}
    config = bigquery.QueryJobConfig(query_parameters=[
        bigquery.ArrayQueryParameter(name, "STRING", list(value)) if isinstance(value, tuple)
        else bigquery.ScalarQueryParameter(name, kinds[type(value)], value)
        for name, value in params.items()])
    return client().query(sql.replace("{ds}", DATASET), job_config=config).to_dataframe()


# Every result table with names joined in (the tables store IDs)
NAMES = """
  LEFT JOIN `{ds}.events` e USING (event_id)
  LEFT JOIN `{ds}.divisions` d USING (division_id)
  LEFT JOIN `{ds}.rounds` ro USING (round_id)
"""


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
    return df.assign(**{column: df[column].map(round_link)}) if column in df.columns else df


# ---------------------------------------------------------------- pages

def overview():
    st.header("Overview")
    totals = query("""
        SELECT
          (SELECT COUNT(DISTINCT CONCAT(event_id, '-', year)) FROM `{ds}.round_rp`) AS events,
          (SELECT COUNT(DISTINCT judge_id) FROM `{ds}.judge_rp`) AS judges,
          (SELECT COUNT(*) FROM `{ds}.round_rp`) + (SELECT COUNT(*) FROM `{ds}.round_yn`) AS rounds,
          (SELECT COUNT(*) FROM `{ds}.dancer_rp`) AS finalists
    """).iloc[0]
    cols = st.columns(4)
    for col, (label, value) in zip(cols, [("Events", totals.events), ("Judges", totals.judges),
                                          ("Rounds Scored", totals.rounds), ("Finalist Placements", totals.finalists)]):
        col.metric(label, f"{int(value):,}")

    by_year = query("""
        SELECT year, COUNT(DISTINCT event_id) AS events, COUNT(*) AS finals,
               ROUND(AVG(mean), 2) AS avg_distance
        FROM `{ds}.round_rp` WHERE scoring = 'RP' GROUP BY year ORDER BY year
    """)
    left, right = st.columns(2)
    chart = readable(by_year.assign(year=by_year.year.astype(str)))
    left.subheader("Events per Year")
    left.bar_chart(chart, x="Year", y="Events")
    right.subheader("Average Judge Distance from Final Placement")
    right.caption("Lower means the judges agreed more with the final results.")
    right.line_chart(chart, x="Year", y="Avg Distance")

    callbacks = query("""
        SELECT year, ROUND(100 * SUM(correct) / SUM(total), 1) AS percent_correct
        FROM `{ds}.round_yn` GROUP BY year ORDER BY year
    """)
    st.subheader("Callback Accuracy by Year")
    st.caption("Share of judges' yes marks given to dancers who advanced.")
    st.line_chart(readable(callbacks.assign(year=callbacks.year.astype(str))), x="Year", y="Callback Accuracy")


def judge_profile():
    st.header("Judge Profile")
    judges = query("""
        SELECT j.judge_id, j.name, COUNT(*) AS rounds
        FROM (SELECT judge_id FROM `{ds}.judge_rp` UNION ALL SELECT judge_id FROM `{ds}.judge_yn`)
        JOIN `{ds}.judges` j USING (judge_id)
        WHERE NOT STARTS_WITH(j.name, 'JUDGE ')
        GROUP BY 1, 2 ORDER BY name
    """)
    choice = st.selectbox("Judge", judges.name, index=None, placeholder="Type a name…")
    if not choice:
        st.info("Pick a judge to see their record.")
        return
    judge_id = int(judges.loc[judges.name == choice, "judge_id"].iloc[0])

    finals = query(f"""
        SELECT r.year, e.name AS event, r.comp_type, d.code AS division, r.role, ro.name AS round,
               r.scoring, r.mean, r.size, r.full_code
        FROM `{{ds}}.judge_rp` r {NAMES}
        WHERE r.judge_id = @judge ORDER BY r.year DESC, event
    """, judge=judge_id)
    callbacks = query(f"""
        SELECT r.year, e.name AS event, r.comp_type, d.code AS division, r.role, ro.name AS round,
               r.correct, r.total, r.percent_correct, r.size, r.full_code
        FROM `{{ds}}.judge_yn` r {NAMES}
        WHERE r.judge_id = @judge ORDER BY r.year DESC, event
    """, judge=judge_id)
    overall = query("""
        SELECT (SELECT AVG(mean) FROM `{ds}.judge_rp` WHERE scoring = 'RP') AS rp,
               (SELECT 100 * SUM(correct) / SUM(total) FROM `{ds}.judge_yn`) AS yn
    """).iloc[0]

    rp = finals[finals.scoring == "RP"]
    cols = st.columns(4)
    cols[0].metric("Events Judged", pd.concat([finals, callbacks])[["event", "year"]].drop_duplicates().shape[0])
    cols[1].metric("Rounds Judged", len(finals) + len(callbacks))
    if not rp.empty:
        cols[2].metric("Avg Distance from Final", f"{rp['mean'].mean():.2f}",
                       f"{rp['mean'].mean() - overall.rp:+.2f} vs all judges", delta_color="inverse",
                       help="Average gap between this judge's placement and the final placement. Lower is closer.")
    if callbacks.total.sum():
        pct = 100 * callbacks.correct.sum() / callbacks.total.sum()
        cols[3].metric("Callback Accuracy", f"{pct:.1f}%", f"{pct - overall.yn:+.1f} vs all judges",
                       help="Share of this judge's yes marks that went to dancers who advanced.")

    left, right = st.columns(2)
    if not rp.empty:
        trend = rp.groupby("year", as_index=False)["mean"].mean()
        left.subheader("Distance from Final, by Year")
        left.line_chart(trend.assign(year=trend.year.astype(str)).rename(columns={"year": "Year", "mean": "Avg Distance"}),
                        x="Year", y="Avg Distance")
    if not callbacks.empty:
        trend = callbacks.groupby("year", as_index=False)[["correct", "total"]].sum()
        trend["percent_correct"] = 100 * trend.correct / trend.total
        right.subheader("Callback Accuracy, by Year")
        right.line_chart(readable(trend.assign(year=trend.year.astype(str))), x="Year", y="Callback Accuracy")

    st.subheader("Finals")
    show_table(finals.assign(round=round_label(finals)).drop(columns=["comp_type", "division", "role"])
               .rename(columns={"mean": "avg_distance"}))
    st.subheader("Callback Rounds")
    show_table(callbacks.assign(round=round_label(callbacks)).drop(columns=["comp_type", "division", "role"]))


def event_results():
    st.header("Event Results")
    events = query("""
        SELECT DISTINCT r.year, r.event_id, e.name FROM `{ds}.round_rp` r
        JOIN `{ds}.events` e USING (event_id) ORDER BY year DESC, name
    """)
    left, right = st.columns([1, 3])
    year = left.selectbox("Year", sorted(events.year.unique(), reverse=True))
    options = events[events.year == year]
    name = right.selectbox("Event", options.name)
    event_id = int(options.loc[options.name == name, "event_id"].iloc[0])

    finals = query(f"""
        SELECT r.full_code, r.comp_type, d.code AS division, r.role, ro.name AS round, r.scoring,
               r.mean, r.median, r.max, r.num_judges, r.size, r.tier
        FROM `{{ds}}.round_rp` r {NAMES}
        WHERE r.event_id = @event AND r.year = @year ORDER BY r.comp_type, division
    """, event=event_id, year=int(year))
    callbacks = query(f"""
        SELECT r.full_code, r.comp_type, d.code AS division, r.role, ro.name AS round,
               r.correct, r.total, r.percent_correct, r.num_judges, r.size, r.tier
        FROM `{{ds}}.round_yn` r {NAMES}
        WHERE r.event_id = @event AND r.year = @year ORDER BY r.comp_type, division, r.round_id
    """, event=event_id, year=int(year))

    st.subheader("Finals")
    st.caption("Average distance between each judge's placement and the final placement. Lower means more agreement.")
    show_table(finals.assign(round=round_label(finals)).drop(columns=["comp_type", "division", "role"]))
    st.subheader("Callback Rounds")
    show_table(callbacks.assign(round=round_label(callbacks)).drop(columns=["comp_type", "division", "role"]))

    codes = finals.full_code.tolist() + callbacks.full_code.tolist()
    code = st.selectbox("Judges in One Round", codes, index=None, placeholder="Pick a round…")
    if code:
        table, value = ("judge_yn", "percent_correct") if code.endswith("-YN") else ("judge_rp", "mean")
        judges = query(f"""
            SELECT j.name AS judge, r.{value}, r.size FROM `{{ds}}.{table}` r
            JOIN `{{ds}}.judges` j USING (judge_id) WHERE r.full_code = @code ORDER BY r.{value}
        """, code=code)
        chart = readable(judges)
        st.bar_chart(chart, x="Judge", y=chart.columns[1], horizontal=True)


def judge_pairs():
    st.header("Judge Pairs")
    st.caption("How far apart two judges' placements were in the finals they judged together. Lower means they agreed more.")
    judges = query("""
        SELECT j.judge_id, j.name FROM `{ds}.judges` j
        WHERE judge_id IN (SELECT judge_1_id FROM `{ds}.judge_pairs` UNION DISTINCT SELECT judge_2_id FROM `{ds}.judge_pairs`)
          AND NOT STARTS_WITH(j.name, 'JUDGE ')
        ORDER BY name
    """)
    left, right = st.columns(2)
    first = left.selectbox("Judge", judges.name, index=None, placeholder="Type a name…")
    second = right.selectbox("Compared With (Optional)", judges.name, index=None, placeholder="Anyone")
    if not first:
        st.info("Pick a judge.")
        return
    a = int(judges.loc[judges.name == first, "judge_id"].iloc[0])

    if second:
        b = int(judges.loc[judges.name == second, "judge_id"].iloc[0])
        rows = query(f"""
            SELECT p.year, e.name AS event, p.full_code, p.size, p.mean, p.median, p.max
            FROM `{{ds}}.judge_pairs` p LEFT JOIN `{{ds}}.events` e USING (event_id)
            WHERE p.judge_1_id = LEAST(@a, @b) AND p.judge_2_id = GREATEST(@a, @b)
            ORDER BY p.year DESC
        """, a=a, b=b)
        if rows.empty:
            st.warning("These two haven't judged a final together.")
            return
        st.metric("Finals Together", len(rows))
        st.metric("Average Distance", f"{rows['mean'].mean():.2f}")
        show_table(rows)
        return

    minimum = st.slider("Minimum Finals Judged Together", 1, 20, 3)
    similar = query("""
        SELECT j.name AS judge, COUNT(*) AS finals, ROUND(AVG(p.mean), 2) AS avg_distance
        FROM `{ds}.judge_pairs` p
        JOIN `{ds}.judges` j ON j.judge_id = IF(p.judge_1_id = @a, p.judge_2_id, p.judge_1_id)
        WHERE @a IN (p.judge_1_id, p.judge_2_id) AND NOT STARTS_WITH(j.name, 'JUDGE ')
        GROUP BY judge HAVING finals >= @minimum ORDER BY avg_distance
    """, a=a, minimum=minimum)
    if similar.empty:
        st.warning("No judges meet that minimum.")
        return
    left, right = st.columns(2)
    with left:
        st.subheader("Agreed with Most")
        show_table(similar.head(10))
    with right:
        st.subheader("Agreed with Least")
        show_table(similar.tail(10).iloc[::-1])


def round_summary():
    st.header("Round Summary")
    rounds = query(f"""
        SELECT r.full_code, r.year, e.name AS event, r.comp_type, d.code AS division, r.role, ro.name AS round,
               r.round_id, r.scoring
        FROM (SELECT full_code, year, event_id, comp_type, division_id, role, round_id, scoring FROM `{{ds}}.round_rp`
              UNION ALL
              SELECT full_code, year, event_id, comp_type, division_id, role, round_id, 'YN' FROM `{{ds}}.round_yn`) r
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
    st.caption(f"`{code}`  ·  scored {scoring}")
    dancers = query("""
        SELECT entry_no, dancer, dancer_role, partner, placement, advanced, num_judges, yes_votes
        FROM `{ds}.dancer_rounds` WHERE full_code = @code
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
    cells = query("SELECT row_no, col_no, `column`, value FROM `{ds}.raw_results` WHERE full_code = @code", code=code)
    if cells.empty:
        return
    marks = query("SELECT entry_no, judge_no, mark FROM `{ds}.judge_marks` WHERE full_code = @code AND mark IS NOT NULL",
                  code=code)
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
    st.markdown("**Raw Results**")
    st.caption("The round as the results sheet showed it, with every original column. "
               "Columns named after judges hold their marks.")
    st.dataframe(grid, hide_index=True, width="stretch")
    st.download_button("Download the raw results as CSV", grid.to_csv(index=False).encode("utf-8"),
                       file_name=f"{code}.csv", mime="text/csv", key="raw_csv")


def callback_round(code, scoring, round_id, dancers):
    stats = query("SELECT * FROM `{ds}.round_yn` WHERE full_code = @code", code=code).iloc[0]
    overall = query("SELECT 100 * SUM(correct) / SUM(total) AS pct FROM `{ds}.round_yn` WHERE round_id = @r",
                    r=round_id).iloc[0].pct
    cols = st.columns(5)
    cols[0].metric("Entries", int(stats["size"]))
    cols[1].metric("Judges", int(stats.num_judges))
    cols[2].metric("Advanced", int(dancers.advanced.sum()) if len(dancers) else "–")
    cols[3].metric("Callback Accuracy", f"{stats.percent_correct:.1f}%", f"{stats.percent_correct - overall:+.1f}",
                   help=f"Share of the judges' yes marks that went to dancers who advanced. "
                        f"The change is against the average of every round of this type ({overall:.1f}%).")
    cols[4].metric("Tier", "–" if pd.isna(stats.tier) else int(stats.tier))

    judges = query("""
        SELECT j.name AS judge, r.correct, r.total, r.percent_correct FROM `{ds}.judge_yn` r
        JOIN `{ds}.judges` j USING (judge_id) WHERE r.full_code = @code ORDER BY r.percent_correct DESC
    """, code=code)
    left, right = st.columns(2)
    left.markdown("**Judges**")
    with left:
        show_table(judges)
    right.markdown("**Dancers**")
    table = dancers.assign(result=dancers.advanced.map({True: "Advanced", False: "Out"}))
    table = table.sort_values(["advanced", "yes_votes", "dancer"], ascending=[False, False, True])
    with right:
        show_table(table[["dancer", "dancer_role", "partner", "yes_votes", "result"]])


def placement_round(code, scoring, round_id, dancers):
    stats = query("SELECT * FROM `{ds}.round_rp` WHERE full_code = @code", code=code).iloc[0]
    overall = query("SELECT AVG(mean) AS mean FROM `{ds}.round_rp` WHERE scoring = @s AND round_id = @r",
                    s=scoring, r=round_id).iloc[0]["mean"]
    unit = "places" if scoring == "RP" else "points"
    cols = st.columns(6)
    cols[0].metric("Entries", int(stats["size"]))
    cols[1].metric("Judges", int(stats.num_judges))
    cols[2].metric("Mean", f"{stats['mean']:.2f}", f"{stats['mean'] - overall:+.2f}", delta_color="inverse",
                   help=f"Average distance, in {unit}, between each judge's mark and the result. Lower means more "
                        f"agreement. The change is against the average of every {scoring} round of this type "
                        f"({overall:.2f}).")
    cols[3].metric("Median", f"{stats['median']:.2f}")
    cols[4].metric("IQR", f"{stats.q3 - stats.q1:.2f}", help=f"Q3 ({stats.q3:.2f}) minus Q1 ({stats.q1:.2f}).")
    cols[5].metric("Tier", "–" if pd.isna(stats.tier) else int(stats.tier))

    marks = query("""
        SELECT m.distance FROM `{ds}.judge_marks` m JOIN `{ds}.dancer_rp` d USING (full_code, entry_no)
        WHERE m.full_code = @code AND d.placement IS NOT NULL AND m.distance IS NOT NULL
    """, code=code)
    if len(marks):
        st.markdown("**Distribution of Judge Distances**")
        st.altair_chart(distance_chart(marks.distance, stats, scoring), width="stretch")
        explain(DISTRIBUTION_EXPLAINED.format(unit=unit))

    judges = query("""
        SELECT j.name AS judge, r.mean, r.median, r.q1, r.q3, r.q3 - r.q1 AS iqr, r.min, r.max
        FROM `{ds}.judge_rp` r JOIN `{ds}.judges` j USING (judge_id)
        WHERE r.full_code = @code ORDER BY r.mean
    """, code=code)
    # One row per finalist entry: "Leader & Follower", or "Am & Pro" in pro-am divisions
    results = query("""
        SELECT placement, entry_no, ARRAY_TO_STRING(ARRAY(SELECT n FROM UNNEST([dancer1, dancer2]) n WHERE n IS NOT NULL), ' & ')
                 AS dancers, mean, min, q1, q3, max
        FROM `{ds}.dancer_rp` WHERE full_code = @code ORDER BY placement IS NULL, placement, entry_no
    """, code=code)
    results["iqr"] = results.q3 - results.q1
    results["dancers"] = results.dancers.replace("", None).fillna("(names not available)")

    st.markdown("**Results**")
    st.caption(f"Mean, Min, Q1, Q3, Max and IQR: how far the judges' marks were from each result, in {unit}.")
    show_table(results[["placement", "dancers", "mean", "min", "q1", "q3", "max", "iqr"]])
    st.markdown("**Judges**")
    st.caption(f"How far each judge's marks were from the results, in {unit}. Lower means closer to the final result.")
    show_table(judges)
    if len(judges):
        st.bar_chart(readable(judges), x="Judge", y="Mean", horizontal=True)

    pairs = query("""
        SELECT a.name AS judge_1, b.name AS judge_2, p.mean, p.median, p.max FROM `{ds}.judge_pairs` p
        JOIN `{ds}.judges` a ON a.judge_id = p.judge_1_id JOIN `{ds}.judges` b ON b.judge_id = p.judge_2_id
        WHERE p.full_code = @code ORDER BY p.mean
    """, code=code)
    if len(pairs):
        st.markdown("**Judge Pairs**")
        st.caption("How far apart each pair of judges' placements were. Lower means they agreed more.")
        show_table(pairs)


# Chart colors per theme: bars, curve, stat markers and label text
CHART_COLORS = {
    "light": {"bar": "#9dc8f7", "curve": "#1b64be", "marker": "#666666", "text": "#191919"},
    "dark": {"bar": "#2370cd", "curve": "#84b9f3", "marker": "#9c9c9c", "text": "#efefef"},
}


def chart_colors():
    """The colors for the theme the viewer is using (light or dark)."""
    try:
        theme = st.context.theme.type
    except Exception:
        theme = None
    return CHART_COLORS.get(theme or "dark", CHART_COLORS["dark"])


def distance_chart(distances, stats, scoring):
    """Histogram and smoothed curve of every judge's distance from the result, with the stats marked."""
    colors = chart_colors()
    d = distances.dropna().astype(float)
    n, top_value = len(d), max(float(d.max()), float(stats["max"]), 1.0)
    if scoring == "RP":   # whole places: one bar per distance
        counts = d.round().value_counts().sort_index()
        bars = pd.DataFrame({"start": counts.index - 0.4, "end": counts.index + 0.4, "count": counts.values,
                             "label": counts.index.map(lambda v: f"{v:g}")})
        bin_width, bandwidth_floor = 1.0, 0.45
    else:                 # averaged scores: equal-width bins
        edges = np.histogram_bin_edges(d, bins=min(20, max(5, int(np.sqrt(n)))))
        counts, edges = np.histogram(d, bins=edges)
        bars = pd.DataFrame({"start": edges[:-1], "end": edges[1:], "count": counts,
                             "label": [f"{a:.2f}–{b:.2f}" for a, b in zip(edges[:-1], edges[1:])]})
        bin_width, bandwidth_floor = float(edges[1] - edges[0]), 0.05 * top_value
    bars["percent"] = 100 * bars["count"] / n
    bars["zero"] = 0.0

    if scoring == "RP":
        # Whole places: a smooth line through the top of every bar (0 where no judge landed)
        steps = np.arange(0, int(round(top_value)) + 1)
        shares = (d.round().value_counts() / n * 100).reindex(steps, fill_value=0)
        curve = pd.DataFrame({"distance": steps, "percent": shares.values})
    else:
        # Averaged scores: a smoothed curve (Gaussian kernel) in the same units as the bars. Distances
        # can't be negative, so the kernel is reflected at 0 to keep the curve from leaking below it.
        bandwidth = max(1.06 * d.std(ddof=1) * n ** -0.2 if n > 1 else 0, bandwidth_floor)
        xs = np.linspace(0, top_value * 1.05, 200)
        kernel = lambda centers: np.exp(-0.5 * ((xs[:, None] - centers[None, :]) / bandwidth) ** 2).sum(axis=1)
        density = (kernel(d.values) + kernel(-d.values)) / (n * bandwidth * np.sqrt(2 * np.pi)) * bin_width * 100
        curve = pd.DataFrame({"distance": xs, "percent": density})
    y_top = max(bars.percent.max(), curve.percent.max()) * 1.35

    # Stat markers. Stats with the same value share one label, and labels step down so they don't overlap.
    markers = [("Min", stats["min"]), ("Q1", stats.q1), ("Mean", stats["mean"]), ("Q3", stats.q3),
               ("Max", stats["max"])]
    groups = {}
    for name, value in markers:
        groups.setdefault(round(float(value), 2), []).append(name)
    rules = pd.DataFrame([{"value": v, "stat": " · ".join(names), "text": f"{' · '.join(names)} {v:g}"}
                          for v, names in sorted(groups.items())])
    rules["y"] = [y_top * (0.97 - 0.09 * (i % 3)) for i in range(len(rules))]
    rules["dash"] = rules.stat.str.contains("Mean")

    x = alt.X("distance:Q", title=f"Distance from Result ({'places' if scoring == 'RP' else 'points'})",
              scale=alt.Scale(domain=[-0.5 if scoring == "RP" else 0, top_value * 1.05], nice=False),
              axis=alt.Axis(values=list(range(int(top_value) + 1)), format="d") if scoring == "RP" else alt.Axis())
    y_scale = alt.Scale(domain=[0, y_top], nice=False)
    y_axis = alt.Axis(title="Share of Judges' Marks (%)")
    iqr = alt.Chart(pd.DataFrame({"start": [stats.q1], "end": [stats.q3]})).mark_rect(
        color=colors["marker"], opacity=0.15).encode(x="start:Q", x2="end:Q")
    hist = alt.Chart(bars).mark_bar(color=colors["bar"], cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("start:Q"), x2="end:Q",
        y=alt.Y("percent:Q", scale=y_scale, axis=y_axis), y2="zero:Q",
        tooltip=[alt.Tooltip("label:N", title="Distance"), alt.Tooltip("count:Q", title="Marks"),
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


def readable(df):
    """Rename snake_case columns to readable headers: full_code -> Full Code."""
    return df.rename(columns=lambda c: HEADERS.get(c, c.replace("_", " ").title()))


def show_table(df, select_key=None):
    """Show a table with readable headers. With select_key, one row can be selected; returns the selection."""
    if select_key is None:
        return st.dataframe(readable(with_links(df)), hide_index=True, width="stretch", column_config=STAT_COLUMNS)
    return st.dataframe(readable(with_links(df)), hide_index=True, width="stretch", column_config=STAT_COLUMNS,
                        on_select="rerun", selection_mode="single-row", key=select_key)


# Parts of the FullCode a round table can be filtered by: (column, label)
CODE_PARTS = [("event", "Event"), ("year", "Year"), ("comp_type", "Comp Type"), ("division", "Division"),
              ("dancer_role", "Role"), ("round_name", "Round")]
BLANK = "(none)"
ROUND_COLUMNS = ["name", "year", "event", "full_code", "round", "dancer_role", "partner"]


def round_table(rows, scoring, columns):
    """Every round of one scoring type, with multi-select filters on the parts of the FullCode."""
    st.markdown(f"**Every {scoring} Round**")
    parts = rows.assign(dancer_role=rows.dancer_role.fillna(BLANK), division=rows.division.fillna(BLANK))
    keep = pd.Series(True, index=rows.index)
    filters = st.columns(len(CODE_PARTS))
    for box, (column, label) in zip(filters, CODE_PARTS):
        values = parts[column].dropna().unique().tolist()
        values = sorted(values, reverse=column == "year")
        picked = box.multiselect(label, values, key=f"filter_{scoring}_{column}", placeholder="All")
        if picked:
            keep &= parts[column].isin(picked)
    table = rows.loc[keep, columns]
    selectable = scoring in ("RP", "RW")
    st.caption(f"{len(table)} of {len(rows)} rounds" +
               ("  ·  Select a row to chart how far each judge was from that result." if selectable else ""))
    event = show_table(table, select_key=f"table_{scoring}" if selectable else None)
    st.download_button(f"Download these {scoring} rounds as CSV", readable(table).to_csv(index=False).encode("utf-8"),
                       file_name=f"dancer_rounds_{scoring}.csv", mime="text/csv", key=f"csv_{scoring}")
    picked = event.selection.rows if selectable and event is not None else []
    if picked and picked[0] < len(table):
        couple_chart(rows.loc[table.index[picked[0]]], scoring)


def couple_chart(row, scoring):
    """The distribution chart for one dancer's result in one RP or RW round."""
    title = f"**{row['name']} · {row.event} {row.year} · {row['round']} · Place {row.placement}**"
    marks = query("""
        SELECT distance FROM `{ds}.judge_marks`
        WHERE full_code = @code AND entry_no = @entry AND distance IS NOT NULL
    """, code=row.full_code, entry=int(row.entry_no)) if pd.notna(row.entry_no) and pd.notna(row.placement) else pd.DataFrame()
    stats = row[["min", "q1", "mean", "q3", "max"]].astype(float)
    if marks.empty or stats.isna().any():
        st.info("There are no judge marks for this result, so it can't be charted.")
        return
    with st.container(border=True):
        st.markdown(title)
        st.altair_chart(distance_chart(marks.distance, stats, scoring), width="stretch")
        st.markdown(COUPLE_EXPLAINED.format(unit="places" if scoring == "RP" else "points",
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
    cols[0].metric("Rounds", len(rows))
    cols[1].metric("Advanced", int(rows.advanced.sum()))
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
    cols[0].metric("Finals", len(finals))
    cols[1].metric("Wins", int((finals.placement == 1).sum()), help=WIN_HELP)
    cols[2].metric("Podiums", int((finals.placement <= 3).sum()), help="1st, 2nd or 3rd place in a final.")
    cols[3].metric("Average Place", f"{finals.placement.mean():.1f}" if len(finals) else "–",
                   help="Average place in finals. Lower is better.")
    if others:
        st.caption(f"Also {others} non-final rounds scored this way (placed but not counted as wins).")
    explain(PLACEMENT_EXPLAINED.format(unit="places" if rows.scoring.iloc[0] == "RP" else "points"))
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
        SELECT dancer_key, APPROX_TOP_COUNT(dancer, 1)[OFFSET(0)].value AS name, COUNT(*) AS rounds
        FROM `{ds}.dancer_rounds` GROUP BY dancer_key ORDER BY name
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
        FROM `{{ds}}.dancer_rounds` r {NAMES}
        WHERE r.dancer_key IN UNNEST(@keys)
        ORDER BY r.year DESC, event, r.full_code
    """, keys=keys)
    names = dict(zip(dancers.dancer_key, dancers.name))
    rows["name"] = rows.dancer_key.map(names)
    finals = rows[(rows.round_id == FINAL_ROUND) & rows.placement.notna()]

    cols = st.columns(4)
    cols[0].metric("Events", rows[["event", "year"]].drop_duplicates().shape[0])
    cols[1].metric("Scored Rounds", len(rows))
    cols[2].metric("Finals", len(finals), help="Finals scored by relative placement (RP) or average score (RW).")
    cols[3].metric("Wins", int((finals.placement == 1).sum()), help=WIN_HELP)

    st.subheader("By Dancer")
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
            st.subheader("Rounds They Shared")
            together = shared.groupby(["year", "event", "full_code"]).agg(
                dancers=("name", lambda s: ", ".join(sorted(set(s))))).reset_index()
            show_table(together.sort_values(["year", "event"], ascending=[False, True]))


PAGES = {"Overview": overview, "Judge Profile": judge_profile, "Event Results": event_results,
         ROUND_PAGE: round_summary, "Judge Pairs": judge_pairs, "Dancer Stats": dancer_stats}
st.sidebar.title("WCS Judging Results")
# Links can open a page directly: ?page=Round+Summary&code=... (any capitalization)
names = list(PAGES)
linked = {n.lower(): n for n in names}.get(str(st.query_params.get("page", "")).lower())
page = st.sidebar.radio("Page", names, index=names.index(linked) if linked else 0)
if page != linked:
    st.query_params.clear()
    st.query_params["page"] = page
st.sidebar.caption("Data: event-results-prod · wcs_results")
PAGES[page]()
