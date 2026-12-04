"""WCS judging results, read from BigQuery (event-results-prod.wcs_results).

Local:   streamlit run streamlit_app.py
         (uses .streamlit/secrets.toml, or the key file in the WCS_Data_Scraping folder beside this one)
Hosted:  Streamlit Community Cloud. Paste the service account key into the app's
         Settings -> Secrets as a [gcp_service_account] table (see .streamlit/secrets.toml.example).
"""
from pathlib import Path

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
                                          ("Rounds scored", totals.rounds), ("Finalist placements", totals.finalists)]):
        col.metric(label, f"{int(value):,}")

    by_year = query("""
        SELECT year, COUNT(DISTINCT event_id) AS events, COUNT(*) AS finals,
               ROUND(AVG(mean), 2) AS avg_distance
        FROM `{ds}.round_rp` WHERE scoring = 'RP' GROUP BY year ORDER BY year
    """)
    left, right = st.columns(2)
    left.subheader("Events per year")
    left.bar_chart(by_year.assign(year=by_year.year.astype(str)), x="year", y="events")
    right.subheader("Average judge distance from final placement")
    right.caption("Lower means the judges agreed more with the final results.")
    right.line_chart(by_year.assign(year=by_year.year.astype(str)), x="year", y="avg_distance")

    callbacks = query("""
        SELECT year, ROUND(100 * SUM(correct) / SUM(total), 1) AS percent_correct
        FROM `{ds}.round_yn` GROUP BY year ORDER BY year
    """)
    st.subheader("Callback accuracy by year")
    st.caption("Share of judges' yes marks given to dancers who advanced.")
    st.line_chart(callbacks.assign(year=callbacks.year.astype(str)), x="year", y="percent_correct")


def judge_profile():
    st.header("Judge profile")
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
    cols[0].metric("Events judged", pd.concat([finals, callbacks])[["event", "year"]].drop_duplicates().shape[0])
    cols[1].metric("Rounds judged", len(finals) + len(callbacks))
    if not rp.empty:
        cols[2].metric("Avg distance from final", f"{rp['mean'].mean():.2f}",
                       f"{rp['mean'].mean() - overall.rp:+.2f} vs all judges", delta_color="inverse",
                       help="Average gap between this judge's placement and the final placement. Lower is closer.")
    if callbacks.total.sum():
        pct = 100 * callbacks.correct.sum() / callbacks.total.sum()
        cols[3].metric("Callback accuracy", f"{pct:.1f}%", f"{pct - overall.yn:+.1f} vs all judges",
                       help="Share of this judge's yes marks that went to dancers who advanced.")

    left, right = st.columns(2)
    if not rp.empty:
        trend = rp.groupby("year", as_index=False)["mean"].mean()
        left.subheader("Distance from final, by year")
        left.line_chart(trend.assign(year=trend.year.astype(str)), x="year", y="mean")
    if not callbacks.empty:
        trend = callbacks.groupby("year", as_index=False)[["correct", "total"]].sum()
        trend["percent_correct"] = 100 * trend.correct / trend.total
        right.subheader("Callback accuracy, by year")
        right.line_chart(trend.assign(year=trend.year.astype(str)), x="year", y="percent_correct")

    st.subheader("Finals")
    st.dataframe(finals.assign(round=round_label(finals)).drop(columns=["comp_type", "division", "role"]),
                 hide_index=True, width="stretch",
                 column_config={"mean": st.column_config.NumberColumn("avg distance", format="%.2f")})
    st.subheader("Callback rounds")
    st.dataframe(callbacks.assign(round=round_label(callbacks)).drop(columns=["comp_type", "division", "role"]),
                 hide_index=True, width="stretch",
                 column_config={"percent_correct": st.column_config.NumberColumn("% correct", format="%.1f")})


def event_results():
    st.header("Event results")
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
    st.dataframe(finals.assign(round=round_label(finals)).drop(columns=["comp_type", "division", "role"]),
                 hide_index=True, width="stretch")
    st.subheader("Callback rounds")
    st.dataframe(callbacks.assign(round=round_label(callbacks)).drop(columns=["comp_type", "division", "role"]),
                 hide_index=True, width="stretch")

    codes = finals.full_code.tolist() + callbacks.full_code.tolist()
    code = st.selectbox("Judges in one round", codes, index=None, placeholder="Pick a round…")
    if code:
        table, value = ("judge_yn", "percent_correct") if code.endswith("-YN") else ("judge_rp", "mean")
        judges = query(f"""
            SELECT j.name AS judge, r.{value}, r.size FROM `{{ds}}.{table}` r
            JOIN `{{ds}}.judges` j USING (judge_id) WHERE r.full_code = @code ORDER BY r.{value}
        """, code=code)
        st.bar_chart(judges, x="judge", y=value, horizontal=True)


def judge_pairs():
    st.header("Judge pairs")
    st.caption("How far apart two judges' placements were in the finals they judged together. Lower means they agreed more.")
    judges = query("""
        SELECT j.judge_id, j.name FROM `{ds}.judges` j
        WHERE judge_id IN (SELECT judge_1_id FROM `{ds}.judge_pairs` UNION DISTINCT SELECT judge_2_id FROM `{ds}.judge_pairs`)
          AND NOT STARTS_WITH(j.name, 'JUDGE ')
        ORDER BY name
    """)
    left, right = st.columns(2)
    first = left.selectbox("Judge", judges.name, index=None, placeholder="Type a name…")
    second = right.selectbox("Compared with (optional)", judges.name, index=None, placeholder="Anyone")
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
        st.metric("Finals together", len(rows))
        st.metric("Average distance", f"{rows['mean'].mean():.2f}")
        st.dataframe(rows, hide_index=True, width="stretch")
        return

    minimum = st.slider("Only judges they've shared at least this many finals with", 1, 20, 3)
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
    left.subheader("Agreed with most")
    left.dataframe(similar.head(10), hide_index=True, width="stretch")
    right.subheader("Agreed with least")
    right.dataframe(similar.tail(10).iloc[::-1], hide_index=True, width="stretch")


FINAL_ROUND = 4
WIN_HELP = ("A win is 1st place in a final (RP or RW scoring). Each partner of a winning couple gets the win. "
            "Placements in RP or RW prelims are not counted as wins.")
YEAR_COLUMNS = {"first_year": st.column_config.NumberColumn(format="%d"),
                "last_year": st.column_config.NumberColumn(format="%d")}


def callback_section(rows):
    """Stats for YN rounds: judges vote yes/no, and the dancer either advances or is out."""
    st.subheader("Callback rounds (YN)")
    st.caption("Judges vote yes or no on each dancer. Advanced means they were called back to the next round.")
    if rows.empty:
        st.info("No YN rounds for these dancers.")
        return
    cols = st.columns(3)
    cols[0].metric("Rounds", len(rows))
    cols[1].metric("Advanced", int(rows.advanced.sum()))
    cols[2].metric("Callback rate", f"{100 * rows.advanced.mean():.0f}%",
                   help="Share of YN rounds where they were called back.")
    table = rows.groupby("name").agg(
        rounds=("full_code", "size"), advanced=("advanced", "sum"),
        prelims=("round_id", lambda s: int((s == 1).sum())),
        quarters=("round_id", lambda s: int((s == 3).sum())),
        semis=("round_id", lambda s: int((s == 2).sum())),
    ).reset_index()
    table["callback_rate"] = (100 * table.advanced / table.rounds).round(0)
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"callback_rate": st.column_config.NumberColumn("callback %", format="%.0f%%")})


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
    cols[3].metric("Average place", f"{finals.placement.mean():.1f}" if len(finals) else "–",
                   help="Average place in finals. Lower is better.")
    if others:
        st.caption(f"Also {others} non-final rounds scored this way (placed but not counted as wins).")
    if finals.empty:
        return
    table = finals.groupby("name").agg(
        finals=("full_code", "size"), wins=("placement", lambda s: int((s == 1).sum())),
        podiums=("placement", lambda s: int((s <= 3).sum())), best_place=("placement", "min"),
        avg_place=("placement", "mean"), avg_field=("size", "mean"),
    ).reset_index()
    table["win_rate"] = (100 * table.wins / table.finals).round(0)
    table[["avg_place", "avg_field"]] = table[["avg_place", "avg_field"]].round(1)
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"win_rate": st.column_config.NumberColumn("win %", format="%.0f%%"),
                                "avg_field": st.column_config.NumberColumn("avg finalists",
                                                                           help="Average number in the final.")})


def dancer_stats():
    st.header("Dancer stats")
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
               r.advanced, r.size
        FROM `{{ds}}.dancer_rounds` r {NAMES}
        WHERE r.dancer_key IN UNNEST(@keys)
        ORDER BY r.year DESC, event, r.full_code
    """, keys=keys)
    names = dict(zip(dancers.dancer_key, dancers.name))
    rows["name"] = rows.dancer_key.map(names)
    finals = rows[(rows.round_id == FINAL_ROUND) & rows.placement.notna()]

    cols = st.columns(4)
    cols[0].metric("Events", rows[["event", "year"]].drop_duplicates().shape[0])
    cols[1].metric("Scored rounds", len(rows))
    cols[2].metric("Finals", len(finals), help="Finals scored by relative placement (RP) or average score (RW).")
    cols[3].metric("Wins", int((finals.placement == 1).sum()), help=WIN_HELP)

    st.subheader("By dancer")
    overview_table = rows.groupby("name").agg(
        events=("event", lambda s: rows.loc[s.index, ["event", "year"]].drop_duplicates().shape[0]),
        first_year=("year", "min"), last_year=("year", "max"), scored_rounds=("full_code", "size"),
        divisions=("division", lambda s: ", ".join(sorted(set(s.dropna())))),
    ).reset_index()
    st.dataframe(overview_table, hide_index=True, width="stretch", column_config=YEAR_COLUMNS)

    st.divider()
    callback_section(rows[rows.scoring == "YN"])
    st.divider()
    placement_section(rows[rows.scoring == "RP"], "Relative placement (RP)",
                      "Judges rank every couple; places come from the majority of judges' rankings.")
    st.divider()
    placement_section(rows[rows.scoring == "RW"], "Average score (RW)",
                      "Judges give each couple a score; places come from the average score.")
    st.divider()

    if len(keys) > 1:
        shared = rows.groupby("full_code").filter(lambda g: g.dancer_key.nunique() > 1)
        if not shared.empty:
            st.subheader("Rounds they shared")
            together = shared.groupby(["year", "event", "full_code"]).agg(
                dancers=("name", lambda s: ", ".join(sorted(set(s))))).reset_index()
            st.dataframe(together.sort_values(["year", "event"], ascending=[False, True]),
                         hide_index=True, width="stretch")

    st.subheader("Every round")
    rows["result"] = rows.placement.map(lambda p: f"Place {int(p)}" if pd.notna(p) else None)
    rows.loc[rows.advanced.notna(), "result"] = rows.advanced.map({True: "Advanced", False: "Out"})
    table = rows.assign(round=round_label(rows))[
        ["name", "year", "event", "full_code", "round", "scoring", "dancer_role", "partner", "result", "size"]]
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"year": st.column_config.NumberColumn(format="%d"),
                                "dancer_role": "role", "size": "entries"})
    st.download_button("Download as CSV", table.to_csv(index=False).encode("utf-8"),
                       file_name="dancer_rounds.csv", mime="text/csv")


PAGES = {"Overview": overview, "Judge profile": judge_profile, "Event results": event_results,
         "Judge pairs": judge_pairs, "Dancer stats": dancer_stats}
st.sidebar.title("WCS Judging Results")
page = st.sidebar.radio("Page", list(PAGES))
st.sidebar.caption("Data: event-results-prod · wcs_results")
PAGES[page]()
