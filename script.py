import io
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


# ----------------------------
# UI CONFIG
# ----------------------------
st.set_page_config(page_title="Team Performance Report", layout="wide")

# ----------------------------
# ACCESS CONTROL (simple password, no DB)
# ----------------------------
PASSWORD_DEFAULT = "design123"
try:
    APP_PASSWORD = st.secrets["APP_PASSWORD"]
except Exception:
    APP_PASSWORD = PASSWORD_DEFAULT

def _is_authed() -> bool:
    if st.session_state.get("auth", False):
        return True
    params = st.experimental_get_query_params()
    if params.get("auth", [""])[0] == "ok":
        st.session_state["auth"] = True
        return True
    return False

def _login_ui():
    st.markdown("## 🔒 Access required")
    pwd = st.text_input("Password", type="password")
    remember = st.checkbox("Remember me on this browser", value=True)
    if st.button("Enter", type="primary"):
        if pwd == APP_PASSWORD:
            st.session_state["auth"] = True
            if remember:
                st.experimental_set_query_params(auth="ok")
            st.experimental_rerun()
        else:
            st.error("Invalid password")

if not _is_authed():
    _login_ui()
    st.stop()

with st.sidebar:
    if st.button("Log out"):
        st.session_state["auth"] = False
        st.experimental_set_query_params()  # clear token
        st.experimental_rerun()


# ----------------------------
# UTILITIES
# ----------------------------
REQUIRED_FIELDS = {
    "member": ["team member(s)", "team member", "member", "employee", "assignee", "owner", "name", "designer"],
    "mode": ["remote", "remote/onsite", "work mode", "mode", "location", "work location", "onsite"],
    "project_type": ["type of project", "project type", "category", "type"],
    "client_name": ["client name", "client", "customer", "account"],
    "account_manager": ["account manager name", "account manager", "am", "manager"],
    "project_details": ["project details", "task name", "task title", "title", "description", "ticket", "work item"],
    "clickup_link": ["clickup link", "clickup", "task url", "ticket url", "link"],
    "note": ["note/comments", "note", "notes", "comment", "remarks"],
    "start_date": ["start date", "start", "started", "created", "date started", "kickoff", "start day"],
    "planned_end": ["planned end date", "planned end", "due date", "target date", "deadline", "planned completion"],
    "actual_end": ["actual end date", "actual end", "completed date", "done date", "finish date", "actual completion"],
    "status": ["status", "state", "progress", "current status"],
}

COMPLETED_STATUS = {"completed", "done", "finished", "closed", "delivered", "approved"}
IN_PROGRESS_STATUS = {"in progress", "ongoing", "working", "started"}
BLOCKED_STATUS = {"blocked", "on hold", "hold", "paused", "waiting"}

REMOTE_TOKENS = {"remote", "wfh", "home", "work from home"}
ONSITE_TOKENS = {"onsite", "on-site", "office", "in office", "site"}
NO_TASK_TOKENS = {"no task", "notask", "no-task"}
OFF_TOKENS = {"off", "day off", "leave", "vacation"}

def norm_text(x: Optional[str]) -> str:
    if x is None:
        return ""
    return re.sub(r"\s+", " ", str(x).strip().lower())

def try_parse_date_series(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce", dayfirst=True)

MONTH_ALIASES: Dict[str, int] = {
    # Jan
    "jan": 1, "jan.": 1, "january": 1,
    # Feb
    "feb": 2, "feb.": 2, "february": 2,
    # Mar
    "mar": 3, "mar.": 3, "march": 3,
    # Apr
    "apr": 4, "apr.": 4, "april": 4,
    # May
    "may": 5,
    # Jun
    "jun": 6, "jun.": 6, "june": 6,
    # Jul
    "jul": 7, "jul.": 7, "july": 7,
    # Aug
    "aug": 8, "aug.": 8, "august": 8,
    # Sep variants
    "sep": 9, "sept": 9, "sept.": 9, "september": 9,
    # Oct
    "oct": 10, "oct.": 10, "october": 10,
    # Nov
    "nov": 11, "nov.": 11, "november": 11,
    # Dec
    "dec": 12, "dec.": 12, "december": 12,
}

def _extract_year_from_filename(filename: str) -> Optional[int]:
    m = re.search(r"(19|20)\d{2}", filename)
    return int(m.group(0)) if m else None

def try_parse_sheet_date(sheet_name: str, default_year: Optional[int] = None) -> Optional[pd.Timestamp]:
    # Normalize
    raw = str(sheet_name).strip()
    s = re.sub(r"[_\-]", " ", raw).strip().lower()
    # Find any explicit 4-digit year
    y_match = re.search(r"(19|20)\d{2}", s)
    year = int(y_match.group(0)) if y_match else (default_year or pd.Timestamp.today().year)

    # Try to find month token
    month_token = None
    for token in re.findall(r"[a-zA-Z\.]+", s):
        tk = token.lower()
        if tk in MONTH_ALIASES:
            month_token = tk
            break

    # Try to find a day (1..31), ignoring 4-digit numbers
    day_num: Optional[int] = None
    for num in re.findall(r"\d{1,2}", s):
        n = int(num)
        if 1 <= n <= 31:
            day_num = n
            break

    if month_token and day_num is not None:
        month = MONTH_ALIASES[month_token]
        try:
            return pd.Timestamp(year=year, month=month, day=day_num).normalize()
        except Exception:
            return None

    # Fallback to pandas parser
    try:
        dt = pd.to_datetime(raw, errors="coerce", dayfirst=True)
        if pd.notna(dt):
            # If year missing, enforce default
            if pd.isna(dt.year) and default_year:
                dt = dt.replace(year=default_year)
            return dt.normalize()
    except Exception:
        pass
    return None

def soft_guess_mapping(cols: List[str]) -> Dict[str, Optional[str]]:
    """Heuristically map headers to required fields.

    Safer than naive substring: uses token and phrase matches, and avoids
    1–2 letter patterns (like 'am') accidentally matching words like 'team'.
    """
    lower_cols = [norm_text(c) for c in cols]
    tokenized_cols = [set(re.findall(r"[a-z0-9]+", c)) for c in lower_cols]

    def score_match(col_idx: int, pattern: str) -> int:
        p = norm_text(pattern)
        if not p:
            return 0
        tokens = set(re.findall(r"[a-z0-9]+", p))
        col = lower_cols[col_idx]
        col_tokens = tokenized_cols[col_idx]

        # Exact equals
        if col == p:
            return 100
        # All tokens present (phrase order-insensitive)
        if tokens and tokens.issubset(col_tokens):
            return 90
        # For very short patterns (<=2), only allow token equality
        if len(p) <= 2:
            return 80 if p in col_tokens else 0
        # Substring fallback
        if p in col:
            return 70
        return 0

    mapping: Dict[str, Optional[str]] = {k: None for k in REQUIRED_FIELDS.keys()}
    for key, patterns in REQUIRED_FIELDS.items():
        best_idx: Optional[int] = None
        best_score = -1
        for i in range(len(cols)):
            score = 0
            for pat in patterns:
                score = max(score, score_match(i, pat))
            if score > best_score:
                best_score = score
                best_idx = i
        mapping[key] = cols[best_idx] if best_idx is not None and best_score > 0 else None
    return mapping

def normalize_mode(val: str) -> Optional[str]:
    v = norm_text(val)
    if not v:
        return None
    # Look for tokens
    for tok in REMOTE_TOKENS:
        if tok in v:
            return "Remote"
    for tok in ONSITE_TOKENS:
        if tok in v:
            return "Onsite"
    for tok in NO_TASK_TOKENS:
        if tok in v:
            return "No Task"
    for tok in OFF_TOKENS:
        if tok in v:
            return "Off"
    # Fallback exacts
    if v in {"remote", "r"}:
        return "Remote"
    if v in {"onsite", "on-site", "o"}:
        return "Onsite"
    if v in {"hybrid"}:
        return "Hybrid"
    if v == "no task":
        return "No Task"
    if v.strip() == "off":
        return "Off"
    return None

def normalize_status(val: str) -> Optional[str]:
    v = norm_text(val)
    if not v:
        return None
    if any(tok in v for tok in COMPLETED_STATUS):
        return "Completed"
    if "review" in v:
        return "Review"
    if any(tok in v for tok in IN_PROGRESS_STATUS):
        return "In Progress"
    if any(tok in v for tok in BLOCKED_STATUS):
        return "Blocked"
    # Default bucket
    return v.title()

def minmax(series: pd.Series) -> pd.Series:
    s = series.astype(float)
    if s.max() == s.min():
        return pd.Series([0.5] * len(s), index=s.index)
    return (s - s.min()) / (s.max() - s.min())

def build_report_excel(
    member_stats: pd.DataFrame,
    per_member_daily_mode: pd.DataFrame,
    throughput_weekly: pd.DataFrame,
    raw: pd.DataFrame,
    client_summary: Optional[pd.DataFrame] = None,
    client_member_matrix: Optional[pd.DataFrame] = None,
    account_manager_summary: Optional[pd.DataFrame] = None,
    project_type_summary: Optional[pd.DataFrame] = None,
    status_dist: Optional[pd.DataFrame] = None,
    mode_dist: Optional[pd.DataFrame] = None,
    weekly_client: Optional[pd.DataFrame] = None,
) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        workbook = writer.book

        # Formats
        header_fmt = workbook.add_format({
            "bold": True, "bg_color": "#1F2937", "font_color": "#FFFFFF", "align": "center", "valign": "vcenter", "border": 0
        })
        date_fmt = workbook.add_format({"num_format": "yyyy-mm-dd", "align": "left"})
        percent_fmt = workbook.add_format({"num_format": "0.0%"})
        int_fmt = workbook.add_format({"num_format": "0"})
        two_dec_fmt = workbook.add_format({"num_format": "0.00"})

        def write_sheet(df: pd.DataFrame, name: str):
            df.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            # Freeze header and add filter
            ws.freeze_panes(1, 0)
            ws.autofilter(0, 0, len(df), max(0, len(df.columns) - 1))
            ws.set_row(0, None, header_fmt)
            # Auto-fit columns
            for col_idx, col in enumerate(df.columns):
                series = df[col]
                max_len = max(
                    [len(str(col))] + [len(str(x)) for x in series.fillna("").astype(str).tolist()]
                )
                width = min(max(10, max_len + 2), 60)
                fmt = None
                if pd.api.types.is_datetime64_any_dtype(series):
                    fmt = date_fmt
                elif col.endswith("_rate"):
                    fmt = percent_fmt
                elif pd.api.types.is_integer_dtype(series):
                    fmt = int_fmt
                elif pd.api.types.is_float_dtype(series):
                    fmt = two_dec_fmt
                ws.set_column(col_idx, col_idx, width, fmt)

        # Explain sheet
        explain = pd.DataFrame([
            {"Metric": "start_min", "Meaning": "Earliest start date of any task for the member in the timeframe."},
            {"Metric": "end_max", "Meaning": "Latest activity date: Actual End when present, otherwise Start Date (per task), then max across member."},
            {"Metric": "on_time_rate", "Meaning": "On-time completed tasks / completed tasks."},
            {"Metric": "working_days", "Meaning": "Number of calendar days with Remote/Onsite/Hybrid presence (deduped per day)."},
            {"Metric": "no_task_days / off_days", "Meaning": "Days explicitly marked as NO TASK or OFF (tab date)."},
        ])
        write_sheet(explain, "README")

        write_sheet(member_stats, "Summary_By_Member")
        write_sheet(per_member_daily_mode, "Daily_Mode_By_Member")
        write_sheet(throughput_weekly, "Throughput_Weekly")
        write_sheet(raw, "Raw_Normalized")
        if client_summary is not None:
            write_sheet(client_summary, "Clients")
        if client_member_matrix is not None:
            write_sheet(client_member_matrix, "Client_Member")
        if account_manager_summary is not None:
            write_sheet(account_manager_summary, "Account_Managers")
        if project_type_summary is not None:
            write_sheet(project_type_summary, "Project_Types")
        if status_dist is not None:
            write_sheet(status_dist, "Status_Dist")
        if mode_dist is not None:
            write_sheet(mode_dist, "Mode_Dist")
        if weekly_client is not None:
            write_sheet(weekly_client, "Weekly_Client")

        # Conditional formatting on Summary sheet
        ws_sum = writer.sheets.get("Summary_By_Member")
        if ws_sum is not None and len(member_stats) > 0:
            score_col = list(member_stats.columns).index("score")
            completed_col = list(member_stats.columns).index("tasks_completed")
            ws_sum.conditional_format(1, score_col, len(member_stats), score_col, {
                "type": "3_color_scale",
                "min_color": "#FDE68A", "mid_color": "#86EFAC", "max_color": "#22C55E"
            })
            ws_sum.conditional_format(1, completed_col, len(member_stats), completed_col, {
                "type": "data_bar", "bar_color": "#60A5FA"
            })
    buffer.seek(0)
    return buffer.read()


# ----------------------------
# DATA INGESTION
# ----------------------------
st.title("Team Performance Report (Excel)")

uploaded = st.file_uploader("Drag & drop your Excel workbook here (.xlsx)", type=["xlsx"], accept_multiple_files=False)

if uploaded is not None:
    with st.spinner("Reading workbook..."):
        xls = pd.ExcelFile(uploaded)
        sheet_names = xls.sheet_names
        dfs = []
        sheet_dates = {}
        inferred_year = _extract_year_from_filename(getattr(uploaded, "name", ""))
        for s in sheet_names:
            df = pd.read_excel(xls, sheet_name=s, engine="openpyxl")
            df["__sheet_name"] = s
            sheet_dt = try_parse_sheet_date(s, default_year=inferred_year)
            df["__sheet_date"] = sheet_dt
            sheet_dates[s] = sheet_dt
            dfs.append(df)
        df_all = pd.concat(dfs, ignore_index=True)

    st.success(f"Loaded {len(sheet_names)} sheet(s), total rows: {len(df_all)}")
    with st.expander("Sheets overview"):
        st.dataframe(pd.DataFrame({
            "Sheet": sheet_names,
            "Parsed Date": [sheet_dates[s] if sheet_dates[s] is not None else "" for s in sheet_names],
            "Rows": [len(pd.read_excel(xls, sheet_name=s, engine="openpyxl")) for s in sheet_names],
        }))

    # Timeframe picker from parsed sheet-name dates
    parsed_days = sorted({d for d in sheet_dates.values() if d is not None})
    selected_start: Optional[pd.Timestamp] = None
    selected_end: Optional[pd.Timestamp] = None
    if parsed_days:
        st.subheader("Timeframe")
        selected_start, selected_end = st.select_slider(
            "Select date range (based on available sheet tabs)",
            options=parsed_days,
            value=(parsed_days[0], parsed_days[-1]),
            format_func=lambda x: x.strftime("%d %b %Y"),
        )
        st.caption(f"Range: {selected_start.strftime('%d %b %Y')} → {selected_end.strftime('%d %b %Y')}")
    else:
        st.info("Could not parse dates from sheet names. The analysis will use task dates.")

    # ----------------------------
    # COLUMN MAPPING
    # ----------------------------
    st.subheader("Map columns")
    cols = list(df_all.columns)
    # Remove helper cols from candidate list
    candidate_cols = [c for c in cols if c not in {"__sheet_name", "__sheet_date"}]
    auto_map = soft_guess_mapping(candidate_cols)

    col_map: Dict[str, Optional[str]] = {}
    col_layout = st.columns(3)
    keys = list(REQUIRED_FIELDS.keys())
    for i, k in enumerate(keys):
        with col_layout[i % 3]:
            col_map[k] = st.selectbox(
                f"{k.replace('_', ' ').title()}",
                options=[None] + candidate_cols,
                index=(candidate_cols.index(auto_map[k]) + 1) if auto_map.get(k) in candidate_cols else 0,
                help=f"Expected like: {', '.join(REQUIRED_FIELDS[k][:3])}..."
            )

    missing = [k for k, v in col_map.items() if v is None and k in {"member", "mode", "project_details", "start_date", "status"}]
    if missing:
        st.warning(f"Recommended to map these fields: {', '.join(missing)}")

    # ----------------------------
    # PRE-ANALYSIS CONTROLS (apply before running)
    # ----------------------------
    st.subheader("Completion rules")
    treat_review_as_completed = st.checkbox('Treat "Review" as completed', value=True)
    completion_rule = st.radio(
        "Mark task completed when:",
        options=[
            "Either status or actual end present",
            "Status only",
            "Actual end only",
        ],
        index=0,
        horizontal=True,
    )

    st.subheader("De-duplication")
    dedup_enabled = st.checkbox("Remove duplicate task rows across days", value=True,
        help="Keeps the last occurrence within the selected timeframe based on Clickup Link (preferred) or a signature of Member + Client + Project Details + Start Date")

    # ----------------------------
    # NORMALIZATION
    # ----------------------------
    if st.button("Run analysis"):
        with st.spinner("Normalizing and analyzing..."):
            df = df_all.copy()

            # Create canonical columns with safe defaults
            def get_col(k: str) -> Optional[str]:
                return col_map.get(k)

            def get_series(k: str, default=None):
                col = get_col(k)
                if col is None or col not in df.columns:
                    return pd.Series([default] * len(df))
                return df[col]

            out = pd.DataFrame({
                "member": get_series("member").apply(lambda x: norm_text(x).title()),
                "mode": get_series("mode").apply(normalize_mode),
                "project_type": get_series("project_type"),
                "client_name": get_series("client_name"),
                "account_manager": get_series("account_manager"),
                "project_details": get_series("project_details"),
                "clickup_link": get_series("clickup_link"),
                "note": get_series("note"),
                "start_date": try_parse_date_series(get_series("start_date")),
                "planned_end": try_parse_date_series(get_series("planned_end")),
                "actual_end": try_parse_date_series(get_series("actual_end")),
                "status": get_series("status").apply(normalize_status),
                "__sheet_name": df["__sheet_name"],
                "__sheet_date": df["__sheet_date"],
            })

            # Choose a working "day" for counting daily presence
            day = out["__sheet_date"]
            # Prefer sheet date if present; else prefer actual_end if available; else start_date
            fallback_day = out["actual_end"].fillna(out["start_date"])
            day = day.fillna(fallback_day)
            out["day"] = pd.to_datetime(day, errors="coerce", dayfirst=True).dt.normalize()

            # Apply timeframe filter if a range was selected from sheet tabs
            if 'selected_start' in locals() and 'selected_end' in locals() and selected_start is not None and selected_end is not None:
                out = out[(out["day"] >= selected_start) & (out["day"] <= selected_end)]

            # ----------------------------
            # RULES: completion logic (values captured above)
            # ----------------------------

            # Cycle time and KPI flags (exclude No Task / Off rows)
            out["is_task"] = ~out["mode"].isin(["No Task", "Off"]) & out["project_details"].astype(str).str.strip().ne("")

            status_completed = out["status"].eq("Completed") | (treat_review_as_completed & out["status"].eq("Review"))
            actual_end_present = out["actual_end"].notna()

            if completion_rule == "Either status or actual end present":
                is_completed_logic = (status_completed | actual_end_present)
            elif completion_rule == "Status only":
                is_completed_logic = status_completed
            else:  # "Actual end only"
                is_completed_logic = actual_end_present

            out["is_completed"] = is_completed_logic & out["is_task"]

            # ----------------------------
            # De-duplication across days
            # ----------------------------
            if dedup_enabled:
                # Build a stable signature to detect repeats when Clickup link missing
                signature = (
                    out["clickup_link"].fillna("").astype(str).str.strip()
                )
                no_link_mask = signature.eq("")
                fallback_sig = (
                    out["member"].fillna("").astype(str).str.strip() + "|" +
                    out["client_name"].fillna("").astype(str).str.strip() + "|" +
                    out["project_details"].fillna("").astype(str).str.strip() + "|" +
                    out["start_date"].astype(str)
                )
                combined_sig = signature.where(~no_link_mask, fallback_sig)
                out["__dedup_key"] = combined_sig.str.lower()
                # keep the last occurrence (latest day) within timeframe
                out = out.sort_values(["__dedup_key", "day"]).drop_duplicates("__dedup_key", keep="last")
            out["cycle_days"] = (out["actual_end"] - out["start_date"]).dt.days.where(out["is_completed"])
            out["on_time"] = (out["actual_end"] <= out["planned_end"]) & out["is_completed"]

            # Daily mode presence per member with precedence
            tmp_presence = (
                out.dropna(subset=["member", "day"]).assign(mode_cat=out["mode"].fillna("Unknown"))
            )
            precedence = {"Onsite": 5, "Remote": 4, "Hybrid": 3, "No Task": 2, "Off": 1, "Unknown": 0}
            tmp_presence["prio"] = tmp_presence["mode_cat"].map(precedence).fillna(0)
            idx = tmp_presence.groupby(["member", "day"])['prio'].idxmax()
            per_member_daily_mode = tmp_presence.loc[idx, ["member", "day", "mode_cat"]].rename(columns={"mode_cat": "day_mode"}).reset_index(drop=True)

            # Member-level KPIs (tasks only)
            task_rows = out[out["is_task"]].copy()
            task_rows["end_candidate"] = task_rows["actual_end"].fillna(task_rows["start_date"])

            grp = task_rows.groupby("member", dropna=True)
            if len(grp) > 0:
                size = grp.size()
                completed = grp["is_completed"].sum()
                on_time = grp["on_time"].sum()
                avg_cycle = grp["cycle_days"].mean()
                overdue = grp.apply(lambda g: ((g["is_completed"]) & (g["actual_end"] > g["planned_end"]).fillna(False)).sum())
                start_min_series = grp["start_date"].min()
                end_max_series = grp["end_candidate"].max()

                member_stats = pd.DataFrame({
                    "member": size.index,
                    "tasks_total": size.values,
                    "tasks_completed": completed.reindex(size.index).values,
                    "on_time_count": on_time.reindex(size.index).values,
                    "avg_cycle_days": avg_cycle.reindex(size.index).values,
                    "overdue_count": overdue.reindex(size.index).values,
                    "start_min": start_min_series.reindex(size.index).values,
                    "end_max": end_max_series.reindex(size.index).values,
                })
            else:
                member_stats = pd.DataFrame(columns=[
                    "member", "tasks_total", "tasks_completed", "on_time_count", "avg_cycle_days", "overdue_count", "start_min", "end_max"
                ])

            # Merge daily presence
            pres = per_member_daily_mode.copy()
            pres["is_remote"] = pres["day_mode"].eq("Remote")
            pres["is_onsite"] = pres["day_mode"].eq("Onsite")
            pres["is_notask"] = pres["day_mode"].eq("No Task")
            pres["is_off"] = pres["day_mode"].eq("Off")
            pres["is_working"] = pres["day_mode"].isin(["Remote", "Onsite", "Hybrid"])
            pres_agg = pres.groupby("member").agg(
                remote_days=("is_remote", "sum"),
                onsite_days=("is_onsite", "sum"),
                no_task_days=("is_notask", "sum"),
                off_days=("is_off", "sum"),
                working_days=("is_working", "sum"),
                calendar_days=("day", "nunique"),
            ).reset_index()

            member_stats = member_stats.merge(pres_agg, on="member", how="left").fillna({"remote_days": 0, "onsite_days": 0, "no_task_days": 0, "off_days": 0, "working_days": 0, "calendar_days": 0})
            member_stats["on_time_rate"] = (member_stats["on_time_count"] / member_stats["tasks_completed"]).replace([np.inf, -np.inf], np.nan)
            member_stats["on_time_rate"] = member_stats["on_time_rate"].fillna(0.0)
            member_stats["remote_ratio"] = (member_stats["remote_days"] / member_stats["working_days"]).replace([np.inf, -np.inf], np.nan).fillna(0.0)

            # Weekly throughput (completed tasks per ISO week)
            out["week"] = out["actual_end"].dt.to_period("W").astype(str)
            throughput_weekly = (
                out[out["is_completed"]]
                .groupby(["member", "week"], as_index=False)
                .size()
                .rename(columns={"size": "completed"})
            )

            # ----------------------------
            # Extended analyses
            # ----------------------------
            tasks = out[out["is_task"]].copy()
            tasks["client_name"] = tasks["client_name"].fillna("").astype(str).str.strip()
            tasks["client_name_norm"] = tasks["client_name"].str.lower().str.strip()
            tasks["project_type"] = tasks["project_type"].fillna("")
            tasks["account_manager"] = tasks["account_manager"].fillna("")

            # Client level summary
            client_group = tasks.groupby("client_name", dropna=False)
            client_summary = pd.DataFrame({
                "client_name": client_group.size().index,
                "tasks_total": client_group.size().values,
                "tasks_completed": client_group["is_completed"].sum().values,
                "on_time_count": client_group["on_time"].sum().values,
                "avg_cycle_days": client_group["cycle_days"].mean().values,
            }).sort_values(["tasks_total", "tasks_completed"], ascending=[False, False])

            # Client by member matrix
            client_member_matrix = (
                tasks.pivot_table(index="client_name", columns="member", values="project_details", aggfunc="count", fill_value=0)
                .astype(int)
                .reset_index()
            )

            # Account manager analysis
            am_group = tasks.groupby("account_manager", dropna=False)
            account_manager_summary = pd.DataFrame({
                "account_manager": am_group.size().index,
                "tasks_total": am_group.size().values,
                "tasks_completed": am_group["is_completed"].sum().values,
                "on_time_count": am_group["on_time"].sum().values,
                "avg_cycle_days": am_group["cycle_days"].mean().values,
            }).sort_values(["tasks_total", "tasks_completed"], ascending=[False, False])

            # Project type analysis
            ptype_group = tasks.groupby("project_type", dropna=False)
            project_type_summary = pd.DataFrame({
                "project_type": ptype_group.size().index,
                "tasks_total": ptype_group.size().values,
                "tasks_completed": ptype_group["is_completed"].sum().values,
            }).sort_values(["tasks_total", "tasks_completed"], ascending=[False, False])

            # Status distribution (tasks only)
            status_dist = (
                tasks.groupby(["member", "status"], dropna=False).size().reset_index(name="count")
            )

            # Mode distribution for tasks
            mode_dist = (
                tasks.groupby(["member", "mode"], dropna=False).size().reset_index(name="count")
            )

            # Weekly throughput by client
            tasks["week"] = tasks["actual_end"].dt.to_period("W").astype(str)
            weekly_client = (
                tasks[tasks["is_completed"]]
                    .groupby(["client_name", "week"], as_index=False)
                    .size()
                    .rename(columns={"size": "completed"})
            )

            # Ranking / score (weights adjustable in UI)
            st.subheader("Ranking weights")
            c1, c2, c3 = st.columns(3)
            with c1:
                w_completed = st.slider("Weight: Completed tasks", 0.0, 1.0, 0.5, 0.05)
            with c2:
                w_ontime = st.slider("Weight: On-time rate", 0.0, 1.0, 0.3, 0.05)
            with c3:
                w_cycle = st.slider("Weight: Faster cycle (lower is better)", 0.0, 1.0, 0.2, 0.05)

            # Normalize features
            nm_completed = minmax(member_stats["tasks_completed"])
            nm_ontime = member_stats["on_time_rate"].fillna(0.0)
            # Invert cycle days (lower better)
            inv_cycle = (-member_stats["avg_cycle_days"].fillna(member_stats["avg_cycle_days"].max())).pipe(minmax)

            member_stats["score"] = (w_completed * nm_completed) + (w_ontime * nm_ontime) + (w_cycle * inv_cycle)
            member_stats = member_stats.sort_values(["score", "tasks_completed"], ascending=[False, False]).reset_index(drop=True)

        # ----------------------------
        # DISPLAY
        # ----------------------------
        tabs = st.tabs([
            "Best performers",
            "Clients",
            "Account Managers",
            "Project Types",
            "Status & Mode",
            "Weekly",
        ])

        with tabs[0]:
            st.markdown("**How score works**: score = w_completed·completed_norm + w_ontime·on_time_rate + w_cycle·inverted_cycle_days. Use the sliders above to change weights.")
            st.dataframe(member_stats[[
                "member", "score", "tasks_total", "tasks_completed", "on_time_rate",
                "avg_cycle_days", "remote_days", "onsite_days", "no_task_days", "off_days", "working_days", "overdue_count"
            ]].round({"score": 3, "on_time_rate": 3, "avg_cycle_days": 2}), use_container_width=True)

            ch1, ch2 = st.columns(2)
            with ch1:
                fig = px.bar(
                    member_stats,
                    x="member", y="tasks_completed",
                    color="on_time_rate",
                    title="Completed tasks by member (color = on-time rate)",
                    color_continuous_scale="RdYlGn",
                )
                fig.update_layout(xaxis_title="", yaxis_title="Completed")
                st.plotly_chart(fig, use_container_width=True)
            with ch2:
                mode_days = member_stats.melt(
                    id_vars=["member"], value_vars=["remote_days", "onsite_days", "no_task_days", "off_days"], var_name="mode", value_name="days"
                )
                fig2 = px.bar(
                    mode_days, x="member", y="days", color="mode", barmode="stack",
                    title="Workday breakdown (Remote/Onsite/No Task/Off)"
                )
                fig2.update_layout(xaxis_title="", yaxis_title="Days")
                st.plotly_chart(fig2, use_container_width=True)

        with tabs[1]:
            st.subheader("By client")
            st.caption("Totals are computed after applying timeframe, de-duplication and completion rules.")
            st.dataframe(client_summary, use_container_width=True)
            st.subheader("Client × Member matrix")
            st.dataframe(client_member_matrix, use_container_width=True)
            st.subheader("Top clients by completed tasks")
            figc = px.bar(client_summary.head(20), x="client_name", y="tasks_completed", title="Top clients (completed)")
            figc.update_layout(xaxis_title="", yaxis_title="Completed")
            st.plotly_chart(figc, use_container_width=True)

        with tabs[2]:
            st.caption("On-time and cycle are calculated only on tasks marked completed per your rules.")
            st.dataframe(account_manager_summary, use_container_width=True)

        with tabs[3]:
            st.caption("Counts by project type for task rows only.")
            st.dataframe(project_type_summary, use_container_width=True)

        with tabs[4]:
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Status distribution (tasks)")
                st.caption("Status values are normalized (e.g., Review, In Progress).")
                st.dataframe(status_dist.sort_values(["member", "status"]), use_container_width=True)
            with c2:
                st.subheader("Mode distribution (tasks)")
                st.caption("Mode counts are for task rows (No Task/Off excluded).")
                st.dataframe(mode_dist.sort_values(["member", "mode"]), use_container_width=True)

        with tabs[5]:
            st.subheader("Weekly throughput (completed tasks)")
            st.dataframe(
                throughput_weekly.sort_values(["week", "member"]),
                use_container_width=True
            )
            st.subheader("Weekly completed by client")
            st.dataframe(weekly_client.sort_values(["week", "client_name"]), use_container_width=True)

        # ----------------------------
        # EXPORT
        # ----------------------------
        st.subheader("Export")
        excel_bytes = build_report_excel(
            member_stats=member_stats,
            per_member_daily_mode=per_member_daily_mode.rename(columns={"day_mode": "mode"}),
            throughput_weekly=throughput_weekly,
            raw=out,
            client_summary=client_summary,
            client_member_matrix=client_member_matrix,
            account_manager_summary=account_manager_summary,
            project_type_summary=project_type_summary,
            status_dist=status_dist,
            mode_dist=mode_dist,
            weekly_client=weekly_client,
        )
        st.download_button(
            label="Download Excel Report",
            data=excel_bytes,
            file_name="team_performance_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

else:
    st.info("Upload your workbook to begin. The app supports multiple sheets and auto-maps columns. You can adjust mappings before running the analysis.")