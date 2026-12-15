"""Collect and parse the NBA's official injury report PDFs.

The league posts a new report every 15 minutes (hourly in older seasons) at
    https://ak-static.cms.nba.com/referee/injury/Injury-Report_<date>_<time>.pdf
Each report lists every player on upcoming games whose participation may be affected,
with a status (Out, Doubtful, Questionable, Probable, Available) and a reason. Teams must
file by 5 p.m. local time the day before a game (1 p.m. game day for the second night
of a back-to-back) and file again on game day, so a report usually covers today's and
tomorrow's games.

Each PDF is saved to data/raw/injuries/pdf/ and parsed into one row per listed player in
data/raw/injuries/parsed/<report>.csv. load_reports() combines the parsed files.

Usage:
    python collect_injuries.py                         # latest report (run on a schedule)
    python collect_injuries.py --backfill 2024-01-01 2024-01-31
    python collect_injuries.py --backfill 2024-01-01 2024-01-31 --times 01:00PM,07:00PM
    python collect_injuries.py --reparse               # re-parse every saved PDF
"""
import argparse
import re
import time
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pdfplumber
import requests
from nba_api.stats.static import players as static_players
from nba_api.stats.static import teams as static_teams

from config import RAW, season_str

BASE_URL = "https://ak-static.cms.nba.com/referee/injury/"
PDF_DIR = RAW / "injuries" / "pdf"
PARSED_DIR = RAW / "injuries" / "parsed"
ET = ZoneInfo("America/New_York")
SLEEP = 0.3
LOOKBACK_SLOTS = 16          # how many 15-minute slots to step back when finding the latest report
DEFAULT_TIMES = "01:00PM,05:00PM,07:00PM,09:00PM"
STATUSES = {"Out", "Doubtful", "Questionable", "Probable", "Available"}
COLUMNS = ["date", "time", "matchup", "team", "player", "status", "reason", "prev_status"]
HEADER_FIRST_WORDS = {"Game": None, "Matchup": "matchup", "Team": "team", "Player": "player",
                      "Current": "status", "Reason": "reason",
                      "Previous": "prev_status"}        # older reports have a Previous Status column


# ---------------------------------------------------------------- downloading

def report_names(ts):
    """File names a report for ET time `ts` may have: 15-minute style, then the older hourly style."""
    day, hour, minute, ampm = ts.strftime("%Y-%m-%d"), ts.strftime("%I"), ts.strftime("%M"), ts.strftime("%p")
    names = [f"Injury-Report_{day}_{hour}_{minute}{ampm}.pdf"]
    if minute == "00":
        names.append(f"Injury-Report_{day}_{hour}{ampm}.pdf")
    return names


def fetch(ts, session):
    """Return the saved PDF for report time `ts`, downloading it if needed; None if not published."""
    names = report_names(ts)
    for name in names:
        if (PDF_DIR / name).exists():
            return PDF_DIR / name
    for name in names:
        r = session.get(BASE_URL + name, timeout=30)
        time.sleep(SLEEP)
        if r.status_code == 200 and r.content[:4] == b"%PDF":
            PDF_DIR.mkdir(parents=True, exist_ok=True)
            (PDF_DIR / name).write_bytes(r.content)
            return PDF_DIR / name
        if r.status_code not in (403, 404):
            r.raise_for_status()
    return None


def latest(session):
    now = datetime.now(ET).replace(tzinfo=None, second=0, microsecond=0)
    ts = now.replace(minute=now.minute - now.minute % 15)
    for _ in range(LOOKBACK_SLOTS):
        path = fetch(ts, session)
        if path is not None:
            return path
        ts -= timedelta(minutes=15)
    return None


def report_time(path):
    """ET timestamp of a report from its file name."""
    m = re.match(r"Injury-Report_(\d{4}-\d{2}-\d{2})_(\d{2})_?(\d{2})?(AM|PM)", Path(path).name)
    day, hour, minute, ampm = m.groups()
    return datetime.strptime(f"{day} {hour}:{minute or '00'} {ampm}", "%Y-%m-%d %I:%M %p")


# ---------------------------------------------------------------- parsing

def _lines(words, tol=2.0):
    """Group words into text lines by vertical position."""
    lines = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if lines and abs(w["top"] - lines[-1]["top"]) <= tol:
            lines[-1]["words"].append(w)
        else:
            lines.append({"top": w["top"], "words": [w]})
    return lines


def _columns(header_words):
    """Left edge of each column, from the header line ('Game Date', 'Game Time', 'Matchup', ...)."""
    cols, game_seen = [], 0
    for w in sorted(header_words, key=lambda w: w["x0"]):
        if w["text"] == "Game":
            cols.append(("date" if game_seen == 0 else "time", w["x0"]))
            game_seen += 1
        elif HEADER_FIRST_WORDS.get(w["text"]):
            cols.append((HEADER_FIRST_WORDS[w["text"]], w["x0"]))
    return cols


def _cells(line, cols):
    cells = {}
    for w in sorted(line["words"], key=lambda w: w["x0"]):
        name = cols[0][0]
        for col, x0 in cols:
            if w["x0"] >= x0 - 3:
                name = col
        cells.setdefault(name, []).append(w["text"])
    return {k: " ".join(v) for k, v in cells.items()}


def parse(path):
    """One row per player listed in an injury report PDF."""
    rows, state, cols, stamped = [], {}, None, None
    with pdfplumber.open(path) as pdf:
        m = re.search(r"Injury Report:\s*(\d{2}/\d{2}/\d{2})\s+(\d{2}:\d{2})\s*(AM|PM)",
                      pdf.pages[0].extract_text(x_tolerance=1.2) or "")
        if m:
            stamped = datetime.strptime(" ".join(m.groups()), "%m/%d/%y %I:%M %p")
        for page in pdf.pages:
            words = page.extract_words(x_tolerance=1.2)
            lines = _lines(words)
            header = next((l for l in lines if any(w["text"] == "Matchup" for w in l["words"])), None)
            if header is not None:
                cols = _columns(header["words"])
            if cols is None:
                continue
            body = [l for l in lines
                    if (header is None or l["top"] > header["top"] + 2)
                    and not l["words"][0]["text"].startswith("Page")
                    and not " ".join(w["text"] for w in l["words"]).startswith("Injury Report:")]
            # A player row is a line with a name or status. Wrapped reason text sits on lines of
            # its own, vertically centred around its row; other cells (date, time, matchup, team)
            # are printed only when they change and carry forward, across pages too.
            items = []
            for line in body:
                cells = _cells(line, cols)
                nys = "NOT YET SUBMITTED" in " ".join(cells.values()).upper()
                is_row = nys or "player" in cells or "status" in cells
                items.append({"top": line["top"], "cells": cells, "row": is_row, "nys": nys, "extra": []})
            row_items = [it for it in items if it["row"]]
            for it in items:
                if it["row"] or "reason" not in it["cells"]:
                    continue
                first = row_items[0] if row_items else None
                if rows and (first is None or (it["top"] < first["top"] and "reason" in first["cells"])):
                    rows[-1]["reason"] = f"{rows[-1]['reason']} {it['cells']['reason']}".strip()
                elif row_items:
                    nearest = min(row_items, key=lambda r: abs(r["top"] - it["top"]))
                    nearest["extra"].append((it["top"], it["cells"]["reason"]))

            for it in items:
                cells = it["cells"]
                for key in ("date", "time", "matchup", "team"):
                    value = re.sub(r"NOT YET SUBMITTED", "", cells.get(key, ""), flags=re.IGNORECASE).strip()
                    if value:
                        state[key] = value
                if not it["row"]:
                    continue
                parts = ([(it["top"], cells["reason"])] if "reason" in cells else []) + it["extra"]
                rows.append({**{c: state.get(c) for c in ("date", "time", "matchup", "team")},
                             "player": None if it["nys"] else cells.get("player"),
                             "status": "Not Yet Submitted" if it["nys"] else cells.get("status", ""),
                             "reason": "" if it["nys"] else " ".join(t for _, t in sorted(parts)),
                             "prev_status": cells.get("prev_status")})
    df = pd.DataFrame(rows, columns=COLUMNS)
    df.insert(0, "report_time", stamped or report_time(path))
    return clean(df)


# ---------------------------------------------------------------- cleaning and IDs

def _norm(name):
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", " ", s)
    return re.sub(r"[^a-z]", "", s)


def _first_last(name):
    if not isinstance(name, str) or "," not in name:
        return name
    last, first = name.split(",", 1)
    return f"{first.strip()} {last.strip()}"


_TEAMS = static_teams.get_teams()
_TEAM_BY_NAME = {t["full_name"]: t for t in _TEAMS}
_TEAM_BY_NICK = {t["nickname"]: t for t in _TEAMS}
_PLAYER_IDS = None


def _team(name):
    if not isinstance(name, str):
        return None
    if name in _TEAM_BY_NAME:
        return _TEAM_BY_NAME[name]
    return next((t for nick, t in _TEAM_BY_NICK.items() if name.endswith(nick)), None)


def _player_ids():
    """Normalized name -> player_id, from cached player game logs plus nba_api's static list."""
    global _PLAYER_IDS
    if _PLAYER_IDS is None:
        ids = {_norm(p["full_name"]): p["id"] for p in static_players.get_players()}
        for f in sorted((RAW / "player_logs").glob("*_base.csv")):     # later seasons win
            logs = pd.read_csv(f, usecols=["PLAYER_ID", "PLAYER_NAME"]).drop_duplicates()
            ids.update({_norm(n): i for n, i in zip(logs.PLAYER_NAME, logs.PLAYER_ID)})
        _PLAYER_IDS = ids
    return _PLAYER_IDS


_ROSTERS = {}


def _roster(game_date, team_id):
    """Players who appeared for a team in the season of `game_date` (from cached player logs)."""
    d = pd.Timestamp(game_date)
    season = season_str(d.year if d.month >= 8 else d.year - 1)
    if season not in _ROSTERS:
        f = RAW / "player_logs" / f"{season}_base.csv"
        logs = (pd.read_csv(f, usecols=["PLAYER_ID", "PLAYER_NAME", "TEAM_ID"]).drop_duplicates()
                if f.exists() else pd.DataFrame(columns=["PLAYER_ID", "PLAYER_NAME", "TEAM_ID"]))
        logs["last"] = logs.PLAYER_NAME.map(lambda n: _norm(" ".join(str(n).split()[1:]) or n))
        _ROSTERS[season] = logs
    logs = _ROSTERS[season]
    return logs[logs.TEAM_ID == team_id]


def clean(df):
    df["status"] = df.status.str.strip()
    df["reason"] = (df.reason.fillna("").str.replace(r";\s*-\s*", "; ", regex=True)
                    .str.replace(r"\s*-\s*$", "", regex=True).str.strip())
    bad = ~df.status.isin(STATUSES | {"Not Yet Submitted"})
    if bad.any():
        print(f"  warning: {bad.sum()} rows with unrecognized status: {df.loc[bad, 'status'].unique()[:5]}")
    df["game_date"] = pd.to_datetime(df.date, format="%m/%d/%Y", errors="coerce").dt.date
    df["game_time_et"] = df.time.str.replace(r"\s*\(ET\)", "", regex=True)
    teams = df.matchup.str.extract(r"(\w+)@(\w+)")
    df["away_abbr"], df["home_abbr"] = teams[0], teams[1]
    t = df.team.map(_team)
    df["team_id"] = t.map(lambda x: x["id"] if x else None).astype("Int64")
    df["team_abbr"] = t.map(lambda x: x["abbreviation"] if x else None)
    df["player_name"] = df.player.map(_first_last)
    ids = _player_ids()
    df["player_id"] = df.player_name.map(lambda n: ids.get(_norm(n)) if isinstance(n, str) else None).astype("Int64")
    missing = df.player_id.isna() & df.player.notna() & df.team_id.notna()
    for i in df.index[missing]:
        roster = _roster(df.at[i, "game_date"], df.at[i, "team_id"])
        last = _norm(str(df.at[i, "player"]).split(",")[0])
        hits = roster[roster.last == last].PLAYER_ID.unique()
        if len(hits) == 1:
            df.at[i, "player_id"] = hits[0]
    df["category"] = df.reason.str.split(r"\s*-\s*", n=1, regex=True).str[0]
    # times are printed on a 12-hour clock without AM/PM; NBA games tip between noon and midnight ET
    clock = pd.to_datetime(df.game_time_et, format="%I:%M", errors="coerce")
    tip = (pd.to_datetime(df.game_date.astype(str), errors="coerce")
           + pd.to_timedelta(clock.dt.hour % 12 + 12, unit="h") + pd.to_timedelta(clock.dt.minute, unit="m"))
    df["hours_before"] = ((tip - df.report_time).dt.total_seconds() / 3600).round(2)
    df["prev_status"] = df.prev_status.where(df.prev_status.isin(STATUSES))
    return df[["report_time", "game_date", "game_time_et", "away_abbr", "home_abbr", "team_abbr",
               "team_id", "player_name", "player_id", "status", "prev_status", "category", "reason",
               "hours_before"]]


def save_parsed(pdf_path):
    df = parse(pdf_path)
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PARSED_DIR / (Path(pdf_path).stem + ".csv")
    df.to_csv(out, index=False)
    return df, out


def load_reports():
    """Every parsed report, stacked."""
    files = sorted(PARSED_DIR.glob("*.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["report_time"] = pd.to_datetime(df.report_time)
    return df


# ---------------------------------------------------------------- commands

def summarize(df, out):
    listed = df[df.status != "Not Yet Submitted"]
    print(f"{df.report_time.iloc[0]:%Y-%m-%d %I:%M %p} ET report: {len(listed)} players, "
          f"{listed.game_date.nunique()} game dates, "
          f"{(df.status == 'Not Yet Submitted').sum()} teams not yet submitted, "
          f"{listed.player_id.isna().sum()} names without a player_id -> {out}")


def backfill(start, end, times, session):
    day, end = datetime.strptime(start, "%Y-%m-%d"), datetime.strptime(end, "%Y-%m-%d")
    slots = [datetime.strptime(t.strip(), "%I:%M%p").time() for t in times.split(",")]
    found = 0
    while day <= end:
        for slot in slots:
            try:
                path = fetch(datetime.combine(day.date(), slot), session)
                if path is not None and not (PARSED_DIR / (path.stem + ".csv")).exists():
                    summarize(*save_parsed(path))
            except Exception as e:  # noqa: BLE001  keep going; failures are listed in the log
                print(f"  FAILED {day:%Y-%m-%d} {slot}: {type(e).__name__}: {e}")
                path = None
            found += path is not None
        day += timedelta(days=1)
    print(f"{found} reports found")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backfill", nargs=2, metavar=("START", "END"), help="dates YYYY-MM-DD, inclusive")
    ap.add_argument("--times", default=DEFAULT_TIMES, help=f"ET report times for --backfill (default {DEFAULT_TIMES})")
    ap.add_argument("--reparse", action="store_true", help="re-parse every saved PDF")
    args = ap.parse_args()
    session = requests.Session()
    if args.reparse:
        for path in sorted(PDF_DIR.glob("*.pdf")):
            summarize(*save_parsed(path))
    elif args.backfill:
        backfill(*args.backfill, args.times, session)
    else:
        path = latest(session)
        if path is None:
            print("no report found in the last few hours")
            return
        summarize(*save_parsed(path))


if __name__ == "__main__":
    main()
