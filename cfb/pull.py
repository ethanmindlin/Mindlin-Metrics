"""Download the college football data -> data/cfb/raw/<name>/<season>.parquet.

Everything but the AP poll comes from SportsDataverse's release files (CollegeFootballData, ESPN and 247Sports data; CC BY 4.0), so no
API key is needed. Finished seasons are downloaded once; the current one is downloaded again every run. Only
the columns the models use are kept (play-by-play is over 100 MB a season as published, about 7 MB here).

    schedules    every game with a Division I team, 2010 on: scores, sites, conferences, playoff round
    pbp          plays with EPA and win probability, 2014 on (FCS-only games from 2022)
    rosters      players by team and season, with class year
    recruits     high school recruits with 247Sports composite grade and stars
    talent       each roster's recruiting talent
    matchup      FBS games: returning production, closing spread, weather
    teams        names, colors, logos, conferences
    ap           the latest AP poll (.json, from Wikipedia): the schedule's rankings switch to the committee's in November

Usage:
    python -m cfb.pull               # what's missing, plus the current season
    python -m cfb.pull --all         # everything again
"""
import argparse
import io
import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import polars as pl

from cfb.config import FIRST_PBP, FIRST_RECRUITS, FIRST_SCORES, RAW, current_season

REL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
REPO = "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-data/main"

PBP_COLS = [
    "game_id", "week", "game_play_number", "pos_team", "def_pos_team", "home", "away", "home_team_id", "away_team_id",
    "period", "half", "TimeSecsRem", "play_type", "down", "distance", "yards_to_goal", "yards_gained", "EPA", "wp_before",
    "epa_success", "rush", "pass", "sack", "completion", "pos_score_diff_start", "penalty_no_play", "position_rush",
    "id_drive", "drive_result_detailed", "drive_time_minutes_elapsed", "drive_time_seconds_elapsed", "yds_fg", "fg_made",
    "kickoff_play", "punt", "fg_inds", "completion_player_id", "completion_player", "incompletion_player_id",
    "incompletion_player", "interception_thrown_player_id", "interception_thrown_player", "sack_taken_player_id",
    "sack_taken_player", "rush_player_id", "rush_player", "spread", "over_under"]
MATCHUP_COLS = ["game_id", "season", "home_team_id", "away_team_id", "home_off_rtprod", "away_off_rtprod", "home_def_rtprod",
                "away_def_rtprod", "home_talent", "away_talent", "home_hc_tenure", "away_hc_tenure", "spread", "over_under",
                "temperature", "wind_speed", "home_dome"]
SETS = {   # name: (url, first season, columns to keep or None)
    "schedules": (REL + "/cfb_schedules/cfb_schedules_{s}.parquet", FIRST_SCORES, None),
    "pbp": (REL + "/cfbfastR_cfb_pbp/play_by_play_{s}.parquet", FIRST_PBP, PBP_COLS),
    "rosters": (REPO + "/rosters/parquet/cfb_rosters_{s}.parquet", FIRST_PBP - 4,
                ["athlete_id", "first_name", "last_name", "team", "year", "position", "season"]),
    "recruits": (REL + "/cfb_recruits/cfb_recruits_{s}.parquet", FIRST_RECRUITS, None),
    "talent": (REL + "/cfb_team_talent/cfb_team_talent_{s}.parquet", FIRST_PBP, None),
    "matchup": (REL + "/cfb_matchup_line/cfb_matchup_line_{s}.parquet", 2015, MATCHUP_COLS),
}
AP = "https://en.wikipedia.org/w/index.php?title={s}_NCAA_Division_I_FBS_football_rankings&action=raw"
D1 = ("fbs", "fcs")


def fetch(url, retries=4):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "cfb-pull/1.0"}), timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            err = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            err = exc
        if attempt < retries - 1:
            time.sleep(5 * 2 ** attempt)
    raise RuntimeError(f"{url}: {err!r}")


def save(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.write_parquet(tmp)
    tmp.replace(path)


def pull(name, season, tolerate):
    url, _, cols = SETS[name]
    path = RAW / name / f"{season}.parquet"
    try:
        body = fetch(url.format(s=season))
    except RuntimeError as exc:
        if tolerate and path.exists():    # keep yesterday's copy of the current season
            return f"{name} {season}: kept the saved copy ({exc})"
        raise
    if body is None:
        return f"{name} {season}: not published"
    df = pl.read_parquet(io.BytesIO(body), columns=None)
    if cols:
        df = df.select([c for c in cols if c in df.columns])
    if name == "schedules":
        df = df.filter(pl.col("home_division").is_in(D1) | pl.col("away_division").is_in(D1))
    save(df, path)
    return f"{name} {season}: {df.height:,} rows"


def parse_ap(text):
    """The last filled-in week of the AP table in the rankings page's wikitext: {"date", "ranks": [[rank, school], ...]}, or None."""
    m = re.search(r"^==\s*AP poll\s*==$(.*?)(?=^==[^=])", text, re.S | re.M | re.I)
    weeks = {}
    for w, place, v in re.findall(r"^\|\s*Week(\d+)-(\d+)[ \t]*=[ \t]*(.*)$", m[1] if m else "", re.M):
        v = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", re.sub(r"<ref.*?(?:/>|</ref>)|''.*?''", "", v))
        tied = v.rstrip().endswith("\u0442")            # Wikipedia marks ties with this (Cyrillic) letter
        name = re.sub(r"\s*\(\d+\W\d+\).*$|\s*\u0442\s*$", "", v).strip()
        if name:
            weeks.setdefault(int(w), {})[int(place)] = (name, tied)
    full = [w for w, rows in weeks.items() if len(rows) >= 25]
    if not full:
        return None
    ranks, last = [], (0, False)
    for place, (name, tied) in sorted(weeks[max(full)].items()):
        last = (last[0] if tied and last[1] else place, tied)
        ranks.append([last[0], name])
    d = re.search(rf"^\|\s*Week{max(full)}Date\s*=\s*([A-Z][a-z]+\.? \d+)", m[1], re.M)
    return {"date": d[1] if d else None, "ranks": ranks}


def pull_ap(season):
    """Decoration only, so a failure never stops the update: the saved poll stays."""
    path = RAW / "ap" / f"{season}.json"
    try:
        body = fetch(AP.format(s=season), retries=2)
        poll = parse_ap(body.decode("utf-8")) if body else None
    except (RuntimeError, ValueError) as exc:
        return f"ap {season}: kept the saved copy ({exc})"
    if not poll:
        return f"ap {season}: no poll found"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(poll), encoding="utf-8")
    return f"ap {season}: {len(poll['ranks'])} teams, {poll['date']}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    now = current_season()
    jobs = [(n, s) for n, (_, first, _) in SETS.items() for s in range(first, now + 1)
            if args.all or s == now or not (RAW / n / f"{s}.parquet").exists()]
    print(f"college football pull: {len(jobs)} files -> {RAW}")
    small = [j for j in jobs if j[0] != "pbp"]
    with ThreadPoolExecutor(6) as ex:
        for line in ex.map(lambda j: pull(*j, j[1] == now), small):
            print("  " + line, flush=True)
    with ThreadPoolExecutor(3) as ex:     # big files: a few at a time
        for line in ex.map(lambda j: pull(*j, j[1] == now), [j for j in jobs if j[0] == "pbp"]):
            print("  " + line, flush=True)
    body = fetch(REL + f"/cfb_team_info/cfb_team_info_{now}.parquet") or fetch(REL + f"/cfb_team_info/cfb_team_info_{now - 1}.parquet")
    save(pl.read_parquet(io.BytesIO(body)).select("team_id", "school", "mascot", "abbreviation", "conference", "classification",
                                                  "color", "alt_color", "logo"), RAW / "teams" / "all.parquet")
    print("  " + pull_ap(now))
    print("done")


if __name__ == "__main__":
    main()
