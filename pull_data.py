"""Pull and cache the raw data for the game predictor from stats.nba.com.

Per season (one call each):
  - TeamGameLogs, Base      -> box-score counts per team-game (margin, four factors)
  - TeamGameLogs, Advanced  -> per-game actual and estimated ratings, possessions
  - PlayerGameLogs, Base    -> every player-game (availability, player value)
Per game day (no per-game log exists for these):
  - LeagueDashTeamClutch, Base, one day at a time (exact clutch +/- and minutes;
    days with no clutch games return no rows)
  - LeagueHustleStatsTeam, Totals, one day at a time

Every response is cached as CSV under data/raw, so the script can be stopped and
re-run; it only fetches what is missing. The current season's season-level logs
are re-pulled when --refresh-current is passed.

Usage:
    python pull_data.py                     # everything
    python pull_data.py --seasons 2024-25   # one season
    python pull_data.py --skip-daily        # season-level logs only
    python pull_data.py --refresh-current   # update the in-progress season
"""
import argparse
import time
from datetime import date, datetime

import pandas as pd
from nba_api.stats.endpoints import (
    leaguedashteamclutch,
    leaguehustlestatsteam,
    playergamelogs,
    teamgamelogs,
)

from config import ALL_SEASONS, CURRENT_SEASON, RAW, REQUEST_SLEEP, SEASONS

ID_COLS = {"GAME_ID": str, "TEAM_ID": "Int64", "PLAYER_ID": "Int64"}


def read_cached(path):
    return pd.read_csv(path, dtype={k: v for k, v in ID_COLS.items()})


def fetch(path, make, retries=6):
    """Return the cached CSV at path, or call make() and cache the result."""
    if path.exists():
        return read_cached(path)
    for attempt in range(retries):
        try:
            df = make()
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index=False)
            time.sleep(REQUEST_SLEEP)
            return read_cached(path)
        except Exception as exc:  # timeouts, throttling, bad JSON
            wait = min(5 * 2**attempt, 120)
            print(f"    retry {attempt + 1}/{retries} for {path.name} in {wait}s: {exc!r}")
            time.sleep(wait)
    raise RuntimeError(f"giving up on {path}")


def pull_season_logs(season, refresh=False):
    base = RAW / "team_logs" / f"{season}_base.csv"
    adv = RAW / "team_logs" / f"{season}_advanced.csv"
    ply = RAW / "player_logs" / f"{season}_base.csv"
    if refresh:
        for p in (base, adv, ply):
            p.unlink(missing_ok=True)
    common = dict(season_nullable=season, season_type_nullable="Regular Season", timeout=90)
    team_base = fetch(base, lambda: teamgamelogs.TeamGameLogs(**common).get_data_frames()[0])
    fetch(adv, lambda: teamgamelogs.TeamGameLogs(
        **common, measure_type_player_game_logs_nullable="Advanced").get_data_frames()[0])
    fetch(ply, lambda: playergamelogs.PlayerGameLogs(**common).get_data_frames()[0])
    print(f"  {season}: {team_base.GAME_ID.nunique()} games")
    return team_base


def pull_daily(season, team_base):
    """Per-day clutch and hustle team stats for every game date already played."""
    today = date.today()
    dates = sorted({datetime.fromisoformat(d[:10]).date() for d in team_base.GAME_DATE})
    dates = [d for d in dates if d < today]
    todo = [d for d in dates
            if not (RAW / "clutch" / season / f"{d}.csv").exists()
            or not (RAW / "hustle" / season / f"{d}.csv").exists()]
    print(f"  {season}: {len(dates)} game days, {len(todo)} to fetch")
    for i, d in enumerate(todo, 1):
        ds = d.strftime("%m/%d/%Y")
        fetch(RAW / "clutch" / season / f"{d}.csv",
              lambda: leaguedashteamclutch.LeagueDashTeamClutch(
                  season=season, measure_type_detailed_defense="Base",
                  date_from_nullable=ds, date_to_nullable=ds, timeout=90,
              ).get_data_frames()[0])
        fetch(RAW / "hustle" / season / f"{d}.csv",
              lambda: leaguehustlestatsteam.LeagueHustleStatsTeam(
                  season=season, date_from_nullable=ds, date_to_nullable=ds, timeout=90,
              ).get_data_frames()[0])
        if i % 20 == 0 or i == len(todo):
            print(f"    {season}: {i}/{len(todo)} days", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", nargs="*", default=ALL_SEASONS)
    ap.add_argument("--skip-daily", action="store_true")
    ap.add_argument("--refresh-current", action="store_true")
    args = ap.parse_args()

    for season in args.seasons:
        print(f"[{season}]", flush=True)
        team_base = pull_season_logs(season, refresh=args.refresh_current and season == CURRENT_SEASON)
        # 2015-16 only seeds priors; hustle is incomplete that season.
        if not args.skip_daily and season in SEASONS:
            pull_daily(season, team_base)
    print("done")


if __name__ == "__main__":
    main()
