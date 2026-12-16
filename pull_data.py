"""Pull and cache the raw data for the game predictor from stats.nba.com.

Per season (one call each):
  - TeamGameLogs, Base      -> box-score counts per team-game (margin, four factors)
  - TeamGameLogs, Advanced  -> per-game actual and estimated ratings, possessions
  - PlayerGameLogs, Base    -> every player-game (availability, player value)

Every response is cached as CSV under data/raw, so the script can be stopped and
re-run; it only fetches what is missing. The current season's season-level logs
are re-pulled when --refresh-current is passed.

Usage:
    python pull_data.py                     # everything
    python pull_data.py --seasons 2024-25   # one season
    python pull_data.py --refresh-current   # update the in-progress season
"""
import argparse
import time

import pandas as pd
from nba_api.stats.endpoints import playergamelogs, teamgamelogs

from config import ALL_SEASONS, CURRENT_SEASON, RAW, REQUEST_SLEEP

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", nargs="*", default=ALL_SEASONS)
    ap.add_argument("--refresh-current", action="store_true")
    args = ap.parse_args()

    for season in args.seasons:
        print(f"[{season}]", flush=True)
        pull_season_logs(season, refresh=args.refresh_current and season == CURRENT_SEASON)
    print("done")


if __name__ == "__main__":
    main()
