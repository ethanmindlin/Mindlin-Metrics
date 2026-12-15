"""Shared paths and season settings for the Mindlin Metrics game predictor."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"

# 2016-17 is the first full season of hustle stats. 2015-16 is pulled only to
# seed priors (last-season ratings and player values) for 2016-17.
PRIOR_SEASON_START = 2015
FIRST_SEASON_START = 2016
LAST_SEASON_START = 2026  # 2026-27, in progress


def season_str(start_year: int) -> str:
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def season_start(season: str) -> int:
    return int(season[:4])


SEASONS = [season_str(y) for y in range(FIRST_SEASON_START, LAST_SEASON_START + 1)]
ALL_SEASONS = [season_str(PRIOR_SEASON_START)] + SEASONS
CURRENT_SEASON = season_str(LAST_SEASON_START)

# Pause between stats.nba.com requests (seconds).
REQUEST_SLEEP = 0.7
