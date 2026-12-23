"""Paths and season settings for the men's college basketball data. A season is named by the year it ends (2026-27 = 2027)."""
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CBB_DATA = ROOT / "data" / "cbb"
RAW = CBB_DATA / "raw"
PROCESSED = CBB_DATA / "processed"
RECRUITS = ROOT / "cbb" / "recruits.csv"      # in the repository, so a fresh runner needn't ask Wikipedia for 20 seasons
RESULTS = ROOT / "results" / "cbb"

FIRST = 2011             # first season with lineups for every game


def current_season(today=None):
    """The season in progress, or the last one until October."""
    d = today or date.today()
    return d.year + 1 if d.month >= 10 else d.year
