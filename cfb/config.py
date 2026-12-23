"""Paths and season settings for the college football data."""
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CFB_DATA = ROOT / "data" / "cfb"
RAW = CFB_DATA / "raw"
PROCESSED = CFB_DATA / "processed"
RESULTS = ROOT / "results" / "cfb"

FIRST_SCORES = 2010      # game scores (every Division I team) from here on; they seed the score ratings
FIRST_PBP = 2014         # play-by-play: FBS games from 2014, FCS-only games from 2022
FIRST_RECRUITS = 2008    # recruiting classes that could still be playing in 2014


def current_season(today=None):
    """The season in progress, or the last one until August."""
    d = today or date.today()
    return d.year if d.month >= 8 else d.year - 1
