"""Paths and season settings for the NFL data."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NFL_DATA = ROOT / "data" / "nfl"
RAW = NFL_DATA / "raw"
PROCESSED = NFL_DATA / "processed"

# Snap counts start in 2013; earlier seasons have play-by-play
# and box scores but none of the advanced player sets.
FIRST_SEASON = 2012
