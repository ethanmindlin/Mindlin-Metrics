"""Build one Vegas line per game from the Kaggle archive and the live-odds snapshots.

Inputs:
  data/raw/odds/oddsData.csv  Kaggle "NBA Betting Odds & Game Results (2008-2023)"
                              (christophertreasure/nba-odds-data), downloaded by hand
  data/raw/odds/live/*.csv    snapshots saved by collect_odds.py
Output:
  data/processed/lines.csv    game_id, vegas_home_margin (= -home spread), source

Usage:
    python vegas.py
"""
import numpy as np
import pandas as pd

from config import ALL_SEASONS, PROCESSED, RAW

KAGGLE = RAW / "odds" / "oddsData.csv"
LIVE = RAW / "odds" / "live"

NAME_TO_ABBR = {
    "Atlanta": "ATL", "Boston": "BOS", "Brooklyn": "BKN", "New Jersey": "BKN", "Charlotte": "CHA",
    "Chicago": "CHI", "Cleveland": "CLE", "Dallas": "DAL", "Denver": "DEN", "Detroit": "DET",
    "Golden State": "GSW", "Houston": "HOU", "Indiana": "IND", "LA Clippers": "LAC",
    "L.A. Clippers": "LAC", "LA Lakers": "LAL", "L.A. Lakers": "LAL", "Memphis": "MEM",
    "Miami": "MIA", "Milwaukee": "MIL", "Minnesota": "MIN", "New Orleans": "NOP",
    "New York": "NYK", "Oklahoma City": "OKC", "Seattle": "OKC", "Orlando": "ORL",
    "Philadelphia": "PHI", "Phoenix": "PHX", "Portland": "POR", "Sacramento": "SAC",
    "San Antonio": "SAS", "Toronto": "TOR", "Utah": "UTA", "Washington": "WAS",
}


def team_abbr_to_id():
    ids = {}
    for s in ALL_SEASONS:
        b = pd.read_csv(RAW / "team_logs" / f"{s}_base.csv", usecols=["TEAM_ID", "TEAM_ABBREVIATION"])
        ids.update(dict(zip(b.TEAM_ABBREVIATION, b.TEAM_ID)))
    return ids


def kaggle_lines(games):
    if not KAGGLE.exists():
        print(f"no Kaggle file at {KAGGLE}; skipping")
        return pd.DataFrame(columns=["game_id", "vegas_home_margin", "source"])
    k = pd.read_csv(KAGGLE)
    unknown = sorted(set(k.team) - set(NAME_TO_ABBR))
    if unknown:
        print(f"unmapped team names (dropped): {unknown}")
    ids = team_abbr_to_id()
    k["team_id"] = k.team.map(NAME_TO_ABBR).map(ids)
    k["opp_id"] = k.opponent.map(NAME_TO_ABBR).map(ids)
    k["date"] = pd.to_datetime(k.date)
    k = k.dropna(subset=["team_id", "opp_id", "spread"])

    # spread sign check against the moneyline: the moneyline favourite should lay points
    fav = k.moneyLine < k.opponentMoneyLine
    bad = (fav & (k.spread > 0)) | (~fav & (k.spread < 0) & (k.moneyLine != k.opponentMoneyLine))
    print(f"Kaggle rows: {len(k)}; spread sign disagrees with moneyline on {bad.mean():.1%}")

    g = games[["game_id", "date", "home_id", "away_id"]].copy()
    g["date"] = pd.to_datetime(g.date)
    out = []
    for shift in (0, -1, 1):  # allow a one-day date mismatch
        kk = k.assign(date=k.date + pd.Timedelta(days=shift))
        m = g.merge(kk, left_on=["date", "home_id", "away_id"], right_on=["date", "team_id", "opp_id"])
        out.append(m.assign(vegas_home_margin=-m.spread)[["game_id", "vegas_home_margin"]])
    lines = pd.concat(out).drop_duplicates("game_id")
    print(f"matched {len(lines)} of {len(g[g.date <= k.date.max()])} games up to {k.date.max().date()}")
    return lines.assign(source="kaggle")


def live_lines():
    files = sorted(LIVE.glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=["game_id", "vegas_home_margin", "source"])
    s = pd.concat([pd.read_csv(f, dtype={"game_id": str}) for f in files], ignore_index=True)
    s = s.dropna(subset=["home_spread"])
    s["collected_at"] = pd.to_datetime(s.collected_at)
    # latest snapshot per game, then the median across books (US books if any posted)
    last = s[s.collected_at == s.groupby("game_id").collected_at.transform("max")]
    us = last[last.country == "US"]
    use = pd.concat([us, last[~last.game_id.isin(us.game_id)]])
    lines = use.groupby("game_id").home_spread.median().mul(-1).rename("vegas_home_margin").reset_index()
    lines["game_id"] = lines.game_id.astype(int)
    return lines.assign(source="live")


def build():
    games = pd.read_csv(PROCESSED / "games.csv")
    lines = pd.concat([kaggle_lines(games), live_lines()]).drop_duplicates("game_id", keep="last")
    lines.to_csv(PROCESSED / "lines.csv", index=False)
    print(f"wrote {len(lines)} lines to {PROCESSED / 'lines.csv'}")
    return lines


if __name__ == "__main__":
    build()
