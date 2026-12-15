"""Save a snapshot of today's NBA betting lines (nba_api live Odds endpoint).

Each run appends every book's home spread, opening spread and moneylines to
data/raw/odds/live/<date>.csv, with the time collected. Run it several times a
day (for example with Windows Task Scheduler) so the last snapshot before tip-off
approximates the closing line. vegas.py turns these snapshots into one line per game.

Usage:
    python collect_odds.py
"""
from datetime import datetime, timezone

import pandas as pd
from nba_api.live.nba.endpoints import odds

from config import RAW

OUT = RAW / "odds" / "live"


def snapshot():
    data = odds.Odds(timeout=60).get_dict()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for g in data.get("games", []):
        base = {"collected_at": now, "game_id": g["gameId"],
                "home_team_id": g["homeTeamId"], "away_team_id": g["awayTeamId"]}
        books = {}
        for m in g.get("markets", []):
            for b in m.get("books", []):
                rec = books.setdefault(b["id"], {"book": b["name"], "country": b.get("countryCode")})
                for o in b.get("outcomes", []):
                    if m["name"] == "spread" and o["type"] == "home":
                        rec["home_spread"] = float(o["spread"]) if o.get("spread") is not None else None
                        rec["home_opening_spread"] = o.get("opening_spread")
                    elif m["name"] == "2way":
                        rec[f"{o['type']}_ml_decimal"] = float(o["odds"])
        rows += [{**base, **rec} for rec in books.values()]
    return pd.DataFrame(rows)


def main():
    df = snapshot()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{datetime.now().date()}.csv"
    df.to_csv(path, mode="a", header=not path.exists(), index=False)
    print(f"saved {len(df)} book lines for {df.game_id.nunique() if len(df) else 0} games to {path}")


if __name__ == "__main__":
    main()
