"""Every 3-point attempt with its shot detail, from cdn.nba.com play-by-play (works in the cloud).

Writes data/raw/cdn_threes/<season>.csv: game_id, team_id, player_id, made, distance (feet),
corner (1 = corner three), assisted (made shots only), pullup (pull-up/step-back/running), period,
fastbreak and second-chance flags. Shot detail exists from 2019-20 on; each game is cached so later runs
fetch only new games.

Usage:
    python nba_threes.py                 # this season
    python nba_threes.py 2019-20 2020-21 # given seasons
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from config import CURRENT_SEASON, RAW

OUT = RAW / "cdn_threes"
FIRST = "2019-20"   # cdn.nba.com has no shot detail before this


def game_ids(season):
    path = RAW / "team_logs" / f"{season}_base.csv"
    if path.exists():
        ids = pd.read_csv(path, dtype={"GAME_ID": str}).GAME_ID
    else:  # the cloud builds from cdn box scores; the schedule has every game id
        s = pd.read_csv(RAW.parent.parent / "site_data" / "schedule.csv", dtype={"game_id": str})
        ids = s.loc[s.status == 3, "game_id"]
    return sorted({g for g in ids if g[2] == "2"})


def fetch(gid):
    from nba_api.live.nba.endpoints import playbyplay
    actions = playbyplay.PlayByPlay(gid, timeout=30).get_dict()["game"]["actions"]
    rows = []
    for a in actions:
        if a.get("actionType") != "3pt" or not a.get("personId"):
            continue
        q = a.get("qualifiers") or []
        d = (a.get("descriptor") or "")
        area = a.get("area") or ""
        # corner threes: area when given, else the court position (matches the area labels on 2024-25)
        if area:
            corner = "Corner" in area
        else:
            x, y = a.get("x"), a.get("y")
            corner = x is not None and y is not None and min(x, 100 - x) < 15.5 and min(y, 100 - y) < 7
        rows.append({"game_id": gid, "team_id": a.get("teamId"), "player_id": a["personId"],
                     "made": int(a.get("shotResult") == "Made"), "distance": a.get("shotDistance"),
                     "corner": int(bool(corner)), "x": a.get("x"), "y": a.get("y"),
                     "area": area, "assisted": int(bool(a.get("assistPersonId"))),
                     "pullup": int(any(w in d for w in ("pullup", "step back", "running"))),
                     "period": a.get("period"), "fastbreak": int("fastbreak" in q),
                     "second_chance": int("2ndchance" in q)})
    return rows


def pull(season):
    cache = OUT / season
    cache.mkdir(parents=True, exist_ok=True)
    todo = [g for g in game_ids(season) if not (cache / f"{g}.json").exists()]

    def one(g):
        for wait in (0.2, 3, 10):  # cdn.nba.com throttles bursts: back off and retry
            time.sleep(wait)
            try:
                rows = fetch(g)
                break
            except Exception:
                continue
        else:
            return False
        (cache / f"{g}.json").write_text(json.dumps(rows))
        return True
    with ThreadPoolExecutor(4) as ex:
        ok = sum(ex.map(one, todo))
    rows = [r for f in sorted(cache.glob("*.json")) for r in json.loads(f.read_text())]
    df = pd.DataFrame(rows, columns=["game_id", "team_id", "player_id", "made", "distance", "corner", "x", "y",
                                     "area", "assisted", "pullup", "period", "fastbreak", "second_chance"])
    df.to_csv(OUT / f"{season}.csv", index=False)
    print(f"[{season}] {ok} of {len(todo)} new games fetched, {len(df)} threes", flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:] or [CURRENT_SEASON]:
        pull(s)
