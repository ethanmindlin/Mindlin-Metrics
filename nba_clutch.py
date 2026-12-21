"""NBA clutch ratings for the Clutch view of the Power Rankings -> app/data/clutch.json.

Clutch time is the NBA's definition: the last 5 minutes of the 4th quarter or overtime with the score
within 5 points. Each play counts by the score before it. From the play-by-play behind nba.com's
game pages (cdn.nba.com, which answers from cloud servers), for every finished game this season:

  points      from the score change on each play
  FGA, FTA    field goal and free throw attempts; OREB (player rebounds), TOV (all turnovers)
  possessions the NBA's estimate, FGA + TOV + 0.44 x FTA - OREB, per team
  minutes     clock time spent in clutch time

Per team, clutch and the rest of the game: offensive rating (points per 100 possessions), defensive
rating (points allowed per 100 of the opponent's possessions), net rating, and TS%
(points / (2 x (FGA + 0.44 x FTA))). The change is clutch minus the rest. Plus the record in games
that had clutch time.

Descriptive only: the model doesn't use clutch (models.py: no out-of-sample signal).

Play-by-play is cached under data/raw/cdn_pbp/<season>/, trimmed to the fields used here.

Usage:
    python nba_clutch.py
"""
import json
import re
import time
from collections import defaultdict

import pandas as pd

from config import CURRENT_SEASON, RAW, ROOT

SITE = ROOT / "site_data"
PBP = RAW / "cdn_pbp" / CURRENT_SEASON
OUT = ROOT / "app" / "data" / "clutch.json"
CLUTCH_SECS, CLUTCH_PTS = 300, 5
KEEP = ("orderNumber", "period", "clock", "teamId", "actionType", "subType", "shotResult", "isFieldGoal",
        "scoreHome", "scoreAway", "qualifiers")


def secs(iso):
    """'PT04M59.30S' -> 299.3"""
    m = re.match(r"PT(\d+)M([\d.]+)S", iso or "")
    return int(m.group(1)) * 60 + float(m.group(2)) if m else 0.0


def fetch_pbp(game_id):
    """A finished game's play-by-play (cached), or None if it can't be fetched."""
    from nba_api.live.nba.endpoints import playbyplay
    path = PBP / f"{game_id}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    for attempt in range(3):
        try:
            actions = playbyplay.PlayByPlay(game_id, timeout=30).get_dict()["game"]["actions"]
            break
        except Exception as e:  # noqa: BLE001  not posted yet, or a network hiccup
            if attempt == 2:
                print(f"  {game_id}: no play-by-play ({type(e).__name__})")
                return None
            time.sleep(3 * (attempt + 1))
    time.sleep(0.3)
    actions = [{k: a.get(k) for k in KEEP} for a in actions]
    PBP.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(actions, separators=(",", ":")), encoding="utf-8")
    return actions


def game_stats(actions, home, away):
    """{(team_id, clutch): stats} for one game, plus clutch minutes and whether it had clutch time."""
    st = defaultdict(lambda: defaultdict(float))
    h_prev = a_prev = 0
    clock_prev, period_prev = 720.0, 1
    minutes = 0.0
    for a in sorted(actions, key=lambda a: a["orderNumber"]):
        p, c = a["period"], secs(a["clock"])
        if p != period_prev:                      # a new period starts with a full clock
            clock_prev = 720.0 if p <= 4 else 300.0
        clutch = p >= 4 and c <= CLUTCH_SECS and abs(h_prev - a_prev) <= CLUTCH_PTS
        if p >= 4 and abs(h_prev - a_prev) <= CLUTCH_PTS:   # clock run since the last play, inside the last 5:00
            minutes += max(0.0, min(clock_prev, CLUTCH_SECS) - c) / 60
        h = int(a["scoreHome"] or h_prev)
        w = int(a["scoreAway"] or a_prev)
        for team, pts in ((home, h - h_prev), (away, w - a_prev)):
            if pts > 0:
                st[(team, clutch)]["pts"] += pts
        t = a.get("teamId")
        if t in (home, away):
            s = st[(t, clutch)]
            kind = a["actionType"]
            if a.get("isFieldGoal") == 1:
                s["fga"] += 1
            elif kind == "freethrow":
                s["fta"] += 1
            elif kind == "rebound" and a.get("subType") == "offensive" and "team" not in (a.get("qualifiers") or []):
                s["oreb"] += 1
            elif kind == "turnover":
                s["tov"] += 1
        h_prev, a_prev, clock_prev, period_prev = h, w, c, p
    had = any(k[1] for k in st)
    return st, minutes, had


def ratings(tot):
    """Offensive/defensive/net rating and TS% from summed stats {'own': {...}, 'opp': {...}}."""
    o, d = tot["own"], tot["opp"]
    poss = o["fga"] + o["tov"] + 0.44 * o["fta"] - o["oreb"]
    opp_poss = d["fga"] + d["tov"] + 0.44 * d["fta"] - d["oreb"]
    if poss <= 0 or opp_poss <= 0:
        return None
    ortg, drtg = 100 * o["pts"] / poss, 100 * d["pts"] / opp_poss
    shots = 2 * (o["fga"] + 0.44 * o["fta"])
    return {"ortg": ortg, "drtg": drtg, "net": ortg - drtg, "ts": o["pts"] / shots if shots else None,
            "poss": poss}


def build():
    sched = pd.read_csv(SITE / "schedule.csv", dtype={"game_id": str})
    sched = sched[sched["status"] == 3]
    teams = pd.read_csv(SITE / "teams.csv").set_index("team_id")
    tot = defaultdict(lambda: {"own": defaultdict(float), "opp": defaultdict(float)})   # (team, clutch)
    mins = defaultdict(float)
    record = defaultdict(lambda: [0, 0])
    games = 0
    for g in sched.itertuples():
        actions = fetch_pbp(g.game_id)
        if not actions:
            continue
        games += 1
        home, away = int(g.home_id), int(g.away_id)
        st, m, had = game_stats(actions, home, away)
        for team, opp in ((home, away), (away, home)):
            for clutch in (True, False):
                for k, v in st[(team, clutch)].items():
                    tot[(team, clutch)]["own"][k] += v
                for k, v in st[(opp, clutch)].items():
                    tot[(team, clutch)]["opp"][k] += v
            if had:
                mins[team] += m
                won = (g.home_score > g.away_score) == (team == home)
                record[team][0 if won else 1] += 1
    rows = []
    for tid, t in teams.iterrows():
        c, o = ratings(tot[(tid, True)]), ratings(tot[(tid, False)])
        if c is None or o is None:
            continue
        row = {"id": int(tid), "abbr": t["abbr"], "city": t["city"], "name": t["name"],
               "clutch_record": f"{record[tid][0]}-{record[tid][1]}", "minutes": round(mins[tid], 1),
               "poss": round(c["poss"], 1)}
        for k in ("ortg", "drtg", "net"):
            row |= {f"{k}_clutch": round(c[k], 1), f"{k}_other": round(o[k], 1), f"{k}_change": round(c[k] - o[k], 1)}
        row |= {"ts_clutch": round(c["ts"], 4), "ts_other": round(o["ts"], 4), "ts_change": round(c["ts"] - o["ts"], 4)}
        rows.append(row)
    rows.sort(key=lambda r: -r["net_clutch"])
    out = {"season": CURRENT_SEASON, "games": games, "window": {"secs": CLUTCH_SECS, "pts": CLUTCH_PTS},
           "teams": rows}
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"clutch ratings: {games} games, {len(rows)} teams -> {OUT}")
    return out


if __name__ == "__main__":
    build()
