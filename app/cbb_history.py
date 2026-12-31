"""College teams since 2010-11 for the CBB Historical Comps page, in the shape history_view.py wants.

Ratings, pace, records and tournament finishes are the ones on Team Rankings (team_history.py); shot mix, height, four factors and rosters
come from cbb/comp.py. Stats are standardized against the teams of the season before, the team's own and the one after.
"""
import json
from functools import lru_cache

import numpy as np

STATS = [   # key, label, group, description, format
    ("rim", "% of shots at the rim", "style", "Share of shots at the rim.", "pct"),
    ("mid", "% of shots mid-range", "style", "Share of shots that are twos away from the rim.", "pct"),
    ("three", "% of shots from 3", "style", "Share of shots that are threes.", "pct"),
    ("pace", "Pace", "style", "Possessions per 40 minutes.", "1"),
    ("ast_pct", "Assist %", "style", "Share of made baskets that were assisted.", "pct"),
    ("height", "Height", "style", "Average height of everyone who played, weighted by minutes.", "height"),
    ("lean", "Off./def. lean", "style", "Offense minus defense. Above zero, the offense is the stronger side.", "+1"),
    ("net", "Net rating", "success", "Points better than an average Division I team per 100 possessions, adjusted for opponents.", "+1"),
    ("off", "Offense", "other", "Points scored per 100 possessions above average, adjusted for opponents.", "+1"),
    ("def", "Defense", "other", "Points prevented per 100 possessions above average, adjusted for opponents. Higher is better.", "+1"),
    ("efg", "Effective FG%", "other", "Field goal % with threes counted 1.5 times.", "pct"),
    ("tov_pct", "Turnover rate", "other", "Turnovers per possession.", "pct"),
    ("oreb_pct", "Offensive rebound %", "other", "Share of the team's misses it rebounded.", "pct"),
    ("ft_rate", "Free throw rate", "other", "Free throw attempts per shot.", "pct"),
    ("win_pct", "Win %", "other", "Share of games won.", "pct")]
STARS = {"Final Four": 1, "Title game": 2, "Champions": 3}


@lru_cache(maxsize=1)
def load(folder, stamp):
    past = json.loads((folder / "team_seasons.json").read_text(encoding="utf-8"))
    now = json.loads((folder / "team_season.json").read_text(encoding="utf-8"))
    rated = {s: (past["cols"], v["rows"]) for s, v in past["seasons"].items()} | {now["season"]: (now["cols"], now["rows"])}
    teams, start, current = [], [], None
    for f in sorted((folder / "comp").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        season = d["season"]
        if season not in rated or "team_stats" not in d:
            continue
        if not d["final"]:
            current = season
        cols, rows = rated[season]
        for row in rows:
            r = dict(zip(cols, row))
            i = str(r["id"])
            if i not in d["team_stats"] or i not in d["teams"] or r["off"] is None or r["pace"] is None:
                continue
            v, roster = d["team_stats"][i]
            raw = {**dict(zip(d["team_cols"], v)), "pace": r["pace"], "off": r["off"], "def": r["def"], "net": r["off"] + r["def"], "lean": r["off"] - r["def"],
                   "win_pct": r["w"] / max(r["w"] + r["l"], 1)}
            teams.append({"key": f"{season}|{i}", "season": season, "team_id": r["id"], "name": d["teams"][i][0], "abbr": d["teams"][i][1], "look": d["teams"][i],
                          "w": r["w"], "l": r["l"], "stars": STARS.get(r["finish"], 0), "raw": raw, "roster": roster})
            start.append(int(season[:4]))
    if not teams:
        return None
    keys, start = [k for k, *_ in STATS], np.array(start)
    X, now_y = np.array([[t["raw"][k] for k in keys] for t in teams], float), int(current[:4]) if current else None
    for y in np.unique(start):
        pool = X[(np.abs(start - y) <= 1) & ((start != now_y) | (y == now_y))]        # the season in progress doesn't count for the others
        for j in np.flatnonzero(start == y):
            z = (X[j] - pool.mean(0)) / pool.std(0)
            teams[j]["z"] = {k: round(float(v), 3) for k, v in zip(keys, z)}
            teams[j]["y"] = teams[j]["z"]["net"]
    seasons = sorted({t["season"] for t in teams}, reverse=True)
    return {"current_season": current or seasons[0], "seasons": seasons, "teams": teams, "by_key": {t["key"]: t for t in teams},
            "stats": [{"key": k, "label": label, "group": g, "desc": d, "fmt": f} for k, label, g, d, f in STATS]}


def history(folder):
    files = [folder / "team_seasons.json", folder / "team_season.json", *(folder / "comp").glob("*.json")]
    return load(folder, max(f.stat().st_mtime_ns for f in files)) if all(f.exists() for f in files) else None
