"""Player-seasons since 1996-97 for the Historical Comparison page's Players view (app/player_comp.py does the comparing).

    python nba_player_comp.py        # this season, and any finished season without a final file
    python nba_player_comp.py all    # rebuild every one

Writes app/data/comp/<season>.json. Regular-season totals come from the game logs, shot locations and listed positions from
SportsDataverse (shots within 4 feet are at the rim), RAPM and 3-point talent from the Player Rankings files. RAPM covers the season and
the two before it (1996-97 and 1997-98 have too few, so theirs is that season's alone).
"""
import json
import sys

import numpy as np
import pandas as pd

import sdv_pull
from config import CURRENT_SEASON, RAW, ROOT, season_start, season_str

FIRST = 1996
DATA = ROOT / "app" / "data"
OUT = DATA / "comp"
LEAST = 100              # minutes to be in the file
SUMS = ["min", "pts", "ast", "tov", "stl", "blk", "fga", "fgm", "fg3a", "fg3m", "fta", "ftm", "oreb", "dreb"]
COLS = ["id", "name", "team", "abbr", "cls", "listed", "height", "g", "min", "pts", "reb", "ast", "tov", "stl", "blk", "fga", "fgm", "tpa", "tpm", "fta", "ftm",
        "ast_pct", "orb_pct", "drb_pct", "rim", "rim_m", "mid", "mid_m", "talent", "off", "def", "rapm"]


def rate_stats(p, game, team, player):
    """A player's share of his teammates' baskets he assisted and of the rebounds he could have had, over the games he played.
    p: player-games with min, fgm, ast, oreb and dreb."""
    t = p.groupby([game, team])[["min", "fgm", "oreb", "dreb"]].sum()
    both = t.groupby(level=0)[["oreb", "dreb"]].transform("sum")
    t["opp_oreb"], t["opp_dreb"] = both.oreb - t.oreb, both.dreb - t.dreb
    x = p[[game, team, player, "min", "fgm", "ast", "oreb", "dreb"]].join(t, on=[game, team], rsuffix="_t")
    on = (x["min"] / (x.min_t / 5).clip(lower=1)).clip(upper=1)
    x["fg_on"], x["orb_on"], x["drb_on"] = on * x.fgm_t - x.fgm, on * (x.oreb_t + x.opp_dreb), on * (x.dreb_t + x.opp_oreb)
    s = x.groupby(player)[["ast", "oreb", "dreb", "fg_on", "orb_on", "drb_on"]].sum()
    return pd.DataFrame({"ast_pct": s.ast / s.fg_on.clip(lower=1), "orb_pct": s.oreb / s.orb_on.clip(lower=1), "drb_pct": s.dreb / s.drb_on.clip(lower=1)})


def positions(first):
    """Listed position and height by player and season from `first` on; a season he has none in takes the nearest one."""
    r = pd.concat([sdv_pull.read("rosters", season_str(y)).assign(start=y) for y in range(max(first, FIRST), season_start(CURRENT_SEASON) + 1)])
    r["inches"] = r.height.map(sdv_pull.height_inches)
    r = r[r.position.isin(["G", "F", "C", "G-F", "F-G", "F-C", "C-F"])]
    return {i: d[["start", "position", "inches"]].to_numpy() for i, d in r.groupby("player_id")}


def build(start, places):
    season, now = season_str(start), season_start(CURRENT_SEASON)
    if start == now:
        p = pd.read_csv(RAW / "player_logs" / f"{season}_base.csv", dtype={"GAME_ID": str}).rename(columns=str.lower)
        ranks = {r["id"]: r["spans"] for r in json.loads((DATA / "rapm.json").read_text(encoding="utf-8"))["players"]}
        side = {i: (s.get("three") or s.get("season")) for i, s in ranks.items()}
        side = {i: (s["off"], s["def"], s["rapm"]) for i, s in side.items() if s}
        talent = {r["id"]: r["skill"] for r in json.loads((DATA / "threes.json").read_text(encoding="utf-8"))["players"]}
    else:
        p = sdv_pull.read("player_logs", season)
        d = json.loads((DATA / "players" / f"{season}.json").read_text(encoding="utf-8"))
        side = {r[0]: tuple((r[5] or r[4])[d["span"].index(k)] for k in ("off", "def", "rapm")) for r in d["rapm"] if r[5] or r[4]}
        k = 4 + d["three"].index("skill")
        talent = {r[0]: r[k] for r in d["threes"]}
    p = p[p.game_id.str[2] == "2"].drop_duplicates(["game_id", "player_id"]).sort_values("game_date")
    p[SUMS] = p[SUMS].astype(float)
    g = p.groupby("player_id")
    t = g[SUMS].sum().join(g[["player_name", "team_id", "team_abbreviation"]].last()).join(g.size().rename("g")).join(
        rate_stats(p, "game_id", "team_id", "player_id"))
    s = sdv_pull.read("shots", season)
    s = s[(s.season_type_id.astype(str) == "2") & (s.shot_value == 2)]
    near, made = np.hypot(s.x_legacy.astype(float), s.y_legacy.astype(float)) / 10 <= 4, s.shot_result == "Made"
    z = pd.DataFrame({"rim": near, "rim_m": near & made, "mid": ~near, "mid_m": ~near & made}).groupby(s.person_id).sum()
    t = t.join(z)
    rows = []
    for i, r in t[t["min"] >= LEAST].iterrows():
        if i not in side or i not in places:
            continue
        at = places[i][np.argmin(np.abs(places[i][:, 0].astype(int) - start))]
        tal = talent.get(i)
        n = lambda v, k=0: None if v is None or pd.isna(v) else round(float(v), k) if k else int(round(float(v)))
        rows.append([int(i), r.player_name, int(r.team_id), r.team_abbreviation, None, at[1], n(at[2]), int(r.g), n(r["min"]), *(n(r[c]) for c in ("pts",)),
                     n(r.oreb + r.dreb), *(n(r[c]) for c in ("ast", "tov", "stl", "blk", "fga", "fgm", "fg3a", "fg3m", "fta", "ftm")),
                     *(n(r[c], 4) for c in ("ast_pct", "orb_pct", "drb_pct")), *(n(r[c]) for c in ("rim", "rim_m", "mid", "mid_m")),
                     n(tal, 4), *(round(float(v), 2) for v in side[i])])
    OUT.mkdir(parents=True, exist_ok=True)
    games = int(p.groupby("team_id").game_id.nunique().max())
    (OUT / f"{season}.json").write_text(json.dumps({"season": season, "final": start < now, "games": games, "cols": COLS, "players": rows},
                                                   separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"player comparison {season}: {len(rows)} players, {t.rim.notna().mean():.0%} with shot locations", flush=True)


def main():
    now = season_start(CURRENT_SEASON)

    def final(y):
        f = OUT / f"{season_str(y)}.json"
        return f.exists() and json.loads(f.read_text(encoding="utf-8"))["final"]
    todo = [y for y in range(FIRST, now + 1) if y == now or "all" in sys.argv or not final(y)]
    for kind in ("shots", "rosters"):        # this season's grow every day
        (sdv_pull.OUT / f"{kind}_{CURRENT_SEASON}.parquet").unlink(missing_ok=True)
    try:
        places = positions(min(todo) - 1)
        for y in todo:
            build(y, places)
    except Exception as e:  # noqa: BLE001  (the rest of the daily update doesn't need it)
        print(f"::warning::player comparison not updated: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
