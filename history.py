"""Team-season style and success stats for the site's Historical Comps page, 1996-97 on.

    python history.py pull     # past seasons from stats.nba.com (a full rebuild on a PC; each finished
                              # season is added online by sdv_pull.py history)
    python history.py shots    # this season's shot zones from cdn.nba.com play-by-play (works in the cloud)
    python history.py build    # this season from the game logs + both of the above -> app/data/history.json

pull writes site_data/history_seasons.csv (one row per past team-season) and site_data/heights.csv
(player heights, also used for this season). Raw responses are cached in data/raw/history/.

Shot zones: rim = restricted area, mid = every other 2 (paint outside the restricted area and
mid-range), three = every 3. stats.nba.com zones past seasons by shot location; for this season the
play-by-play's shot distance stands in (2s within 4 feet = restricted area).

Every stat is standardized against the teams of three seasons, the one before, its own and the one after
(z-score across all of them), so a team is compared with its era, not by raw numbers that drift (3-point
rate, pace), and one season with a few extreme teams doesn't set the scale by itself. The first season and
the current one have a neighbor on one side only. The season in progress isn't counted toward last season's
scores, so those don't move from day to day. Style score = first principal component of the standardized style stats.
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from config import CURRENT_SEASON, RAW, REQUEST_SLEEP, ROOT, season_start, season_str

SITE = ROOT / "site_data"
CACHE = RAW / "history"
PAST = SITE / "history_seasons.csv"
HEIGHTS = SITE / "heights.csv"
SHOTS = SITE / "shot_zones.csv"
ROSTERS = SITE / "history_rosters.csv"
PLAYOFFS = SITE / "history_playoffs.csv"
OPPONENTS = SITE / "history_opponents.csv"        # what each team allowed: the defensive four factors
OUT = ROOT / "app" / "data" / "history.json"
OUT_FACTORS = ROOT / "app" / "data" / "factors.json"
OUT_ROSTERS = ROOT / "app" / "data" / "rosters.json"
ROSTER_SIZE = 12
FIRST = 1996

# key, label, group, description, display format
STATS = [
    ("rim", "% of shots at the rim", "style", "Share of shots in the restricted area.", "pct"),
    ("mid", "% of shots mid-range", "style", "Share of shots that are twos outside the restricted area.", "pct"),
    ("three", "% of shots from 3", "style", "Share of shots that are threes.", "pct"),
    ("pace", "Pace", "style", "Possessions per 48 minutes.", "1"),
    ("ast_pct", "Assist %", "style", "Share of made baskets that were assisted.", "pct"),
    ("height", "Height", "style", "Average height of everyone who played, weighted by minutes.", "height"),
    ("lean", "Off./def. lean", "style",
     "Offensive rating above average minus defensive rating above average. Above zero, the offense is the "
     "stronger side.", "+1"),
    ("net", "Net rating", "success", "Points scored minus allowed per 100 possessions.", "+1"),
    ("ortg", "Offensive rating", "other", "Points scored per 100 possessions.", "1"),
    ("drtg", "Defensive rating", "other", "Points allowed per 100 possessions. Lower is better.", "1"),
    ("efg", "Effective FG%", "other", "Field goal % with threes counted 1.5 times.", "pct"),
    ("tov_pct", "Turnover rate", "other", "Turnovers per possession.", "pct"),
    ("oreb_pct", "Offensive rebound %", "other", "Share of the team's misses it rebounded.", "pct"),
    ("ft_rate", "Free throw rate", "other", "Free throw attempts per shot.", "pct"),
    ("win_pct", "Win %", "other", "Share of games won.", "pct"),
]
OPP_COLS = ["opp_efg", "opp_tov", "opp_oreb", "opp_ft"]
RAW_COLS = ["rim", "mid", "three", "pace", "ast_pct", "height", "ortg", "drtg", "net", "efg", "tov_pct",
            "oreb_pct", "ft_rate"]
STYLE = [k for k, _, g, _, _ in STATS if g == "style"]


# ------------------------------------------------------------------------ pull (stats.nba.com)
def cached(name, make):
    path = CACHE / f"{name}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    for attempt in range(6):
        try:
            df = make()
            break
        except Exception as e:  # noqa: BLE001 - stats.nba.com times out now and then
            print(f"  {name}: {type(e).__name__}, retry {attempt + 1}")
            time.sleep(5 * (attempt + 1))
    else:
        raise SystemExit(f"stats.nba.com did not answer for {name}")
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_pickle(path)
    time.sleep(REQUEST_SLEEP)
    return df


def zone_shares(z):
    def fga(zone):
        return z[(zone, "FGA")].astype(float) if (zone, "FGA") in z.columns else 0.0
    rim = fga("Restricted Area")
    mid = fga("In The Paint (Non-RA)") + fga("Mid-Range")
    three = fga("Left Corner 3") + fga("Right Corner 3") + fga("Above the Break 3") + fga("Backcourt")
    tot = rim + mid + three
    return pd.DataFrame({"team_id": z[("", "TEAM_ID")].astype(int), "rim": rim / tot, "mid": mid / tot,
                         "three": three / tot})


LOG_COLS = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "GAME_ID", "MIN", "PTS", "REB", "AST"]


def player_logs(season):
    """Regular-season player game logs: the project's own copy when it has one (2015-16 on, and
    this season in the cloud), otherwise stats.nba.com."""
    local = RAW / "player_logs" / f"{season}_base.csv"
    if local.exists():
        return pd.read_csv(local, usecols=LOG_COLS)
    from nba_api.stats.endpoints import playergamelogs
    return cached(f"{season}_plogs_full", lambda: playergamelogs.PlayerGameLogs(
        season_nullable=season, season_type_nullable="Regular Season", timeout=60)
        .get_data_frames()[0][LOG_COLS])


def season_minutes(season):
    """Minutes per player per team (traded players count for each team they played for)."""
    return player_logs(season).groupby(["TEAM_ID", "PLAYER_ID"], as_index=False).MIN.sum()


def roster(season):
    """Each team's top players by minutes: games, minutes, points, rebounds, assists."""
    logs = player_logs(season)
    r = logs.groupby(["TEAM_ID", "PLAYER_ID"], as_index=False).agg(
        name=("PLAYER_NAME", "last"), gp=("GAME_ID", "nunique"), min=("MIN", "sum"), pts=("PTS", "sum"),
        reb=("REB", "sum"), ast=("AST", "sum"))
    r = r.sort_values(["TEAM_ID", "min"], ascending=[True, False]).groupby("TEAM_ID").head(ROSTER_SIZE)
    r.insert(0, "season", season)
    return r.rename(columns={"TEAM_ID": "team_id", "PLAYER_ID": "player_id"})


def playoff_runs(season):
    """Round each playoff team reached (1-4) and the champion. Older game IDs don't encode the
    round, so a team's n-th playoff opponent (by date) is its n-th round."""
    from nba_api.stats.endpoints import leaguegamelog
    g = cached(f"{season}_po", lambda: leaguegamelog.LeagueGameLog(
        season=season, season_type_all_star="Playoffs", timeout=60)
        .get_data_frames()[0][["TEAM_ID", "GAME_ID", "GAME_DATE", "WL"]])
    opp = g[["GAME_ID", "TEAM_ID"]].rename(columns={"TEAM_ID": "OPP"})
    g = g.merge(opp, on="GAME_ID").query("TEAM_ID != OPP").sort_values("GAME_DATE")
    rows = []
    for tid, t in g.groupby("TEAM_ID"):
        opps = list(dict.fromkeys(t.OPP))
        last = t[t.OPP == opps[-1]]
        won_last = (last.WL == "W").sum() > (last.WL == "L").sum()
        rows.append({"season": season, "team_id": int(tid), "round": len(opps),
                     "champion": int(len(opps) == 4 and won_last)})
    return pd.DataFrame(rows)


def minutes_height(mins, heights):
    m = mins.merge(heights, left_on="PLAYER_ID", right_on="player_id", how="inner")
    m["w"] = m.MIN * m.inches
    g = m.groupby("TEAM_ID")[["w", "MIN"]].sum()
    return (g.w / g.MIN).rename("height")


def pull():
    from nba_api.stats.endpoints import (leaguedashplayerbiostats, leaguedashteamshotlocations,
                                         leaguedashteamstats)
    from nba_api.stats.static import teams as static_teams
    abbr = {t["id"]: t["abbreviation"] for t in static_teams.get_teams()}
    last = season_start(CURRENT_SEASON)
    seasons = [season_str(y) for y in range(FIRST, last + 1)]
    bios = {}
    for s in seasons:
        bios[s] = cached(f"{s}_bio", lambda s=s: leaguedashplayerbiostats.LeagueDashPlayerBioStats(
            season=s, timeout=60).get_data_frames()[0][["PLAYER_ID", "PLAYER_HEIGHT_INCHES"]])
    hts = (pd.concat(bios.values()).dropna().rename(columns={"PLAYER_ID": "player_id",
                                                              "PLAYER_HEIGHT_INCHES": "inches"})
           .query("inches > 60").groupby("player_id", as_index=False).inches.median())
    hts.to_csv(HEIGHTS, index=False)
    rows, allowed = [], []
    for s in seasons[:-1]:   # the current season is built from the game logs instead
        print(s)
        z = cached(f"{s}_zones", lambda s=s: leaguedashteamshotlocations.LeagueDashTeamShotLocations(
            season=s, distance_range="By Zone", timeout=60).get_data_frames()[0])
        adv = cached(f"{s}_adv", lambda s=s: leaguedashteamstats.LeagueDashTeamStats(
            season=s, measure_type_detailed_defense="Advanced", timeout=60).get_data_frames()[0])
        base = cached(f"{s}_base", lambda s=s: leaguedashteamstats.LeagueDashTeamStats(
            season=s, timeout=60).get_data_frames()[0])
        ff = cached(f"{s}_ff", lambda s=s: leaguedashteamstats.LeagueDashTeamStats(
            season=s, measure_type_detailed_defense="Four Factors", timeout=60).get_data_frames()[0])
        allowed += [(s, int(r.TEAM_ID), r.OPP_EFG_PCT, r.OPP_TOV_PCT, r.OPP_OREB_PCT, r.OPP_FTA_RATE) for r in ff.itertuples()]
        d = adv.merge(base[["TEAM_ID", "FGA", "FTA"]], on="TEAM_ID")
        d = d.merge(zone_shares(z), left_on="TEAM_ID", right_on="team_id")
        d = d.join(minutes_height(season_minutes(s), hts), on="TEAM_ID")
        for _, r in d.iterrows():
            rows.append({"season": s, "team_id": int(r.TEAM_ID), "abbr": abbr.get(int(r.TEAM_ID), ""),
                         "name": r.TEAM_NAME, "w": int(r.W), "l": int(r.L),
                         "rim": r.rim, "mid": r.mid, "three": r.three, "pace": r.PACE,
                         "ast_pct": r.AST_PCT, "height": r.height, "ortg": r.OFF_RATING, "drtg": r.DEF_RATING,
                         "net": r.NET_RATING, "efg": r.EFG_PCT, "tov_pct": r.TM_TOV_PCT, "oreb_pct": r.OREB_PCT,
                         "ft_rate": r.FTA / r.FGA})
    out = pd.DataFrame(rows)
    out[RAW_COLS] = out[RAW_COLS].round(5)
    out.to_csv(PAST, index=False)
    pd.DataFrame(allowed, columns=["season", "team_id", *OPP_COLS]).to_csv(OPPONENTS, index=False)
    pd.concat([roster(s) for s in seasons[:-1]]).to_csv(ROSTERS, index=False)
    po = pd.concat([playoff_runs(s) for s in seasons[:-1]])
    po.to_csv(PLAYOFFS, index=False)
    bad = po.groupby("season").champion.sum()
    if (bad != 1).any():
        print("check playoff seasons:", bad[bad != 1].to_dict())
    print(f"{len(out)} team-seasons, {out.season.nunique()} seasons -> {PAST}")


# ------------------------------------------------------------------------ shots (cdn.nba.com)
def shots():
    """Shot zones per team for this season's finished games not yet in site_data/shot_zones.csv."""
    from nba_api.live.nba.endpoints import playbyplay
    sched = pd.read_csv(SITE / "schedule.csv", dtype={"game_id": str})
    done = sched[sched.status == 3].game_id
    have = pd.read_csv(SHOTS, dtype={"game_id": str}) if SHOTS.exists() else pd.DataFrame(
        columns=["game_id", "team_id", "rim", "mid", "three"])
    todo = sorted(set(done) - set(have.game_id))
    rows, failed = [], 0
    for i, gid in enumerate(todo):
        try:
            acts = playbyplay.PlayByPlay(gid, timeout=30).get_dict()["game"]["actions"]
        except Exception:  # noqa: BLE001 - not posted yet or a hiccup: try again next run
            failed += 1
            continue
        cnt = {}
        for a in acts:
            if a.get("isFieldGoal") != 1 or not a.get("teamId"):
                continue
            c = cnt.setdefault(int(a["teamId"]), [0, 0, 0])
            if a.get("actionType") == "3pt":
                c[2] += 1
            elif (a.get("shotDistance") or 0) <= 4.0:
                c[0] += 1
            else:
                c[1] += 1
        rows += [{"game_id": gid, "team_id": t, "rim": c[0], "mid": c[1], "three": c[2]} for t, c in cnt.items()]
        if i % 50 == 49:
            print(f"  {i + 1}/{len(todo)}")
        time.sleep(0.2)
    if rows:
        out = pd.concat([have, pd.DataFrame(rows)]).sort_values(["game_id", "team_id"])
        out.to_csv(SHOTS, index=False)
    print(f"shot zones: {len(todo) - failed} new games, {failed} not available yet")


# ------------------------------------------------------------------------ build
def current_season():
    s = CURRENT_SEASON
    base = pd.read_csv(RAW / "team_logs" / f"{s}_base.csv", dtype={"GAME_ID": str})
    adv = pd.read_csv(RAW / "team_logs" / f"{s}_advanced.csv", dtype={"GAME_ID": str},
                      usecols=["GAME_ID", "TEAM_ID", "POSS"])
    g = base.merge(adv, on=["GAME_ID", "TEAM_ID"])
    theirs = ["PTS", "POSS", "DREB", "OREB", "FGM", "FGA", "FG3M", "FTA", "TOV"]
    opp = g[["GAME_ID", "TEAM_ID", *theirs]].rename(columns={"TEAM_ID": "OPP_ID", **{c: f"OPP_{c}" for c in theirs}})
    g = g.merge(opp, on="GAME_ID").query("TEAM_ID != OPP_ID")
    t = g.groupby(["TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME"], as_index=False).agg(
        w=("WL", lambda x: int((x == "W").sum())), l=("WL", lambda x: int((x == "L").sum())),
        MIN=("MIN", "sum"), POSS=("POSS", "sum"), OPP_POSS=("OPP_POSS", "sum"), PTS=("PTS", "sum"),
        OPP_PTS=("OPP_PTS", "sum"), FGM=("FGM", "sum"), FGA=("FGA", "sum"), FG3M=("FG3M", "sum"),
        FTA=("FTA", "sum"), AST=("AST", "sum"), TOV=("TOV", "sum"), OREB=("OREB", "sum"),
        DREB=("DREB", "sum"), **{f"OPP_{c}": (f"OPP_{c}", "sum") for c in theirs[2:]})
    t["ortg"] = 100 * t.PTS / t.POSS
    t["drtg"] = 100 * t.OPP_PTS / t.OPP_POSS
    t["net"] = t.ortg - t.drtg
    t["pace"] = 48 * (t.POSS + t.OPP_POSS) / 2 / t.MIN
    t["ast_pct"] = t.AST / t.FGM
    t["efg"] = (t.FGM + 0.5 * t.FG3M) / t.FGA
    t["tov_pct"] = t.TOV / t.POSS
    t["oreb_pct"] = t.OREB / (t.OREB + t.OPP_DREB)
    t["ft_rate"] = t.FTA / t.FGA
    t["opp_efg"] = (t.OPP_FGM + 0.5 * t.OPP_FG3M) / t.OPP_FGA
    t["opp_tov"] = t.OPP_TOV / t.OPP_POSS
    t["opp_oreb"] = t.OPP_OREB / (t.OPP_OREB + t.DREB)
    t["opp_ft"] = t.OPP_FTA / t.OPP_FGA
    if SHOTS.exists():
        z = pd.read_csv(SHOTS).groupby("team_id")[["rim", "mid", "three"]].sum()
        z = z.div(z.sum(axis=1), axis=0)
        t = t.join(z, on="TEAM_ID")
    else:
        t[["rim", "mid", "three"]] = np.nan
    if HEIGHTS.exists():
        t = t.join(minutes_height(season_minutes(s), pd.read_csv(HEIGHTS)), on="TEAM_ID")
    else:
        t["height"] = np.nan
    t = t.rename(columns={"TEAM_ID": "team_id", "TEAM_ABBREVIATION": "abbr", "TEAM_NAME": "name"})
    t["season"] = s
    return t[["season", "team_id", "abbr", "name", "w", "l"] + RAW_COLS + OPP_COLS]


def standardize(df, keys):
    """Each stat's z-score against every team of the season before, its own season and the season after."""
    start = df.season.map(season_start)
    current = season_start(CURRENT_SEASON)
    z = pd.DataFrame(index=df.index, columns=keys, dtype=float)
    for y in start.unique():
        near = [s for s in (y - 1, y, y + 1) if s == y or s != current]
        pool = df.loc[start.isin(near), keys]
        z.loc[start == y] = (df.loc[start == y, keys] - pool.mean()) / pool.std(ddof=0)
    return z


def build():
    past = pd.read_csv(PAST)
    now = current_season()
    factors = {}
    for r in pd.concat([pd.read_csv(OPPONENTS), now[["season", "team_id", *OPP_COLS]]]).itertuples(index=False):
        factors.setdefault(r.season, {})[int(r.team_id)] = [round(float(v), 4) for v in r[2:]]
    OUT_FACTORS.write_text(json.dumps({"cols": OPP_COLS, "seasons": factors}, separators=(",", ":")), encoding="utf-8")
    df = pd.concat([past[past.season != CURRENT_SEASON], now.drop(columns=OPP_COLS)], ignore_index=True)
    df["win_pct"] = df.w / (df.w + df.l).clip(lower=1)
    df["lean"] = df.ortg + df.drtg - 2 * df.groupby("season").ortg.transform("mean")
    keys = [k for k, *_ in STATS]
    z = standardize(df, keys).fillna(0.0)
    # style score: first principal component of the standardized style stats
    X = z[STYLE].to_numpy(float)
    _, sv, vt = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
    load = vt[0]
    if load[STYLE.index("three")] < 0:
        load = -load
    df["x"] = X @ load
    explained = float(sv[0] ** 2 / (sv ** 2).sum())
    label = {k: lbl for k, lbl, *_ in STATS}
    order = np.argsort(load)
    neg = [label[STYLE[i]] for i in order[:2] if load[i] < -0.25]   # only stats that clearly drive it
    pos = [label[STYLE[i]] for i in order[::-1][:2] if load[i] > 0.25]
    stars = {}
    if PLAYOFFS.exists():
        for r in pd.read_csv(PLAYOFFS).itertuples():
            stars[f"{r.season}|{r.team_id}"] = 3 if r.champion else (2 if r.round == 4 else (1 if r.round == 3 else 0))
    teams = []
    for i, r in df.iterrows():
        teams.append({
            "key": f"{r.season}|{int(r.team_id)}", "season": r.season, "team_id": int(r.team_id),
            "abbr": r.abbr if isinstance(r.abbr, str) else "", "name": r["name"], "w": int(r.w), "l": int(r.l),
            "raw": {k: (None if pd.isna(r[k]) else round(float(r[k]), 4)) for k in keys},
            "z": {k: round(float(z.at[i, k]), 3) for k in keys},
            "x": round(float(r.x), 3), "y": round(float(z.at[i, "net"]), 3),
            "stars": stars.get(f"{r.season}|{int(r.team_id)}", 0)})
    out = {
        "current_season": CURRENT_SEASON,
        "seasons": sorted(df.season.unique().tolist(), reverse=True),
        "stats": [{"key": k, "label": lbl, "group": g, "desc": d, "fmt": f} for k, lbl, g, d, f in STATS],
        "style_axis": {"loadings": {k: round(float(v), 3) for k, v in zip(STYLE, load)},
                       "explained": round(explained, 3), "low": neg, "high": pos},
        "teams": teams,
    }
    OUT.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    past_ros = pd.read_csv(ROSTERS) if ROSTERS.exists() else pd.DataFrame(columns=["season"])
    ros = pd.concat([past_ros[past_ros.season != CURRENT_SEASON], roster(CURRENT_SEASON)])
    rosters = {}
    for (season, tid), t in ros.groupby(["season", "team_id"], sort=False):
        rosters[f"{season}|{int(tid)}"] = [
            [r["name"], int(r.gp), round(r["min"] / r.gp, 1), round(r.pts / r.gp, 1), round(r.reb / r.gp, 1),
             round(r.ast / r.gp, 1)] for _, r in t.sort_values("min", ascending=False).iterrows()]
    OUT_ROSTERS.write_text(json.dumps(rosters, separators=(",", ":")), encoding="utf-8")
    print(f"{len(teams)} team-seasons -> {OUT}; style axis explains {explained:.0%} "
          f"(low: {', '.join(neg)}; high: {', '.join(pos)})")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    {"pull": pull, "shots": shots, "build": build}[cmd]()
