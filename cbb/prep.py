"""Turns the raw files into the tables the models use (data/cbb/processed/):

    games.parquet    every finished or scheduled Division I game: ESPN ids, score, site, closing spread
    players.parquet  player-seasons: a `pid` that follows a player across seasons and transfers, class, height, recruiting
    stints/<season>  possessions summed over each game's distinct ten-man lineups (pids)
    box/<season>     player-game box scores (pids)

stats.ncaa.org (lineups) and ESPN (schedule, lines) name teams differently, and stats.ncaa.org gives players a new id every
season. Teams are matched by the games they played (same day, same score); players by name, then hometown or high school.
"""
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import timedelta

import numpy as np
import polars as pl

from cbb.config import FIRST, PROCESSED, RAW, RECRUITS, current_season

ESPN_COLS = ["game_id", "season", "season_type", "game_date", "date", "home_id", "away_id", "home_score", "away_score", "neutral_site",
             "status_type_completed", "status_type_name", "home_conference_id", "away_conference_id", "notes_headline"]
SITES = ("home", "away")


def seasons():
    return range(FIRST, current_season() + 1)


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", s.replace(".", " ").replace("'", "").replace("-", " "))
    return re.sub(r"[^a-z]", "", s)


def espn_games(y):
    d = pl.read_parquet(RAW / f"sched_{y}.parquet")
    for c in ESPN_COLS:
        if c not in d.columns:
            d = d.with_columns(pl.lit(None).alias(c))
    d = d.select(ESPN_COLS).with_columns(
        pl.col("game_id", "season", "season_type", "home_id", "away_id", "home_score", "away_score", "home_conference_id",
               "away_conference_id").cast(pl.Int64, strict=False),
        pl.col("game_date").cast(pl.String).str.slice(0, 10).str.to_date(), pl.col("date").cast(pl.String),
        pl.col("status_type_completed", "neutral_site").cast(pl.Boolean), pl.col("notes_headline").cast(pl.String))
    return d.unique("game_id", keep="last").sort("game_date", "game_id")


def division_one(espn, least=12):
    """Teams with at least this many games on ESPN's Division I schedule; lower-division opponents have a handful."""
    n = pl.concat([espn.select(t=f"{s}_id", home=pl.lit(s == "home"), conf=pl.col(f"{s}_conference_id")) for s in SITES]).group_by("t").agg(
        pl.len(), pl.col("home").sum(), pl.col("conf").is_not_null().any())
    return set(n.filter(pl.col("len") >= least, pl.col("home") >= 3, pl.col("t") > 0)["t"])


def match_teams(y, espn, known):
    """({NCAA name: ESPN id}, {contest_id: ESPN game id}) for one season, from games both sources have. `known`: last season's names, for
    teams with few games so far."""
    c = pl.read_parquet(RAW / f"schedule_{y}.parquet").with_columns(pl.col("game_date").str.to_date("%m/%d/%Y"),
                                                                   pl.col("home_score", "away_score").cast(pl.Int64, strict=False))
    by = defaultdict(list)
    for g in espn.filter(pl.col("status_type_completed")).iter_rows(named=True):
        k = tuple(sorted((g["home_score"] or 0, g["away_score"] or 0)))
        by[(g["game_date"], k)].append(g)
    votes = defaultdict(Counter)
    rows = c.to_dicts()
    for r in rows:
        k = tuple(sorted((r["home_score"] or 0, r["away_score"] or 0)))
        m = by.get((r["game_date"], k), [])
        if len(m) == 1 and k[0] != k[1]:
            g = m[0]
            same = g["home_score"] == r["home_score"]
            votes[r["home"]][g["home_id"] if same else g["away_id"]] += 1
            votes[r["away"]][g["away_id"] if same else g["home_id"]] += 1
    names = dict(known)
    for n, v in votes.items():
        (t, k), = v.most_common(1)
        if k >= 2 and k / v.total() > .6:
            names[n] = t
    pair = {}
    for g in espn.iter_rows(named=True):
        pair.setdefault((frozenset((g["home_id"], g["away_id"])), g["game_date"]), g["game_id"])
    games = {}
    for r in rows:
        h, a = names.get(r["home"]), names.get(r["away"])
        if h and a:
            for d in (0, -1, 1):
                x = pair.get((frozenset((h, a)), r["game_date"] + timedelta(days=d)))
                if x:
                    games[r["contest_id"]] = x
                    break
    return names, games


CLASS = {"Fr.": 1, "So.": 2, "Jr.": 3, "Sr.": 4}


def link_players(ros):
    """Adds `pid`: the same for a player's every season. A season's player joins the same name from one to three years back when the
    hometown, high school or team matches too. Rosters before 2022-23 have no hometown, so there a transfer is linked when nobody else
    in Division I had the name in either season, his class moved up normally and his height agrees."""
    ros = ros.with_columns(key=pl.col("clean_name").map_elements(norm, return_dtype=pl.String),
                           home=pl.col("hometown").map_elements(norm, return_dtype=pl.String),
                           hs=pl.col("high_school").map_elements(norm, return_dtype=pl.String)).sort("season", "team", "player_id")
    same = Counter(ros.select("season", "key").iter_rows())
    pids, n = [], 0
    # own team's returning players first, so a namesake's transfer can't take one of them
    rows = ros.with_row_index("i").to_dicts()
    pid_of = {}
    last = defaultdict(list)
    for y in sorted({r["season"] for r in rows}):
        now = [r for r in rows if r["season"] == y]
        for stage in ("team", "moved"):
            for r in now:
                if r["i"] in pid_of:
                    continue
                best, score = None, 0
                for p in last[r["key"]]:
                    back = y - p["season"]
                    if not 1 <= back <= 3 or (stage == "team") != (p["team"] == r["team"]):
                        continue
                    step = CLASS.get(r["class"], 0) - CLASS.get(p["class"], 0) if r["class"] in CLASS and p["class"] in CLASS else 1
                    if not -1 <= step <= back + 1:
                        continue
                    home, hs = bool(r["home"] and r["home"] == p["home"]), bool(r["hs"] and r["hs"] == p["hs"])
                    known = bool(r["home"] and p["home"]) or bool(r["hs"] and p["hs"])
                    near = abs((r["ht_inches"] or 0) - (p["ht_inches"] or 0)) <= 1
                    rare = same[(y, r["key"])] == 1 and same[(p["season"], r["key"])] == 1
                    s = (3 * home + 3 * hs + 3 * (stage == "team") + near + 2 * (rare and not known and near and 0 <= step)) - .5 * (back - 1)
                    if s > score:
                        best, score = p, s
                if best is not None and score >= 2:
                    pid_of[r["i"]] = best["pid"]
                    last[r["key"]].remove(best)
        for r in now:
            if r["i"] not in pid_of:
                n += 1
                pid_of[r["i"]] = n
            last[r["key"]].append({**r, "pid": pid_of[r["i"]]})
    pids = [pid_of[r["i"]] for r in rows]
    return ros.with_columns(pid=pl.Series(pids)).drop("key", "home", "hs")


def rosters():
    out = []
    for y in seasons():
        d = pl.read_parquet(RAW / f"team_rosters_{y}.parquet")
        out.append(d.with_columns(pl.col("season", "ht_inches", "gp", "gs").cast(pl.Int64, strict=False)).select(
            "season", "team", "player_id", "player", "clean_name", "class", "position", "ht_inches", "hometown", "high_school", "gp", "gs"))
    return link_players(pl.concat(out).unique(["season", "player_id"], keep="first"))


def add_grades(ros):
    """Recruiting grade (ESPN's 100-point scale), carried through a player's career. Matched on name and team in his first season, or on
    name alone when only one recruit and one player have it (he switched schools after signing)."""
    rec = pl.read_csv(RECRUITS)
    here, any_team = {}, defaultdict(set)
    for y, t, n, g in rec.select("season", "team_id", "name", "grade").iter_rows():
        k = norm(n)
        for yy in (y, y + 1):            # some pages list next year's signings
            here.setdefault((yy, t, k), g)
            any_team[(yy, k)].add(g)
    first = ros.sort("season").unique("pid", keep="first")
    count = Counter((y, norm(n)) for y, n in first.select("season", "clean_name").iter_rows())
    out = {}
    for pid, y, t, n in first.select("pid", "season", "team_id", "clean_name").iter_rows():
        k = norm(n)
        g = here.get((y, t, k))
        if g is None and count[(y, k)] == 1 and len(any_team.get((y, k), ())) >= 1:
            g = max(any_team[(y, k)])
        if g is not None:
            out[pid] = g
    return ros.with_columns(grade=pl.col("pid").replace_strict(out, default=None, return_dtype=pl.Float64))


def lineups(y, ros, names, games):
    """One season's stints and box scores with pids. Players missing from the rosters get an id of their own (negative)."""
    m = ros.filter(pl.col("season") == y)
    pid = dict(zip(zip(m["team"], m["player"]), m["pid"]))
    extra = {}

    def of(team, player):
        k = (team, player)
        if k in pid:
            return pid[k]
        if k not in extra:
            extra[k] = -(y * 100000 + len(extra) + 1)
        return extra[k]
    slots = [f"{s}_{i}" for s in SITES for i in range(1, 6)]
    # a few possessions don't list all ten players
    p = pl.read_parquet(RAW / f"possessions_{y}.parquet").filter(pl.col("contest_id").is_in(list(games))).drop_nulls(slots)
    # one row per distinct ten-man group, team on offense and garbage flag
    g = (p.with_columns(off_home=pl.col("poss_team") == pl.col("home"), garbage=pl.col("is_garbage_time").fill_null(0).cast(pl.Int8))
         .group_by(["contest_id", "home", "away", "off_home", "garbage", *slots]).agg(n=pl.len(), pts=pl.col("pts").sum()))
    for s in SITES:
        u = pl.concat([g.select(team=pl.col(s), player=pl.col(f"{s}_{i}")) for i in range(1, 6)]).unique()
        u = u.with_columns(pid=pl.Series([of(t, x) for t, x in u.iter_rows()], dtype=pl.Int64))
        for i in range(1, 6):
            g = g.join(u.rename({"team": s, "player": f"{s}_{i}", "pid": f"{s}_p{i}"}), on=[s, f"{s}_{i}"], how="left")
    g = g.with_columns(game_id=pl.col("contest_id").replace_strict(games, return_dtype=pl.Int64),
                       home_id=pl.col("home").replace_strict(names, return_dtype=pl.Int64),
                       away_id=pl.col("away").replace_strict(names, return_dtype=pl.Int64)).drop("contest_id", "home", "away", *slots)
    b = pl.read_parquet(RAW / f"player_box_{y}.parquet", columns=[
        "contest_id", "team", "player", "mins", "o_poss", "pts", "orb", "drb", "ast", "stl", "blk", "tov", "pf", "fgm", "fga", "tpm",
        "tpa", "ftm", "fta"]).filter(pl.col("contest_id").is_in(list(games)), pl.col("team").is_in(list(names)))
    b = b.with_columns(pid=pl.Series([of(t, x) for t, x in b.select("team", "player").iter_rows()], dtype=pl.Int64),
                       game_id=pl.col("contest_id").replace_strict(games, return_dtype=pl.Int64),
                       team_id=pl.col("team").replace_strict(names, return_dtype=pl.Int64)).drop("contest_id", "team", "player")
    return g, b


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    (PROCESSED / "stints").mkdir(exist_ok=True)
    (PROCESSED / "box").mkdir(exist_ok=True)
    ros = rosters()
    names, games, matched = {}, [], {}
    for y in seasons():
        e = espn_games(y)
        names[y], matched[y] = match_teams(y, e, names.get(y - 1, {}))
        d1 = division_one(e)
        games.append(e.filter(pl.col("home_id").is_in(d1), pl.col("away_id").is_in(d1)))
    ros = pl.concat([ros.filter(pl.col("season") == y).with_columns(
        team_id=pl.col("team").replace_strict(names[y], default=None, return_dtype=pl.Int64)) for y in seasons()])
    ros = add_grades(ros)
    ros.write_parquet(PROCESSED / "players.parquet")
    lines = pl.concat([pl.read_parquet(f) for f in sorted(RAW.glob("lines_*.parquet"))], how="diagonal").unique("game_id", keep="last")
    g = pl.concat(games).join(lines.select("game_id", line=pl.col("home_team_spread")), on="game_id", how="left")
    g.write_parquet(PROCESSED / "games.parquet")
    for y in seasons():
        keep = set(g.filter(pl.col("season") == y)["game_id"])
        new = lineups(y, ros, names[y], {c: i for c, i in matched[y].items() if i in keep})
        s, b = new if len(new[0]) else (s.head(0), b.head(0))         # before the first games of a season
        s.write_parquet(PROCESSED / "stints" / f"{y}.parquet")
        b.write_parquet(PROCESSED / "box" / f"{y}.parquet")
        print(f"{y}: {len(set(g.filter(pl.col('season') == y)['home_id']))} teams, lineups for {s['game_id'].n_unique()} of "
              f"{g.filter(pl.col('season') == y, pl.col('status_type_completed')).height} finished games, "
              f"{s.height} stints, unlinked players {1 - ((b['pid'] > 0).mean() or 0):.3f}", flush=True)


if __name__ == "__main__":
    main()
