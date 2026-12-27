"""Team-season style and success stats for the NFL Historical Comparison page, 2006 on.

    python -m nfl.history      every update -> app/data/nfl/history.json and history_players.json

Finished seasons come from site_data/nfl_history_seasons.csv; one that is missing is worked out from its
play-by-play and added there, so a season joins the history by itself. The current season comes from nfl.pull's files.

Regular season only. 2006 is the first season with throw distance. Blitz rate starts in 2016: before that it is
blank, and comparisons use the other stats. Every stat is standardized against the teams of
the season before, its own and the one after, as on the NBA page.
"""
import json

import polars as pl

from nfl import award_data as D
from nfl.config import RAW, ROOT
from nfl.features import TEAM_FIX

FIRST = 2006
PAST = ROOT / "site_data" / "nfl_history_seasons.csv"
OUT = ROOT / "app" / "data" / "nfl"
DEEP = 15            # air yards, the NFL's own line for a deep pass
SHORT_YARDAGE = 5    # fourth downs with this many yards or fewer to go count toward the go-for-it rate
BLITZ = 5            # pass rushers

# key, label, group, description, display format
STATS = [
    ("run", "Run %", "style", "Designed runs as a share of plays, with the game in reach (win chance 20-80%, outside the "
     "last two minutes of a half) so a big lead doesn't look like a running team.", "pct"),
    ("short", "Short pass %", "style", f"The passing share of those plays, times the share of the team's throws under {DEEP} yards in the air.", "pct"),
    ("deep", "Deep pass %", "style", f"The same for throws of {DEEP} or more yards in the air.", "pct"),
    ("go", "Go for it %", "style", f"Risk tolerance: share of fourth downs with {SHORT_YARDAGE} or fewer yards to go where "
     "the offense stayed on the field, while the game was in doubt (win chance 10-90%).", "pct"),
    ("pace", "Seconds per play", "style", "Pace: game clock between snaps with the game in reach. Lower is faster.", "1"),
    ("blitz", "Blitz %", "style", f"Share of opponents' dropbacks where the defense sent {BLITZ} or more rushers. From 2016.",
     "pct"),
    ("lean", "Off./def. lean", "style", "Offensive EPA per play above average minus defensive EPA per play above average: "
     "positive leans on offense, negative on defense.", "+3"),
    ("net", "Net EPA per play", "success", "EPA per play on offense minus EPA per play allowed.", "+3"),
    ("off", "Offense EPA per play", "other", "Points added per play on offense.", "+3"),
    ("def", "Defense EPA per play", "other", "Points added per play by opponents (lower is better).", "+3"),
    ("pass_epa", "Pass EPA per play", "other", "Points added per dropback.", "+3"),
    ("run_epa", "Run EPA per play", "other", "Points added per designed run.", "+3"),
    ("shotgun", "Shotgun %", "other", "Share of plays from the shotgun.", "pct"),
    ("no_huddle", "No-huddle %", "other", "Share of plays without a huddle.", "pct"),
    ("giveaway", "Turnover %", "other", "Interceptions and lost fumbles per play.", "pct"),
    ("diff", "Point differential", "other", "Average margin per game.", "+1"),
    ("win_pct", "Win %", "other", "Share of games won, ties counting half.", "pct"),
]
KEYS = [k for k, *_ in STATS]
FROM_PLAYS = [k for k in KEYS if k not in ("lean", "diff", "win_pct")]
OLD_NAMES = [("LA", 2015, "STL", "St. Louis Rams"), ("LAC", 2016, "SD", "San Diego Chargers"), ("LV", 2019, "OAK", "Oakland Raiders"),
             ("WAS", 2019, "WAS", "Washington Redskins"), ("WAS", 2021, "WAS", "Washington Football Team")]
COLS = ["game_id", "play_id", "season", "season_type", "posteam", "defteam", "play_type", "pass", "epa", "air_yards", "down",
        "ydstogo", "qtr", "half_seconds_remaining", "game_seconds_remaining", "wp", "fixed_drive", "shotgun", "no_huddle",
        "two_point_attempt", "interception", "fumble_lost"]


def source(name, season, loader):
    """One season of an nflverse dataset: nfl.pull's file if it is there, else a download."""
    path = RAW / name / f"{season}.parquet"
    if path.exists():
        return pl.read_parquet(path)
    import nflreadpy as nfl
    return getattr(nfl, loader)(season)


def rushers(season):
    """Pass rushers on each play. Participation data comes out after a season, so FTN's charting is used once both exist
    (they agree from 2023; FTN's first season undercounts)."""
    c = pl.col
    if season >= 2023:
        d = source("ftn_charting", season, "load_ftn_charting")
        d = d.select(game_id="nflverse_game_id", play_id="nflverse_play_id", n="n_pass_rushers")
    elif season >= 2016:
        d = source("participation", season, "load_participation")
        d = d.select(game_id="nflverse_game_id", play_id="play_id", n="number_of_pass_rushers")
    else:
        return None
    return d.with_columns(c("play_id").cast(pl.Float64), c("n").cast(pl.Float64)).filter(c("n") > 0).unique(["game_id", "play_id"])


def team_stats(season, finished=True):
    """One row per team: FROM_PLAYS from the season's regular-season play-by-play."""
    c = pl.col
    d = source("pbp", season, "load_pbp").select(COLS).filter(c("season_type") == "REG", c("posteam").is_not_null())
    d = d.with_columns(c("posteam", "defteam").replace(TEAM_FIX), c("play_id").cast(pl.Float64)).sort("game_id", "play_id")
    in_reach = c("wp").is_between(0.2, 0.8) & (c("half_seconds_remaining") > 120) & (c("qtr") <= 4)
    scrimmage = c("play_type").is_in(["pass", "run"])
    plays = d.filter(scrimmage, c("two_point_attempt").fill_null(0) == 0, c("epa").is_not_null())
    offense = plays.group_by("posteam").agg(
        off=c("epa").mean(), pass_epa=c("epa").filter(c("pass") == 1).mean(), run_epa=c("epa").filter(c("pass") == 0).mean(),
        run=(1 - c("pass").filter(in_reach)).mean(), throws_deep=(c("air_yards") >= DEEP).mean(),   # nulls (sacks...) left out
        shotgun=c("shotgun").mean(), no_huddle=c("no_huddle").mean(),
        giveaway=(c("interception").fill_null(0) + c("fumble_lost").fill_null(0)).mean())
    offense = offense.with_columns(short=(1 - c("run")) * (1 - c("throws_deep")), deep=(1 - c("run")) * c("throws_deep"))
    fourth = d.filter(c("down") == 4, c("ydstogo") <= SHORT_YARDAGE, c("wp").is_between(0.1, 0.9),
                      c("play_type").is_in(["pass", "run", "punt", "field_goal"]))
    go = fourth.group_by("posteam").agg(go=scrimmage.mean())
    gap = c("game_seconds_remaining") - c("game_seconds_remaining").shift(-1).over("game_id", "fixed_drive")
    pace = (d.filter(scrimmage).with_columns(gap=gap).filter(in_reach, c("gap").is_between(5, 60))
            .group_by("posteam").agg(pace=c("gap").mean()))
    defense = plays.group_by(posteam="defteam").agg(**{"def": c("epa").mean()})
    out = offense.join(defense, on="posteam").join(go, on="posteam", how="left").join(pace, on="posteam", how="left")
    try:
        r = rushers(season)
    except Exception as exc:  # noqa: BLE001
        if finished:
            raise
        print(f"  no {season} pass-rusher charting yet, blitz rate left blank ({type(exc).__name__})", flush=True)
        r = None
    if r is None:
        out = out.with_columns(blitz=pl.lit(None, pl.Float64))
    else:
        b = plays.filter(c("pass") == 1).join(r, on=["game_id", "play_id"]).group_by(posteam="defteam").agg(
            blitz=(c("n") >= BLITZ).mean())
        out = out.join(b, on="posteam", how="left")
    return out.select(pl.lit(season).alias("season"), pl.col("posteam").alias("team"),
                      *[pl.col(k).cast(pl.Float64).round(5) for k in FROM_PLAYS if k != "net"],
                      net=(c("off") - c("def")).round(5)).sort("team")


def past(current):
    """Every finished season's team stats, working out and saving any that are missing."""
    have = pl.read_csv(PAST, infer_schema_length=None) if PAST.exists() else None
    done = set(have["season"]) if have is not None else set()
    new = [team_stats(s) for s in range(FIRST, current) if s not in done]
    if new:
        have = pl.concat([*([have] if have is not None else []), *new], how="diagonal_relaxed").sort("season", "team")
        have.write_csv(PAST)
        print("added to the history:", ", ".join(str(x["season"][0]) for x in new), flush=True)
    return have


def playoffs():
    """1: reached the conference championship, 2: the Super Bowl, 3: won it."""
    s = pl.read_parquet(RAW / "schedules" / "all.parquet").with_columns(pl.col("home_team", "away_team").replace(TEAM_FIX))
    out = {}
    for g in s.filter(pl.col("game_type").is_in(["CON", "SB"])).iter_rows(named=True):
        for team, margin in ((g["home_team"], g["result"]), (g["away_team"], -g["result"] if g["result"] is not None else None)):
            n = 1 if g["game_type"] == "CON" else 3 if (margin or 0) > 0 else 2
            out[g["season"], team] = max(n, out.get((g["season"], team), 0))
    return out


def key_players(week):
    """{season|team: [[name, position, games, line]]}: the main passer, runners, receivers and defenders."""
    c = pl.col
    pos = dict(D.positions(week).iter_rows())
    d = week.filter(c("season") >= FIRST).sort("week").group_by("season", "team", "player_id").agg(
        c("player_display_name").last().alias("name"), g=pl.len(), **{k: c(k).sum() for k in D.SUM})
    picks = [(1, "attempts", 1, lambda r: f"{r['passing_yards']:,.0f} pass yds, {r['passing_tds']:.0f} TD, {r['passing_interceptions']:.0f} INT"),
             (2, "carries", 20, lambda r: f"{r['rushing_yards']:,.0f} rush yds, {r['rushing_tds']:.0f} TD"),
             (3, "receiving_yards", 1, lambda r: f"{r['receptions']:.0f} rec, {r['receiving_yards']:,.0f} yds, {r['receiving_tds']:.0f} TD"),
             (3, "def_sacks", 1, lambda r: f"{r['def_sacks']:g} sacks"),
             (2, "def_interceptions", 1, lambda r: f"{r['def_interceptions']:.0f} INT")]
    out = {}
    for (season, team), x in d.group_by("season", "team"):
        rows, seen = [], set()
        for n, stat, least, line in picks:
            top = x.filter(c(stat) >= least, ~c("player_id").is_in(list(seen))).sort(stat, "player_id", descending=True).head(n)
            for r in top.iter_rows(named=True):
                seen.add(r["player_id"])
                rows.append([r["name"], pos.get(r["player_id"]) or "-", r["g"], line(r)])
        out[f"{season}|{team}"] = rows
    return out


def standardize(d, current):
    """Adds z_<stat>: z-scores against every team of the season before, its own season and the season after. The season in progress
    isn't counted toward last season's scores, so those don't move from week to week."""
    c = pl.col
    out = []
    for s in d["season"].unique().sort():
        pool = d.filter(c("season").is_in([x for x in (s - 1, s, s + 1) if x == s or x != current]))
        out.append(d.filter(c("season") == s).with_columns(**{f"z_{k}": (c(k) - pool[k].mean()) / pool[k].std() for k in KEYS}))
    return pl.concat(out, how="diagonal_relaxed")


def build():
    current = D.latest_season()
    week = D.load(current)
    c = pl.col
    stats = pl.concat([past(current), team_stats(current, finished=False)], how="diagonal_relaxed").with_columns(c("season").cast(pl.Int32))
    teams = D.team_seasons(week).select("season", "team", "w", "l", "t", "win_pct", "diff")
    d = stats.join(teams, on=["season", "team"], how="inner")
    mean = lambda k: c(k).mean().over("season")
    # both parts from the league average; a good defense has a negative one, so adding them gives offense minus defense
    d = d.with_columns(lean=(c("off") - mean("off")) + (c("def") - mean("def")))
    d = standardize(d, current)
    info = pl.read_parquet(RAW / "teams" / "all.parquet")
    names = dict(zip(info["team_abbr"], info["team_name"]))
    deep_run = playoffs()
    rows = []
    for r in d.sort("season", "team").iter_rows(named=True):
        season, team = r["season"], r["team"]
        abbr, name = next(((a, n) for t, last, a, n in OLD_NAMES if t == team and season <= last), (team, names[team]))
        clean = lambda v, n: None if v is None or v != v else round(v, n)
        rows.append({"key": f"{season}|{team}", "season": str(season), "team_id": team, "abbr": abbr, "name": name,
                     "w": r["w"], "l": r["l"], "rec": f"{r['w']}-{r['l']}" + (f"-{r['t']}" if r["t"] else ""),
                     "raw": {k: clean(r[k], 4) for k in KEYS}, "z": {k: clean(r[f"z_{k}"], 3) for k in KEYS},
                     "y": clean(r["z_net"], 3), "stars": deep_run.get((season, team), 0)})
    out = {"current_season": str(current), "seasons": [str(s) for s in range(current, FIRST - 1, -1)],
           "stats": [dict(zip(("key", "label", "group", "desc", "fmt"), s)) for s in STATS], "teams": rows}
    (OUT / "history.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    (OUT / "history_players.json").write_text(json.dumps(key_players(week), separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"history: {len(rows)} team-seasons, {FIRST}-{current}", flush=True)


if __name__ == "__main__":
    build()
