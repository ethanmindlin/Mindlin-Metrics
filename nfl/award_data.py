"""One row per NFL player-season with every candidate input for the award models (nfl/awards.py).

Regular season only, 1999 on (when nflverse's play-by-play, and so EPA, begins). Counting stats are put on a
per-team-game pace so a table built in December is on the same scale as a finished season; the *_z columns
compare a player with the season's regulars at his position.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl

from nfl.config import RAW, ROOT
from nfl.features import TEAM_FIX

FIRST = 1999
FOLDER = RAW / "award_stats"
ALL_PROS = ROOT / "site_data" / "nfl_all_pros.csv"     # defenders on the AP All-Pro teams since 1996
SUM = ["completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions", "sacks_suffered", "passing_epa",
       "carries", "rushing_yards", "rushing_tds", "rushing_epa", "receptions", "targets", "receiving_yards",
       "receiving_tds", "receiving_epa", "fumbles_lost_total", "special_teams_tds", "def_tackles_solo",
       "def_tackles_with_assist", "def_tackle_assists", "def_sacks", "def_interceptions", "def_pass_defended",
       "def_fumbles_forced", "def_tds"]
OFFENSE, DEFENSE = ["QB", "RB", "WR", "TE"], ["EDGE", "DT", "LB", "DB"]
# regulars at each position (per team game): the reference group for the z-scores
REGULAR = {"QB": ("attempts", 14), "RB": ("touches", 8), "WR": ("receptions", 2.5), "TE": ("receptions", 1.8)}
UNDRAFTED = 260
EDGE_SACKS = 0.3     # linebackers with this many sacks a game over their careers are pass rushers


def pull(season, refresh=False):
    """Weekly player stats, a file per season (a finished season is downloaded once)."""
    import nflreadpy as nfl
    path = FOLDER / f"{season}.parquet"
    if path.exists() and not refresh:
        return
    d = nfl.load_player_stats(season, summary_level="week")
    keep = ["player_id", "player_display_name", "position", "season", "week", "season_type", "team", "opponent_team",
            "game_id", *SUM]
    path.parent.mkdir(parents=True, exist_ok=True)
    d.select(keep).write_parquet(path)


def load(current):
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda y: pull(y, y == current), range(FIRST, current + 1)))
    d = pl.concat([pl.read_parquet(FOLDER / f"{y}.parquet") for y in range(FIRST, current + 1)], how="diagonal_relaxed")
    return (d.filter(pl.col("season_type") == "REG", pl.col("player_id").is_not_null())
            .with_columns(pl.col("team", "opponent_team").replace(TEAM_FIX), pl.col(SUM).cast(pl.Float64).fill_null(0)))


def team_seasons(week, through=99):
    """Record, win % and EPA per play on offense and allowed, per team-season."""
    s = pl.read_parquet(RAW / "schedules" / "all.parquet").filter(
        pl.col("season") >= FIRST, pl.col("game_type") == "REG", pl.col("result").is_not_null(),
        pl.col("week") <= through).with_columns(
        pl.col("home_team", "away_team").replace(TEAM_FIX))
    side = lambda t, sign: s.select("season", team=pl.col(t), m=pl.col("result") * sign)
    rec = pl.concat([side("home_team", 1), side("away_team", -1)]).group_by("season", "team").agg(
        team_games=pl.len(), w=(pl.col("m") > 0).sum(), l=(pl.col("m") < 0).sum(), t=(pl.col("m") == 0).sum(),
        diff=pl.col("m").mean())
    plays, epa = pl.col("attempts") + pl.col("sacks_suffered") + pl.col("carries"), pl.col("passing_epa") + pl.col("rushing_epa")
    off = week.group_by("season", "team").agg(off_epa=epa.sum() / plays.sum())
    dfn = week.group_by("season", pl.col("opponent_team").alias("team")).agg(def_epa=epa.sum() / plays.sum())
    t = rec.join(off, on=["season", "team"], how="left").join(dfn, on=["season", "team"], how="left")
    z = lambda c: (pl.col(c) - pl.col(c).mean().over("season")) / pl.col(c).std().over("season")
    return t.with_columns(win_pct=(pl.col("w") + 0.5 * pl.col("t")) / pl.col("team_games"),
                          team_off_z=z("off_epa"), team_def_z=-z("def_epa"))


def positions(week):
    """Position group per player. nflverse lists one position for a career; pass-rushing linebackers go with the ends."""
    g = week.group_by("player_id").agg(pl.col("position").drop_nulls().last(), n=pl.len(), s=pl.col("def_sacks").sum())
    p = pl.col("position")
    return g.select("player_id", pos=pl.when(p == "QB").then(pl.lit("QB")).when(p.is_in(["RB", "FB"])).then(pl.lit("RB"))
                    .when(p.is_in(["WR", "TE"])).then(p)
                    .when((p == "DE") | (p.is_in(["OLB", "LB", "DL"]) & (pl.col("s") / pl.col("n") >= EDGE_SACKS)))
                    .then(pl.lit("EDGE")).when(p.is_in(["DT", "NT", "DL"])).then(pl.lit("DT"))
                    .when(p.is_in(["LB", "OLB", "ILB", "MLB"])).then(pl.lit("LB"))
                    .when(p.is_in(["CB", "DB", "S", "FS", "SS", "SAF"])).then(pl.lit("DB")))


def reputation():
    """All-Pro selections in the three seasons before each one: 1 for the first team, half for the second."""
    a = pl.read_csv(ALL_PROS).select("player_id", "season", ap=pl.when(pl.col("team") == 1).then(1.0).otherwise(0.5))
    return pl.concat([a.with_columns(pl.col("season") + k) for k in (1, 2, 3)]).group_by("season", "player_id").agg(
        all_pro=pl.col("ap").sum()).with_columns(pl.col("season").cast(pl.Int32))


def latest_season():
    """The last season with a finished regular-season game."""
    s = pl.read_parquet(RAW / "schedules" / "all.parquet")
    return s.filter(pl.col("game_type") == "REG", pl.col("result").is_not_null())["season"].max()


def build(week, through=99):
    """week: load(); through: only games up to this week (to see a season as it stood then)."""
    pos = positions(week)
    week = week.filter(pl.col("week") <= through)
    teams = team_seasons(week, through)
    last = week.sort("week").group_by("season", "player_id").agg(
        name=pl.col("player_display_name").last(), games=pl.len(), team=pl.col("team").mode().sort().last(), **{c: pl.col(c).sum() for c in SUM})
    d = last.join(teams, on=["season", "team"], how="inner").join(pos, on="player_id").drop_nulls("pos")
    p = pl.read_parquet(RAW / "players" / "all.parquet").select(
        "gsis_id", "rookie_season", "headshot", "draft_pick").unique("gsis_id")
    d = d.join(p, left_on="player_id", right_on="gsis_id", how="left")
    c = pl.col
    d = d.with_columns(
        dropbacks=c("attempts") + c("sacks_suffered"), touches=c("carries") + c("receptions"),
        targets=pl.max_horizontal("targets", "receptions"),
        scrim_yards=c("rushing_yards") + c("receiving_yards"),
        tds=c("rushing_tds") + c("receiving_tds") + c("special_teams_tds"),
        # solo + every assist; the split between the two assist columns varies by season
        tackles=c("def_tackles_solo") + c("def_tackles_with_assist") + c("def_tackle_assists"),
        epa=c("passing_epa") + c("rushing_epa") + c("receiving_epa"),
        rookie=(c("rookie_season") == c("season")).fill_null(False))
    d = d.with_columns(
        pick=-c("draft_pick").fill_null(UNDRAFTED).log(),
        plays=c("dropbacks") + c("carries") + c("targets"),
        yards=pl.when(c("pos") == "QB").then(c("passing_yards") + c("rushing_yards")).otherwise(c("scrim_yards")),
        all_tds=pl.when(c("pos") == "QB").then(c("passing_tds") + c("tds")).otherwise(c("tds")),
        turnovers=c("passing_interceptions") + c("fumbles_lost_total"))
    d = d.with_columns(epa_play=c("epa") / c("plays").clip(lower_bound=1))
    # 17-game pace
    pace = ["yards", "all_tds", "turnovers", "epa", "tackles", "def_sacks", "def_interceptions", "def_pass_defended",
            "def_fumbles_forced", "def_tds", "scrim_yards"]
    d = d.with_columns(**{f"{k}_p": c(k) * 17 / c("team_games") for k in pace})
    # scrimmage yards beyond a 1,500-yard pace, in 500s: 2,000-yard seasons win OPOY far more than a straight line says
    # (capped at 2,500, about the record, so a hot first week can't run away with it)
    d = d.with_columns(big=(c("scrim_yards_p") - 1500).clip(0, 1000) / 500)
    reg = pl.lit(False)
    for pos, (col, least) in REGULAR.items():
        reg = reg | ((c("pos") == pos) & (c(col) >= least * c("team_games")))
    d = d.with_columns(regular=reg | (c("pos").is_in(DEFENSE) & (c("games") >= 0.6 * c("team_games"))
                                      & (c("tackles") + 4 * c("def_sacks") >= 1.5 * c("team_games"))))
    by = ["season", "pos"]
    z = lambda k, by: ((c(k) - c(k).filter("regular").mean().over(by)) / c(k).filter("regular").std().over(by)).fill_nan(0).fill_null(0)
    d = d.with_columns(**{f"{k}_z": z(f"{k}_p", by) for k in ("yards", "all_tds", "turnovers", "epa")}, epa_play_z=z("epa_play", by))
    side = c("pos").is_in(OFFENSE)
    d = d.with_columns(**{k: side_z(c, z_name, side) for k, z_name in {
        "sacks_z": "def_sacks_p", "ints_z": "def_interceptions_p", "pd_z": "def_pass_defended_p", "ff_z": "def_fumbles_forced_p",
        "dtd_z": "def_tds_p", "tackles_z": "tackles_p"}.items()})
    d = d.with_columns(**{f"is_{x.lower()}": (c("pos") == x).cast(pl.Float64) for x in OFFENSE + DEFENSE})
    d = d.with_columns(c("season").cast(pl.Int32)).join(reputation(), on=["season", "player_id"], how="left")
    return d.with_columns(c("all_pro").fill_null(0)).sort("season", "player_id")


def side_z(c, k, offense):
    """Against every regular defender that season (0 for offensive players)."""
    ref = c("regular") & ~offense
    return pl.when(offense).then(0.0).otherwise(((c(k) - c(k).filter(ref).mean().over("season"))
                                                / c(k).filter(ref).std().over("season")).fill_nan(0).fill_null(0))
