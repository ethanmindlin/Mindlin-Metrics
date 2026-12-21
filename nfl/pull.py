"""Pull and cache NFL data from nflverse for game predictions and player analysis.

Every dataset is saved as Parquet under data/nfl/raw/<dataset>/. Seasonal sets get one
file per season (<season>.parquet); reference sets get one file (all.parquet).
A finished season is downloaded once and then skipped; the current season is
re-downloaded on every run, so running this each morning picks up the previous
day's games (nflverse rebuilds play-by-play and stats overnight, and the NFL's
stat corrections land by Thursday).

After the pull, build_team_games() turns play-by-play into one row per team-game
with offensive and defensive EPA and success rates: data/nfl/processed/team_games.parquet.

Usage:
    python -m nfl.pull                         # everything, 2012 to now
    python -m nfl.pull --first-season 2018     # a shorter history
    python -m nfl.pull --only pbp team_week    # some datasets
    python -m nfl.pull --no-refresh            # don't re-pull the current season
    python -m nfl.pull --list                  # show the datasets
    python -m nfl.pull --log nfl_pull.log      # append output to a log (scheduled runs)

Run by nfl/daily.py, which Windows Task Scheduler runs as "MindlinNFL": 7:00 a.m. (overnight nflverse rebuild of
the previous day's games) and 6:00 p.m. (late-week injury reports and practice status).
"""
import argparse
import sys
import time
from datetime import datetime
from dataclasses import dataclass, field

import nflreadpy as nfl
from nflreadpy.config import update_config
import polars as pl

from nfl.config import FIRST_SEASON, PROCESSED, RAW


@dataclass
class Dataset:
    name: str
    loader: callable
    first: int | None  # first season available; None for a reference set
    about: str
    kwargs: dict = field(default_factory=dict)
    in_season: bool = True  # False when nflverse posts a season only after it ends


DATASETS = [
    # Game results and box scores
    Dataset("schedules", nfl.load_schedules, None,
            "every game: score, spread, total, moneylines, rest, roof, surface, QBs, coaches"),
    Dataset("pbp", nfl.load_pbp, 1999,
            "play-by-play: EPA, WPA, success, air yards, CPOE, players on each play"),
    Dataset("team_week", nfl.load_team_stats, 1999,
            "team box score per game (passing, rushing, receiving, defense, kicking, EPA)",
            {"summary_level": "week"}),
    Dataset("player_week", nfl.load_player_stats, 1999,
            "player box score per game, with EPA, target share, air yards share, WOPR",
            {"summary_level": "week"}),
    # Advanced player stats
    Dataset("ngs_passing", nfl.load_nextgen_stats, 2016,
            "Next Gen Stats passing: time to throw, CPOE, aggressiveness, air yards",
            {"stat_type": "passing"}),
    Dataset("ngs_receiving", nfl.load_nextgen_stats, 2016,
            "Next Gen Stats receiving: separation, cushion, YAC over expected",
            {"stat_type": "receiving"}),
    Dataset("ngs_rushing", nfl.load_nextgen_stats, 2016,
            "Next Gen Stats rushing: rush yards over expected, time to line of scrimmage",
            {"stat_type": "rushing"}),
    Dataset("pfr_pass", nfl.load_pfr_advstats, 2018,
            "PFR passing: pressures, blitzes, drops, bad throws, pocket time",
            {"stat_type": "pass", "summary_level": "week"}),
    Dataset("pfr_rush", nfl.load_pfr_advstats, 2018,
            "PFR rushing: yards before/after contact, broken tackles",
            {"stat_type": "rush", "summary_level": "week"}),
    Dataset("pfr_rec", nfl.load_pfr_advstats, 2018,
            "PFR receiving: drops, broken tackles, ADOT, passer rating when targeted",
            {"stat_type": "rec", "summary_level": "week"}),
    Dataset("pfr_def", nfl.load_pfr_advstats, 2018,
            "PFR defense: pressures, hurries, sacks, missed tackles, coverage allowed",
            {"stat_type": "def", "summary_level": "week"}),
    Dataset("snap_counts", nfl.load_snap_counts, 2013,
            "offense, defense and special-teams snaps per player per game"),
    Dataset("ftn_charting", nfl.load_ftn_charting, 2022,
            "FTN charting per play: play action, motion, blitz, screen, RPO, drops"),
    Dataset("participation", nfl.load_participation, 2016,
            "players on the field, formation and coverage per play", in_season=False),
    # Availability and roles
    Dataset("injuries", nfl.load_injuries, 2009,
            "weekly injury reports: practice status and game status"),
    Dataset("rosters_weekly", nfl.load_rosters_weekly, 2002,
            "who was on each roster each week, with status"),
    Dataset("depth_charts", nfl.load_depth_charts, 2001,
            "depth charts (timestamped updates from 2025, weekly before)"),
    Dataset("officials", nfl.load_officials, 2015, "referee crew for each game"),
    # Reference
    Dataset("players", nfl.load_players, None,
            "every player: position, birth date, size, draft, and ids for other sources"),
    Dataset("teams", nfl.load_teams, None, "team abbreviations, names, divisions, colors"),
    Dataset("draft_picks", nfl.load_draft_picks, None, "every draft pick since 1980, with career AV"),
    Dataset("combine", nfl.load_combine, None, "combine measurements and drills"),
    Dataset("contracts", nfl.load_contracts, None, "OverTheCap contracts"),
    Dataset("trades", nfl.load_trades, None, "trades and the picks or players in them"),
]
BY_NAME = {d.name: d for d in DATASETS}


def call(loader, retries=4, **kwargs):
    for attempt in range(retries):
        try:
            return loader(**kwargs)
        except ValueError:
            raise  # season not available: retrying won't help
        except Exception as exc:  # network errors, GitHub throttling
            if attempt == retries - 1:
                raise
            wait = 10 * 2**attempt
            print(f"    retry {attempt + 1}/{retries} in {wait}s: {exc!r}")
            time.sleep(wait)


def save(df: pl.DataFrame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.write_parquet(tmp)
    tmp.replace(path)


def pull(ds: Dataset, first_season: int, current: int, refresh: bool):
    folder = RAW / ds.name
    if ds.first is None:
        # Reference sets are small and change often; always refresh.
        kwargs = dict(ds.kwargs)
        if ds.name in ("schedules", "draft_picks", "combine"):
            kwargs["seasons"] = True
        df = call(ds.loader, **kwargs)
        save(df, folder / "all.parquet")
        print(f"  {ds.name}: {df.height:,} rows")
        return

    last = current if ds.in_season else current - 1
    for season in range(max(ds.first, first_season), last + 1):
        path = folder / f"{season}.parquet"
        is_current = season == current
        if path.exists() and not (is_current and refresh):
            continue
        try:
            df = call(ds.loader, seasons=season, **ds.kwargs)
        except Exception as exc:
            print(f"  {ds.name} {season}: not available ({exc.__class__.__name__}: {exc})")
            continue
        if df.height == 0:
            print(f"  {ds.name} {season}: empty, not saved")
            continue
        save(df, path)
        print(f"  {ds.name} {season}: {df.height:,} rows")


def build_team_games():
    """One row per team-game: offense and defense EPA/play and success rate from pbp.

    Plays counted: runs and dropbacks (incl. sacks and scrambles), with EPA, excluding
    two-point tries. Defense columns are the opponent's offense in the same game.
    """
    files = sorted((RAW / "pbp").glob("*.parquet"))
    if not files:
        return
    cols = ["game_id", "season", "week", "season_type", "game_date", "posteam", "defteam",
            "play_type", "epa", "success", "pass", "rush", "qb_dropback", "down", "two_point_attempt"]
    plays = (
        pl.scan_parquet(files)
        .select(cols)
        .filter(pl.col("play_type").is_in(["pass", "run"]) & pl.col("epa").is_not_null()
                & (pl.col("two_point_attempt").fill_null(0) == 0) & pl.col("posteam").is_not_null())
    )
    is_pass = pl.col("pass") == 1
    is_rush = pl.col("rush") == 1
    early = pl.col("down") <= 2
    off = (
        plays.group_by(["game_id", "season", "week", "season_type", "game_date", "posteam", "defteam"])
        .agg(
            plays=pl.len(),
            epa_play=pl.col("epa").mean(),
            success_rate=pl.col("success").mean(),
            pass_plays=is_pass.sum(),
            pass_epa_play=pl.col("epa").filter(is_pass).mean(),
            pass_success=pl.col("success").filter(is_pass).mean(),
            rush_plays=is_rush.sum(),
            rush_epa_play=pl.col("epa").filter(is_rush).mean(),
            rush_success=pl.col("success").filter(is_rush).mean(),
            early_down_pass_rate=is_pass.filter(early).mean(),
            total_epa=pl.col("epa").sum(),
        )
        .rename({"posteam": "team", "defteam": "opponent"})
        .collect()
    )
    stat_cols = [c for c in off.columns if c not in
                 ("game_id", "season", "week", "season_type", "game_date", "team", "opponent")]
    defense = off.select(
        "game_id", pl.col("opponent").alias("team"),
        *[pl.col(c).alias(f"def_{c}") for c in stat_cols],
    )
    games = (
        off.rename({c: f"off_{c}" for c in stat_cols})
        .join(defense, on=["game_id", "team"], how="left")
        .sort(["season", "week", "game_id", "team"])
    )
    save(games, PROCESSED / "team_games.parquet")
    print(f"  team_games: {games.height:,} team-games, {games['season'].min()}-{games['season'].max()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--first-season", type=int, default=FIRST_SEASON)
    ap.add_argument("--only", nargs="*", choices=list(BY_NAME), help="datasets to pull")
    ap.add_argument("--no-refresh", action="store_true", help="skip the current season if cached")
    ap.add_argument("--list", action="store_true", help="list the datasets and exit")
    ap.add_argument("--log", help="append output to this file (for Task Scheduler, which has no console)")
    args = ap.parse_args()

    if args.log:
        sys.stdout = sys.stderr = open(args.log, "a", encoding="utf-8", buffering=1)
        print(f"\n=== {datetime.now():%Y-%m-%d %H:%M} ===")

    if args.list:
        for d in DATASETS:
            span = f"{d.first}+" if d.first else "ref"
            print(f"{d.name:15} {span:6} {d.about}")
        return

    update_config(verbose=False)
    current = nfl.get_current_season()
    print(f"nflverse pull: seasons {args.first_season}-{current} -> {RAW}")
    for ds in [BY_NAME[n] for n in args.only] if args.only else DATASETS:
        print(f"[{ds.name}]", flush=True)
        try:
            pull(ds, args.first_season, current, refresh=not args.no_refresh)
        except Exception as exc:
            print(f"  {ds.name}: FAILED ({exc!r})")
    if not args.only or "pbp" in args.only:
        print("[team_games]")
        build_team_games()
    print("done")


if __name__ == "__main__":
    main()
