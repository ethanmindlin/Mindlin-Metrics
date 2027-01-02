"""Positional player rankings for the NFL Player Rankings page.

    python -m nfl.player_rankings              this season -> app/data/nfl/players/<season>.json (past ones if missing or made with an older FORMULA)
    python -m nfl.player_rankings all          rebuild every season
    python -m nfl.player_rankings reliability  how much playing time each stat needs (the K values below)

Regular season, 2018 on (the first season with Pro-Football-Reference's charting: pressures, contact, coverage).
Every rate is a sum over a sum. PFR posts a game a few days late, so its rates only use the games it has charted.

Nobody publishes pass-rush, coverage or route snaps during a season. In their place: a player's snaps in a game times the
share of that game's plays that were dropbacks ("pass snaps").

Score: each stat's gap from the average regular at the position, in standard deviations, shrunk by n / (n + K) and
averaged with the weights below. K is where a stat is half signal, half noise, so small samples and noisy stats count less.
A missing stat counts as average.
Quarterbacks are ranked by the model's own QB talent instead (features.qb_rater): past seasons are in it, and playoff games.
"""
import json
import sys

import numpy as np
import polars as pl
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from nfl import award_data as D
from nfl.config import RAW, ROOT
from nfl.features import QB_K, RUSH_K, RUSH_W, TEAM_FIX, qb_games, qb_rater

FIRST = 2018
FORMULA = 2                       # raise it when a score changes, and the next run rebuilds the past seasons
OUT = ROOT / "app" / "data" / "nfl" / "players"
LISTED, REGULAR = 0.20, 0.35      # share of the team's snaps to be listed, and to count as a regular
KICKS = 0.6                       # field goal tries per team game for a regular kicker
c = pl.col

# key: (numerator, denominator, sign: +1 higher is better, -1 lower, 0 neither)
RATES = {
    "epa_db": ("passing_epa", "dropbacks", 1), "cpoe": ("cpoe_sum", "cpoe_n", 1),
    "sack_pct": ("sacks_suffered", "dropbacks", -1), "int_pct": ("passing_interceptions", "attempts", -1),
    "bad_pct": ("bad_throws", "pfr_att", -1), "pressure_faced": ("pressured", "pfr_db", 0),
    "rush_epa_snap": ("qb_rush_epa", "offense_snaps", 1), "adot_qb": ("air_sum", "air_n", 0),
    "ypc": ("rushing_yards", "carries", 1), "epa_car": ("rushing_epa", "carries", 1),
    "ybc": ("ybc", "pfr_car", 0), "yac_con": ("yac_con", "pfr_car", 1),
    "broken": ("broken", "pfr_touch", 1),
    "yds_snap": ("receiving_yards", "off_pass", 1), "epa_tgt": ("receiving_epa", "targets", 1),
    "drop_pct": ("drops", "pfr_tgt", -1), "tgt_share": ("targets", "team_att", 1),
    "air_share": ("receiving_air_yards", "team_air", 1), "adot": ("receiving_air_yards", "targets", 0),
    "press_pct": ("pressures", "def_pass_pfr", 1), "sack_rate": ("def_sacks", "def_pass", 1),
    "hit_rate": ("hits", "def_pass_pfr", 1), "tfl_pct": ("def_tackles_for_loss", "defense_snaps", 1),
    "tkl_pct": ("tackles", "defense_snaps", 1), "miss_pct": ("missed", "miss_n", -1),
    "yds_cov": ("cov_yards", "def_pass_pfr", -1), "yds_tgt": ("cov_yards", "cov_tgt", -1),
    "cmp_allowed": ("cov_cmp", "cov_tgt", -1), "ball_pct": ("ball", "def_pass", 1),
    "fg_oe": ("fg_over", "fg_n", 1),
}
# Next Gen Stats season averages (players with enough volume): (file, column, sign, volume column)
NGS = {
    "ttt": ("ngs_passing", "avg_time_to_throw", 0, "attempts"),
    "aggr": ("ngs_passing", "aggressiveness", 0, "attempts"),
    "ryoe_att": ("ngs_rushing", "rush_yards_over_expected_per_att", 1, "rush_attempts"),
    "ryoe": ("ngs_rushing", "rush_yards_over_expected", 1, "rush_attempts"),
    "box8": ("ngs_rushing", "percent_attempts_gte_eight_defenders", 0, "rush_attempts"),
    "sep": ("ngs_receiving", "avg_separation", 1, "targets"),
    "cushion": ("ngs_receiving", "avg_cushion", 0, "targets"),
    "yac_oe": ("ngs_receiving", "avg_yac_above_expectation", 1, "receptions"),
}
# what goes into each position's score: stat: (weight, K in units of the stat's denominator, from `reliability`)
WEIGHTS = {
    "QB": {"epa_db": (100 * (1 - RUSH_W), QB_K), "rush_epa_snap": (100 * RUSH_W, RUSH_K)},      # used by features.qb_rater
    "RB": {"ryoe_att": (35, 488), "yac_con": (20, 136), "broken": (15, 122), "yds_snap": (15, 109), "epa_car": (10, 1000),
           "epa_tgt": (5, 339)},
    "WR": {"yds_snap": (35, 137), "tgt_share": (20, 37), "epa_tgt": (20, 191), "sep": (10, 43), "yac_oe": (10, 65),
           "drop_pct": (5, 453)},
    "TE": {"yds_snap": (35, 69), "tgt_share": (20, 26), "epa_tgt": (20, 166), "sep": (10, 59), "yac_oe": (10, 42),
           "drop_pct": (5, 500)},
    "EDGE": {"press_pct": (45, 270), "sack_rate": (20, 512), "tfl_pct": (20, 1187), "hit_rate": (10, 366), "miss_pct": (5, 478)},
    "DT": {"press_pct": (40, 159), "tfl_pct": (30, 1051), "sack_rate": (15, 482), "hit_rate": (10, 274), "miss_pct": (5, 158)},
    "LB": {"tkl_pct": (20, 394), "tfl_pct": (20, 1346), "yds_cov": (20, 768), "miss_pct": (15, 248), "ball_pct": (15, 3212),
           "press_pct": (10, 277)},
    "CB": {"yds_cov": (40, 1208), "ball_pct": (30, 2959), "cmp_allowed": (20, 134), "miss_pct": (10, 245)},
    "S": {"yds_cov": (30, 668), "ball_pct": (30, 1888), "tkl_pct": (15, 338), "miss_pct": (15, 196), "tfl_pct": (10, 1406)},
    "K": {"fg_oe": (100, 189)},
}
PFF = {"ED": "EDGE", "DI": "DT", "LB": "LB", "CB": "CB", "S": "S", "QB": "QB", "HB": "RB", "FB": "RB", "WR": "WR", "TE": "TE",
       "K": "K"}
WEEKLY = ["completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions", "sacks_suffered", "passing_epa",
          "carries", "rushing_yards", "rushing_tds", "rushing_epa", "receptions", "targets", "receiving_yards", "receiving_tds",
          "receiving_epa", "receiving_air_yards", "def_sacks", "def_interceptions", "def_pass_defended",
          "def_tackles_for_loss", "def_fumbles_forced", "def_tackles_solo", "def_tackle_assists", "def_tackles_with_assist"]


def read(name, season):
    """Regular-season rows. Some sources start a week or two into a season: until then, last season's columns and no rows."""
    path = RAW / name / f"{season}.parquet"
    d = pl.read_parquet(path) if path.exists() else pl.read_parquet(RAW / name / f"{season - 1}.parquet").clear()
    kind = next((k for k in ("season_type", "game_type") if k in d.columns), None)
    return d.filter(c(kind) == "REG") if kind else d


def fg_model():
    """Chance of a field goal by distance, league-wide since FIRST."""
    d = pl.concat([read("pbp", y).select("field_goal_result", "kick_distance") for y in range(FIRST, D.latest_season() + 1)])
    d = d.drop_nulls()
    x = d["kick_distance"].to_numpy()[:, None] / 10
    m = LogisticRegression(max_iter=1000).fit(np.hstack([x, x ** 2]), (d["field_goal_result"] == "made").to_numpy())
    return lambda k: m.predict_proba(np.hstack([k[:, None] / 10, (k[:, None] / 10) ** 2]))[:, 1]


def games(season, fg_chance):
    """One row per player-game with every numerator and denominator."""
    info = pl.read_parquet(RAW / "players" / "all.parquet")
    ids = info.drop_nulls("pfr_id").unique("pfr_id").select(pfr_player_id="pfr_id", player_id="gsis_id").drop_nulls()
    pbp = read("pbp", season)
    plays = pbp.filter(c("play_type").is_in(["pass", "run"]), c("two_point_attempt").fill_null(0) == 0, c("epa").is_not_null())
    team = c("posteam").replace(TEAM_FIX)
    share = plays.group_by("game_id", team=team).agg(share=c("pass").mean())
    opp = plays.group_by("game_id", team=c("defteam").replace(TEAM_FIX)).agg(opp_share=c("pass").mean())

    snaps = read("snap_counts", season).join(ids, on="pfr_player_id").with_columns(c("team").replace(TEAM_FIX))
    snaps = snaps.select("player_id", "game_id", "week", "team", *[c(x).cast(pl.Float64) for x in ("offense_snaps", "defense_snaps")])
    w = read("player_week", season).filter(c("player_id").is_not_null()).with_columns(
        c("team").replace(TEAM_FIX), c(WEEKLY).cast(pl.Float64).fill_null(0))
    of_team = w.group_by("game_id", "team").agg(team_att=c("targets").sum(), team_air=c("receiving_air_yards").sum())
    w = w.select("player_id", "game_id", "week", "team", *WEEKLY)
    d = snaps.join(w, on=["player_id", "game_id", "week", "team"], how="full", coalesce=True)
    d = d.join(share, on=["game_id", "team"], how="left").join(opp, on=["game_id", "team"], how="left").join(
        of_team, on=["game_id", "team"], how="left")

    q = pbp.filter(c("cpoe").is_not_null()).group_by("game_id", player_id="passer_player_id").agg(
        cpoe_sum=c("cpoe").sum(), cpoe_n=pl.len(), air_sum=c("air_yards").sum(), air_n=c("air_yards").count())
    k = pbp.filter(c("field_goal_result").is_not_null(), c("kick_distance").is_not_null(), c("kicker_player_id").is_not_null())
    k = k.with_columns(p=pl.Series(fg_chance(k["kick_distance"].to_numpy().astype(float))), made=c("field_goal_result") == "made")
    far = c("kick_distance") >= 50
    k = k.group_by("game_id", player_id="kicker_player_id").agg(
        fg_n=pl.len(), fg_made=c("made").sum(), fg_exp=c("p").sum(), fg_over=(c("made") - c("p")).sum(),
        fg50_n=far.sum(), fg50=(far & c("made")).sum())
    runs = plays.filter(c("play_type") == "run", c("rusher_player_id").is_not_null()).group_by("game_id", player_id="rusher_player_id").agg(qb_rush_epa=c("epa").sum())
    d = d.join(runs, on=["game_id", "player_id"], how="left")      # without kneel-downs, which rushing_epa counts
    d = d.join(q, on=["game_id", "player_id"], how="left").join(k, on=["game_id", "player_id"], how="left")

    def pfr(name, **cols):
        x = read(name, season).join(ids, on="pfr_player_id")
        out = x.group_by("game_id", "player_id").agg(**{k: c(v).cast(pl.Float64).sum() for k, v in cols.items()})
        return out, x.select("game_id").unique().with_columns(pl.lit(1.0).alias(f"has_{name}"))
    for name, cols in (
            ("pfr_pass", dict(bad_throws="passing_bad_throws", pressured="times_pressured")),
            ("pfr_rush", dict(ybc="rushing_yards_before_contact", yac_con="rushing_yards_after_contact", broken_run="rushing_broken_tackles")),
            ("pfr_rec", dict(drops="receiving_drop", broken_rec="receiving_broken_tackles")),
            ("pfr_def", dict(pressures="def_pressures", hurries="def_times_hurried", hits="def_times_hitqb", missed="def_missed_tackles",
                             pfr_tkl="def_tackles_combined", cov_tgt="def_targets", cov_cmp="def_completions_allowed",
                             cov_yards="def_yards_allowed", cov_td="def_receiving_td_allowed", cov_int="def_ints"))):
        stats, charted = pfr(name, **cols)
        d = d.join(stats, on=["game_id", "player_id"], how="left").join(charted, on="game_id", how="left")
    d = d.with_columns(pl.selectors.numeric().exclude("share", "opp_share").cast(pl.Float64).fill_null(0))
    return d.with_columns(
        season=pl.lit(season), games=pl.lit(1.0), dropbacks=c("attempts") + c("sacks_suffered"),
        tackles=c("def_tackles_solo") + c("def_tackle_assists") + c("def_tackles_with_assist"),
        ball=c("def_interceptions") + c("def_pass_defended"), broken=c("broken_run") + c("broken_rec"),
        off_pass=c("offense_snaps") * c("share").fill_null(0), def_pass=c("defense_snaps") * c("opp_share").fill_null(0),
        pfr_att=c("attempts") * c("has_pfr_pass"), pfr_db=(c("attempts") + c("sacks_suffered")) * c("has_pfr_pass"),
        pfr_car=c("carries") * c("has_pfr_rush"), pfr_tgt=c("targets") * c("has_pfr_rec"),
        pfr_touch=c("carries") * c("has_pfr_rush") + c("receptions") * c("has_pfr_rec"),
        def_pass_pfr=c("defense_snaps") * c("opp_share").fill_null(0) * c("has_pfr_def"), miss_n=c("pfr_tkl") + c("missed"))


def positions(d):
    """One group per player. nflverse's own position fills in where there is no PFF one."""
    p = pl.read_parquet(RAW / "players" / "all.parquet").drop_nulls("gsis_id").unique("gsis_id")
    main = c("pff_position").replace_strict(PFF, default=None)
    pos = c("position")
    other = (pl.when(pos == "QB").then(pl.lit("QB")).when(pos.is_in(["RB", "FB", "HB"])).then(pl.lit("RB"))
             .when(pos.is_in(["WR", "TE", "K"])).then(pos).when(pos.is_in(["DE", "OLB"])).then(pl.lit("EDGE"))
             .when(pos.is_in(["DT", "NT", "DL"])).then(pl.lit("DT")).when(pos.is_in(["LB", "ILB", "MLB"])).then(pl.lit("LB"))
             .when(pos.is_in(["CB", "DB"])).then(pl.lit("CB")).when(pos.is_in(["S", "FS", "SS", "SAF"])).then(pl.lit("S")))
    return p.select(player_id="gsis_id", pos=pl.coalesce(main, other), name="display_name", pic="headshot")


def total(d):
    """Season sums and rates per player."""
    skip = {"season", "week", "share", "opp_share"}
    sums = [x for x, t in d.schema.items() if t.is_numeric() and x not in skip]
    played = d.filter((c("offense_snaps") + c("defense_snaps") > 0) | (c("fg_n") > 0) | (c("attempts") + c("targets") + c("carries") > 0))
    t = played.sort("week").group_by("season", "player_id").agg(c("team").last(), *[c(x).sum() for x in sums])
    of = d.group_by("season", "team", "game_id").agg(o=c("offense_snaps").max(), f=c("defense_snaps").max()).group_by("season", "team").agg(
        c("o", "f").sum(), team_games=pl.len())
    t = t.join(of, on=["season", "team"]).with_columns(snap_share=pl.max_horizontal(c("offense_snaps") / c("o"), c("defense_snaps") / c("f")))
    return t.with_columns(**{k: pl.when(c(den) > 0).then(c(num) / c(den)) for k, (num, den, _) in RATES.items()})


def add_ngs(t, season):
    for file in dict.fromkeys(v[0] for v in NGS.values()):
        x = read(file, season).filter(c("week") == 0).unique("player_gsis_id")
        t = t.join(x.select(player_id="player_gsis_id", **{k: c(v[1]).cast(pl.Float64) for k, v in NGS.items() if v[0] == file},
                            **{f"n_{k}": c(v[3]).cast(pl.Float64) for k, v in NGS.items() if v[0] == file}), on="player_id", how="left")
    return t


def spec(key):
    """(sign, column holding the sample size)"""
    if key in RATES:
        return RATES[key][2], RATES[key][1]
    return NGS[key][2], f"n_{key}"


# stats shown but not rates: season totals. +1 / 0 as above; percentiles are given for the +1 ones
TOTALS = {"games": 0, "dropbacks": 0, "passing_yards": 1, "passing_tds": 1, "passing_interceptions": 0, "carries": 0, "rushing_yards": 1,
          "rushing_tds": 1, "targets": 0, "receptions": 1, "receiving_yards": 1, "receiving_tds": 1, "pressures": 1, "hurries": 1,
          "hits": 1, "def_sacks": 1, "def_tackles_for_loss": 1, "tackles": 1, "def_interceptions": 1, "def_pass_defended": 1,
          "cov_tgt": 0, "fg_made": 0, "fg_n": 0, "fg50": 0, "fg50_n": 0, "fg_over": 1, "snap_share": 0}


def rating_allowed():
    """Passer rating on throws at him."""
    part = lambda e: e.clip(0, 2.375)
    n = c("cov_tgt")
    r = (part((c("cov_cmp") / n - 0.3) * 5) + part((c("cov_yards") / n - 3) * 0.25) + part(c("cov_td") / n * 20)
         + part(2.375 - c("cov_int") / n * 25)) / 6 * 100
    return pl.when(n > 0).then(r)


def rank(t, pos):
    """The listed players at a position with their score and percentiles (against the regulars)."""
    x = t.filter(c("pos") == pos)
    kicker = pos == "K"
    regular = (c("fg_n") >= KICKS * c("team_games")) if kicker else (c("snap_share") >= REGULAR)
    x = x.filter(c("fg_n") > 0) if kicker else x.filter(c("snap_share") >= LISTED)
    x = x.with_columns(regular=regular)
    reg = x.filter("regular")
    if reg.height < 5:
        return x.clear()
    z = c("talent") if pos == "QB" else pl.lit(0.0)
    for key, (weight, k) in WEIGHTS[pos].items() if pos != "QB" else ():
        sign, n = spec(key)
        have = reg[key].drop_nulls()
        sd = have.std()
        if not sd:
            continue
        g = sign * (c(key) - have.mean()) / sd
        z = z + weight * (g.clip(-3.5, 3.5) * c(n) / (c(n) + k)).fill_null(0)
    x = x.with_columns(z=z)
    s = x.filter("regular")["z"]
    x = x.with_columns(score=(c("z") - s.mean()) / s.std())
    x = x.with_columns(score=pl.Series(norm.cdf(x["score"].to_numpy()) * 100))
    signs = {**{k: v[2] for k, v in RATES.items()}, **{k: v[2] for k, v in NGS.items()}, **TOTALS, "rating_allowed": -1}
    for key, sign in signs.items():
        if not sign:
            continue
        pool = np.sort((reg[key].drop_nulls().to_numpy()) * sign)
        v = x[key].to_numpy().astype(float) * sign
        p = (np.searchsorted(pool, v, "left") + np.searchsorted(pool, v, "right")) / 2 / max(len(pool), 1) * 100
        x = x.with_columns(pl.Series(f"p_{key}", np.where(np.isnan(v), np.nan, p)))
    return x.sort("score", descending=True)


SHOW = {   # what each position's rows carry, in the page's order (labels are in app/nfl_players.py)
    "QB": ["games", "dropbacks", "passing_yards", "passing_tds", "passing_interceptions", "epa_db", "rush_epa_snap", "cpoe", "ttt", "adot_qb",
           "aggr", "bad_pct", "pressure_faced", "sack_pct"],
    "RB": ["games", "carries", "rushing_yards", "rushing_tds", "ryoe_att", "ryoe", "epa_car", "ybc", "yac_con", "broken", "box8",
           "receiving_yards", "yds_snap", "epa_tgt"],
    "WR": ["games", "targets", "receptions", "receiving_yards", "receiving_tds", "yds_snap", "epa_tgt", "sep", "cushion", "yac_oe",
           "adot", "tgt_share", "air_share", "drop_pct"],
    "EDGE": ["games", "snap_share", "press_pct", "pressures", "hurries", "hits", "def_sacks", "def_tackles_for_loss", "tfl_pct",
             "tackles", "miss_pct"],
    "LB": ["games", "snap_share", "tackles", "tkl_pct", "def_tackles_for_loss", "miss_pct", "pressures", "press_pct", "cov_tgt", "yds_cov",
           "yds_tgt", "rating_allowed", "def_interceptions", "def_pass_defended"],
    "CB": ["games", "snap_share", "cov_tgt", "yds_cov", "yds_tgt", "cmp_allowed", "rating_allowed", "def_interceptions",
           "def_pass_defended", "ball_pct", "tackles", "miss_pct"],
    "K": ["fg_made", "fg_n", "fg_over", "fg_oe", "fg50", "fg50_n"],
}
SHOW["TE"], SHOW["DT"], SHOW["S"] = SHOW["WR"], SHOW["EDGE"], SHOW["CB"]


def season_table(season, fg_chance, rater):
    d = games(season, fg_chance)
    t = add_ngs(total(d), season).join(positions(d), on="player_id")
    talent, history = rater      # with the season's games in, as the model would have him for the next one
    t = t.with_columns(talent=pl.Series([talent(history(p, season + 1), season) if pos == "QB" else None for p, pos in t.select("player_id", "pos").iter_rows()], dtype=pl.Float64))
    return d, t.with_columns(rating_allowed=rating_allowed())


def write(season, fg_chance, rater):
    d, t = season_table(season, fg_chance, rater)
    out = {"season": season, "formula": FORMULA, "week": int(d["week"].max()),
           "charted": round(d.group_by("game_id").agg(c("has_pfr_def").max())["has_pfr_def"].mean(), 3),
           "positions": {}}
    prefix = "https://static.www.nfl.com/image/"
    clean = lambda v, n: None if v is None or v != v else round(float(v), n)
    for pos in WEIGHTS:
        x = rank(t, pos)
        out["positions"][pos] = [
            {"id": r["player_id"], "name": r["name"], "team": r["team"], "reg": bool(r["regular"]), "share": clean(r["snap_share"], 3),
             "pic": (r["pic"] or "").removeprefix(prefix) if (r["pic"] or "").startswith(prefix) else "",
             "score": clean(r["score"], 1),
             "s": {k: [clean(r[k], 4), clean(r.get(f"p_{k}"), 0)] for k in SHOW[pos]}} for r in x.iter_rows(named=True)]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{season}.json").write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"player rankings {season}: " + ", ".join(f"{p} {len(v)}" for p, v in out["positions"].items()), flush=True)


def build(every=False):
    current = D.latest_season()
    fg_chance, rater = fg_model(), qb_rater(qb_games())
    for season in range(FIRST, current + 1):
        path = OUT / f"{season}.json"
        if every or season == current or not path.exists() or json.loads(path.read_text(encoding="utf-8")).get("formula") != FORMULA:
            write(season, fg_chance, rater)


def reliability():
    """Split each finished season into odd and even weeks: K = half-season sample x (1 - r) / r."""
    fg_chance = fg_model()
    halves = []
    for season in range(FIRST, D.latest_season()):
        d = games(season, fg_chance)
        info = positions(d)
        who = total(d).filter((c("snap_share") >= REGULAR) | (c("fg_n") >= KICKS * c("team_games")))["player_id"]
        for h in (0, 1):
            halves.append(total(d.filter(c("week") % 2 == h, c("player_id").is_in(who.to_list()))).with_columns(h=pl.lit(h)))
    t = pl.concat(halves, how="diagonal_relaxed").join(info, on="player_id")
    for pos in WEIGHTS:
        for key in WEIGHTS[pos]:
            if key not in RATES:
                file, col, _, vol = NGS[key]
                x = pl.concat([read(file, s).filter(c("week") > 0).select("season", "week", player_id="player_gsis_id", v=c(col).cast(pl.Float64),
                                                                          n=c(vol).cast(pl.Float64)) for s in range(FIRST, D.latest_season())])
                x = x.join(info, on="player_id").filter(c("pos") == pos).group_by("season", "player_id", h=c("week") % 2).agg(
                    v=(c("v") * c("n")).sum() / c("n").sum(), n=c("n").sum())
                x = x.filter(c("n") >= 15)
            else:
                x = t.filter(c("pos") == pos).select("season", "player_id", "h", v=c(key), n=c(RATES[key][1]))
            x = x.with_columns(v=c("v") - c("v").mean().over("season"))
            j = x.filter(c("h") == 0).join(x.filter(c("h") == 1), on=["season", "player_id"]).drop_nulls()
            r = np.corrcoef(j["v"], j["v_right"])[0, 1]
            n = 2 / (1 / j["n"] + 1 / j["n_right"]).mean() if j["n"].min() > 0 else j["n"].mean()
            print(f"{pos:5}{key:12} r={r:.2f}  half-season n={n:6.0f}  K={n * (1 - r) / r if r > 0.02 else float('inf'):7.0f}  now {WEIGHTS[pos][key][1]}  ({j.height})")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    reliability() if arg == "reliability" else build(arg == "all")
