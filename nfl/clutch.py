"""Clutch ratings for the NFL site's Clutch Ratings page -> app/data/nfl/clutch.json (written by nfl/site.py).

Clutch plays: the last 6 minutes of the 4th quarter, or overtime, with the offense within two scores
(features.clutch_flag). A clutch rating is the change in EPA/play: EPA per play on clutch plays minus
EPA per play on every other play.

  Teams  this season only. Offense: its clutch change. Defense: the change in EPA/play it allows
         (negative is better). Net = offense change minus defense change. Plus the record in games
         decided by 8 points or fewer.
  QBs    dropbacks, with past seasons counted like QB talent: last season as much as this one, each
         season before that SEASON_DECAY times the one after it.

Descriptive only, not a model input: clutch EPA doesn't repeat from one half of a season to the other
(odd/even-week r about 0) and adding it made LAMAR's predictions worse out of sample.
"""
import polars as pl

from nfl.features import FIRST_SEASON, REACH_PTS, REACH_SECS, SEASON_DECAY, clutch_flag, fix_team, read

QB_MIN_DROPBACKS = 100      # this season's dropbacks to be listed


def plays():
    pbp = read("pbp", columns=["game_id", "season", "posteam", "defteam", "epa", "play_type", "two_point_attempt",
                               "qtr", "game_seconds_remaining", "score_differential", "qb_dropback", "id"])
    return (pbp.filter(pl.col("play_type").is_in(["pass", "run"]), pl.col("epa").is_not_null(),
                       pl.col("two_point_attempt").fill_null(0) == 0, pl.col("posteam").is_not_null())
            .with_columns(fix_team("posteam"), fix_team("defteam"), c=clutch_flag()))


def split(df, by):
    """Clutch and other plays, and EPA per play on each, per group."""
    return (df.group_by(by)
            .agg(n_c=pl.col("c").sum(), epa_c=pl.col("epa").filter("c").sum(),
                 n_o=(~pl.col("c")).sum(), epa_o=pl.col("epa").filter(~pl.col("c")).sum()))



def r(v, d=3):
    return None if v is None else round(float(v), d)


def team_ratings(p, season):
    cur = p.filter(pl.col("season") == season)
    off = split(cur, "posteam").rename({"posteam": "team"})
    dfn = split(cur, "defteam").rename({"defteam": "team"})
    sched = read("schedules").filter(pl.col("season") == season, pl.col("result").is_not_null()).with_columns(
        fix_team("home_team"), fix_team("away_team"))
    close = {}
    for x in sched.filter(pl.col("result").abs() <= 8).iter_rows(named=True):
        for t, m in ((x["home_team"], x["result"]), (x["away_team"], -x["result"])):
            w = close.setdefault(t, [0, 0, 0])
            w[0 if m > 0 else 1 if m < 0 else 2] += 1
    out = []
    dmap = {x["team"]: x for x in dfn.iter_rows(named=True)}
    for o in off.iter_rows(named=True):
        d = dmap[o["team"]]
        oc, oo = o["epa_c"] / max(o["n_c"], 1), o["epa_o"] / max(o["n_o"], 1)
        dc, do = d["epa_c"] / max(d["n_c"], 1), d["epa_o"] / max(d["n_o"], 1)
        w = close.get(o["team"], [0, 0, 0])
        out.append({"team": o["team"], "off_plays": o["n_c"], "off_clutch": r(oc), "off_other": r(oo),
                    "off_change": r(oc - oo), "def_plays": d["n_c"], "def_clutch": r(dc), "def_other": r(do),
                    "def_change": r(dc - do), "net": r((oc - oo) - (dc - do)),
                    "close_record": f"{w[0]}-{w[1]}" + (f"-{w[2]}" if w[2] else "")})
    return sorted(out, key=lambda x: -x["net"])


def qb_ratings(p, season, names):
    d = p.filter(pl.col("qb_dropback") == 1, pl.col("id").is_not_null(), pl.col("season").is_between(FIRST_SEASON, season))
    w = pl.when(pl.col("season") >= season - 1).then(1.0).otherwise(pl.lit(SEASON_DECAY).pow(season - 1 - pl.col("season")))
    by = (d.with_columns(w=w)
          .group_by("id")
          .agg(n_c=(pl.col("w") * pl.col("c")).sum(), epa_c=(pl.col("w") * pl.col("epa")).filter("c").sum(),
               n_o=(pl.col("w") * ~pl.col("c")).sum(), epa_o=(pl.col("w") * pl.col("epa")).filter(~pl.col("c")).sum()))
    cur = split(d.filter(pl.col("season") == season), "id")
    team = (d.filter(pl.col("season") == season).sort("game_id")
            .group_by("id").agg(team=pl.col("posteam").last(), n=pl.len()))
    rows = by.join(cur, on="id", suffix="_now").join(team, on="id").filter(pl.col("n") >= QB_MIN_DROPBACKS)
    out = []
    for x in rows.iter_rows(named=True):
        c, o = x["epa_c"] / max(x["n_c"], 1e-9), x["epa_o"] / max(x["n_o"], 1e-9)
        now = (x["epa_c_now"] / x["n_c_now"] - x["epa_o_now"] / x["n_o_now"]) if x["n_c_now"] else None
        out.append({"qb": names.get(x["id"], x["id"]), "team": x["team"], "dropbacks": x["n"],
                    "clutch_dropbacks": r(x["n_c"], 1), "clutch": r(c), "other": r(o), "change": r(c - o),
                    "season_clutch_dropbacks": x["n_c_now"], "season_change": r(now)})
    return sorted(out, key=lambda x: -x["change"])


def build(season):
    p = plays()
    players = read("players", columns=["gsis_id", "display_name"])
    names = dict(zip(players["gsis_id"], players["display_name"]))
    return {"season": season, "window": {"secs": REACH_SECS, "pts": REACH_PTS}, "teams": team_ratings(p, season),
            "qbs": qb_ratings(p, season, names)}


if __name__ == "__main__":
    import json
    s = int(read("schedules")["season"].max())
    b = build(s)
    print(json.dumps(b["teams"][:3], indent=1), json.dumps(b["qbs"][:3], indent=1), len(b["qbs"]))
