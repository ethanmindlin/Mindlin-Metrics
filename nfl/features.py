"""Build LAMAR's pre-game features: one row per NFL game -> data/nfl/processed/games.parquet.

LAMAR = Logistic And Monte-carlo Adjusted Ratings. Design: nfl/MODEL_PLAN.md.
Every feature uses only games before the one it describes. Seasons 2013 on are built (2012 seeds
the ratings); models train on 2016 on.

Feature groups (home minus away where it says _diff):
  ratings   Elo-style opponent-adjusted EPA/play ratings for pass and run, offense and defense
  ridge     market (closing spreads of earlier games), success rate and special teams, opponent-adjusted
  qb        starter talent (EPA per dropback and rushing EPA per snap with a past-season prior), CPOE and pressured-EPA z (not in the model),
            years of experience, and the starter's talent relative to the team's recent QB play
  injuries  starters out and returning, tiered by production for WR/TE/RB/pass rushers,
            plain counts for OL/LB/DB
  context   home (0 at neutral sites), rest, short week, bye, divisional, roof/weather, Vegas line

Usage:
    python -m nfl.features
"""
from collections import defaultdict

import numpy as np
import polars as pl

from nfl.config import PROCESSED, RAW

FIRST_SEASON = 2012          # first season read (seeds ratings and priors)
TEAM_FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

# Elo-style EPA ratings (tuned on 2019-2022 by nfl/models.py --tune; results/nfl/tuned.json)
K = {"pass": 0.06, "run": 0.05}  # share of a game's surprise taken into the rating (tuned)
CARRY = 0.67                     # share of last season's rating kept in Week 1 (tuned)
GARBAGE_W = 0.25                 # weight on plays with win probability outside 10-90%

# Ridge team ratings (schedule_ratings), from earlier weeks only: (half-life in weeks, weight of a season
# relative to the one after it, ridge penalty). Picked on 2019-2022 (Dec 2026).
RIDGE = {"mkt": (4, 0.15, 0.05),     # closing spreads of games already played: how the market has rated each team
         "succ": (16, 0.3, 4.0),     # success rate on runs and dropbacks
         "st": (8, 0.3, 4.0)}        # special-teams EPA per game

# QB talent: passing and rushing, each in standard deviations of the league's 32 busiest QBs (qb_rater)
SEASON_DECAY = 0.8               # weight of a past season relative to the one after it (tuned)
QB_K = 250                       # dropbacks of replacement-level prior mixed into every QB
RUSH_K = 700                     # the same in snaps, for rushing EPA per snap
RUSH_W = 0.4                     # rushing's share of talent; passing has the rest (picked on 2019-2022, same gain since)
QB_SD = (0.1045, 0.0130)         # spread between busy QBs in a season: EPA per dropback, rushing EPA per snap
QB_PRESS_K = 60                  # pressured dropbacks of prior for the pressure z-score

# clutch: the game is within reach late, i.e. the last 6 minutes of the 4th quarter (or overtime)
# with the offense within two scores. Used by the Clutch view of Team Rankings (nfl/clutch.py). Not a model input:
# clutch EPA doesn't repeat (odd/even-week r ~ 0), and up-weighting clutch dropbacks in QB talent didn't help.
REACH_SECS, REACH_PTS = 360, 16


def clutch_flag():
    """Polars expression: the play is in the clutch window (needs qtr, game_seconds_remaining,
    score_differential)."""
    return ((((pl.col("qtr") == 4) & (pl.col("game_seconds_remaining") <= REACH_SECS)) | (pl.col("qtr") >= 5))
            & (pl.col("score_differential").abs() <= REACH_PTS))

# injuries: tiers by league rank among expected starters at the group that week
TIERS = {"WR": (12, 36), "TE": (8, 20), "RB": (10, 24), "RUSH": (16, 48)}
VALUE_K = 4                      # games of zero production mixed into each player's value
STARTER_SHARE = 0.5              # average snap share over recent games to count as a starter
LOOKBACK = 17                    # team games used to judge a player's role and his injury weight
POS_GROUP = {
    "WR": "WR", "TE": "TE", "RB": "RB",
    "DE": "RUSH", "DT": "RUSH", "NT": "RUSH", "OLB": "RUSH", "DL": "RUSH", "EDGE": "RUSH",
    "T": "OL", "G": "OL", "C": "OL", "OT": "OL", "OG": "OL", "OL": "OL",
    "LB": "LB", "ILB": "LB", "MLB": "LB",
    "CB": "DB", "S": "DB", "FS": "DB", "SS": "DB", "DB": "DB",
}
OFF_ROSTER = {"CUT", "TRD"}
DEPARTED = {"CUT", "TRD", "RET"}         # latest roster status: no longer with the team
RESERVE = {"RES", "EXE", "SUS"}          # latest roster status: injured reserve / PUP / NFI, exempt, suspended
MISSES = {"Out", "Doubtful"}             # injury report statuses counted as missing the game


def fix_team(col):
    return pl.col(col).replace(TEAM_FIX)


def read(name, first=FIRST_SEASON, columns=None):
    files = sorted(p for p in (RAW / name).glob("*.parquet")
                   if p.stem == "all" or int(p.stem) >= first)
    return pl.concat([pl.read_parquet(f, columns=columns) for f in files], how="diagonal_relaxed")


# ---------------------------------------------------------------- schedule

def load_schedule():
    s = (read("schedules")
         .filter(pl.col("season") >= FIRST_SEASON)
         .with_columns(fix_team("home_team"), fix_team("away_team"))
         .sort(["gameday", "gametime", "game_id"]))
    return s


# ---------------------------------------------------------------- EPA ratings

def team_game_epa():
    """Weighted EPA/play per team-game for pass and run offense (garbage time down-weighted)."""
    pbp = read("pbp", columns=["game_id", "season", "posteam", "defteam", "epa", "wp",
                               "pass", "rush", "play_type", "two_point_attempt"])
    plays = (pbp
             .filter(pl.col("play_type").is_in(["pass", "run"]), pl.col("epa").is_not_null(),
                     pl.col("two_point_attempt").fill_null(0) == 0, pl.col("posteam").is_not_null())
             .with_columns(fix_team("posteam"), fix_team("defteam"),
                           pl.when(pl.col("pass") == 1).then(pl.lit("pass")).otherwise(pl.lit("run")).alias("kind"),
                           pl.when(pl.col("wp").is_between(0.1, 0.9)).then(1.0).otherwise(GARBAGE_W).alias("w")))
    return (plays.group_by(["game_id", "posteam", "defteam", "kind"])
            .agg(n=pl.col("w").sum(), epa=(pl.col("epa") * pl.col("w")).sum() / pl.col("w").sum()))


def epa_ratings(sched, tg):
    """Walk games in date order; record each team's ratings before the game, then update.

    For each kind (pass, run): expected offense EPA = league mean + off[team] + def[opponent].
    Both ratings move by K x (actual - expected). def is EPA allowed above average (lower is better).
    """
    league = {"pass": 0.05, "run": -0.08}     # running league mean, updated as games go
    off = defaultdict(lambda: {"pass": 0.0, "run": 0.0})
    dfn = defaultdict(lambda: {"pass": 0.0, "run": 0.0})
    pass_rate = defaultdict(lambda: 0.58)     # team's share of plays that are dropbacks (sim input)
    by_game = defaultdict(dict)
    for r in tg.iter_rows(named=True):
        by_game[r["game_id"]][(r["posteam"], r["kind"])] = (r["n"], r["epa"])

    rows, season_seen = [], None
    for g in sched.iter_rows(named=True):
        if g["season"] != season_seen:       # new season: regress every rating
            season_seen = g["season"]
            for d in (off, dfn):
                for t in d:
                    d[t] = {k: v * CARRY for k, v in d[t].items()}
        h, a = g["home_team"], g["away_team"]
        rec = {"game_id": g["game_id"]}
        for side, t in (("home", h), ("away", a)):
            rec |= {f"{side}_off_pass": off[t]["pass"], f"{side}_off_run": off[t]["run"],
                    f"{side}_def_pass": dfn[t]["pass"], f"{side}_def_run": dfn[t]["run"],
                    f"{side}_pass_rate": pass_rate[t]}
        rows.append(rec)
        stats = by_game.get(g["game_id"])
        if not stats:                         # not played yet
            continue
        new_off = {t: dict(off[t]) for t in (h, a)}
        new_def = {t: dict(dfn[t]) for t in (h, a)}
        for t, o in ((h, a), (a, h)):
            n_tot = 0.0
            for kind in ("pass", "run"):
                if (t, kind) not in stats:
                    continue
                n, epa = stats[(t, kind)]
                n_tot += n
                err = epa - (league[kind] + off[t][kind] + dfn[o][kind])
                new_off[t][kind] += K[kind] * err
                new_def[o][kind] += K[kind] * err
                league[kind] += 0.002 * (epa - league[kind])
            if n_tot and (t, "pass") in stats:
                pass_rate[t] += 0.1 * (stats[(t, "pass")][0] / n_tot - pass_rate[t])
        for t in (h, a):
            off[t], dfn[t] = new_off[t], new_def[t]
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- ridge team ratings

def schedule_ratings(sched):
    """home_/away_ mkt, succ and st: each team's rating before the week's first game, by weighted ridge.

    Each game's home-minus-away value (closing spread, success rate, special-teams EPA) is regressed on the two
    teams and home field, so opponents are accounted for. Only games before the week starts are used, from this
    season and the two before it. The spread of the game being predicted is never an input."""
    plays = (read("pbp", columns=["game_id", "posteam", "epa", "play_type", "wp", "special_teams_play", "success"])
             .filter(pl.col("epa").is_not_null(), pl.col("posteam").is_not_null()).with_columns(fix_team("posteam")))
    w = pl.when(pl.col("wp").is_between(0.05, 0.95)).then(1.0).otherwise(0.3)
    succ = (plays.filter(pl.col("play_type").is_in(["pass", "run"])).group_by(["game_id", "posteam"])
            .agg(v=(pl.col("success") * w).sum() / w.sum()))
    st = plays.filter(pl.col("special_teams_play") == 1).group_by(["game_id", "posteam"]).agg(v=pl.col("epa").sum())

    ids, home, away = (sched[c].to_list() for c in ("game_id", "home_team", "away_team"))
    teams = sorted(set(home) | set(away))
    ix, n = {t: i for i, t in enumerate(teams)}, len(teams)
    h, a = np.array([ix[t] for t in home]), np.array([ix[t] for t in away])
    season, week = sched["season"].to_numpy(), sched["week"].to_numpy()
    day = sched["gameday"].str.to_date().cast(pl.Int32).to_numpy()
    field = (sched["location"] != "Neutral").to_numpy().astype(float)

    def diff(table):
        v = {(g, t): x for g, t, x in table.iter_rows()}
        return np.array([v.get((g, x), np.nan) - v.get((g, y), np.nan) for g, x, y in zip(ids, home, away)])
    values = {"mkt": sched["spread_line"].cast(pl.Float64).to_numpy(), "succ": diff(succ), "st": diff(st)}
    out = {f"{side}_{k}": np.zeros(len(ids)) for k in RIDGE for side in ("home", "away")}
    for s, wk in sorted(set(zip(season.tolist(), week.tolist()))):
        now = np.flatnonzero((season == s) & (week == wk))
        first = day[now].min()
        for k, (half, carry, lam) in RIDGE.items():
            y = values[k]
            tr = np.flatnonzero((day < first) & (season >= s - 2) & ~np.isnan(y))
            if not len(tr):
                continue
            back = s - season[tr]
            weeks = np.clip((first - day[tr]) / 7 - 28 * back, 0, None)   # weeks ago, off-seasons not counted
            gw = 0.5 ** (weeks / half) * carry ** back
            X = np.zeros((len(tr), n + 1))
            r = np.arange(len(tr))
            X[r, h[tr]], X[r, a[tr]], X[r, n] = 1, -1, field[tr]
            Xw = X * gw[:, None]
            b = np.linalg.solve(Xw.T @ X + np.diag(np.r_[np.full(n, lam), 0.5]), Xw.T @ y[tr])
            out[f"home_{k}"][now], out[f"away_{k}"][now] = b[h[now]], b[a[now]]
    return pl.DataFrame({"game_id": ids, **out})


# ---------------------------------------------------------------- QB talent

def qb_games():
    """One row per QB-game: dropbacks (throws and sacks) and their EPA, his snaps, and the EPA of his runs (scrambles and designed, no kneels)."""
    c = pl.col
    p = read("pbp", columns=["game_id", "season", "posteam", "play_type", "two_point_attempt", "passer_player_id", "rusher_player_id", "epa", "qb_epa"])
    p = p.filter(c("epa").is_not_null(), c("two_point_attempt").fill_null(0) == 0, c("play_type").is_in(["pass", "run"]))
    throws = p.filter(c("passer_player_id").is_not_null())
    runs = p.filter(c("rusher_player_id").is_not_null()).group_by("game_id", id="rusher_player_id").agg(rush=c("epa").sum())
    team = p.group_by("game_id", "posteam").agg(plays=pl.len(), team_db=c("passer_player_id").is_not_null().sum())
    players = read("players", columns=["gsis_id", "pfr_id", "position"]).unique("gsis_id")
    snaps = (read("snap_counts", columns=["game_id", "pfr_player_id", "offense_snaps"])
             .join(players.drop_nulls("pfr_id").unique("pfr_id").select(id="gsis_id", pfr_player_id="pfr_id"), on="pfr_player_id")
             .group_by("game_id", "id").agg(snaps=c("offense_snaps").cast(pl.Float64).sum()))
    # no snap count (before 2013, or not posted yet): his team's plays times his share of its dropbacks
    return (throws.group_by("game_id", "season", id="passer_player_id").agg(c("posteam").first(), db=pl.len(), epa=c("qb_epa").sum())
            .join(players.select(id="gsis_id", position="position"), on="id").filter(c("position") == "QB")
            .join(runs, on=["game_id", "id"], how="left").join(team, on=["game_id", "posteam"]).join(snaps, on=["game_id", "id"], how="left")
            .select("id", "game_id", "season", c("db").cast(pl.Float64), "epa",
                    snaps=pl.when(c("snaps") > 0).then(c("snaps")).otherwise(c("plays") * c("db") / c("team_db")), rush=c("rush").fill_null(0)))


def qb_rater(games):
    """(talent, history) for QB-games from qb_games.

    talent(sums, season): his [dropbacks, EPA, snaps, rushing EPA] as one number: EPA per dropback and rushing EPA per snap (EPA per run times
    the share of his snaps he runs on), each mixed with QB_K dropbacks / RUSH_K snaps of a replacement-level QB, in standard deviations above an
    average starter, weighted 1 - RUSH_W and RUSH_W. Starters are a season's 32 busiest QBs, replacements the rest, over the three seasons before.
    history(qb, season): those sums for his seasons before it, each one further back counting SEASON_DECAY as much."""
    cols = ["db", "epa", "snaps", "rush"]
    s = games.group_by("id", "season").agg(pl.sum(*cols)).sort("season", "id").with_columns(busy=pl.col("db").rank("ordinal", descending=True).over("season") <= 32)
    totals = {(r["id"], r["season"]): np.array([r[x] for x in cols]) for r in s.iter_rows(named=True)}
    rates = {(r["season"], r["busy"]): np.array([r["epa"] / r["db"], r["rush"] / r["snaps"]])
             for r in s.group_by("season", "busy").agg(pl.sum(*cols)).iter_rows(named=True)}
    first = s["season"].min()

    def level(season, busy):
        return np.mean([rates[y, busy] for y in range(season - 3, season) if (y, busy) in rates] or [rates[first, busy]], axis=0)
    levels = {y: (level(y, True), level(y, False)) for y in range(first, s["season"].max() + 2)}

    def talent(sums, season):
        (avg, repl), (db, epa, snaps, rush) = levels[season], sums
        passing = ((epa + QB_K * repl[0]) / (db + QB_K) - avg[0]) / QB_SD[0]
        running = ((rush + RUSH_K * repl[1]) / (snaps + RUSH_K) - avg[1]) / QB_SD[1]
        return float((1 - RUSH_W) * passing + RUSH_W * running)

    def history(qb, season):
        return sum((SEASON_DECAY ** (season - 1 - y) * totals[qb, y] for y in range(first, season) if (qb, y) in totals), np.zeros(4))
    return talent, history


def qb_talent(sched):
    """Talent of each game's listed starters, from games before it (qb_rater), and the numbers left out of the model:
    CPOE, mixed with QB_K dropbacks of a replacement-level QB (QB-seasons outside the top 32 by dropbacks, three prior seasons).
    Pressured-EPA z: from past seasons only (participation data is posted after a season ends).
    """
    pbp = read("pbp", columns=["game_id", "play_id", "season", "week", "id", "qb_dropback", "epa", "cpoe"])
    drop = pbp.filter(pl.col("qb_dropback") == 1, pl.col("id").is_not_null(), pl.col("epa").is_not_null())
    part = read("participation", columns=["nflverse_game_id", "play_id", "was_pressure"])
    drop = drop.join(part.rename({"nflverse_game_id": "game_id"}), on=["game_id", "play_id"], how="left")
    qg = (drop.group_by(["id", "game_id", "season"])
          .agg(n=pl.len(), epa=pl.col("epa").sum(), cpoe_n=pl.col("cpoe").is_not_null().sum(),
               cpoe=pl.col("cpoe").fill_null(0).sum(),
               np=(pl.col("was_pressure") == True).sum(),  # noqa: E712
               epa_p=pl.col("epa").filter(pl.col("was_pressure") == True).sum()))  # noqa: E712
    qs = (qg.group_by(["id", "season"])
          .agg(pl.col("n", "epa", "cpoe_n", "cpoe", "np", "epa_p").sum()))

    # replacement level per season, from QB-seasons outside the top 32 by dropbacks
    ranked = qs.with_columns(rk=pl.col("n").rank("ordinal", descending=True).over("season"))
    backup = ranked.filter(pl.col("rk") > 32).group_by("season").agg(
        repl=pl.col("epa").sum() / pl.col("n").sum(),
        repl_cpoe=pl.col("cpoe").sum() / pl.col("cpoe_n").sum())
    repl = {r["season"]: r for r in backup.iter_rows(named=True)}

    # pressured EPA per QB-season as a z-score among QBs with 50+ pressured dropbacks
    pz = qs.filter(pl.col("np") > 0).with_columns(pe=pl.col("epa_p") / pl.col("np"))
    lg = pz.filter(pl.col("np") >= 50).group_by("season").agg(mu=pl.col("pe").mean(), sd=pl.col("pe").std())
    pz = pz.join(lg, on="season").with_columns(z=(pl.col("pe") - pl.col("mu")) / pl.col("sd"))
    press_repl = float(pz.filter(pl.col("np") < 50)["z"].mean())   # low-volume QBs' average z

    games = qb_games()
    talent_of, history = qb_rater(games)
    sums_by_game = defaultdict(list)
    for r in games.iter_rows(named=True):
        sums_by_game[r["game_id"]].append((r["id"], np.array([r["db"], r["epa"], r["snaps"], r["rush"]])))

    season_tot = {(r["id"], r["season"]): r for r in qs.iter_rows(named=True)}
    press = {(r["id"], r["season"]): (r["np"], r["z"]) for r in pz.iter_rows(named=True)}
    by_game = defaultdict(list)
    for r in qg.iter_rows(named=True):
        by_game[r["game_id"]].append(r)

    def repl_for(season):
        rs = [repl[s] for s in range(season - 3, season) if s in repl] or list(repl.values())
        return (float(np.mean([r["repl"] for r in rs])), float(np.mean([r["repl_cpoe"] for r in rs])))

    def prior(qb, season):
        n = e = cn = c = pn = pzs = 0.0
        for s in range(FIRST_SEASON, season):
            w = SEASON_DECAY ** (season - 1 - s)
            if (qb, s) in season_tot:
                r = season_tot[(qb, s)]
                n += w * r["n"]; e += w * r["epa"]; cn += w * r["cpoe_n"]; c += w * r["cpoe"]
            if (qb, s) in press:
                npr, z = press[(qb, s)]
                pn += w * npr; pzs += w * npr * z
        return n, e, cn, c, pn, pzs

    players = read("players", columns=["gsis_id", "rookie_season", "draft_pick"]).unique("gsis_id")
    rookie = {r["gsis_id"]: r["rookie_season"] for r in players.iter_rows(named=True)}

    cur = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])   # (qb, season) -> n, epa, cpoe_n, cpoe so far
    now = defaultdict(lambda: np.zeros(4))             # (qb, season) -> his qb_rater sums so far
    team_qb = defaultdict(lambda: None)                # recent QB talent behind each team's offense
    last_starter = {}                                  # team -> most recent starting QB
    def level(qb, team, season):
        """A quarterback's numbers as the games so far leave them, by the names of the columns they fill."""
        (rp, rc), (n0, e0, cn0, c0, pn0, pz0), (n1, e1, cn1, c1) = repl_for(season), prior(qb, season), cur[(qb, season)]
        talent, rs, base = talent_of(history(qb, season) + now[qb, season], season), rookie.get(qb), team_qb[team]
        return {"qb_talent": talent, "qb_cpoe": (c1 + c0 + QB_K * rc) / (cn1 + cn0 + QB_K),
                "qb_press_z": (pz0 + QB_PRESS_K * press_repl) / (pn0 + QB_PRESS_K), "qb_yoe": (season - rs) if rs else None,
                "qb_vs_team": 0.0 if base is None else talent - base, "qb_dropbacks": n1 + n0}

    rows = []
    for g in sched.iter_rows(named=True):
        rec = {"game_id": g["game_id"]}
        season = g["season"]
        for side in ("home", "away"):
            qb, team = g[f"{side}_qb_id"], g[f"{side}_team"]
            if qb is None and g["result"] is None:
                qb = last_starter.get(team)   # upcoming game: assume the most recent starter
            rec[f"{side}_qb_used"] = qb
            if qb is None:
                rec |= {f"{side}_qb_talent": None, f"{side}_qb_cpoe": None, f"{side}_qb_press_z": None,
                        f"{side}_qb_yoe": None, f"{side}_qb_vs_team": None, f"{side}_qb_dropbacks": None}
                continue
            rec |= {f"{side}_{k}": v for k, v in level(qb, team, season).items()}
        rows.append(rec)
        if g["result"] is None:
            continue
        # after the game: every QB who dropped back adds this game to his season-to-date
        for r in by_game.get(g["game_id"], ()):
            c = cur[(r["id"], season)]
            c[0] += r["n"]; c[1] += r["epa"]; c[2] += r["cpoe_n"]; c[3] += r["cpoe"]
        for qb, sums in sums_by_game[g["game_id"]]:
            now[qb, season] += sums
        # the team's recent QB level: moving average of its starters' talent
        for side in ("home", "away"):
            t, team = rec.get(f"{side}_qb_talent"), g[f"{side}_team"]
            if g[f"{side}_qb_id"] is not None:
                last_starter[team] = g[f"{side}_qb_id"]
            if t is not None:
                base = team_qb[team]
                team_qb[team] = t if base is None else 0.8 * base + 0.2 * t
    return pl.DataFrame(rows, infer_schema_length=None), level


def hurt_qbs(sched, level):
    """Quarterbacks who miss their team's next game (upcoming_status's rules) after starting for it this season, or most of last season,
    with their numbers now: what the team gets back when they return. A benched quarterback isn't here."""
    season = sched["season"].max()
    sides = pl.concat([sched.filter(pl.col("season") >= season - 1).select(
        "season", "week", "gameday", "result", team=f"{s}_team", gsis_id=f"{s}_qb_id") for s in ("home", "away")]).sort("gameday")
    done = sides.filter(pl.col("result").is_not_null(), pl.col("gsis_id").is_not_null())
    starts = done.group_by(["season", "team", "gsis_id"]).agg(starts=pl.len(), last=pl.col("gameday").max())
    usual = (starts.filter(pl.col("season") < season).sort("starts", descending=True).unique("team", keep="first")
             .select("team", "gsis_id", starts=pl.lit(0, pl.UInt32)))
    cand = pl.concat([starts.filter(pl.col("season") == season).select("team", "gsis_id", "starts"), usual]).unique(["team", "gsis_id"], keep="first", maintain_order=True)
    nxt = sides.filter(pl.col("season") == season, pl.col("result").is_null()).unique("team", keep="first", maintain_order=True).select("team", "season", "week")
    played = done.filter(pl.col("season") == season).unique("team", keep="last", maintain_order=True).select("team", "gsis_id", played_last=pl.lit(True))
    players = read("players", columns=["gsis_id", "pfr_id", "display_name"]).unique("gsis_id").rename({"pfr_id": "pfr_player_id", "display_name": "name"})
    rows = (cand.join(nxt, on="team").join(played, on=["team", "gsis_id"], how="left").with_columns(pl.col("played_last").fill_null(False))
            .join(players, on="gsis_id", how="left"))
    out = upcoming_status(rows.with_columns(out=pl.lit(False))).filter(pl.col("out"))       # nobody once the season is over
    stats = [level(q, t, season) for q, t in out.select("gsis_id", "team").iter_rows()]
    keys = ("qb_talent", "qb_cpoe", "qb_press_z", "qb_yoe", "qb_vs_team")
    return out.select("team", "gsis_id", "name", "starts", "status", "injury").with_columns(
        **{k: pl.Series([x[k] for x in stats], dtype=pl.Float64) for k in keys})


# ---------------------------------------------------------------- injuries

def player_values():
    """Per (gsis_id, season, week): production per game before that week, shrunk toward zero.

    WR/TE/RB: receiving + rushing EPA per game. Pass rushers: sacks + 0.5 x QB hits per game.
    Past seasons count SEASON_DECAY^years; this season's earlier weeks count fully.
    """
    pw = read("player_week", columns=["player_id", "season", "week", "receiving_epa", "rushing_epa",
                                      "def_sacks", "def_qb_hits"])
    pw = pw.with_columns(
        off=pl.col("receiving_epa").fill_null(0) + pl.col("rushing_epa").fill_null(0),
        rush=pl.col("def_sacks").fill_null(0) + 0.5 * pl.col("def_qb_hits").fill_null(0),
        g=pl.lit(1.0)).sort(["player_id", "season", "week"])
    # season-to-date before each week
    pw = pw.with_columns([
        (pl.col(c).cum_sum().over(["player_id", "season"]) - pl.col(c)).alias(f"{c}_std")
        for c in ("off", "rush", "g")])
    seasons = pw.group_by(["player_id", "season"]).agg(pl.col("off", "rush", "g").sum())
    tot = {(r["player_id"], r["season"]): (r["off"], r["rush"], r["g"]) for r in seasons.iter_rows(named=True)}
    cache = {}

    def prior(pid, season):
        if (pid, season) not in cache:
            o = ru = gg = 0.0
            for s in range(FIRST_SEASON, season):
                if (pid, s) in tot:
                    w = SEASON_DECAY ** (season - 1 - s)
                    a, b, c = tot[(pid, s)]
                    o += w * a; ru += w * b; gg += w * c
            cache[(pid, season)] = (o, ru, gg)
        return cache[(pid, season)]
    return pw.select("player_id", "season", "week", "off_std", "rush_std", "g_std"), prior


def upcoming_status(role):
    """Expected starters for games not yet played: out, back, and the status that decided it.

    In order: Out or Doubtful on that week's injury report; on injured reserve (or exempt or suspended)
    on the team's latest roster; and, before the week's report is out, missed the team's last game
    while listed Out or Doubtful. Questionable counts as playing (most do). Players cut, traded or
    retired since don't count at all. back = playing (counted w_back, the games he missed, and w_new, the games before he joined)."""
    if role.height == 0:
        return role.with_columns(status=pl.lit(None, pl.String), injury=pl.lit(None, pl.String))
    inj = (read("injuries", columns=["season", "week", "team", "gsis_id", "report_status", "report_primary_injury"])
           .with_columns(fix_team("team"), pl.col("week").cast(pl.Int32)).filter(pl.col("gsis_id").is_not_null()))
    report = {(r["season"], r["week"], r["team"], r["gsis_id"]): (r["report_status"], r["report_primary_injury"])
              for r in inj.iter_rows(named=True)}
    reported = {(r["season"], r["week"], r["team"]) for r in inj.select("season", "week", "team").unique().iter_rows(named=True)}
    history = defaultdict(list)     # (season, team, player) -> [(week, status)] with a status
    for r in inj.filter(pl.col("report_status").is_not_null()).iter_rows(named=True):
        history[(r["season"], r["team"], r["gsis_id"])].append((r["week"], r["report_status"]))
    rw = read("rosters_weekly", columns=["season", "week", "team", "pfr_id", "status"]).with_columns(fix_team("team"))
    last_week = rw.group_by(["season", "team"]).agg(pl.col("week").max())
    latest = {(r["season"], r["team"], r["pfr_id"]): r["status"]
              for r in rw.join(last_week, on=["season", "team", "week"]).iter_rows(named=True)}
    rows = []
    for r in role.iter_rows(named=True):
        key = (r["season"], r["week"], r["team"])
        rep, why = report.get((*key, r["gsis_id"]), (None, None))
        rst = latest.get((r["season"], r["team"], r["pfr_player_id"]))
        prev = [s for w, s in history.get((r["season"], r["team"], r["gsis_id"]), []) if w < r["week"]]
        status, out = rep, False
        if rst is None or rst in DEPARTED:
            status, on = "No longer on roster", False
        else:
            on = True
            if rep in MISSES:
                out = True
            elif rst in RESERVE:
                status, out = "Injured reserve", True
            elif key not in reported and not r["played_last"] and prev and prev[-1] in MISSES:
                status, out = f"{prev[-1]} last week, no report yet", True
        rows.append({**r, "on_roster": on, "played": on and not out, "out": out,
                     "back": on and not out, "status": status, "injury": why})
    return pl.DataFrame(rows, schema_overrides=dict(role.schema) | {"status": pl.String, "injury": pl.String})


def injury_features(sched):
    snaps = read("snap_counts", columns=["game_id", "season", "week", "pfr_player_id", "position", "team",
                                         "offense_pct", "defense_pct"])
    snaps = (snaps.with_columns(fix_team("team"),
                                grp=pl.col("position").replace_strict(POS_GROUP, default=None),
                                share=pl.max_horizontal(pl.col("offense_pct").fill_null(0),
                                                        pl.col("defense_pct").fill_null(0)))
             .filter(pl.col("grp").is_not_null()))
    ids = read("players", columns=["gsis_id", "pfr_id"]).drop_nulls().unique("pfr_id")
    snaps = snaps.join(ids.rename({"pfr_id": "pfr_player_id"}), on="pfr_player_id", how="left")

    # every team's games in order (across seasons), to look back LOOKBACK games
    tg = pl.concat([
        sched.select("game_id", "season", "week", "gameday", "gametime", pl.col("home_team").alias("team")),
        sched.select("game_id", "season", "week", "gameday", "gametime", pl.col("away_team").alias("team")),
    ]).sort(["team", "gameday", "gametime"]).with_columns(seq=pl.int_range(pl.len()).over("team"))
    snaps = snaps.join(tg.select("game_id", "team", "seq"), on=["game_id", "team"], how="inner")

    # candidates: anyone who played for the team in its previous LOOKBACK games.
    # Injury weight w: the share of the team's current rating built from games he played. A rating
    # keeps (1 - K) of itself each game and CARRY across a season, so game j back weighs
    # K (1 - K)^(j - 1) CARRY^(seasons crossed). Out counts w (just hurt: ~1; out for months: ~0,
    # the ratings already know). A starter who plays splits the rest, 1 - w, into
    #   back = games he missed while already on the team (a real return), and
    #   new  = games before his first game for the team (rookie, signing, trade, promoted backup),
    # which are kept apart: a new starter usually means the old one left, a downgrade. Each is one
    # pooled count over all positions: per-tier return terms were noise (a full return is worth ~0).
    k_mem = 0.58 * K["pass"] + 0.42 * K["run"]
    season_of = tg.select("team", pl.col("seq").alias("target"), pl.col("season").alias("t_season"))

    def memory(df):
        return (df.with_columns(off=pl.int_ranges(1, LOOKBACK + 1)).explode("off")
                .with_columns(target=pl.col("seq") + pl.col("off"))
                .join(season_of, on=["team", "target"], how="inner")
                .with_columns(mw=k_mem * (1 - k_mem) ** (pl.col("off") - 1)
                              * CARRY ** (pl.col("t_season") - pl.col("season"))))
    prev = memory(snaps.select("team", "seq", "season", "pfr_player_id", "gsis_id", "grp", "share"))
    tm = (memory(snaps.select("team", "seq", "season").unique())
          .sort(["team", "target", "seq"], descending=[False, False, True])
          .with_columns(since=pl.col("mw").cum_sum().over(["team", "target"])))   # memory from game seq on
    den = tm.group_by(["team", "target"]).agg(den=pl.col("mw").sum())
    first = snaps.group_by(["team", "pfr_player_id"]).agg(first=pl.col("seq").min())
    role = (prev.group_by(["team", "target", "pfr_player_id"])
            .agg(pl.col("gsis_id").first(), pl.col("grp").last(), role=pl.col("share").mean(),
                 mem=pl.col("mw").sum(), played_last=(pl.col("off") == 1).any()))
    role = (role.join(den, on=["team", "target"], how="left")
            .join(first, on=["team", "pfr_player_id"], how="left")
            .join(tm.select("team", "target", pl.col("seq").alias("first"), "since"),
                  on=["team", "target", "first"], how="left")
            .with_columns(pl.col("since").fill_null(pl.col("den")))   # joined before the window
            .with_columns(w=(pl.col("mem") / pl.col("den")).clip(0, 1),
                          w_back=((pl.col("since") - pl.col("mem")) / pl.col("den")).clip(0, 1),
                          w_new=((pl.col("den") - pl.col("since")) / pl.col("den")).clip(0, 1))
            .drop("first", "since")
            .filter(pl.col("role") >= STARTER_SHARE).rename({"target": "seq"}))
    role = role.join(tg.select("team", "seq", "game_id", "season", "week"), on=["team", "seq"], how="inner")
    now = snaps.select("game_id", "team", "pfr_player_id", played=pl.col("share") > 0)
    role = role.join(now, on=["game_id", "team", "pfr_player_id"], how="left").with_columns(
        pl.col("played").fill_null(False))
    # team-games with snap data; without it (not played yet, or missing) who played is unknown
    has_snaps = pl.concat([
        snaps.select("game_id", "team").unique(),
        tg.filter(pl.col("game_id").is_in(sched.filter(pl.col("result").is_null())["game_id"].to_list()))
        .select("game_id", "team")]).unique().with_columns(has_snaps=pl.lit(True))

    # on the team's roster that week (so departed players don't count as out)
    rw = read("rosters_weekly", columns=["season", "week", "team", "pfr_id", "status"])
    rw = (rw.with_columns(fix_team("team")).filter(~pl.col("status").is_in(list(OFF_ROSTER)))
          .select("season", "week", "team", pl.col("pfr_id").alias("pfr_player_id")).unique()
          .with_columns(on_roster=pl.lit(True)))
    role = role.join(rw, on=["season", "week", "team", "pfr_player_id"], how="left").with_columns(
        pl.col("on_roster").fill_null(False))
    role = role.with_columns(
        out=~pl.col("played") & pl.col("on_roster"),
        back=pl.col("played"))   # weighted w_back / w_new below: the rating built without him
    # games not played yet: who misses it comes from the injury report and the latest roster
    upcoming = sched.filter(pl.col("result").is_null())["game_id"].to_list()
    # every upcoming game uses the starters and recent usage as of the team's next game (the
    # lookback for later games would otherwise count unplayed games as missed); only the week differs
    up = role.filter(pl.col("game_id").is_in(upcoming))
    nxt = up.group_by("team").agg(pl.col("seq").min().alias("first"))
    base = up.join(nxt, on="team").filter(pl.col("seq") == pl.col("first")).drop("first", "game_id", "season", "week", "seq")
    up_games = tg.filter(pl.col("game_id").is_in(upcoming)).select("game_id", "team", "season", "week", "seq")
    up = base.join(up_games, on="team", how="inner").select(role.columns)
    role = pl.concat([role.filter(~pl.col("game_id").is_in(upcoming)), upcoming_status(up)], how="diagonal_relaxed")

    # value and tier for tiered groups
    vals, prior = player_values()
    role = role.join(vals.rename({"player_id": "gsis_id"}), on=["gsis_id", "season", "week"], how="left")
    pri = [prior(r["gsis_id"], r["season"]) if r["gsis_id"] else (0.0, 0.0, 0.0)
           for r in role.select("gsis_id", "season").iter_rows(named=True)]
    role = role.with_columns(
        p_off=pl.Series([p[0] for p in pri]), p_rush=pl.Series([p[1] for p in pri]),
        p_g=pl.Series([p[2] for p in pri]))
    g_all = pl.col("g_std").fill_null(0) + pl.col("p_g")
    role = role.with_columns(value=pl.when(pl.col("grp") == "RUSH")
                             .then((pl.col("rush_std").fill_null(0) + pl.col("p_rush")) / (g_all + VALUE_K))
                             .otherwise((pl.col("off_std").fill_null(0) + pl.col("p_off")) / (g_all + VALUE_K)))
    role = role.with_columns(rank=pl.col("value").rank("ordinal", descending=True).over(["season", "week", "grp"]))
    tier = pl.lit(None, dtype=pl.String)
    for grp, (t1, t2) in TIERS.items():
        tier = (pl.when((pl.col("grp") == grp) & (pl.col("rank") <= t1)).then(pl.lit("1"))
                .when((pl.col("grp") == grp) & (pl.col("rank") <= t2)).then(pl.lit("2"))
                .when(pl.col("grp") == grp).then(pl.lit("3"))
                .otherwise(tier))
    role = role.with_columns(key=pl.when(tier.is_not_null()).then(pl.col("grp") + "_" + tier)
                             .otherwise(pl.col("grp")))

    keys = sorted(role["key"].unique().to_list())
    out = (role.filter(pl.col("out")).group_by(["game_id", "team", "key"]).agg(n=pl.col("w").sum())
           .pivot(on="key", index=["game_id", "team"], values="n"))
    back = (role.filter(pl.col("back")).group_by(["game_id", "team"])
            .agg(back_all=pl.col("w_back").sum(), new_all=pl.col("w_new").sum()))
    out = out.rename({k: f"out_{k}" for k in keys if k in out.columns})
    team_inj = (tg.select("game_id", "team").join(out, on=["game_id", "team"], how="left")
                .join(back, on=["game_id", "team"], how="left")
                .join(has_snaps, on=["game_id", "team"], how="left"))
    cols = [c for c in team_inj.columns if c.startswith(("out_", "back_", "new_"))]
    # zero where snaps exist and nobody was out; null where there are no snaps to tell
    team_inj = team_inj.with_columns(
        [pl.when(pl.col("has_snaps")).then(pl.col(c).fill_null(0)).otherwise(None).cast(pl.Float64).alias(c)
         for c in cols]
    ).drop("has_snaps")
    return team_inj, cols, role


def injury_report(sched, role):
    """Expected starters in games not yet played, with the status the model used (for the site)."""
    upcoming = sched.filter(pl.col("result").is_null())["game_id"].to_list()
    names = read("players", columns=["gsis_id", "display_name", "position"]).unique("gsis_id")
    return (role.filter(pl.col("game_id").is_in(upcoming), pl.col("on_roster"))
            .join(names, on="gsis_id", how="left")
            .select("game_id", "team", "gsis_id", pl.col("display_name").alias("name"), "position", "grp", "key",
                    "value", "rank", "role", "w", "w_back", "w_new", "status", "injury", "out", "back"))


# ---------------------------------------------------------------- assemble

_CACHE = {}   # inputs that don't depend on the tuned settings, kept between builds when tuning


def build(write=True, verbose=True):
    """Build the game table. With write=False it is only returned (used by the tuner in nfl/models.py,
    which changes K, CARRY, QB_K or SEASON_DECAY between calls)."""
    log = print if verbose else (lambda *a, **k: None)
    if not _CACHE:
        sched = load_schedule()
        team_inj, cols, role = injury_features(sched)
        _CACHE.update(sched=sched, tg=team_game_epa(), inj=(team_inj, cols), report=injury_report(sched, role),
                      ridge=schedule_ratings(sched))
    sched, tg = _CACHE["sched"], _CACHE["tg"]
    team_inj, inj_cols = _CACHE["inj"]
    log(f"schedule: {sched.height} games {sched['season'].min()}-{sched['season'].max()}; "
        f"{len(inj_cols)} injury columns")
    ratings = epa_ratings(sched, tg)
    qb, qb_level = qb_talent(sched)

    g = (sched.select(
            "game_id", "season", "week", "game_type", "gameday", "gametime", "home_team", "away_team",
            "home_score", "away_score", "result", "total", "overtime", "location", "div_game",
            "home_rest", "away_rest", "roof", "surface", "temp", "wind", "spread_line", "total_line",
            "home_moneyline", "away_moneyline", "home_qb_id", "away_qb_id", "home_qb_name", "away_qb_name")
         .join(ratings, on="game_id", how="left")
         .join(qb, on="game_id", how="left")
         .join(_CACHE["ridge"], on="game_id", how="left"))
    for side in ("home", "away"):
        g = g.join(team_inj.rename({c: f"{side}_{c}" for c in inj_cols} | {"team": f"{side}_team"}),
                   on=["game_id", f"{side}_team"], how="left")

    w_pass = 0.58   # rough league dropback share, to combine pass and run ratings into one number
    g = g.with_columns(
        home=(pl.col("location") != "Neutral").cast(pl.Int8),
        playoff=(pl.col("game_type") != "REG").cast(pl.Int8),
        div=pl.col("div_game").cast(pl.Int8),
        home_win=pl.when(pl.col("result") > 0).then(1.0).when(pl.col("result") < 0).then(0.0)
                 .when(pl.col("result") == 0).then(0.5).otherwise(None),
        off_diff=(w_pass * (pl.col("home_off_pass") - pl.col("away_off_pass"))
                  + (1 - w_pass) * (pl.col("home_off_run") - pl.col("away_off_run"))),
        def_diff=(w_pass * (pl.col("home_def_pass") - pl.col("away_def_pass"))
                  + (1 - w_pass) * (pl.col("home_def_run") - pl.col("away_def_run"))),
        rest_diff=pl.col("home_rest").clip(upper_bound=14) - pl.col("away_rest").clip(upper_bound=14),
        short_diff=(pl.col("home_rest") <= 5).cast(pl.Int8) - (pl.col("away_rest") <= 5).cast(pl.Int8),
        bye_diff=(pl.col("home_rest") >= 12).cast(pl.Int8) - (pl.col("away_rest") >= 12).cast(pl.Int8),
        qb_diff=pl.col("home_qb_talent") - pl.col("away_qb_talent"),
        qb_cpoe_diff=pl.col("home_qb_cpoe") - pl.col("away_qb_cpoe"),
        qb_press_diff=pl.col("home_qb_press_z") - pl.col("away_qb_press_z"),
        qb_yoe_diff=pl.col("home_qb_yoe").clip(upper_bound=10) - pl.col("away_qb_yoe").clip(upper_bound=10),
        qb_change_diff=pl.col("home_qb_vs_team") - pl.col("away_qb_vs_team"),
        **{f"{k}_diff": pl.col(f"home_{k}") - pl.col(f"away_{k}") for k in RIDGE},
        vegas_home_margin=pl.col("spread_line"),
    )
    g = g.with_columns([(pl.col(f"home_{c}") - pl.col(f"away_{c}")).alias(f"{c}_diff") for c in inj_cols])
    g = g.filter(pl.col("season") >= 2013).sort(["gameday", "gametime", "game_id"])
    if write:
        PROCESSED.mkdir(parents=True, exist_ok=True)
        g.write_parquet(PROCESSED / "games.parquet")
        log(f"saved {PROCESSED / 'games.parquet'}: {g.height} games, {g.width} columns")
        rep = _CACHE["report"]
        rep.write_parquet(PROCESSED / "injury_report.parquet")
        log(f"saved {PROCESSED / 'injury_report.parquet'}: {rep.height} expected starters in upcoming games, "
            f"{rep['out'].sum()} out (weighted {rep.filter(pl.col('out'))['w'].sum():.1f}), "
            f"returning weight {rep.filter(pl.col('back'))['w_back'].sum():.1f}, "
            f"new-to-team weight {rep.filter(pl.col('back'))['w_new'].sum():.1f}")
        hurt = hurt_qbs(sched, qb_level)
        hurt.write_parquet(PROCESSED / "hurt_qbs.parquet")
        log(f"saved {PROCESSED / 'hurt_qbs.parquet'}: {hurt.height} starting quarterbacks out")
    return g


if __name__ == "__main__":
    build()
