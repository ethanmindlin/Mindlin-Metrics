"""LAMAR's drive-level Monte Carlo: a full margin distribution for each game.

Each simulated game is played drive by drive (20,000 times by default):
  Stage A, every drive: where does it end before the red zone? Classes: reaches the red zone,
     long touchdown, field goal attempt, punt, turnover, defensive touchdown, turnover on downs,
     safety. A multinomial logistic regression on the drive's start (yard line), the offense's
     run and pass EPA ratings, the defense's, the QB, 4th-down aggressiveness, weather, and game
     state (trailing or leading late, two-minute drill).
  Stage B, drives that reach the red zone: touchdown, field goal attempt, turnover, or turnover on
     downs, from the team's red-zone TD rate and the defense's red-zone rate (both shrunk hard),
     the same ratings, aggressiveness and game state.
  Field goals: make probability by distance, roof, wind and cold.
  Each drive's length in seconds, the kick distance and the next drive's start come from a real
  drive with the same outcome and start, drawn at random; length is scaled by the offense's pace
  and by game state (hurry-up when trailing late, clock-killing when leading).
  Touchdowns: extra point, or a two-point try by the usual chart.
  Overtime: the rules in force for that season and game type (see ot_rules).

The simulated margins are then tilted (exponentially reweighted, which keeps every margin a whole
number, so 3s and 7s stay put) until their mean equals LAMAR's regression margin. The regression
sets the center; the simulation supplies the shape.

Walk-forward: the drive models for season s are fit on drives from 2016..s-1.

Usage:
    python -m nfl.simulate                  # backtest 2019 on -> results/nfl/sim_*.csv
    python -m nfl.simulate --game 2026_16_GB_CHI   # one game's distribution
"""
import argparse
import warnings
from collections import defaultdict

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from nfl.config import PROCESSED, ROOT
from nfl.features import FIRST_SEASON, fix_team, read

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

RESULTS = ROOT / "results" / "nfl"
FIT_FROM, TEST_FROM, HOLDOUT_FROM = 2016, 2019, 2023
N_SIMS = 20_000
POOL_SEASONS = 3          # recent seasons whose real drives supply lengths and next starts
RATE_DECAY = 0.8          # past-season weight for team red-zone, 4th-down and pace rates
SHRINK = {"rz": 40, "go": 30, "pace": 300}   # drives / decisions / plays of league average mixed in

# EOH: the clock runs out on the drive (kneel-downs, a two-minute drill that falls short)
A_CLASSES = ["RZ", "TD_LONG", "FGA", "PUNT", "TO", "OPPTD", "TOD", "SAF", "EOH"]
EOH_WINDOW, EOH_WINDOW_OT = 360, 120   # seconds left in the half (or OT period) when EOH is possible
B_CLASSES = ["TD", "FGA", "TO", "TOD"]
A_FEATS = ["off_pass", "off_run", "opp_def_pass", "opp_def_run", "qb", "aggr", "dome", "wind", "cold",
           "start", "start2", "trail_late", "lead_late", "two_min", "late_tied", "late_down3", "late_down8", "late_up8"]
B_FEATS = ["rz_off", "rz_def", "off_pass", "off_run", "opp_def_pass", "opp_def_run", "qb", "aggr",
           "dome", "wind", "cold", "trail_late", "lead_late", "two_min", "late_tied", "late_down3", "late_down8", "late_up8"]
# game state: field position, blowouts in the 4th quarter, the two-minute drill, and the score in the
# last 5 minutes and overtime (where walk-off and tying field goals make the 3-point margins)
STATE = ["start", "start2", "trail_late", "lead_late", "two_min", "late_tied", "late_down3", "late_down8", "late_up8"]
# Simulated drives run about 6% shorter than real ones (drawn lengths are not conditioned on game
# state), which adds ~0.4 drives a team-game; this scale was set on 2021 so drives per game match.
TIME_SCALE = 1.06
HURRY_FIT = 0.65  # set on 2021 so simulated points per game match
OT_PACE = 0.88   # real overtime drives (2017-2025) run 12% shorter than regulation drives
TALLY = None   # set to {} to count scoring events while simulating (diagnostics)
SCRIMMAGE = ["run", "pass", "punt", "field_goal", "qb_kneel", "qb_spike", "no_play"]


# ---------------------------------------------------------------- drives

def mmss(col):
    parts = pl.col(col).str.split(":")
    return parts.list.get(0, null_on_oob=True).cast(pl.Float64) * 60 + parts.list.get(1, null_on_oob=True).cast(pl.Float64)


def load_drives():
    """One row per drive (2012 on): start, furthest point, result, length, score and clock at the start."""
    pbp = read("pbp", columns=[
        "game_id", "season", "season_type", "week", "play_id", "posteam", "defteam", "fixed_drive",
        "fixed_drive_result", "play_type", "yardline_100", "drive_time_of_possession", "drive_play_count",
        "game_half", "half_seconds_remaining", "posteam_score", "defteam_score", "field_goal_attempt",
        "kick_distance", "down", "ydstogo"])
    pbp = pbp.filter(pl.col("posteam").is_not_null()).with_columns(fix_team("posteam"), fix_team("defteam"))
    scr = pbp.filter(pl.col("play_type").is_in(SCRIMMAGE), pl.col("yardline_100").is_not_null())
    d = (scr.sort("play_id").group_by(["game_id", "fixed_drive"], maintain_order=True)
         .agg(pl.col("season", "season_type", "week", "posteam", "defteam", "fixed_drive_result",
                     "game_half", "drive_play_count", "drive_time_of_possession").first(),
              start=pl.col("yardline_100").first(), furthest=pl.col("yardline_100").min(),
              half_secs=pl.col("half_seconds_remaining").first(),
              diff=(pl.col("posteam_score") - pl.col("defteam_score")).first(),
              fg_dist=pl.col("kick_distance").filter(pl.col("field_goal_attempt") == 1).last()))
    d = d.with_columns(secs=mmss("drive_time_of_possession")).sort(["game_id", "fixed_drive"])
    # the next drive's start (the other team's, after kickoff, punt or turnover), same half only
    d = d.with_columns(
        next_start=pl.col("start").shift(-1).over("game_id"),
        next_half=pl.col("game_half").shift(-1).over("game_id"))
    d = d.with_columns(next_start=pl.when(pl.col("next_half") == pl.col("game_half"))
                       .then(pl.col("next_start")).otherwise(None))
    res = pl.col("fixed_drive_result")
    rz = pl.col("furthest") <= 20
    d = d.with_columns(
        a=pl.when(res == "End of half").then(pl.lit("EOH"))
        .when(rz & (res != "Safety")).then(pl.lit("RZ"))
        .when(res == "Touchdown").then(pl.lit("TD_LONG"))
        .when(res.is_in(["Field goal", "Missed field goal"])).then(pl.lit("FGA"))
        .when(res == "Punt").then(pl.lit("PUNT"))
        .when(res == "Turnover").then(pl.lit("TO"))
        .when(res == "Opp touchdown").then(pl.lit("OPPTD"))
        .when(res == "Turnover on downs").then(pl.lit("TOD"))
        .when(res == "Safety").then(pl.lit("SAF")),
        b=pl.when(~rz | (res == "End of half")).then(None)
        .when(res == "Touchdown").then(pl.lit("TD"))
        .when(res.is_in(["Field goal", "Missed field goal"])).then(pl.lit("FGA"))
        .when(res.is_in(["Turnover", "Opp touchdown"])).then(pl.lit("TO"))
        .otherwise(pl.lit("TOD")),
        q4=(pl.col("game_half") == "Half2") & (pl.col("half_secs") <= 900),
        late=((pl.col("game_half") == "Half2") & (pl.col("half_secs") <= 300)) | (pl.col("game_half") == "Overtime"),
    )
    return d.with_columns(
        trail_late=(pl.col("q4") & (pl.col("diff") <= -9)).cast(pl.Float64),
        lead_late=(pl.col("q4") & (pl.col("diff") >= 9)).cast(pl.Float64),
        two_min=(pl.col("half_secs") <= 120).cast(pl.Float64),
        late_tied=(pl.col("late") & (pl.col("diff") == 0)).cast(pl.Float64),
        late_down3=(pl.col("late") & pl.col("diff").is_between(-3, -1)).cast(pl.Float64),
        late_down8=(pl.col("late") & pl.col("diff").is_between(-8, -4)).cast(pl.Float64),
        late_up8=(pl.col("late") & pl.col("diff").is_between(1, 8)).cast(pl.Float64),
        start2=(pl.col("start") / 100) ** 2,
        sbin=(pl.col("start") // 10).clip(0, 9).cast(pl.Int32))


# ---------------------------------------------------------------- team rates (pre-game)

def team_rates(sched, drives):
    """Per (game_id, team), from games before it: red-zone TD rate on offense and allowed on defense,
    4th-down go rate in the decision zone, and seconds per play. Past seasons weigh RATE_DECAY^years."""
    pbp = read("pbp", columns=["game_id", "posteam", "down", "ydstogo", "yardline_100", "play_type",
                               "half_seconds_remaining"])
    dec = (pbp.filter(pl.col("down") == 4, pl.col("ydstogo") <= 4, pl.col("yardline_100") <= 60,
                      pl.col("half_seconds_remaining") > 120, pl.col("posteam").is_not_null())
           .with_columns(fix_team("posteam"), go=pl.col("play_type").is_in(["run", "pass"]))
           .group_by(["game_id", "posteam"]).agg(n_dec=pl.len(), n_go=pl.col("go").sum()))
    rz = drives.filter(pl.col("b").is_not_null())
    off = rz.group_by(["game_id", "posteam"]).agg(n_rz=pl.len(), td_rz=(pl.col("b") == "TD").sum())
    dfn = rz.group_by(["game_id", "defteam"]).agg(n_rzd=pl.len(), td_rzd=(pl.col("b") == "TD").sum())
    pace = (drives.filter(pl.col("two_min") == 0, pl.col("secs").is_not_null(), pl.col("drive_play_count") > 0)
            .group_by(["game_id", "posteam"]).agg(secs=pl.col("secs").sum(), plays=pl.col("drive_play_count").sum()))
    stats = defaultdict(dict)
    for df, key in ((dec, "posteam"), (off, "posteam"), (dfn, "defteam"), (pace, "posteam")):
        for r in df.iter_rows(named=True):
            stats[(r["game_id"], r[key])].update({k: v for k, v in r.items() if k not in ("game_id", key)})
    fields = ["n_dec", "n_go", "n_rz", "td_rz", "n_rzd", "td_rzd", "secs", "plays"]
    lg = {f: sum(s.get(f, 0) for s in stats.values()) for f in fields}
    league = {"rz": lg["td_rz"] / lg["n_rz"], "go": lg["n_go"] / lg["n_dec"], "pace": lg["secs"] / lg["plays"]}

    acc, prior, season_of = defaultdict(lambda: dict.fromkeys(fields, 0.0)), {}, {}
    rows = []
    for g in sched.sort(["gameday", "gametime"]).iter_rows(named=True):
        for team in (g["home_team"], g["away_team"]):
            if season_of.get(team) != g["season"]:      # new season: fold this one into the prior
                p = prior.get(team, dict.fromkeys(fields, 0.0))
                cur = acc[team]
                prior[team] = {f: RATE_DECAY * (p[f] + cur[f]) for f in fields} if team in season_of else p
                acc[team] = dict.fromkeys(fields, 0.0)
                season_of[team] = g["season"]
            t = {f: prior[team][f] + acc[team][f] for f in fields}
            rows.append({
                "game_id": g["game_id"], "team": team,
                "rz_off": (t["td_rz"] + SHRINK["rz"] * league["rz"]) / (t["n_rz"] + SHRINK["rz"]),
                "rz_def": (t["td_rzd"] + SHRINK["rz"] * league["rz"]) / (t["n_rzd"] + SHRINK["rz"]),
                "aggr": (t["n_go"] + SHRINK["go"] * league["go"]) / (t["n_dec"] + SHRINK["go"]),
                "pace": (t["secs"] + SHRINK["pace"] * league["pace"]) / (t["plays"] + SHRINK["pace"]) / league["pace"],
            })
        for team in (g["home_team"], g["away_team"]):
            for f, v in stats.get((g["game_id"], team), {}).items():
                acc[team][f] += v
    return pl.DataFrame(rows), league


def drive_covariates(drives, games, rates):
    """Attach the offense's and defense's pre-game ratings and rates to each drive."""
    side = []
    for s, o in (("home", "away"), ("away", "home")):
        side.append(games.select(
            "game_id", pl.col(f"{s}_team").alias("posteam"),
            pl.col(f"{s}_off_pass").alias("off_pass"), pl.col(f"{s}_off_run").alias("off_run"),
            pl.col(f"{o}_def_pass").alias("opp_def_pass"), pl.col(f"{o}_def_run").alias("opp_def_run"),
            pl.col(f"{s}_qb_talent").alias("qb"),
            dome=pl.col("roof").is_in(["dome", "closed"]).cast(pl.Float64),
            wind=pl.when(pl.col("roof").is_in(["dome", "closed"])).then(0.0)
                 .otherwise(pl.col("wind").fill_null(8).cast(pl.Float64)),
            cold=(pl.col("temp").fill_null(60) < 40).cast(pl.Float64)))
    cov = pl.concat(side)
    r = rates.rename({"team": "posteam"})
    rd = rates.select("game_id", pl.col("team").alias("defteam"), pl.col("rz_def").alias("rz_def_opp"))
    return (drives.join(cov, on=["game_id", "posteam"], how="inner")
            .join(r.drop("rz_def"), on=["game_id", "posteam"], how="left")
            .join(rd, on=["game_id", "defteam"], how="left")
            .rename({"rz_def_opp": "rz_def"}))


# ---------------------------------------------------------------- fitted drive models

class DriveModels:
    """Stage A and B multinomial models, the field goal model and the real-drive pools for one season."""

    def __init__(self, drives, season):
        tr = drives.filter(pl.col("season").is_between(FIT_FROM, season - 1)).drop_nulls(
            ["off_pass", "qb", "aggr", "rz_off", "rz_def"])
        self.A = self._fit(tr.filter(pl.col("a").is_not_null()), A_FEATS, "a", A_CLASSES)
        self.B = self._fit(tr.filter(pl.col("b").is_not_null()), B_FEATS, "b", B_CLASSES)
        fg = tr.filter(pl.col("fg_dist").is_not_null())
        made = fg["fixed_drive_result"] == "Field goal"
        Xf = self._fg_x(fg["fg_dist"].to_numpy(), fg["dome"].to_numpy(), fg["wind"].to_numpy(), fg["cold"].to_numpy())
        self.fg = LogisticRegression(C=10.0, max_iter=2000).fit(Xf, made.to_numpy())
        recent = drives.filter(pl.col("season").is_between(season - POOL_SEASONS, season - 1),
                               pl.col("secs").is_not_null())
        self.pools = {}
        for key, col in (("a", A_CLASSES), ("b", B_CLASSES)):
            for cls in col:
                sub = recent.filter(pl.col(key) == cls)
                for sb in range(10):
                    p = sub.filter(pl.col("sbin") == sb)
                    if p.height < 30:   # thin: widen to neighbouring start bins
                        p = sub.filter((pl.col("sbin") - sb).abs() <= 2)
                    if p.height == 0:
                        p = sub
                    self.pools[(key, cls, sb)] = (
                        p["secs"].to_numpy().astype(float),
                        p["fg_dist"].fill_null(0).to_numpy().astype(float),
                        p["next_start"].fill_null(75).to_numpy().astype(float))
        # two-minute drives keep their own lengths (hurry-up, timeouts, spikes), by thirds of the field
        two = recent.filter(pl.col("two_min") == 1)
        for key, col in (("a", A_CLASSES), ("b", B_CLASSES)):
            for cls in col:
                sub = two.filter(pl.col(key) == cls)
                for third in range(3):
                    p = sub.filter((pl.col("sbin") // 4).clip(0, 2) == third)
                    if p.height < 30:
                        p = sub
                    if p.height < 30:   # too few: use the ordinary drives, sped up in simulate_game
                        continue
                    self.pools[(key, cls, "2m", third)] = (
                        p["secs"].to_numpy().astype(float),
                        p["fg_dist"].fill_null(0).to_numpy().astype(float),
                        p["next_start"].fill_null(75).to_numpy().astype(float))
        ko = recent.filter(pl.col("a").is_in(["RZ", "TD_LONG", "FGA"]), pl.col("next_start").is_not_null())
        self.kickoff = ko["next_start"].to_numpy().astype(float)
        self.xp = 0.94

    @staticmethod
    def _fg_x(dist, dome, wind, cold):
        dist = np.asarray(dist, float)
        return np.column_stack([dist, (dist / 10) ** 2, dome, wind * (1 - dome), cold])

    @staticmethod
    def _fit(df, feats, label, classes):
        Xm = df.select(feats).fill_null(0).to_numpy().astype(float)
        mu, sd = Xm.mean(0), Xm.std(0) + 1e-9
        y = df[label].to_numpy()
        m = LogisticRegression(C=1.0, max_iter=3000).fit((Xm - mu) / sd, y)
        order = [list(m.classes_).index(c) for c in classes]
        return {"feats": feats, "mu": mu, "sd": sd, "coef": m.coef_[order], "b": m.intercept_[order],
                "classes": classes}

    def fg_prob(self, dist, dome, wind, cold):
        X = self._fg_x(dist, np.full(len(dist), dome), np.full(len(dist), wind), np.full(len(dist), cold))
        return self.fg.predict_proba(X)[:, 1]


def ot_rules(season, game_type):
    """(period seconds, both teams possess, ties allowed) for that season and game type."""
    if game_type != "REG":
        return 900, season >= 2022, False
    return (600 if season >= 2017 else 900), season >= 2025, True


# ---------------------------------------------------------------- the simulator

def two_point_try(diff_after_td, late):
    """Go for two by the usual chart: trailing by 2, 5, 9, 12 or 16, or leading by 1 or 5 (second half)."""
    chart = np.isin(diff_after_td, [-2, -5, -9, -12, -16, 1, 5])
    return chart & late


def simulate_game(m, side_cov, season, game_type, n=N_SIMS, rng=None):
    """Simulate one game n times. side_cov[s] holds the offense covariates when side s (0 home,
    1 away) has the ball. Returns home and away points."""
    rng = rng or np.random.default_rng()
    A, B = m.A, m.B

    def const_part(model, cov):
        feats = model["feats"]
        x = np.array([0.0 if f in STATE else (cov.get(f) if cov.get(f) is not None else 0.0) for f in feats])
        z = (x - model["mu"]) / model["sd"]
        z[[feats.index(f) for f in STATE if f in feats]] = 0.0
        return model["coef"] @ z + model["b"]

    constA = [const_part(A, side_cov[s]) for s in (0, 1)]
    constB = [const_part(B, side_cov[s]) for s in (0, 1)]
    idxA = [A["feats"].index(f) for f in STATE]
    idxB = [B["feats"].index(f) for f in STATE if f in B["feats"]]
    stB = [f for f in STATE if f in B["feats"]]
    pace = np.array([side_cov[0].get("pace", 1.0), side_cov[1].get("pace", 1.0)])
    weather = (side_cov[0]["dome"], side_cov[0]["wind"], side_cov[0]["cold"])

    def sample(probs):
        u = rng.random(len(probs))[:, None]
        return (probs.cumsum(1) < u).sum(1).clip(0, probs.shape[1] - 1)

    def softmax(eta):
        eta = eta - eta.max(1, keepdims=True)
        e = np.exp(eta)
        return e / e.sum(1, keepdims=True)

    def draw(pool_key, cls_names, cls_idx, sbin, tm):
        """Real drives' length, kick distance and next start; tm marks two-minute drives. Also
        returns which drives came from the two-minute pools (their pace is already real)."""
        secs, fgd, nxt = (np.empty(len(cls_idx)) for _ in range(3))
        used2 = np.zeros(len(cls_idx), bool)
        third = np.clip(sbin // 4, 0, 2)
        for ci, cname in enumerate(cls_names):
            for two in (False, True):
                for sb in np.unique(sbin[(cls_idx == ci) & (tm == two)]):
                    sel = (cls_idx == ci) & (sbin == sb) & (tm == two)
                    p = m.pools.get((pool_key, cname, "2m", int(third[sel][0]))) if two else None
                    if two and p is not None and not np.all(third[sel] == third[sel][0]):
                        p = None
                    if p is None:
                        p = m.pools[(pool_key, cname, int(sb))]
                    else:
                        used2[sel] = True
                    j = rng.integers(0, len(p[0]), sel.sum())
                    secs[sel], fgd[sel], nxt[sel] = p[0][j], p[1][j], p[2][j]
        return secs, fgd, nxt, used2

    def drive(off, start, diff, half_secs, late_ok, ot=False):
        """One drive for each active sim. Returns points to offense, points to defense, seconds used,
        next start, whether possession changes."""
        k = len(off)
        q4 = late_ok & (half_secs <= 900)
        st = {"start": start, "start2": (start / 100) ** 2,
              "trail_late": (q4 & (diff <= -9)).astype(float), "lead_late": (q4 & (diff >= 9)).astype(float),
              "two_min": (half_secs <= 120).astype(float)}
        late = (late_ok & (half_secs <= 300)) | ot
        st |= {"late_tied": (late & (diff == 0)).astype(float),
               "late_down3": (late & (diff >= -3) & (diff <= -1)).astype(float),
               "late_down8": (late & (diff >= -8) & (diff <= -4)).astype(float),
               "late_up8": (late & (diff >= 1) & (diff <= 8)).astype(float)}
        zs = np.column_stack([(st[f] - A["mu"][i]) / A["sd"][i] for f, i in zip(STATE, idxA)])
        etaA = np.where(off[:, None] == 0, constA[0], constA[1]) + zs @ A["coef"][:, idxA].T
        pa = softmax(etaA)
        pa[:, 8] *= half_secs <= (EOH_WINDOW_OT if ot else EOH_WINDOW)
        a = sample(pa / pa.sum(1, keepdims=True))
        sbin = np.clip(start // 10, 0, 9).astype(int)
        tm = st["two_min"] > 0
        secs, fgd, nxt, real2 = draw("a", A_CLASSES, a, sbin, tm)
        rz = a == 0
        if rz.any():
            zb = np.column_stack([(st[f][rz] - B["mu"][i]) / B["sd"][i] for f, i in zip(stB, idxB)])
            etaB = np.where(off[rz, None] == 0, constB[0], constB[1]) + zb @ B["coef"][:, idxB].T
            b = sample(softmax(etaB))
            s2, f2, n2, r2 = draw("b", B_CLASSES, b, sbin[rz], tm[rz])
            secs[rz], fgd[rz], nxt[rz], real2[rz] = s2, f2, n2, r2
        else:
            b = np.zeros(0, int)
        td = np.zeros(k, bool); fga = np.zeros(k, bool); opptd = np.zeros(k, bool); saf = np.zeros(k, bool)
        td[a == 1] = True; fga[a == 2] = True; opptd[a == 5] = True; saf[a == 7] = True
        ridx = np.flatnonzero(rz)
        td[ridx[b == 0]] = True; fga[ridx[b == 1]] = True
        # time: pace and game state; the clock can end the half first
        hurry = (st["trail_late"] + st["late_down3"] + st["late_down8"]) > 0
        milk = (st["lead_late"] + st["late_up8"]) > 0
        mult = np.where(real2, 1.0, (OT_PACE if ot else TIME_SCALE) * pace[off] * np.where(tm, 0.6, np.where(hurry, 0.8, np.where(milk, 1.15, 1.0))))
        secs = secs * mult
        secs[a == 8] = half_secs[a == 8] + 1   # EOH: runs out the clock
        out_of_time = secs > half_secs
        made = np.zeros(k, bool)
        if fga.any():
            fi = np.flatnonzero(fga)
            made[fi] = rng.random(len(fi)) < m.fg_prob(np.clip(fgd[fi], 18, 70), *weather)
        # short of time, a scoring drive goes hurry-up: it still scores if it fits at HURRY_FIT of its
        # drawn length (finishing as the half ends); a field goal can still be tried as time expires
        hurried = out_of_time & (td | fga) & (secs * HURRY_FIT <= half_secs)
        cut = out_of_time & ~hurried & ~(fga & (half_secs >= 8))
        td &= ~cut; made &= ~cut; opptd &= ~cut; saf &= ~cut
        if TALLY is not None:   # diagnostics: scoring events per drive
            for k_, v_ in (("drives", k), ("td", td.sum()), ("fga", (fga & ~cut).sum()), ("fg", made.sum()),
                           ("opptd", opptd.sum()), ("cut", cut.sum()), ("eoh", (a == 8).sum()),
                           ("cut_score", (cut & (a != 8) & ((a == 0) | (a == 1) | (a == 2))).sum()),
                           ("secs_full", np.minimum(secs, half_secs)[~out_of_time].sum()), ("n_full", (~out_of_time).sum()),
                           ("hurry", (hurry & ~real2).sum()), ("milk", (milk & ~real2).sum()), ("tm", (tm & ~real2).sum())):
                TALLY[k_] = TALLY.get(k_, 0) + int(v_)
        pts_off = np.where(td, 6, 0) + np.where(made, 3, 0)
        pts_def = np.where(opptd, 6, 0) + np.where(saf, 2, 0)
        return pts_off, pts_def, td, opptd, saf, np.minimum(secs, half_secs), nxt, cut

    def try_after(scored_td, diff_after, late, pts):
        go2 = scored_td & two_point_try(diff_after, late)
        kick = scored_td & ~go2
        return pts + np.where(go2 & (rng.random(len(pts)) < 0.48), 2, 0) + np.where(kick & (rng.random(len(pts)) < m.xp), 1, 0)

    score = np.zeros((2, n))
    first_recv = (rng.random(n) < 0.5).astype(int)
    for half in (1, 2):
        poss = first_recv if half == 1 else 1 - first_recv
        start = rng.choice(m.kickoff, n)
        secs_left = np.full(n, 1800.0)
        active = np.ones(n, bool)
        while active.any():
            i = np.flatnonzero(active)
            off = poss[i]
            diff = score[off, i] - score[1 - off, i]
            po, pd, td, otd, sf, used, nxt, cut = drive(off, start[i], diff, secs_left[i], half == 2)
            late = (half == 2) & (secs_left[i] <= 1800)
            po = try_after(td, diff + 6, late, po)
            pd = try_after(otd, -(diff) + 6, late, pd)
            score[off, i] += po
            score[1 - off, i] += pd
            secs_left[i] -= used
            # possession: other team after anything but a defensive TD (they kick back to the offense)
            new_poss = np.where(otd, off, 1 - off)
            poss[i] = new_poss
            start[i] = np.where(otd, rng.choice(m.kickoff, len(i)), nxt)
            active[i] = (secs_left[i] > 0) & ~cut

    # overtime
    period, both, ties = ot_rules(season, game_type)
    tied = score[0] == score[1]
    if tied.any():
        i0 = np.flatnonzero(tied)
        k = len(i0)
        s = np.zeros((2, k))
        poss = (rng.random(k) < 0.5).astype(int)
        had = np.zeros((2, k), bool)
        n_drives = np.zeros(k, int)
        secs_left = np.full(k, float(period))
        done = np.zeros(k, bool)
        start = rng.choice(m.kickoff, k)
        periods = np.ones(k, int)
        for _ in range(40):
            live = ~done
            if not live.any():
                break
            j = np.flatnonzero(live)
            off = poss[j]
            diff = s[off, j] - s[1 - off, j]
            po, pd, td, otd, sf, used, nxt, cut = drive(off, start[j], diff, secs_left[j], False, ot=True)
            po = try_after(td, diff + 6, np.zeros(len(j), bool), po)
            s[off, j] += po
            s[1 - off, j] += pd
            had[off, j] = True
            n_drives[j] += 1
            secs_left[j] -= used
            def_score = otd | sf
            if both:
                end = def_score | (had[0, j] & had[1, j] & (s[0, j] != s[1, j]))
            else:
                end = def_score | (td & (n_drives[j] == 1)) | ((n_drives[j] >= 2) & (s[0, j] != s[1, j]))
            out = (secs_left[j] <= 0) | cut
            if ties:
                end |= out
            else:   # playoffs: another period
                more = out & ~end
                secs_left[j[more]] = period
                periods[j[more]] += 1
            done[j] = end
            poss[j] = np.where(otd, off, 1 - off)
            start[j] = np.where(otd, rng.choice(m.kickoff, len(j)), nxt)
        score[:, i0] += s
    return score[0], score[1]


# ---------------------------------------------------------------- centering and scoring

def tilt(margins, target):
    """Weights w ~ exp(lam * margin) whose weighted mean margin equals target."""
    m = margins.astype(float)
    lam = 0.0
    for _ in range(50):
        z = lam * (m - m.mean())
        w = np.exp(z - z.max())
        w /= w.sum()
        mean = w @ m
        var = w @ (m - mean) ** 2
        if abs(mean - target) < 1e-4 or var <= 0:
            break
        lam += np.clip((target - mean) / var, -0.05, 0.05)
    return w


def side_covariates(row, rates_by):
    cov = []
    for s, o in (("home", "away"), ("away", "home")):
        r = rates_by.get((row["game_id"], row[f"{s}_team"]), {})
        ro = rates_by.get((row["game_id"], row[f"{o}_team"]), {})
        dome = 1.0 if row["roof"] in ("dome", "closed") else 0.0
        cov.append({
            "off_pass": row[f"{s}_off_pass"], "off_run": row[f"{s}_off_run"],
            "opp_def_pass": row[f"{o}_def_pass"], "opp_def_run": row[f"{o}_def_run"],
            "qb": row[f"{s}_qb_talent"], "aggr": r.get("aggr"), "pace": r.get("pace", 1.0),
            "rz_off": r.get("rz_off"), "rz_def": ro.get("rz_def"),
            "dome": dome, "wind": 0.0 if dome else float(row["wind"] if row["wind"] is not None else 8),
            "cold": float((row["temp"] if row["temp"] is not None else 60) < 40)})
    return cov


def prepare():
    games = pl.read_parquet(PROCESSED / "games.parquet")
    sched = read("schedules").filter(pl.col("season") >= FIRST_SEASON).with_columns(
        fix_team("home_team"), fix_team("away_team"))
    drives = load_drives()
    rates, league = team_rates(sched, drives)
    dcov = drive_covariates(drives, games, rates)
    rates_by = {(r["game_id"], r["team"]): r for r in rates.iter_rows(named=True)}
    return games, dcov, rates_by


def backtest(n=N_SIMS, seed=7):
    games, dcov, rates_by = prepare()
    oos = pl.read_csv(RESULTS / "oos_predictions.csv", schema_overrides={"game_id": pl.String})
    finals = dict(zip(oos["game_id"], oos["final"]))
    rng = np.random.default_rng(seed)
    rows = []
    for season in range(TEST_FROM, games["season"].max() + 1):
        m = DriveModels(dcov, season)
        test = games.filter(pl.col("season") == season, pl.col("result").is_not_null())
        for row in test.iter_rows(named=True):
            cov = side_covariates(row, rates_by)
            h, a = simulate_game(m, cov, season, row["game_type"], n, rng)
            mg = (h - a).astype(int)
            target = finals.get(row["game_id"])
            w = tilt(mg, target) if target is not None else np.full(n, 1 / n)
            y = row["result"]
            p_raw = float(np.mean(mg > 0) + 0.5 * np.mean(mg == 0))
            p_tilt = float(w[mg > 0].sum() + 0.5 * w[mg == 0].sum())
            rows.append({
                "game_id": row["game_id"], "season": season, "result": y, "home_win": row["home_win"],
                "final": target, "sim_mean": float(mg.mean()), "sim_sd": float(mg.std()),
                "sim_total": float((h + a).mean()), "total": row["total"], "total_line": row["total_line"],
                "p_sim_raw": p_raw, "p_sim": p_tilt,
                "p_exact": float(w[mg == y].sum()),           # probability put on the exact final margin
                "p_abs3": float(w[np.abs(mg) == 3].sum()), "p_abs7": float(w[np.abs(mg) == 7].sum()),
                "p_tie": float(w[mg == 0].sum()),
                "p_cover": float(w[mg + row["spread_line"] * -1 > 0].sum()) if row["spread_line"] is not None else None,
            })
        print(f"  {season}: {test.height} games", flush=True)
    return pl.DataFrame(rows, infer_schema_length=None)


BLEND_DEFAULT = 0.5   # logit weight for a season with no earlier backtest seasons


def blend_weight(d, season):
    """Logit share of the win probability for `season`: the weight (0 to 1 in steps of 0.05) with the lowest
    log loss of w * p_logit + (1 - w) * p_sim over every backtest season before it."""
    prior = d.filter(pl.col("season") < season)
    if prior.height == 0:
        return BLEND_DEFAULT
    y, pl_, ps = (prior[c].to_numpy().astype(float) for c in ("home_win", "p_logit", "p_sim"))

    def loss(w):
        p = np.clip(w * pl_ + (1 - w) * ps, 1e-6, 1 - 1e-6)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return float(min(np.round(np.linspace(0, 1, 21), 2), key=loss))


def blend_weights(d):
    """season -> walk-forward logit weight, for every backtest season and the next one."""
    seasons = sorted(set(d["season"].to_list()))
    return {s: blend_weight(d, s) for s in seasons + [seasons[-1] + 1]}


def report(sim):
    oos = pl.read_csv(RESULTS / "oos_predictions.csv", schema_overrides={"game_id": pl.String})
    d = sim.join(oos.select("game_id", "p_logit", "p_normal", "p_vegas", "sd"), on="game_id", how="left")
    y = d["home_win"].to_numpy()

    def ll(p):
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    # discrete normal around LAMAR's margin, for the exact-margin comparison
    from math import erf, sqrt

    def ncdf(x):
        return 0.5 * (1 + erf(x / sqrt(2)))
    p_norm_exact = [ncdf((r - f + 0.5) / s) - ncdf((r - f - 0.5) / s)
                    for r, f, s in zip(d["result"], d["final"], d["sd"])]
    # walk-forward blend: each season's logit weight is chosen on all earlier seasons
    wts = blend_weights(d)
    d = d.with_columns(w_logit=pl.col("season").replace_strict(wts, default=None))
    d = d.with_columns(p_blend=pl.col("w_logit") * pl.col("p_logit") + (1 - pl.col("w_logit")) * pl.col("p_sim"))
    best_w = wts.get(int(d["season"].max()) + 1, BLEND_DEFAULT)
    res = d["result"].to_numpy()
    out = {
        "games": d.height,
        "logloss_sim_raw": ll(d["p_sim_raw"]), "logloss_sim": ll(d["p_sim"]), "logloss_logit": ll(d["p_logit"]),
        "logloss_normal": ll(d["p_normal"]), "logloss_blend": ll(d["p_blend"]),
        "w_logit_by_season": {s: round(w, 2) for s, w in sorted(wts.items()) if s in set(d["season"].to_list())},
        "logloss_vegas": ll(d["p_vegas"].fill_null(0.5)),
        "rmse_sim_raw_mean": float(np.sqrt(np.mean((res - d["sim_mean"].to_numpy()) ** 2))),
        "exact_margin_loglik_sim": float(np.mean(np.log(np.clip(d["p_exact"].to_numpy(), 1e-6, 1)))),
        "exact_margin_loglik_normal": float(np.mean(np.log(np.clip(np.array(p_norm_exact), 1e-6, 1)))),
        "pred_abs3": float(d["p_abs3"].mean()), "actual_abs3": float(np.mean(np.abs(res) == 3)),
        "pred_abs7": float(d["p_abs7"].mean()), "actual_abs7": float(np.mean(np.abs(res) == 7)),
        "pred_tie": float(d["p_tie"].mean()), "actual_tie": float(np.mean(res == 0)),
        "sim_sd_mean": float(d["sim_sd"].mean()),
        "sim_total_mean": float(d["sim_total"].mean()), "actual_total_mean": float(d["total"].mean()),
    }
    return d, best_w, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", help="simulate one game id and print its margin distribution")
    ap.add_argument("--sims", type=int, default=N_SIMS)
    ap.add_argument("--from-csv", action="store_true", help="report from results/nfl/sim_backtest.csv")
    args = ap.parse_args()
    if args.game:
        games, dcov, rates_by = prepare()
        row = games.filter(pl.col("game_id") == args.game).row(0, named=True)
        m = DriveModels(dcov, row["season"])
        h, a = simulate_game(m, side_covariates(row, rates_by), row["season"], row["game_type"], args.sims)
        mg = (h - a).astype(int)
        vals, cnt = np.unique(mg, return_counts=True)
        print(f"{row['away_team']} @ {row['home_team']}: mean margin {mg.mean():+.1f}, home win "
              f"{np.mean(mg > 0) + 0.5 * np.mean(mg == 0):.1%}, mean total {(h + a).mean():.1f}")
        for v, c in zip(vals, cnt):
            if c / len(mg) >= 0.01:
                print(f"  {v:+4d} {c / len(mg):6.1%} " + "#" * int(200 * c / len(mg)))
        return
    if args.from_csv:   # re-report the saved backtest (e.g. after changing the blend), no new simulations
        sim = pl.read_csv(RESULTS / "sim_backtest.csv").drop("p_logit", "p_normal", "p_vegas", "sd", "p_blend",
                                                              "w_logit", strict=False)
    else:
        sim = backtest(args.sims)
    d, w, summary = report(sim)
    RESULTS.mkdir(parents=True, exist_ok=True)
    d.write_csv(RESULTS / "sim_backtest.csv")
    y = d["home_win"].to_numpy()
    for part, f in (("2019-2022 (tuning)", pl.col("season") < HOLDOUT_FROM),
                    ("2023+ (holdout)", pl.col("season") >= HOLDOUT_FROM)):
        _, _, s = report(sim.filter(f))
        sub = d.filter(f)
        s["logloss_blend"] = float(-np.mean(sub["home_win"].to_numpy() * np.log(sub["p_blend"].to_numpy()) + (1 - sub["home_win"].to_numpy()) * np.log(1 - sub["p_blend"].to_numpy())))   # full-run weights
        s.pop("w_logit_by_season")
        print(part, {k: round(v, 4) for k, v in s.items()})
    print("all", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()})
    print(f"logit weight for next season: {w:.2f} ({len(y)} games)")


if __name__ == "__main__":
    main()
