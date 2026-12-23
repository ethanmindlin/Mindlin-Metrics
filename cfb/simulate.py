"""Fits BURROW's drive-by-drive Monte Carlo and backtests it (the method of nfl/simulate.py; the simulator itself is
app/cfb_sim.py, which the site also runs).

Walk-forward: the drive models for season s are fit on drives from FIT_FROM..s-1. The simulated margins are tilted until their
mean equals the regression's margin: the regression sets the center, the simulation the shape. The win probability
blends the logistic regression with the simulation, at the weight that did best in the seasons before.

Usage:
    python -m cfb.simulate            # backtest 2019 on -> results/cfb/sim_backtest.csv
"""
import argparse
import multiprocessing
import os
import sys
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from cfb.config import PROCESSED, RAW, RESULTS, ROOT

sys.path.insert(0, str(ROOT / "app"))
import cfb_sim as C  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

FIT_FROM, TEST_FROM, HOLDOUT_FROM = 2016, 2019, 2023
FIT_YEARS = 5                 # drive models use this many seasons before the one simulated
POOL_SEASONS, POOL_MAX = 3, 300
RATE_DECAY = 0.6
SHRINK = {"rz": 40, "go": 30, "pace": 300}
TIME_SCALE, HURRY = 1.04, 0.65        # set so simulated points per game match 2021-2022
N_BACKTEST = 1000
BLEND_DEFAULT = 0.5
RESULT = {"TD": ["Rushing Touchdown", "Passing Touchdown", "Fumble Recovery (Own) Touchdown"],
          "FGA": ["Field Goal Good", "Field Goal Missed", "Blocked Field Goal"], "PUNT": ["Punt", "Blocked Punt"],
          "TO": ["Interception Return", "Fumble", "Fumble Recovery (Opponent)"], "TOD": ["Downs Turnover"], "SAF": ["Safety"],
          "EOH": ["End Half", "End Game", "End of Half", "End of Game"],
          "OPPTD": ["Interception Return Touchdown", "Fumble Recovery (Opponent) Touchdown", "Fumble Return Touchdown",
                    "Punt Return Touchdown", "Blocked Punt Touchdown", "Blocked Field Goal Touchdown"]}
KIND = {r: k for k, v in RESULT.items() for r in v}


# ---------------------------------------------------------------- drives

def load_plays(first=2015):
    cols = ["game_id", "game_play_number", "pos_team", "home", "home_team_id", "away_team_id", "period", "half", "TimeSecsRem", "play_type",
            "down", "distance", "yards_to_goal", "id_drive", "drive_result_detailed", "pos_score_diff_start", "rush", "pass", "yds_fg",
            "fg_inds", "fg_made", "punt"]
    out = []
    for f in sorted((RAW / "pbp").glob("*.parquet")):
        if int(f.stem) >= first:
            out.append(pl.read_parquet(f, columns=cols).with_columns(season=pl.lit(int(f.stem)), game_id=pl.col("game_id").cast(pl.Int64)))
    p = pl.concat(out, how="vertical_relaxed")
    home = pl.col("pos_team") == pl.col("home")
    return p.with_columns(off=pl.when(home).then(pl.col("home_team_id")).otherwise(pl.col("away_team_id")).cast(pl.Int64),
                          dfn=pl.when(home).then(pl.col("away_team_id")).otherwise(pl.col("home_team_id")).cast(pl.Int64),
                          go=(pl.col("rush") == 1) | (pl.col("pass") == 1), kick=(pl.col("fg_inds") == 1), pt=(pl.col("punt") == 1))


def load_drives(p):
    """One row per drive: start, furthest point, result, length, score and clock at the start."""
    d = (p.filter(pl.col("go") | pl.col("kick") | pl.col("pt"), pl.col("yards_to_goal").is_between(1, 99))
         .sort("game_id", "game_play_number").group_by("game_id", "id_drive", maintain_order=True)
         .agg(pl.col("season", "off", "dfn", "period", "half").first(), res=pl.col("drive_result_detailed").first(), start=pl.col("yards_to_goal").first(),
              furthest=pl.col("yards_to_goal").min(), half_secs=pl.col("TimeSecsRem").first(), diff=pl.col("pos_score_diff_start").first(),
              plays=pl.col("go").sum(), fg_dist=pl.col("yds_fg").filter(pl.col("kick")).last(), n_clock=pl.col("TimeSecsRem").n_unique()))
    d = d.with_columns(k=pl.col("res").replace_strict(KIND, default=None), clocks=pl.col("half_secs").n_unique().over("game_id"),
                       nx_start=pl.col("start").shift(-1).over("game_id"), nx_half=pl.col("half").shift(-1).over("game_id"),
                       nx_secs=pl.col("half_secs").shift(-1).over("game_id"))
    same = pl.col("nx_half") == pl.col("half")
    ot = pl.col("period") >= 5
    good = (pl.col("clocks") >= 12) & ~ot            # games recorded without a clock teach nothing about time
    rz = pl.col("furthest") <= 20
    q4, late = (pl.col("half") == 2) & (pl.col("half_secs") <= 900), (pl.col("half") == 2) & (pl.col("half_secs") <= 300)
    diff = pl.col("diff")
    return d.with_columns(
        ot=ot, good=good, next_start=pl.when(same).then(pl.col("nx_start")),
        secs=pl.when(same & good).then(pl.col("half_secs") - pl.col("nx_secs")),
        a=pl.when(pl.col("k").is_null()).then(None).when(pl.col("k") == "EOH").then(pl.lit("EOH")).when(pl.col("k").is_in(["SAF", "OPPTD"])).then(pl.col("k"))
        .when(rz).then(pl.lit("RZ")).when(pl.col("k") == "TD").then(pl.lit("TD_LONG")).otherwise(pl.col("k")),
        b=pl.when(~rz | pl.col("k").is_null() | pl.col("k").is_in(["EOH", "SAF", "OPPTD"])).then(None)
        .when(pl.col("k") == "PUNT").then(pl.lit("TOD")).otherwise(pl.col("k")),
        trail_late=(q4 & (diff <= -9)).cast(pl.Float64), lead_late=(q4 & (diff >= 9)).cast(pl.Float64), two_min=(pl.col("half_secs") <= 120).cast(pl.Float64),
        late_tied=(late & (diff == 0)).cast(pl.Float64), late_down3=(late & diff.is_between(-3, -1)).cast(pl.Float64),
        late_down8=(late & diff.is_between(-8, -4)).cast(pl.Float64), late_up8=(late & diff.is_between(1, 8)).cast(pl.Float64),
        start2=(pl.col("start") / 100) ** 2, sbin=(pl.col("start") // 10).clip(0, 9).cast(pl.Int32)).with_columns(
        secs=pl.when(pl.col("secs").is_between(3, 900)).then(pl.col("secs")))


# ---------------------------------------------------------------- team rates (pre-game)

FIELDS = ["n_dec", "n_go", "n_rz", "td_rz", "n_rzd", "td_rzd", "secs", "plays"]


def team_rates(games, plays, drives):
    """Per (game, team), from games before it: red-zone touchdown rate and rate allowed, 4th-down go rate and seconds per play
    against average. Also each team's current values."""
    dec = (plays.filter(pl.col("down") == 4, pl.col("distance") <= 4, pl.col("yards_to_goal") <= 60, pl.col("period") <= 4,
                        pl.col("go") | pl.col("kick") | pl.col("pt"))
           .group_by("game_id", team=pl.col("off")).agg(n_dec=pl.len(), n_go=pl.col("go").sum()))
    rz = drives.filter(pl.col("b").is_not_null(), ~pl.col("ot"))
    off = rz.group_by("game_id", team=pl.col("off")).agg(n_rz=pl.len(), td_rz=(pl.col("b") == "TD").sum())
    dfn = rz.group_by("game_id", team=pl.col("dfn")).agg(n_rzd=pl.len(), td_rzd=(pl.col("b") == "TD").sum())
    pace = (drives.filter(pl.col("two_min") == 0, pl.col("secs").is_not_null(), pl.col("plays") > 0)
            .group_by("game_id", team=pl.col("off")).agg(secs=pl.col("secs").sum(), plays=pl.col("plays").sum()))
    stats = defaultdict(dict)
    for df in (dec, off, dfn, pace):
        for r in df.iter_rows(named=True):
            stats[(r["game_id"], r["team"])].update({k: v for k, v in r.items() if k not in ("game_id", "team")})
    lg = {f: sum(s.get(f, 0) for s in stats.values()) for f in FIELDS}
    league = {"rz": lg["td_rz"] / lg["n_rz"], "go": lg["n_go"] / lg["n_dec"], "pace": lg["secs"] / lg["plays"]}
    acc, season_of, rows = defaultdict(lambda: dict.fromkeys(FIELDS, 0.0)), {}, {}

    def now(team):
        t = acc[team]
        return {"rz_off": (t["td_rz"] + SHRINK["rz"] * league["rz"]) / (t["n_rz"] + SHRINK["rz"]),
                "rz_def": (t["td_rzd"] + SHRINK["rz"] * league["rz"]) / (t["n_rzd"] + SHRINK["rz"]),
                "aggr": (t["n_go"] + SHRINK["go"] * league["go"]) / (t["n_dec"] + SHRINK["go"]),
                "pace": (t["secs"] + SHRINK["pace"] * league["pace"]) / (t["plays"] + SHRINK["pace"]) / league["pace"]}
    for g in games.sort("when").select("game_id", "season", "home_id", "away_id").iter_rows():
        for team in g[2:]:
            if season_of.get(team, g[1]) != g[1]:
                acc[team] = {f: RATE_DECAY * v for f, v in acc[team].items()}
            season_of[team] = g[1]
            rows[(g[0], team)] = now(team)
        for team in g[2:]:
            for f, v in stats.get((g[0], team), {}).items():
                acc[team][f] += v
    return rows, now


def edge(op, dp, orun, drun):
    return 0.5 * (op + dp) + 0.5 * (orun + drun)


def sides(row, rates):
    """The two offenses' covariates for one game (cfb_sim.TEAM and pace)."""
    out = []
    for s, o in (("home", "away"), ("away", "home")):
        r, ro = rates.get((row["game_id"], row[f"{s}_id"]), {}), rates.get((row["game_id"], row[f"{o}_id"]), {})
        out.append(side(row[f"{s}_off_pass"], row[f"{s}_off_run"], row[f"{o}_def_pass"], row[f"{o}_def_run"], row[f"{s}_qb_vs_team"], r, ro))
    return out


def side(op, orun, dp, drun, qb, r, ro):
    return {"off_pass": op, "off_run": orun, "opp_def_pass": dp, "opp_def_run": drun, "edge": edge(op, dp, orun, drun), "qb": qb or 0.0,
            "aggr": r.get("aggr"), "rz_off": r.get("rz_off"), "rz_def": ro.get("rz_def"), "pace": r.get("pace", 1.0)}


def with_covariates(drives, games, rates):
    rows = []
    for g in games.iter_rows(named=True):
        for i, sd in enumerate(sides(g, rates)):
            rows.append({"game_id": g["game_id"], "off": g["home_id" if i == 0 else "away_id"], **{k: sd[k] for k in C.TEAM}})
    return drives.join(pl.DataFrame(rows, infer_schema_length=None), on=["game_id", "off"], how="inner")


# ---------------------------------------------------------------- fitting

def fit_multi(df, feats, label, classes, C_=0.3):
    X = df.select(feats).fill_null(0).to_numpy().astype(float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    m = LogisticRegression(C=C_, max_iter=3000).fit((X - mu) / sd, df[label].to_numpy())
    order = [list(m.classes_).index(c) for c in classes]
    return {"feats": feats, "mu": mu, "sd": sd, "coef": m.coef_[order], "b": m.intercept_[order]}


def fit(dcov, season, seed=5):
    """The drive models for one season, as the plain numbers cfb_sim.Model takes."""
    rng = np.random.default_rng(seed)
    tr = dcov.filter(pl.col("season").is_between(max(FIT_FROM, season - FIT_YEARS), season - 1))
    reg = tr.filter(pl.col("good"))
    A = fit_multi(reg.filter(pl.col("a").is_not_null()), C.TEAM[:7] + C.STATE, "a", C.A_CLASSES)
    B = fit_multi(reg.filter(pl.col("b").is_not_null()), C.TEAM + C.STATE, "b", C.B_CLASSES)
    ot = dcov.filter(pl.col("ot"), pl.col("season") < season, pl.col("start") == 25, pl.col("k").is_not_null()).with_columns(
        o=pl.when(pl.col("k") == "TD").then(pl.lit("TD")).when(pl.col("res") == "Field Goal Good").then(pl.lit("FG")).otherwise(pl.lit("NONE")))
    O = fit_multi(ot, ["edge"], "o", C.OT_CLASSES, 0.1)   # noqa: E741
    fg = tr.filter(pl.col("fg_dist").is_between(17, 65), pl.col("k") == "FGA")
    d = fg["fg_dist"].to_numpy() / 10
    f = LogisticRegression(C=10.0, max_iter=2000).fit(np.column_stack([d, d ** 2]), (fg["res"] == "Field Goal Good").to_numpy())
    recent = reg.filter(pl.col("season") >= season - POOL_SEASONS, pl.col("secs").is_not_null())
    pools = {}

    def keep(p):
        if p.height > POOL_MAX:
            p = p[np.sort(rng.choice(p.height, POOL_MAX, replace=False)).tolist()]
        return p.select(pl.col("secs"), pl.col("fg_dist").fill_null(35), pl.col("next_start").fill_null(75)).to_numpy().astype(float)
    for key, col in (("a", C.A_CLASSES), ("b", C.B_CLASSES)):
        for cls in col:
            sub = recent.filter(pl.col(key) == cls)
            if sub.height == 0:      # EOH drives have no next drive; their length is the clock
                sub = recent[:1]
            for sb in range(10):
                p = sub.filter(pl.col("sbin") == sb)
                if p.height < 30:
                    p = sub.filter((pl.col("sbin") - sb).abs() <= 2)
                pools[f"{key}|{cls}|{sb}"] = keep(p if p.height else sub)
            for third in range(3):
                p = sub.filter(pl.col("two_min") == 1, (pl.col("sbin") // 4).clip(0, 2) == third)
                p = p if p.height >= 30 else sub.filter(pl.col("two_min") == 1)
                if p.height >= 30:
                    pools[f"{key}|{cls}|2m{third}"] = keep(p)
    ko = recent.filter(pl.col("a").is_in(["RZ", "TD_LONG", "FGA"]), pl.col("k") != "TOD", pl.col("next_start").is_not_null())
    kick = ko.filter((pl.col("k") == "TD") | (pl.col("res") == "Field Goal Good"))["next_start"].to_numpy().astype(float)
    return {"A": A, "B": B, "OT": O, "fg": [float(f.intercept_[0]), *map(float, f.coef_[0])], "kickoff": rng.choice(kick, 2000), "pools": pools,
            "time_scale": TIME_SCALE, "hurry": HURRY, "xp": 0.965, "two": 0.42}


def prepare(first=2015):
    games = pl.read_parquet(PROCESSED / "games.parquet").filter(pl.col("season") >= first)
    plays = load_plays(first)
    drives = load_drives(plays)
    rates, now = team_rates(games, plays, drives)
    return games, with_covariates(drives, games, rates), rates, now


# ---------------------------------------------------------------- backtest

def season_task(a):
    season, model, rows, n, seed = a
    m, rng, out = C.Model(model), np.random.default_rng(seed + season), []
    for sd, r in rows:
        h, w = C.simulate(m, sd, n, rng)
        mg = h - w
        wt = C.tilt(mg, r["final"])
        out.append({**r, "sim_mean": float(mg.mean()), "sim_sd": float(mg.std()), "tilt_sd": float(np.sqrt(wt @ (mg - wt @ mg) ** 2)),
                    "sim_total": float((h + w) @ wt), "p_sim_raw": float(np.mean(mg > 0)), "p_sim": float(wt[mg > 0].sum()),
                    "p_abs3": float(wt[np.abs(mg) == 3].sum()), "p_abs7": float(wt[np.abs(mg) == 7].sum()),
                    "p_exact": float(wt[mg == r["result"]].sum()), "ess": float(1 / np.sum(wt ** 2) / n)})
    return out


def backtest(n=N_BACKTEST, seasons=None, seed=7):
    games, dcov, rates, _ = prepare()
    oos = pl.read_csv(RESULTS / "oos_predictions.csv")
    g = games.join(oos.select("game_id", "final", "sd", "p_logit", "p_normal", "p_vegas"), on="game_id").filter(pl.col("result").is_not_null())
    tasks = []
    for s in seasons or range(TEST_FROM, games["season"].max() + 1):
        rows = [(sides(r, rates), {"game_id": r["game_id"], "season": s, "level": r["home_division"] + "-" + r["away_division"], "result": r["result"],
                                   "home_win": r["home_win"], "total": r["home_points"] + r["away_points"],
                                   **{k: r[k] for k in ("total_line", "final", "sd", "p_logit", "p_normal", "p_vegas")}})
                for r in g.filter(pl.col("season") == s).iter_rows(named=True)]
        model = fit(dcov, s)
        tasks += [(s, model, rows[i:i + 250], n, seed + i) for i in range(0, len(rows), 250)]
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "POLARS_MAX_THREADS"):
        os.environ[k] = "1"
    with ProcessPoolExecutor(max(1, min(4, os.cpu_count() or 2)), mp_context=multiprocessing.get_context("spawn")) as ex:
        out = [r for part in ex.map(season_task, tasks) for r in part]
    return pl.DataFrame(out, infer_schema_length=None).sort("season", "game_id")


def blend_weight(d, season):
    """Logit share of the win probability: the lowest log loss over the backtest seasons before this one."""
    p = d.filter(pl.col("season") < season)
    if p.height == 0:
        return BLEND_DEFAULT
    y, a, b = (p[c].to_numpy().astype(float) for c in ("home_win", "p_logit", "p_sim"))

    def loss(w):
        q = np.clip(w * a + (1 - w) * b, 1e-4, 1 - 1e-4)
        return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))
    return float(min(np.round(np.linspace(0, 1, 21), 2), key=loss))


def report(d):
    def ll(x, c):
        y, p = x["home_win"].to_numpy(), np.clip(x[c].to_numpy().astype(float), 1e-4, 1 - 1e-4)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    wts = {s: blend_weight(d, s) for s in sorted(d["season"].unique())}
    d = d.with_columns(w_logit=pl.col("season").replace_strict(wts))
    d = d.with_columns(p_blend=pl.col("w_logit") * pl.col("p_logit") + (1 - pl.col("w_logit")) * pl.col("p_sim"))
    parts = {"2019-2022": pl.col("season") < HOLDOUT_FROM, "2023+": pl.col("season") >= HOLDOUT_FROM, "all": pl.lit(True)}
    for lev in ("fbs-fbs", "fcs-fcs"):
        parts[lev] = pl.col("level") == lev
    out = {}
    for n, f in parts.items():
        x = d.filter(f)
        if x.height < 2:
            continue
        r = x["result"]
        out[n] = {"games": x.height, "ll_sim_raw": ll(x, "p_sim_raw"), "ll_sim": ll(x, "p_sim"), "ll_logit": ll(x, "p_logit"), "ll_blend": ll(x, "p_blend"),
                  "pred3": x["p_abs3"].mean(), "act3": (r.abs() == 3).mean(), "pred7": x["p_abs7"].mean(), "act7": (r.abs() == 7).mean(),
                  "total_sim": x["sim_total"].mean(), "total": x["total"].mean(), "sd_tilt": x["tilt_sd"].mean(),
                  "sd_resid": float((x["result"] - x["final"]).std()), "raw_vs_final": float(pl.DataFrame({"a": x["sim_mean"], "b": x["final"]}).select(pl.corr("a", "b")).item()),
                  "raw_slope": float(np.polyfit(x["final"].to_numpy(), x["sim_mean"].to_numpy(), 1)[0]), "ess": x["ess"].mean()}
    return d, out, wts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=N_BACKTEST)
    ap.add_argument("--seasons", type=int, nargs="*")
    args = ap.parse_args()
    d, out, wts = report(backtest(args.sims, args.seasons))
    for k, v in out.items():
        print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()})
    print("logit weights", wts)
    if not args.seasons:
        d.with_columns(pl.col(pl.Float64).round(5)).write_csv(RESULTS / "sim_backtest.csv")
        print(f"next season's logit weight: {blend_weight(d, d['season'].max() + 1)}")


if __name__ == "__main__":
    main()
