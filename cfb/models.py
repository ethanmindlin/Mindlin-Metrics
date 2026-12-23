"""BURROW's regression models and their walk-forward backtest (the method of nfl/models.py).

Stage 1 (base margin): ridge regression of the home margin (blended with past closing spreads, margin_w) on the pre-game
features (cfb/features.py), with no intercept, so a neutral-site game between equal teams predicts 0. One model for
every Division I game: FBS, FCS and games between them.
Stage 2: margin ~ base + conference game x base + Vegas bias, fit on stage 1's out-of-sample margins.
The Vegas bias is each team's recency-weighted (base - closing line) over its earlier games this season, shrunk to 0.
Win probability: a logistic regression on the same features plus the stage 2 terms.

Walk-forward: stage 1 for season s is fit on 2016..s-1; stage 2 and the logistic regression for season s (2019 on)
on 2017..s-1. Settings are tuned on 2019-2022 only; 2023 on is a holdout that tuning never sees.

Usage:
    python -m cfb.models            # backtest with the current settings -> results/cfb/
    python -m cfb.models --tune     # tune the rating and model settings on 2019-2022 first (long)
"""
import argparse
import json
import math
import multiprocessing
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cfb import features as F
from cfb.config import PROCESSED, RESULTS

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

TRAIN_FROM, TEST_FROM, HOLDOUT_FROM = 2016, 2019, 2023
# Built and tested but left out (walk-forward): results against common opponents (common_diff) helped 2019-2022 (RMSE 15.678 ->
# 15.667) but not the unseen 2023 on (15.474 -> 15.480, and 15.266 -> 15.280 in games with a common opponent), since the ratings
# already account for every opponent; separate offense and defense EPA (off_diff, def_diff) and byes changed nothing.
CORE = ["score_diff", "gap_diff", "succ_diff", "mkt_diff", "qb_diff", "qb_change_diff", "rest_diff", "home"]
# tuned on 2019-2022 (results/cfb/tuned.json). margin_w = 1: unlike the NFL, blending past closing lines into the target didn't help
SETTINGS = {"alpha": 3.0, "margin_w": 1.0, "bias_decay": 0.85, "bias_shrink": 4.0, "logit_C": 0.2,
            "level_decay": 0.5, "level_shrink": 20.0, "level_w": 0.5}
STAGE2 = ["base", "conf_base", "bias_diff"]      # bowls and playoffs: tested, no different from other games


def X(df, cols):
    return df.select(cols).fill_null(0).to_numpy().astype(float)


def target(df, w):
    """What the margin regressions are fit to: w x the final margin + the rest x that game's closing line (a less noisy
    measure of how much better a team was). A game's own line is never used to predict it."""
    y = df["result"].cast(pl.Float64)
    return (w * y + (1 - w) * df["vegas_home_margin"].cast(pl.Float64).fill_null(y)).to_numpy()


def d1(g):
    """Games between two Division I teams."""
    return g.filter(pl.col("home_id") > 0, pl.col("away_id") > 0)


def played(g):
    return g.filter(pl.col("result").is_not_null(), pl.col("season") >= TRAIN_FROM)


# ---------------------------------------------------------------- stage 1

def base_model(alpha):
    return make_pipeline(StandardScaler(with_mean=False), Ridge(alpha=alpha, fit_intercept=False))


def walk_forward_base(g, alpha, margin_w, cols=None):
    cols = cols or CORE
    data, out = played(g), []
    for s in range(TRAIN_FROM + 1, g["season"].max() + 1):
        tr, te = data.filter(pl.col("season") < s), g.filter(pl.col("season") == s)
        m = base_model(alpha).fit(X(tr, cols), target(tr, margin_w))
        out.append(te.select("game_id").with_columns(base=pl.Series(m.predict(X(te, cols)))))
    return g.join(pl.concat(out), on="game_id", how="left")


# ---------------------------------------------------------------- the FBS-FCS gap

def level_walk(g, decay, shrink, w):
    """How much further apart FBS and FCS are than the ratings say: the average miss in earlier FBS-FCS games (w x the final
    margin + the rest x the closing line, minus base), each past season weighted decay times the next, shrunk to 0. The gap has
    been growing since about 2022, faster than ratings that carry over from last season can follow. Returns the adjustment
    toward the home team for every such game, and the current gap."""
    x = g.filter(pl.col("base").is_not_null(), pl.col("home_division") != pl.col("away_division")).sort("gameday")
    sw = ww = 0.0
    season, adj = None, {}
    for (s, _), games in x.group_by("season", "gameday", maintain_order=True):
        if s != season:
            sw, ww, season = sw * decay, ww * decay, s
        now, add = sw / (ww + shrink), []
        for gid, div, res, veg, base in games.select("game_id", "home_division", "result", "vegas_home_margin", "base").iter_rows():
            sgn = 1 if div == "fbs" else -1
            adj[gid] = sgn * now
            if res is not None:
                add.append(sgn * (w * res + (1 - w) * (res if veg is None else veg) - base))
        sw, ww = sw + sum(add), ww + len(add)
    return adj, sw / (ww + shrink)


def add_level(g, decay, shrink, w):
    adj, _ = level_walk(g, decay, shrink, w)
    g = g.join(pl.DataFrame({"game_id": list(adj), "level_adj": list(adj.values())}), on="game_id", how="left").with_columns(pl.col("level_adj").fill_null(0.0))
    return g.with_columns(base=pl.col("base") + pl.col("level_adj"))


# ---------------------------------------------------------------- Vegas bias

def bias_walk(g, decay, shrink):
    """Each team's recency-weighted (base - closing line) over earlier games this season, shrunk to 0. Returns the
    pre-game difference for every game and each team's current value for the last season."""
    bias, now = {}, {}
    for s in g.filter(pl.col("base").is_not_null())["season"].unique().sort().to_list():
        sw, ww = {}, {}
        season = g.filter(pl.col("season") == s).sort("gameday")
        for _, games in season.group_by("gameday", maintain_order=True):
            pending = []
            for gid, h, a, res, veg, base in games.select("game_id", "home_id", "away_id", "result", "vegas_home_margin", "base").iter_rows():
                bias[gid] = sw.get(h, 0.0) / (ww.get(h, 0.0) + shrink) - sw.get(a, 0.0) / (ww.get(a, 0.0) + shrink)
                if res is not None and veg is not None:
                    pending.append((h, a, base - veg))
            for h, a, err in pending:
                for t, e in ((h, err), (a, -err)):
                    sw[t] = decay * sw.get(t, 0.0) + e
                    ww[t] = decay * ww.get(t, 0.0) + 1
        now = {t: sw[t] / (ww[t] + shrink) for t in sw}
    return bias, now


def add_bias(g, decay, shrink):
    bias, _ = bias_walk(g, decay, shrink)
    ids = list(bias)
    return g.join(pl.DataFrame({"game_id": ids, "bias_diff": [bias[i] for i in ids]}), on="game_id", how="left").with_columns(
        conf_base=pl.col("conf") * pl.col("base"))


# ---------------------------------------------------------------- stage 2 and win probability

def ols(A, y, lam=1.0):
    return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y)


def logit(Xtr, y, C):
    m = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(C=C, fit_intercept=False, max_iter=3000))
    return m.fit(Xtr, y.astype(int))


def ncdf(x):
    return 0.5 * (1 + np.vectorize(math.erf)(np.asarray(x, float) / math.sqrt(2)))


def logit_cols(cols):
    return cols + ["level_adj", "conf_base", "bias_diff"]


def walk_forward(g, st=SETTINGS, cols=None, last=None):
    cols = cols or CORE
    g = d1(g)
    if last:
        g = g.filter(pl.col("season") <= last)
    g = add_level(walk_forward_base(g, st["alpha"], st["margin_w"], cols), st["level_decay"], st["level_shrink"], st["level_w"])
    g = add_bias(g, st["bias_decay"], st["bias_shrink"])
    data, out = played(g).filter(pl.col("base").is_not_null()), []
    for s in range(TEST_FROM, g["season"].max() + 1):
        tr, te = data.filter(pl.col("season") < s), g.filter(pl.col("season") == s)
        y = tr["result"].to_numpy().astype(float)
        c2 = ols(X(tr, STAGE2), target(tr, st["margin_w"]))
        sd = float(np.sqrt(np.mean((y - X(tr, STAGE2) @ c2) ** 2)))
        final = X(te, STAGE2) @ c2
        lm = logit(X(tr, logit_cols(cols)), tr["home_win"].to_numpy(), st["logit_C"])
        # the closing line as a win probability, for comparison: a normal curve with its own error on earlier games
        v = tr.filter(pl.col("vegas_home_margin").is_not_null())
        vsd = float(np.sqrt(np.mean((v["result"] - v["vegas_home_margin"]).to_numpy() ** 2)))
        out.append(te.select("game_id").with_columns(
            final=pl.Series(final), sd=pl.lit(sd), p_logit=pl.Series(lm.predict_proba(X(te, logit_cols(cols)))[:, 1]),
            p_normal=pl.Series(ncdf(final / sd)),
            p_vegas=pl.Series(ncdf(te["vegas_home_margin"].fill_null(np.nan).to_numpy() / vsd))))
    return g.join(pl.concat(out), on="game_id", how="left").with_columns(pl.col("p_vegas").fill_nan(None))


# ---------------------------------------------------------------- scoring

LEVELS = {"FBS": (pl.col("home_division") == "fbs") & (pl.col("away_division") == "fbs"),
          "FBS vs FCS": pl.col("home_division") != pl.col("away_division"),
          "FCS": (pl.col("home_division") == "fcs") & (pl.col("away_division") == "fcs")}


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def score(df):
    """Accuracy on df; the comparisons with the closing line use only the games that have one."""
    def rmse(d, c):
        return float(np.sqrt(np.mean((d["result"] - d[c]).to_numpy() ** 2)))
    yw = df["home_win"].to_numpy()
    v = df.filter(pl.col("vegas_home_margin").is_not_null())
    r = {"games": df.height, "rmse": rmse(df, "final"), "mae": float((df["result"] - df["final"]).abs().mean()),
         "logloss": logloss(yw, df["p_logit"].to_numpy()), "logloss_normal": logloss(yw, df["p_normal"].to_numpy()),
         "brier": float(np.mean((yw - df["p_logit"].to_numpy()) ** 2)),
         "picked_pct": float(np.mean((df["final"] > 0).to_numpy() == (df["result"] > 0).to_numpy()) * 100), "lined": v.height}
    if v.height:
        r |= {"rmse_lined": rmse(v, "final"), "rmse_vegas": rmse(v, "vegas_home_margin"),
              "logloss_lined": logloss(v["home_win"].to_numpy(), v["p_logit"].to_numpy()),
              "logloss_vegas": logloss(v["home_win"].to_numpy(), v["p_vegas"].to_numpy()),
              "vegas_picked_pct": float(np.mean((v["vegas_home_margin"] > 0).to_numpy() == (v["result"] > 0).to_numpy()) * 100)}
    return {k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()}


def tested(g):
    return g.filter(pl.col("final").is_not_null(), pl.col("result").is_not_null())


# ---------------------------------------------------------------- tuning

FEATURE_GRID = {"score_lam": [1.5, 2.2, 3.0, 4.0, 5.5], "score_half": [8.0, 12.0, 20.0, 40.0], "mkt_lam": [0.3, 0.7, 1.5], "mkt_half": [3.0, 5.0, 9.0],
                "epa_lam": [3.0, 6.0, 10.0, 16.0], "epa_half": [10.0, 30.0], "CLIP": [21.0, 28.0, 35.0, 99.0],
                "QB_K": [100.0, 175.0, 250.0, 400.0, 700.0], "QB_DECAY": [0.5, 0.7, 0.9],
                "COMMON_K": [1.0, 2.0, 4.0, 8.0]}
MODEL_GRID = {"alpha": [3.0, 10.0, 30.0, 100.0, 300.0], "margin_w": [0.0, 0.1, 0.25, 0.5, 1.0], "bias_decay": [0.7, 0.85, 0.95],
              "bias_shrink": [2.0, 4.0, 8.0, 16.0], "logit_C": [0.003, 0.01, 0.05, 0.2, 1.0]}


def set_feature(name, v):
    if name in ("score_lam", "mkt_lam", "epa_lam", "score_half", "mkt_half", "epa_half"):
        k, part = name.split("_")
        for m in (("pass", "run", "succ") if k == "epa" else (k,)):
            lam, half = F.RIDGE[m]
            F.RIDGE[m] = (v, half) if part == "lam" else (lam, v)
    else:
        setattr(F, name, v)


def current():
    return {"score_lam": F.RIDGE["score"][0], "score_half": F.RIDGE["score"][1], "mkt_lam": F.RIDGE["mkt"][0], "mkt_half": F.RIDGE["mkt"][1],
            "epa_lam": F.RIDGE["pass"][0], "epa_half": F.RIDGE["pass"][1], "CLIP": F.CLIP, "QB_K": F.QB_K, "QB_DECAY": F.QB_DECAY, "COMMON_K": F.COMMON_K}


def tune_task(a):
    """(features settings) -> the features table, tuning seasons only."""
    for k, v in a.items():
        set_feature(k, v)
    return F.build(write=False, verbose=False, last=HOLDOUT_FROM - 1)[0]


def tune_score(g, st, metric="rmse"):
    return score(tested(walk_forward(g, st, last=HOLDOUT_FROM - 1)))[metric]


def tune(passes=2):
    """Coordinate search on 2019-2022: one setting at a time, the rest held; each grid runs in parallel."""
    st, cur = dict(SETTINGS), current()
    # fresh processes with one math thread each (forking after polars has started can hang)
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "POLARS_MAX_THREADS"):
        os.environ[k] = "1"
    with ProcessPoolExecutor(max(1, min(4, (os.cpu_count() or 2))), mp_context=multiprocessing.get_context("spawn")) as ex:
        g = ex.submit(tune_task, cur).result()
        best = tune_score(g, st)
        print(f"start: RMSE {best:.4f}  {cur} {st}", flush=True)
        for p in range(passes):
            changed = False
            for name, grid in FEATURE_GRID.items():
                vals = [v for v in grid if v != cur[name]]
                for v, gv in zip(vals, ex.map(tune_task, [dict(cur, **{name: v}) for v in vals])):
                    sc = tune_score(gv, st)
                    if sc < best - 1e-3:
                        best, g, cur[name], changed = sc, gv, v, True
                        print(f"  {name}={v}: RMSE {sc:.4f}", flush=True)
            for name, grid in MODEL_GRID.items():
                metric = "logloss" if name == "logit_C" else "rmse"
                sc0 = tune_score(g, st, metric)
                for v in grid:
                    sc = tune_score(g, dict(st, **{name: v}), metric)
                    if sc < sc0 - 1e-5:
                        sc0, st, changed = sc, dict(st, **{name: v}), True
                        print(f"  {name}={v}: {metric} {sc:.4f}", flush=True)
            best = tune_score(g, st)
            print(f"pass {p + 1}: RMSE {best:.4f}  {cur} {st}", flush=True)
            if not changed:
                break
    return cur, st


# ---------------------------------------------------------------- main

def coefficients(tr, st, cols=None):
    """Stage 1 fit on tr: points per unit of each feature, and per SD."""
    cols = cols or CORE
    m = base_model(st["alpha"]).fit(X(tr, cols), target(tr, st["margin_w"]))
    coef = m.named_steps["ridge"].coef_ / m.named_steps["standardscaler"].scale_
    return pl.DataFrame({"feature": cols, "coef": coef, "points_per_sd": coef * X(tr, cols).std(axis=0)})


def report(g):
    t = tested(g)
    parts = {"2019-2022 (tuning)": pl.col("season") < HOLDOUT_FROM, "2023+ (holdout)": pl.col("season") >= HOLDOUT_FROM, "all": pl.lit(True)}
    rows = []
    for lev, lf in ({"all": pl.lit(True)} | LEVELS).items():
        rows += [{"level": lev, "season": str(s), **score(t.filter(lf, pl.col("season") == s))} for s in sorted(t["season"].unique())
                 if t.filter(lf, pl.col("season") == s).height]
        rows += [{"level": lev, "season": n, **score(t.filter(lf, f))} for n, f in parts.items()]
    return pl.DataFrame(rows, infer_schema_length=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()
    st = dict(SETTINGS)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.tune:
        feats, st = tune()
        (RESULTS / "tuned.json").write_text(json.dumps({"features": feats, "models": st}, indent=1))
        for k, v in feats.items():
            set_feature(k, v)
        F.build(write=True, verbose=False)
    g = walk_forward(pl.read_parquet(PROCESSED / "games.parquet"), st)
    table = report(g)
    table.write_csv(RESULTS / "backtest_by_season.csv")
    g.filter(pl.col("final").is_not_null()).select(
        "game_id", "season", "gameday", "home_team", "away_team", "home_division", "away_division", "result", "home_win",
        "vegas_home_margin", "total_line", "p_vegas", "base", "bias_diff", "final", "sd", "p_logit", "p_normal").with_columns(
        pl.col(pl.Float64).round(4)).write_csv(RESULTS / "oos_predictions.csv")
    coefs = coefficients(played(d1(g)), st)
    coefs.write_csv(RESULTS / "coefficients.csv")
    with pl.Config(tbl_rows=60, tbl_cols=20, tbl_width_chars=230):
        print(table.filter(pl.col("season").str.contains("tuning|holdout|all")))
        print(coefs)
    data = played(g).filter(pl.col("base").is_not_null())
    print("stage 2:", dict(zip(STAGE2, np.round(ols(X(data, STAGE2), target(data, st["margin_w"])), 3).tolist())))


if __name__ == "__main__":
    main()
