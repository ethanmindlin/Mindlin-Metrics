"""LAMAR's regression models and their walk-forward backtest.

Stage 1 (base margin): ridge regression of the home margin (blended with past closing spreads, margin_w) on the pre-game features
(nfl/features.py), with no intercept, so a neutral-site game between equal teams predicts 0.
Stage 2 (Grayson Alpha style): margin ~ base + div x base + Vegas bias, fit on stage 1's
out-of-sample margins. div x base shrinks divisional spreads; the Vegas bias is each team's
recency-weighted (base - closing line) over its earlier games this season, shrunk toward 0.
Win probability: a logistic regression on the same features plus the stage 2 terms (ties count
as half a win), and, for comparison, a normal curve around the stage 2 margin.

Walk-forward: stage 1 for season s is fit on 2016..s-1; stage 2 and the logistic regression
for season s (2019 on) are fit on 2017..s-1, the seasons with out-of-sample stage 1 margins.
Settings are tuned on 2019-2022 only; 2023 on is a holdout that tuning never sees.

Usage:
    python -m nfl.models            # backtest with the current settings -> results/nfl/
    python -m nfl.models --tune     # tune rating/shrinkage settings on 2019-2022 first
"""
import argparse
import json
import math
import warnings

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nfl import features as F
from nfl.config import PROCESSED, ROOT

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

RESULTS = ROOT / "results" / "nfl"
TRAIN_FROM, TEST_FROM, HOLDOUT_FROM = 2016, 2019, 2023
# qb_cpoe_diff and qb_press_diff are still built but left out: walk-forward they added nothing (Dec 2026)
CORE = ["off_diff", "def_diff", "mkt_diff", "succ_diff", "st_diff", "qb_diff", "qb_yoe_diff",
        "qb_change_diff", "rest_diff", "short_diff", "bye_diff", "home", "playoff"]
# tuned on 2019-2022 (results/nfl/tuned.json)
# margin_w: the regressions are fit to margin_w x the final margin + the rest x the closing spread of past games
# (a far less noisy measure of how much better a team was). A game's own spread is never used to predict it.
SETTINGS = {"alpha": 100.0, "margin_w": 0.25, "bias_decay": 0.7, "bias_shrink": 2.0, "logit_C": 0.01}


def injury_cols(g):
    return sorted(c for c in g.columns if c.endswith("_diff") and c.startswith(("out_", "back_", "new_")))


def X(df, cols):
    return df.select(cols).fill_null(0).to_numpy().astype(float)


def target(df, w):
    """What the margin regressions are fit to: see margin_w above. Games without a spread use the margin."""
    y = df["result"].cast(pl.Float64)
    line = df["vegas_home_margin"].cast(pl.Float64).fill_null(y)
    return (w * y + (1 - w) * line).to_numpy()


def played(g):
    inj = injury_cols(g)
    return g.filter(pl.col("result").is_not_null(), pl.col("season") >= TRAIN_FROM,
                    pl.all_horizontal(pl.col(inj).is_not_null()))


# ---------------------------------------------------------------- stage 1

def base_model(alpha):
    return make_pipeline(StandardScaler(with_mean=False), Ridge(alpha=alpha, fit_intercept=False))


def walk_forward_base(g, alpha, margin_w):
    """Out-of-sample base margin for every game from 2017 on (fit on 2016..season-1)."""
    cols = CORE + injury_cols(g)
    data = played(g)
    out = []
    for s in range(TRAIN_FROM + 1, g["season"].max() + 1):
        tr = data.filter(pl.col("season") < s)
        te = g.filter(pl.col("season") == s)
        m = base_model(alpha).fit(X(tr, cols), target(tr, margin_w))
        out.append(te.select("game_id").with_columns(base=pl.Series(m.predict(X(te, cols)))))
    return g.join(pl.concat(out), on="game_id", how="left")


# ---------------------------------------------------------------- Vegas bias

def add_bias(g, decay, shrink):
    """Each team's recency-weighted (base - Vegas) over earlier games this season, shrunk to 0.

    From the team's side: a home team's error is base - vegas, the away team's is its negative.
    Games on the same date don't see each other.
    """
    bias = {}
    for s in g.filter(pl.col("base").is_not_null())["season"].unique().sort().to_list():
        sw, ww = {}, {}
        season = g.filter(pl.col("season") == s).sort("gameday")
        for day, games in season.group_by("gameday", maintain_order=True):
            pending = []
            for r in games.iter_rows(named=True):
                h, a = r["home_team"], r["away_team"]
                bh = sw.get(h, 0.0) / (ww.get(h, 0.0) + shrink)
                ba = sw.get(a, 0.0) / (ww.get(a, 0.0) + shrink)
                bias[r["game_id"]] = bh - ba
                if r["result"] is not None and r["vegas_home_margin"] is not None:
                    pending.append((h, a, r["base"] - r["vegas_home_margin"]))
            for h, a, err in pending:
                for t, e in ((h, err), (a, -err)):
                    sw[t] = decay * sw.get(t, 0.0) + e
                    ww[t] = decay * ww.get(t, 0.0) + 1
    ids = list(bias)
    return g.join(pl.DataFrame({"game_id": ids, "bias_diff": [bias[i] for i in ids]}),
                  on="game_id", how="left").with_columns(div_base=pl.col("div") * pl.col("base"))


# ---------------------------------------------------------------- stage 2 and win probability

STAGE2 = ["base", "div_base", "bias_diff"]


def ols(A, y):
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef


def fractional_logit(Xtr, y, C):
    """Logistic regression where a tie (y=0.5) is half a win: one row each way, weight 0.5."""
    w = np.where(y == 0.5, 0.5, 1.0)
    tie = y == 0.5
    Xa = np.vstack([Xtr, Xtr[tie]])
    ya = np.concatenate([np.where(tie, 1.0, y), np.zeros(tie.sum())])
    wa = np.concatenate([w, np.full(tie.sum(), 0.5)])
    m = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(C=C, fit_intercept=False, max_iter=2000))
    return m.fit(Xa, ya.astype(int), logisticregression__sample_weight=wa)


def ncdf(x):
    return 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def vegas_prob(df):
    """Home win probability from the closing moneylines, vig removed."""
    def imp(ml):
        return pl.when(ml < 0).then(-ml / (-ml + 100)).otherwise(100 / (ml + 100))
    h, a = imp(pl.col("home_moneyline").cast(pl.Float64)), imp(pl.col("away_moneyline").cast(pl.Float64))
    return df.with_columns(p_vegas=h / (h + a))


def walk_forward(g, st=SETTINGS):
    g = walk_forward_base(g, st["alpha"], st["margin_w"])
    g = add_bias(g, st["bias_decay"], st["bias_shrink"])
    g = vegas_prob(g)
    inj = injury_cols(g)
    logit_cols = CORE + inj + ["div_base", "bias_diff"]
    data = played(g).filter(pl.col("base").is_not_null())
    out = []
    for s in range(TEST_FROM, g["season"].max() + 1):
        tr = data.filter(pl.col("season") < s)
        te = g.filter(pl.col("season") == s)
        y = tr["result"].to_numpy().astype(float)
        c2 = ols(X(tr, STAGE2), target(tr, st["margin_w"]))
        sd = float(np.sqrt(np.mean((y - X(tr, STAGE2) @ c2) ** 2)))
        final = X(te, STAGE2) @ c2
        lm = fractional_logit(X(tr, logit_cols), tr["home_win"].to_numpy(), st["logit_C"])
        out.append(te.select("game_id").with_columns(
            final=pl.Series(final), sd=pl.lit(sd),
            p_logit=pl.Series(lm.predict_proba(X(te, logit_cols))[:, 1]),
            p_normal=pl.Series(ncdf(final / sd))))
    return g.join(pl.concat(out), on="game_id", how="left")


# ---------------------------------------------------------------- scoring

def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def score(df):
    y, yw = df["result"].to_numpy().astype(float), df["home_win"].to_numpy()
    v = df["vegas_home_margin"].to_numpy().astype(float)
    pv = df["p_vegas"].to_numpy()
    ok = ~np.isnan(pv)
    r = {"games": df.height,
         "rmse_base": float(np.sqrt(np.mean((y - df["base"].to_numpy()) ** 2))),
         "rmse_lamar": float(np.sqrt(np.mean((y - df["final"].to_numpy()) ** 2))),
         "rmse_vegas": float(np.sqrt(np.mean((y - v) ** 2))),
         "mae_lamar": float(np.mean(np.abs(y - df["final"].to_numpy()))),
         "mae_vegas": float(np.mean(np.abs(y - v))),
         "logloss_logit": logloss(yw, df["p_logit"].to_numpy()),
         "logloss_normal": logloss(yw, df["p_normal"].to_numpy()),
         "logloss_vegas": logloss(yw[ok], pv[ok]),
         "brier_logit": float(np.mean((yw - df["p_logit"].to_numpy()) ** 2)),
         "brier_vegas": float(np.mean((yw[ok] - pv[ok]) ** 2)),
         "picked_pct": float(np.mean((df["final"].to_numpy() > 0) == (y > 0)) * 100)}
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}


def tested(g):
    return g.filter(pl.col("final").is_not_null(), pl.col("result").is_not_null())


# ---------------------------------------------------------------- tuning

FEATURE_GRID = {"K_pass": [0.06, 0.10, 0.14, 0.18], "K_run": [0.03, 0.05, 0.07, 0.10],
                "CARRY": [0.5, 0.6, 0.67, 0.75, 0.85], "QB_K": [100, 175, 250, 400, 600],
                "SEASON_DECAY": [0.4, 0.6, 0.8]}
MODEL_GRID = {"alpha": [3.0, 10.0, 30.0, 100.0, 300.0], "margin_w": [0.0, 0.25, 0.5, 1.0], "bias_decay": [0.7, 0.85, 0.95],
              "bias_shrink": [2.0, 4.0, 8.0], "logit_C": [0.01, 0.05, 0.2, 1.0]}


def set_feature(name, value):
    if name == "K_pass":
        F.K["pass"] = value
    elif name == "K_run":
        F.K["run"] = value
    else:
        setattr(F, name, value)


def tune_score(st, metric="rmse_lamar"):
    g = walk_forward(F.build(write=False, verbose=False), st)
    t = tested(g).filter(pl.col("season") < HOLDOUT_FROM)
    return score(t)[metric]


def tune(passes=2):
    """Coordinate search: one setting at a time, the rest held, on 2019-2022 only."""
    st = dict(SETTINGS)
    cur = {"K_pass": F.K["pass"], "K_run": F.K["run"], "CARRY": F.CARRY, "QB_K": F.QB_K,
           "SEASON_DECAY": F.SEASON_DECAY}
    best = tune_score(st)
    print(f"start: RMSE {best:.4f}  {cur} {st}")
    for p in range(passes):
        for name, grid in FEATURE_GRID.items():
            for v in grid:
                if v == cur[name]:
                    continue
                set_feature(name, v)
                sc = tune_score(st)
                if sc < best - 1e-4:
                    best, cur[name] = sc, v
                    print(f"  {name}={v}: RMSE {sc:.4f}")
            set_feature(name, cur[name])
        for name, grid in MODEL_GRID.items():
            metric = "logloss_logit" if name == "logit_C" else "rmse_lamar"
            base_sc = tune_score(st, metric)
            for v in grid:
                trial = dict(st, **{name: v})
                sc = tune_score(trial, metric)
                if sc < base_sc - 1e-5:
                    base_sc, st = sc, trial
                    print(f"  {name}={v}: {metric} {sc:.4f}")
        best = tune_score(st)
        print(f"pass {p + 1}: RMSE {best:.4f}  {cur} {st}")
    return cur, st


# ---------------------------------------------------------------- main

def coefficients(g, st):
    """Stage 1 refit on every played game since 2016, in points per unit of each feature."""
    cols = CORE + injury_cols(g)
    data = played(g)
    m = base_model(st["alpha"]).fit(X(data, cols), target(data, st["margin_w"]))
    coef = m.named_steps["ridge"].coef_ / m.named_steps["standardscaler"].scale_
    sd = X(data, cols).std(axis=0)
    return pl.DataFrame({"feature": cols, "coef": coef, "points_per_sd": coef * sd}).sort(
        pl.col("points_per_sd").abs(), descending=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()
    st = dict(SETTINGS)
    if args.tune:
        feats, st = tune()
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "tuned.json").write_text(json.dumps({"features": feats, "models": st}, indent=1))
    g = F.build(write=True, verbose=False) if args.tune else pl.read_parquet(PROCESSED / "games.parquet")
    g = walk_forward(g, st)
    t = tested(g)

    rows = [{"season": s, **score(t.filter(pl.col("season") == s))} for s in sorted(t["season"].unique())]
    rows += [{"season": "2019-2022 (tuning)", **score(t.filter(pl.col("season") < HOLDOUT_FROM))},
             {"season": "2023+ (holdout)", **score(t.filter(pl.col("season") >= HOLDOUT_FROM))},
             {"season": "all", **score(t)}]
    table = pl.DataFrame(rows, infer_schema_length=None).with_columns(pl.col("season").cast(pl.String))
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.write_csv(RESULTS / "backtest_by_season.csv")
    g.filter(pl.col("final").is_not_null()).select(
        "game_id", "season", "week", "gameday", "home_team", "away_team", "result", "home_win",
        "vegas_home_margin", "p_vegas", "base", "bias_diff", "final", "sd", "p_logit", "p_normal",
    ).write_csv(RESULTS / "oos_predictions.csv")
    coefs = coefficients(g, st)
    coefs.write_csv(RESULTS / "coefficients.csv")

    with pl.Config(tbl_rows=40, tbl_cols=20, tbl_width_chars=220):
        print(table)
        print(coefs.head(20))
    data = played(g).filter(pl.col("base").is_not_null(), pl.col("season") < g["season"].max())
    c2 = ols(X(data, STAGE2), target(data, st["margin_w"]))
    print("stage 2 (2017-2025):", dict(zip(STAGE2, np.round(c2, 3))))
    print(f"saved {RESULTS}")


if __name__ == "__main__":
    main()
