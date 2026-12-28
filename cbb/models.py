"""The spread regression and its walk-forward backtest: every season is predicted by a model fit only on earlier ones.

Stage 1  margin ~ home court + team rating + roster + the situational variables (STAGE1)
         and the roster points lost to regulars who sat out
Stage 2  margin ~ stage 1's line + Vegas bias: how far this season's earlier closing lines sat from ours for the two teams.
         The line of the game itself is never used.
         + past: each team's average margin over or under stage 1's line this season, shrunk toward zero (negative: it evens out)
Volatility: the error's standard deviation grows with tempo, with the size of the spread, and early in the season.

There is no archive of injury reports, so the backtest's lines only expect a regular who missed his team's last games to miss more
(chain.py's exp columns). They are a little worse than the site's.

    python -m cbb.models      # backtest -> results/cbb/*.csv
"""
import math

import numpy as np
import polars as pl

from cbb import chain
from cbb import players as P
from cbb.config import RESULTS, current_season

FIRST_TRAIN = 2013
FIRST_TEST = 2015
STAGE1 = ["home", "net", "roster", "sos", "momentum", "out"]
VOL = ["tempo", "big", "few"]
STAGE2 = ["my", "bias", "past"]
BIAS_K = 4.0             # games of weight pulling a team's Vegas bias toward zero
PAST_K = 8.0             # the same for its average result against our line


def norm_cdf(z):
    return np.array([0.5 * (1 + math.erf(x / math.sqrt(2))) for x in z])


def features(g):
    """Home minus away, in points of margin at the two teams' expected tempo."""
    pace = (pl.col("pace_h") + pl.col("pace_a") - P.AVG_POSS) / 100
    z = lambda k: pl.col(k).fill_nan(0.0).fill_null(0.0)   # noqa: E731
    d = lambda k: pl.col(f"{k}_h") - pl.col(f"{k}_a")   # noqa: E731
    return g.with_columns(
        home=1.0 - pl.col("neutral_site").fill_null(False).cast(pl.Float64), exp_poss=pace * 100,
        net=d("net") * pace, roster=d("ros") * pace, sos=d("sos") * pace, momentum=d("mom") * pace,
        rest=pl.col("rest_h").clip(1, 5) - pl.col("rest_a").clip(1, 5), pre=d("pre") * pace,
        out=(z("out_h") - z("out_a")) * pace, exp=(z("exp_h") - z("exp_a")) * pace)


def clean_lines(g):
    """ESPN's stored spread has the favorite backwards in up to 1% of games before 2021. Turn a line around when that is the only way it
    makes sense, and drop the few that make none either way."""
    p, v = 3.3 * pl.col("home") + .5 * pl.col("net") + .5 * pl.col("roster"), pl.col("line")
    g = g.with_columns(line=pl.when((p - v).abs() > 9, (p + v).abs() < (p - v).abs() / 3).then(-v).otherwise(v))
    return g.with_columns(line=pl.when((p - pl.col("line")).abs() > 18).then(None).otherwise(pl.col("line")))


def ols(X, y):
    """Least squares without an intercept: (coefficients, standard errors)."""
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ c
    return c, np.sqrt(np.diag(e @ e / (len(y) - X.shape[1]) * np.linalg.inv(X.T @ X)))


def bias(g, line="my", k=BIAS_K):
    """Vegas bias before every game: this season's (closing line - our line) solved for each team, shrunk toward zero. One season's games."""
    H, A = g["home_id"].to_numpy(), g["away_id"].to_numpy()
    ids = np.unique(np.r_[H, A])
    h, a = np.searchsorted(ids, H), np.searchsorted(ids, A)
    e = (g["line"] - g[line]).to_numpy().astype(float)
    ok = ~np.isnan(e)
    day = g["game_date"].to_numpy()
    M, b = k * np.eye(len(ids)), np.zeros(len(ids))
    out, r = np.zeros(len(g)), np.zeros(len(ids))
    for d in np.unique(day):
        t = np.flatnonzero(day == d)
        out[t] = r[h[t]] - r[a[t]]
        t = t[ok[t]]
        if len(t):
            np.add.at(M, (h[t], h[t]), 1)
            np.add.at(M, (a[t], a[t]), 1)
            np.add.at(M, (h[t], a[t]), -1)
            np.add.at(M, (a[t], h[t]), -1)
            np.add.at(b, h[t], e[t])
            np.add.at(b, a[t], -e[t])
            r = np.linalg.solve(M, b)
    return out, dict(zip(ids.tolist(), r.tolist()))


def past(g, line="my", k=PAST_K):
    """Over/under expected before every game: the sum of this season's (margin - our line) over games played + k. One season's games."""
    H, A = g["home_id"].to_numpy(), g["away_id"].to_numpy()
    ids = np.unique(np.r_[H, A])
    h, a = np.searchsorted(ids, H), np.searchsorted(ids, A)
    e = (g["margin"] - g[line]).to_numpy().astype(float)
    ok = g["fin"].fill_null(False).to_numpy() & ~np.isnan(e)
    day = g["game_date"].to_numpy()
    s, n, out = np.zeros(len(ids)), np.zeros(len(ids)), np.zeros(len(g))
    for d in np.unique(day):
        t = np.flatnonzero(day == d)
        out[t] = s[h[t]] / (n[h[t]] + k) - s[a[t]] / (n[a[t]] + k)
        t = t[ok[t]]
        for i, sign in ((h[t], 1), (a[t], -1)):
            np.add.at(s, i, sign * e[t])
            np.add.at(n, i, 1)
    return out, dict(zip(ids.tolist(), (s / (n + k)).tolist()))


def fit(g, cols, upto):
    tr = g.filter(pl.col("fin"), pl.col("season") < upto, pl.col("season") >= FIRST_TRAIN)
    return ols(tr.select(cols).to_numpy(), tr["margin"].to_numpy())


def walk(g, cols=STAGE1, first=FIRST_TEST, k=BIAS_K, know_outs=False):
    """Out-of-sample lines: `my` (stage 1) and `spread` (stage 2) for every game from `first` on."""
    out = []
    last = g["season"].max()
    for y in range(first, last + 1):
        c, _ = fit(g, cols, y)
        t = g.filter(pl.col("season") == y)
        if not know_outs:
            t = t.with_columns(out=pl.col("exp"))
        t = t.with_columns(my=pl.Series(t.select(cols).to_numpy() @ c))
        out.append(t.with_columns(bias=pl.Series(bias(t, k=k)[0]), past=pl.Series(past(t)[0])))
    o = pl.concat(out)
    res = []
    for y in range(first, last + 1):
        tr = o.filter(pl.col("fin"), pl.col("season") < y, pl.col("bias") != 0)
        t = o.filter(pl.col("season") == y)
        c = ols(tr.select(STAGE2).to_numpy(), tr["margin"].to_numpy())[0] if tr["season"].n_unique() >= 2 else np.array([1.0, .5, 0.0])
        res.append(t.with_columns(spread=pl.Series(t.select(STAGE2).to_numpy() @ c)))
    return pl.concat(res)


def rmse(d, c):
    return float(((d["margin"] - d[c]) ** 2).mean() ** .5)


def vol_x(d):
    return np.c_[(d["exp_poss"] - P.AVG_POSS) / 5, d["spread"].abs() / 10, 1 / (1 + d.select(pl.min_horizontal("n_h", "n_a")).to_series())]


def fit_vol(d):
    """Log of the squared error on VOL: a gamma regression with a log link, by iterated least squares."""
    X = np.c_[np.ones(len(d)), vol_x(d)]
    y = ((d["margin"] - d["spread"]) ** 2).to_numpy() + 1
    b = np.r_[np.log(y.mean()), 0, 0, 0]
    for _ in range(50):
        mu = np.exp(X @ b)
        step = np.linalg.lstsq(X, (y - mu) / mu, rcond=None)[0]
        b = b + step
        if np.abs(step).max() < 1e-8:
            break
    return dict(zip(["const", *VOL], b.tolist()))


def sd_of(d, v):
    x = v["const"] + vol_x(d) @ np.array([v[k] for k in VOL])
    return np.sqrt(np.maximum(np.exp(x) - 1, 1))


def with_odds(o, first=FIRST_TEST + 2):
    """Adds each game's standard deviation and win probability, from volatility fit on earlier seasons."""
    out = []
    for y in range(first, o["season"].max() + 1):
        t = o.filter(pl.col("season") == y)
        sd = sd_of(t, fit_vol(o.filter(pl.col("fin"), pl.col("season") < y)))
        out.append(t.with_columns(sd=pl.Series(sd), p_win=pl.Series(norm_cdf(t["spread"].to_numpy() / sd))))
    return pl.concat(out)


def final_model(g, o, season):
    """Coefficients for `season`'s games, fit on every season before it. `o`: every season from walk()."""
    c, se = fit(g, STAGE1, season)
    tr = g.filter(pl.col("fin"), pl.col("season") < season, pl.col("season") >= FIRST_TRAIN)
    lines = o.filter(pl.col("fin"), pl.col("season") < season, pl.col("bias") != 0)
    c2, se2 = ols(lines.select(STAGE2).to_numpy(), lines["margin"].to_numpy())
    past = o.filter(pl.col("fin"), pl.col("season") < season)
    shown = past.filter(pl.col("season") >= FIRST_TEST + 2)
    return {"stage1": dict(zip(STAGE1, c.tolist())), "stage1_se": dict(zip(STAGE1, se.tolist())),
            "x_sd": {**{k: float(tr[k].std()) for k in STAGE1}, **{k: float(lines[k].std()) for k in STAGE2[1:]}},
            "stage2": dict(zip(STAGE2, c2.tolist())), "stage2_se": dict(zip(STAGE2, se2.tolist())),
            "vol": fit_vol(past), "sd": rmse(shown, "spread"), "n": len(tr), "seasons": [FIRST_TRAIN, season - 1]}


def accuracy(d):
    """Errors and picks on finished games, all of them and those with a closing line."""
    d = d.filter(pl.col("fin"), pl.col("margin") != 0)
    v = d.filter(pl.col("line").is_not_null(), pl.col("line") != 0)
    pick = lambda x, c: round(100 * float(((x[c] > 0) == (x["margin"] > 0)).mean()), 1) if len(x) else None   # noqa: E731
    return {"n": len(d), "rmse": round(rmse(d, "spread"), 2) if len(d) else None, "picked": pick(d, "spread"), "n_line": len(v),
            "rmse_line": round(rmse(v, "spread"), 2) if len(v) else None, "rmse_vegas": round(rmse(v, "line"), 2) if len(v) else None,
            "picked_line": pick(v, "spread"), "picked_vegas": pick(v, "line")}


def backtest():
    """(games, out-of-sample lines with odds, chain's states, out-of-sample lines from the first season on)"""
    g, state = chain.run()
    g = clean_lines(features(g))
    w = walk(g)
    return g, with_odds(w), state, w


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    g, o, _, w = backtest()
    now = current_season()
    rows = [{"season": y, **accuracy(o.filter(pl.col("season") == y))} for y in range(o["season"].min(), now + 1)]
    past = o.filter(pl.col("season") < now)
    rows.append({"season": 0, **accuracy(past)})
    t = pl.DataFrame(rows)
    t.write_csv(RESULTS / "backtest.csv")
    print(t)
    k = with_odds(walk(g, know_outs=True)).filter(pl.col("season") < now)
    print("knowing who sat out:", accuracy(k))
    m = final_model(g, w, now)
    print({a: (round(b, 3), round(m["stage1_se"][a], 3)) for a, b in m["stage1"].items()}, m["stage2"], m["vol"])


if __name__ == "__main__":
    main()
