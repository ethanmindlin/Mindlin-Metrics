"""Compare game-margin regressions with a walk-forward backtest.

For each test season from 2018-19 on, every model is trained on all earlier
seasons (weighted toward recent ones) and scored on the test season it has
never seen. The headline metric is pooled out-of-sample RMSE (the regression's
"stderror" on new games), with MAE alongside.

Usage:
    python models.py
Writes results/model_comparison.csv, results/rmse_by_season.csv,
results/best_model_coefficients.csv and results/oos_predictions.csv.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, RidgeCV

from config import PROCESSED, RESULTS, SEASONS, season_start

SEASON_WEIGHT_GRID = [1.0, 0.8, 0.6]  # weight per season of age, 1.0 = all seasons equal
TEST_SEASONS = SEASONS[2:]            # 2018-19 on: at least two seasons of training data

COMMON = ["home_court", "no_fans", "b2b_diff", "inactive_diff", "addback_diff", "sos_diff"]
EXTRAS = ["momentum_diff", "clutch_diff", "hustle_pc1"]


def ff(s):
    return [f"{f}_edge_{s}" for f in ["efg", "tov", "orb", "ftr"]]


BASE_MODELS = {
    "home_only": ["home_court", "no_fans"],
    "net_sd": ["net_edge_sd"] + COMMON,
    "net_dc": ["net_edge_dc"] + COMMON,
    "ff_sd": ff("sd") + COMMON,  # your previous model's structure
    "ff_dc": ff("dc") + COMMON,
    "ff_net_sd": ["net_edge_sd"] + ff("sd") + COMMON,
    "ff_pca1_sd": ["ff_pc1"] + COMMON,
    "ff_pca2_sd": ["ff_pc1", "ff_pc2"] + COMMON,
    "enet_sd": ["enet_edge_sd"] + COMMON,
    "enet_dc": ["enet_edge_dc"] + COMMON,
    "adjnet": ["adjnet_edge"] + [c for c in COMMON if c != "sos_diff"],
    "roster": ["net_edge_dc", "roster_edge", "home_court", "no_fans", "b2b_diff", "sos_diff"],
    # same, with the roster term as value over replacement on a depth chart (features.py, rvor)
    "rvor": ["net_edge_dc", "rvor_edge", "home_court", "no_fans", "b2b_diff", "sos_diff"],
}
STANDINGS = ["eliminated_diff", "tank_diff", "race_diff", "secure_diff"]

MODELS = dict(BASE_MODELS)
for name, cols in BASE_MODELS.items():
    if name != "home_only":
        MODELS[name + "+x"] = cols + EXTRAS
        MODELS[name + "+s"] = cols + STANDINGS
        MODELS[name + "+x+s"] = cols + EXTRAS + STANDINGS
ALL_FEATURES = sorted({c for cols in MODELS.values() for c in cols} | set(ff("dc")))
MODELS["ridge_all"] = ALL_FEATURES
BLENDS = {"blend_ff+enet": ("ff_sd+x+s", "enet_dc+x+s"),
          "blend_roster+adjnet": ("roster+x+s", "adjnet+x+s")}


def hustle_cols(g, side):
    return sorted(c for c in g.columns if c.startswith(f"{side}_h_"))


def add_fold_features(train, test):
    """PCA features fit on the training seasons only."""
    train, test = train.copy(), test.copy()
    # four-factor edges -> principal components
    cols = ff("sd")
    mu, sd = train[cols].mean(), train[cols].std()
    pca = PCA(n_components=2).fit((train[cols] - mu) / sd)
    for df in (train, test):
        pcs = pca.transform((df[cols] - mu) / sd)
        df["ff_pc1"], df["ff_pc2"] = pcs[:, 0], pcs[:, 1]
    # hustle: z-score each team rate, first principal component, home minus away
    hc, ac = hustle_cols(train, "home"), hustle_cols(train, "away")
    stacked = pd.concat([train[hc].set_axis(range(len(hc)), axis=1),
                         train[ac].set_axis(range(len(ac)), axis=1)]).dropna()
    if len(stacked) < 100:  # hustle not available for these seasons
        for df in (train, test):
            df["hustle_pc1"] = 0.0
            df["clutch_diff"] = df["clutch_diff"].fillna(0.0)
            df["roster_edge"] = df["roster_edge"].fillna(0.0)
            df["rvor_edge"] = df["rvor_edge"].fillna(0.0)
        return train, test
    hmu, hsd = stacked.mean(), stacked.std()
    hp = PCA(n_components=1).fit((stacked - hmu) / hsd)
    for df in (train, test):
        zh = ((df[hc].set_axis(range(len(hc)), axis=1) - hmu) / hsd).fillna(0.0)
        za = ((df[ac].set_axis(range(len(ac)), axis=1) - hmu) / hsd).fillna(0.0)
        df["hustle_pc1"] = hp.transform(zh)[:, 0] - hp.transform(za)[:, 0]
    for df in (train, test):
        df["clutch_diff"] = df["clutch_diff"].fillna(0.0)
        df["roster_edge"] = df["roster_edge"].fillna(0.0)
        df["rvor_edge"] = df["rvor_edge"].fillna(0.0)
    return train, test


def season_weights(train, test_season, decay):
    age = season_start(test_season) - train.season.map(season_start) - 1
    return decay ** age.to_numpy()


def fit(name, X, y, w):
    if name == "ridge_all":
        # scale without centring: home_court is ~constant 1 and carries home advantage
        rms = np.sqrt((X ** 2).mean()).replace(0, 1)
        m = RidgeCV(alphas=np.logspace(-2, 4, 25), fit_intercept=False).fit(X / rms, y, sample_weight=w)
        return lambda Z: m.predict(Z / rms)
    m = LinearRegression(fit_intercept=False).fit(X, y, sample_weight=w)
    return m.predict


def walk_forward(g):
    preds = []
    for test_season in TEST_SEASONS:
        tr = g[g.season.map(season_start) < season_start(test_season)]
        te = g[g.season == test_season]
        tr, te = add_fold_features(tr, te)
        out = te[["game_id", "season", "date", "margin", "games_played_min"]].copy()
        for decay in SEASON_WEIGHT_GRID:
            w = season_weights(tr, test_season, decay)
            for name, cols in MODELS.items():
                out[f"{name}|{decay}"] = fit(name, tr[cols], tr.margin, w)(te[cols])
            for bname, (a, b) in BLENDS.items():
                out[f"{bname}|{decay}"] = (out[f"{a}|{decay}"] + out[f"{b}|{decay}"]) / 2
        preds.append(out)
        print(f"  tested {test_season} ({len(te)} games)", flush=True)
    return pd.concat(preds, ignore_index=True)


def score(preds):
    rows = []
    pred_cols = [c for c in preds.columns if "|" in c]
    settled = preds.games_played_min >= 15
    for c in pred_cols:
        name, decay = c.split("|")
        err = preds.margin - preds[c]
        rows.append({"model": name, "season_weight": float(decay),
                     "rmse": np.sqrt((err ** 2).mean()), "mae": err.abs().mean(),
                     "rmse_after_15_games": np.sqrt((err[settled] ** 2).mean())})
    res = pd.DataFrame(rows)
    best = res.loc[res.groupby("model").rmse.idxmin()].sort_values("rmse")
    return res, best


def final_fit(g, name, decay):
    """Fit the chosen model on every season, weighted toward the latest, and report coefficients."""
    latest = SEASONS[-1]
    tr, _ = add_fold_features(g, g.iloc[:1])
    cols = MODELS[name]
    w = decay ** (season_start(latest) - tr.season.map(season_start)).to_numpy()
    m = sm.WLS(tr.margin, tr[cols], weights=w).fit()
    resid_sd = np.sqrt(np.average(m.resid ** 2, weights=w))
    return m, resid_sd


VEGAS_BASE = "rvor+x+s"
BIAS_DECAY = 0.9     # per team game
BIAS_SHRINK = 5.0    # games of weight pulling the bias toward 0


def team_bias(g):
    """Pre-game, recency-weighted average of (my line - Vegas line) per team, within a season.

    Built from the base model's out-of-sample lines, so it only exists from the
    first walk-forward test season on. Positive = I have been rating the team
    higher than Vegas.
    """
    rows = []
    for side, sign in (("home", 1), ("away", -1)):
        rows.append(pd.DataFrame({"game_id": g.game_id, "season": g.season, "date": g.date,
                                  "team": g[f"{side}_id"], "side": side,
                                  "err": sign * (g.my_line - g.vegas_home_margin),
                                  "has_my": g.my_line.notna()}))
    tg = pd.concat(rows).sort_values(["team", "season", "date"])
    bias = np.full(len(tg), np.nan)
    for _, idx in tg.groupby(["team", "season"]).indices.items():
        s = w = 0.0
        err = tg.err.to_numpy()[idx]
        has = tg.has_my.to_numpy()[idx]
        for j, i in enumerate(idx):
            if has[j]:
                bias[i] = s / (w + BIAS_SHRINK)
            if not np.isnan(err[j]):
                s, w = BIAS_DECAY * s + err[j], BIAS_DECAY * w + 1
    tg["bias"] = bias
    piv = tg.pivot_table(index="game_id", columns="side", values="bias")
    return g.game_id.map(piv["home"] - piv["away"])


def vegas_eval(g, preds, decay=1.0):
    path = PROCESSED / "lines.csv"
    if not path.exists():
        print("\nNo data/processed/lines.csv yet; run vegas.py to add the Vegas comparison.")
        return
    lines = pd.read_csv(path)
    g = g.merge(lines[["game_id", "vegas_home_margin"]], on="game_id", how="left")
    g["my_line"] = g.game_id.map(preds.set_index("game_id")[f"{VEGAS_BASE}|{decay}"])
    g["bias_diff"] = team_bias(g)
    base_cols = MODELS[VEGAS_BASE]
    # my_line is the base model's out-of-sample prediction, so these are second-stage fits
    specs = {"my line (no Vegas)": ["my_line"],
             "my line + team bias (no Vegas)": ["my_line", "bias_diff"],
             "vegas only": ["vegas_home_margin"],
             "my line + vegas": ["my_line", "vegas_home_margin"],
             "all base variables + vegas": base_cols + ["vegas_home_margin"]}
    ok = g.vegas_home_margin.notna() & g.bias_diff.notna()
    first_bias = g.loc[g.bias_diff.notna(), "season"].map(season_start).min()
    tests = [s for s in TEST_SEASONS
             if (ok & (g.season == s)).sum() > 100 and season_start(s) > first_bias]
    if not tests:
        print("\nNot enough seasons with both Vegas lines and team-bias history to compare.")
        return
    out = []
    for test_season in tests:
        tr = g[g.season.map(season_start) < season_start(test_season)]
        te = g[(g.season == test_season) & ok]
        tr, te = add_fold_features(tr, te)
        res = te[["game_id", "season", "margin"]].copy()
        for name, cols in specs.items():
            trn = tr.dropna(subset=cols)
            w = season_weights(trn, test_season, decay)
            res[name] = fit(name, trn[cols], trn.margin, w)(te[cols])
        out.append(res)
    res = pd.concat(out)
    rows = []
    for name in specs:
        e = res.margin - res[name]
        rows.append({"model": name, "rmse": np.sqrt((e ** 2).mean()), "mae": e.abs().mean(),
                     **{s: np.sqrt((e[res.season == s] ** 2).mean()) for s in tests}})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "vegas_comparison.csv", index=False)
    print(f"\nVegas comparison on {len(res)} games with lines ({tests[0]} to {tests[-1]}):")
    print(table.round(3).to_string(index=False))

    tr, _ = add_fold_features(g[g.vegas_home_margin.notna() & g.bias_diff.notna()], g.iloc[:1])
    for name in ["my line + team bias (no Vegas)", "my line + vegas"]:
        m = sm.OLS(tr.margin, tr[specs[name]]).fit()
        print(f"\n{name}, fit on all games with lines and bias history:")
        print(pd.DataFrame({"coef": m.params, "t": m.tvalues}).round(3).to_string())


def main():
    g = pd.read_csv(PROCESSED / "games.csv")
    print(f"{len(g)} games, seasons {g.season.min()} to {g.season.max()}")
    preds = walk_forward(g)
    res, best = score(preds)
    RESULTS.mkdir(exist_ok=True)
    preds.to_csv(RESULTS / "oos_predictions.csv", index=False)
    res.sort_values("rmse").to_csv(RESULTS / "model_comparison.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nOut-of-sample results, 2018-19 to now (best season weighting per model):")
    print(best.round(3).to_string(index=False))

    by_season = []
    for _, r in best.head(6).iterrows():
        c = f"{r.model}|{r.season_weight}"
        e = preds.margin - preds[c]
        by_season.append(e.pow(2).groupby(preds.season).mean().pow(0.5).rename(r.model))
    by_season = pd.concat(by_season, axis=1)
    by_season.to_csv(RESULTS / "rmse_by_season.csv")
    print("\nRMSE by test season, top models:")
    print(by_season.round(2).to_string())

    top = best[~best.model.str.startswith(("blend", "ridge"))].iloc[0]
    m, resid_sd = final_fit(g, top.model, top.season_weight)
    coefs = pd.DataFrame({"coef": m.params, "se": m.bse, "t": m.tvalues})
    coefs.to_csv(RESULTS / "best_model_coefficients.csv")
    print(f"\nBest single model: {top.model} (season weight {top.season_weight}), fit on all seasons")
    print(coefs.round(3).to_string())
    print(f"in-sample residual stdev {resid_sd:.2f}, out-of-sample RMSE {top.rmse:.2f}, MAE {top.mae:.2f}")

    vegas_eval(g, preds)


if __name__ == "__main__":
    main()
