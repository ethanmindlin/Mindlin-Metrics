"""Fit the models the website uses and save them to site_data/model.json.

Stage 1 ("my line"): the best backtest model, rvor+x+s, fit on every completed season
before the current one, so current-season predictions are out of sample.
Stage 2, fit on past games' out-of-sample lines (results/oos_predictions.csv):
  with a Vegas line:     margin ~ my_line + vegas
  without a Vegas line:  margin ~ my_line + team bias (recency-weighted my line - Vegas)
Each stage-2 model's out-of-sample RMSE (results/vegas_comparison.csv) is its spread SD.

Run after models.py whenever the backtest changes (once a season is plenty).

Usage:
    python site_model.py
"""
import json

import numpy as np
import pandas as pd

from config import CURRENT_SEASON, PROCESSED, RESULTS, ROOT, season_start
from models import MODELS, VEGAS_BASE, add_fold_features, team_bias

OUT = ROOT / "site_data" / "model.json"


def ols(X, y):
    """Least squares without an intercept: (coefficients, standard errors), keyed by column."""
    A, b = X.to_numpy(float), y.to_numpy(float)
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    resid = b - A @ coef
    s2 = resid @ resid / (len(b) - A.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(A.T @ A)))
    return dict(zip(X.columns, coef.round(6).tolist())), dict(zip(X.columns, se.round(6).tolist()))


def main():
    g = pd.read_csv(PROCESSED / "games.csv")
    past = g[g.season.map(season_start) < season_start(CURRENT_SEASON)].copy()

    tr, _ = add_fold_features(past, past.iloc[:1])
    cols = MODELS[VEGAS_BASE]
    stage1, stage1_se = ols(tr[cols], tr.margin)
    resid = tr.margin - tr[cols].to_numpy(float) @ np.array([stage1[c] for c in cols])

    # stage 2 on the walk-forward (out-of-sample) lines
    lines = pd.read_csv(PROCESSED / "lines.csv")
    preds = pd.read_csv(RESULTS / "oos_predictions.csv")
    h = g.merge(lines[["game_id", "vegas_home_margin"]], on="game_id", how="left")
    h["my_line"] = h.game_id.map(preds.set_index("game_id")[f"{VEGAS_BASE}|1.0"])
    h["bias_diff"] = team_bias(h)
    ok = h.vegas_home_margin.notna() & h.bias_diff.notna() & h.my_line.notna()
    with_line, with_line_se = ols(h.loc[ok, ["my_line", "vegas_home_margin"]], h.loc[ok, "margin"])
    no_line, no_line_se = ols(h.loc[ok, ["my_line", "bias_diff"]], h.loc[ok, "margin"])
    comp = pd.read_csv(RESULTS / "vegas_comparison.csv").set_index("model").rmse

    model = {
        "trained_through": past.season.max(),
        "stage1": {"features": cols, "coef": stage1, "se": stage1_se, "n": int(len(tr)),
                   "seasons": [tr.season.min(), tr.season.max()],
                   "insample_sd": float(np.sqrt((resid ** 2).mean())),
                   # spread of each input, for the site's standardized (per 1 SD) effects
                   "x_sd": {c: round(float(tr[c].std()), 4) for c in cols},
                   "x_mean_abs": {c: round(float(tr[c].abs().mean()), 4) for c in cols}},
        "with_line": {"coef": with_line, "se": with_line_se, "sd": round(float(comp["my line + vegas"]), 3)},
        "no_line": {"coef": no_line, "se": no_line_se, "n": int(ok.sum()),
                    "sd": round(float(comp["my line + team bias (no Vegas)"]), 3),
                    "x_sd": {"bias_diff": round(float(h.loc[ok, "bias_diff"].std()), 4)},
                    "x_mean_abs": {"bias_diff": round(float(h.loc[ok, "bias_diff"].abs().mean()), 4)},
                    "mae": round(float(pd.read_csv(RESULTS / "vegas_comparison.csv").set_index("model")
                                       .mae["my line + team bias (no Vegas)"]), 3)},
        "bias": {"decay": 0.9, "shrink": 5.0},
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(model, indent=1))
    print(json.dumps({k: model[k] for k in ("stage1", "with_line", "no_line")}, indent=1))
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
