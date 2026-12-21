"""Quick exploratory checks on the game feature table.


Usage:
    python eda.py
"""
import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

from config import PROCESSED

FEATURES = ["net_edge_sd", "net_edge_dc", "enet_edge_sd", "enet_edge_dc", "adjnet_edge",
            "roster_edge", "efg_edge_sd", "tov_edge_sd", "orb_edge_sd", "ftr_edge_sd",
            "sos_diff", "b2b_diff", "rest_diff", "inactive_diff", "addback_diff",
            "momentum_diff", "clutch_diff"]


def main():
    g = pd.read_csv(PROCESSED / "games.csv")
    pd.set_option("display.width", 200)

    print(f"{len(g)} games\n\nMargin (home - away):")
    print(g.margin.describe().round(2).to_string())

    print("\nHome edge by season (mean margin at non-neutral sites; no_fans share):")
    hc = g[g.home_court == 1]
    print(hc.groupby("season").agg(home_margin=("margin", "mean"), games=("margin", "size"),
                                   no_fans=("no_fans", "mean")).round(2).to_string())

    print("\nCorrelation with margin:")
    print(g[FEATURES + ["margin"]].corr()["margin"].drop("margin").sort_values().round(3).to_string())

    print("\nFour-factor edges: correlation with each other")
    ff = ["efg_edge_sd", "tov_edge_sd", "orb_edge_sd", "ftr_edge_sd"]
    print(g[ff].corr().round(2).to_string())

    print("\nVariance inflation (four factors + net edge + common terms):")
    cols = ["net_edge_sd"] + ff + ["sos_diff", "b2b_diff", "inactive_diff", "addback_diff"]
    X = g[cols].dropna().to_numpy()
    vif = pd.Series([variance_inflation_factor(X, i) for i in range(X.shape[1])], index=cols)
    print(vif.round(2).to_string())

    print("\nMargin by B2B situation (home b2b - away b2b):")
    print(g.groupby("b2b_diff").margin.agg(["mean", "size"]).round(2).to_string())

    print("\nEarly-season noise: correlation of net_edge_sd with margin by games played")
    bins = pd.cut(g.games_played_min, [-1, 5, 15, 30, 50, 90])
    print(g.groupby(bins, observed=True)[["net_edge_sd", "margin"]].apply(
        lambda d: d.net_edge_sd.corr(d.margin)).round(3).to_string())


if __name__ == "__main__":
    main()
