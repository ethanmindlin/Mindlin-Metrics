"""Builds the college football pages' data: app/data/cfb/*.json.

    meta.json    update time, season, BURROW's fitted coefficients and the logit/simulation blend weight
    teams.json   every Division I team: record, results, current ratings, strength of schedule and QBs
    sim.json     the drive models, which the site's Game Simulator runs live (app/cfb_sim.py)
    about.json   backtest, this season's record, the QB aging curve, simulation calibration

The models are the ones used for this season in the walk-forward backtest (fit on 2016 to last season).

Usage:
    python -m cfb.site
"""
import json
import re
from collections import defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from cfb import features as F
from cfb import models as M
from cfb import simulate as S
from cfb.config import RAW, RESULTS, ROOT

OUT = ROOT / "app" / "data" / "cfb"
STARS = [("5 stars", 98.0), ("4 stars", 92.0), ("3 stars", 85.0), ("Unrated", None)]


def r(x, n=3):
    return None if x is None or x != x else round(float(x), n)


def fit_season(g, season):
    st = M.SETTINGS
    wf = M.walk_forward(g, st)
    raw = wf.with_columns(base=pl.col("base") - pl.col("level_adj"))
    _, gap = M.level_walk(raw, st["level_decay"], st["level_shrink"], st["level_w"])
    tr = M.played(wf).filter(pl.col("season") < season)
    c1 = M.coefficients(tr, st)
    tr2 = tr.filter(pl.col("base").is_not_null())
    c2 = M.ols(M.X(tr2, M.STAGE2), M.target(tr2, st["margin_w"]))
    cols = M.logit_cols(M.CORE)
    lm = M.logit(M.X(tr2, cols), tr2["home_win"].to_numpy(), st["logit_C"])
    return wf, {"stage1": dict(zip(c1["feature"], c1["coef"])), "stage1_sd": dict(zip(M.CORE, M.X(tr, M.CORE).std(axis=0).tolist())),
                "stage2": dict(zip(M.STAGE2, c2.tolist())), "logit": dict(zip(cols, (lm[-1].coef_[0] / lm[0].scale_).tolist())),
                "level_gap": gap, "slope_succ": F.SLOPE_SUCC, "train": [int(tr["season"].min()), int(tr["season"].max())], "n_train": tr.height}


def team_rows(g, extra, coefs, bias, rates_now, season):
    """Every Division I team's current numbers. net = offense + defense + quarterback + Vegas gap, in points against an average
    FBS team at a neutral site."""
    info = {x["team_id"]: x for x in pl.read_parquet(RAW / "teams" / "all.parquet").iter_rows(named=True)}
    sg = g.filter(pl.col("season") == season).sort("when")
    end, prof, qbs = extra["history"][season], extra["prof"], extra["qb_now"]
    div, conf, name = {}, {}, {}
    games = defaultdict(list)
    for x in sg.iter_rows(named=True):
        for s, o, sgn in (("home", "away", 1), ("away", "home", -1)):
            t = x[f"{s}_id"]
            div[t], conf[t], name[t] = x[f"{s}_division"], x[f"{s}_conference"], x[f"{s}_team"]
            if x["result"] is not None:
                games[t].append({"opp": int(x[f"{o}_id"]), "name": x[f"{o}_team"], "margin": int(sgn * x["result"]), "for": x[f"{s}_points"],
                                 "against": x[f"{o}_points"], "site": "n" if x["neutral"] else "h" if sgn > 0 else "a", "date": str(x["gameday"]),
                                 "conf": bool(x["conf"])})
    teams = [t for t in end if t > 0 and div.get(t) in F.D1]
    fbs = [t for t in teams if div[t] == "fbs"]
    c1, base = coefs["stage1"], coefs["stage2"]["base"]
    out = {}
    qb_mean = np.mean([qbs[t][0]["talent"] for t in fbs if t in qbs])
    for t in teams:
        e = end[t]
        succ = e["off_succ"] - e["def_succ"]
        core = base * (c1["score_diff"] * e["score"] + (c1["succ_diff"] * (succ * F.SLOPE_SUCC - e["score"]) if e["n_pass"] > 0 else 0)
                       + (c1["mkt_diff"] * (e["mkt"] - e["score"]) if e["n_mkt"] > 0 else 0))
        if div[t] != "fbs":
            core -= base * coefs["level_gap"]
        q = [{**x, "name": prof[x["id"]]["name"], "stars": prof[x["id"]]["stars"], "grade": prof[x["id"]]["grade"],
              "pts": base * (c1["qb_diff"] * (x["talent"] - qb_mean) + c1["qb_change_diff"] * (x["talent"] - x["level"]))} for x in qbs.get(t, [])]
        out[t] = {"core": core, "off_epa": 0.5 * (e["off_pass"] + e["off_run"]), "def_epa": 0.5 * (e["def_pass"] + e["def_run"]), "qbs": q, "e": e, "succ": succ}
    mean = np.mean([out[t]["core"] for t in fbs])
    # one points scale for EPA per play: what a point of EPA has been worth across teams
    x = np.array([out[t]["off_epa"] - out[t]["def_epa"] for t in teams])
    y = np.array([out[t]["core"] - mean for t in teams])
    k = float(x @ y / (x @ x))
    rows = {}
    for t in teams:
        v, i = out[t], info[t]
        e, core = v["e"], v["core"] - mean
        rest = (core - k * (v["off_epa"] - v["def_epa"])) / 2        # what EPA doesn't explain is split evenly
        qb = v["qbs"][0]["pts"] if v["qbs"] else 0.0
        vegas = coefs["stage2"]["bias_diff"] * bias.get(t, 0.0)
        # drop missing and near-white colors, which wouldn't show on the page
        good = [c for c in (i["color"], i["alt_color"]) if re.fullmatch("#[0-9a-fA-F]{6}", c or "") and sum(bytes.fromhex(c[1:])) < 640]
        color, color2 = (good + [None, None])[:2]
        color = color or "#334455"
        w = sum(a["margin"] > 0 for a in games[t])
        cg = [a for a in games[t] if a["conf"]]
        cw = sum(a["margin"] > 0 for a in cg)
        rn = rates_now(t)
        rows[t] = {"id": int(t), "abbr": i["abbreviation"], "name": i["school"], "mascot": i["mascot"], "logo": f"https://a.espncdn.com/i/teamlogos/ncaa/500/{t}.png", "color": color, "color2": color2, "conf": conf[t], "level": div[t].upper(), "record": f"{w}-{len(games[t]) - w}",
                   "conf_record": f"{cw}-{len(cg) - cw}" if cg else None, "net": core + qb + vegas, "off_pts": k * v["off_epa"] + rest,
                   "def_pts": -k * v["def_epa"] + rest, "qb_pts": qb, "vegas_pts": vegas, "score": e["score"], "mkt": e["mkt"], "succ": v["succ"],
                   "pre": e["pre"], "has_plays": bool(e["n_pass"] > 0), "has_lines": bool(e["n_mkt"] > 0), "bias": bias.get(t, 0.0), **{c: e[c] for c in ("off_pass", "off_run", "def_pass", "def_run")}, **rn,
                   "qbs": [{**{c: x[c] for c in ("name", "stars", "year", "dropbacks", "starter")}, **{c: r(x[c], 4) for c in ("talent", "level", "pts", "prior")}}
                           for x in v["qbs"] if x["starter"] or x["dropbacks"] >= 5][:5],
                   "games": games[t]}
    # strength of schedule: the average rating of the teams played (lower divisions at their shared rating)
    low = {t: base * coefs["stage1"]["score_diff"] * end[t]["score"] - base * coefs["level_gap"] - mean for t in end if t < 0}
    for t, v in rows.items():
        opp = [rows[a["opp"]]["net"] if a["opp"] in rows else low.get(a["opp"], -45.0) for a in games[t]]
        v["sos"] = float(np.mean(opp)) if opp else None
    for t, v in rows.items():
        rows[t] = {a: (r(b, 4) if isinstance(b, float) else b) for a, b in v.items()}
    return {str(t): v for t, v in rows.items()}


def about_data(wf, season, extra, sim):
    bt = pl.read_csv(RESULTS / "backtest_by_season.csv", schema_overrides={"season": pl.String})
    pick = {n: {x["level"]: x for x in bt.filter(pl.col("season") == lab).iter_rows(named=True)}
            for n, lab in (("tuning", "2019-2022 (tuning)"), ("holdout", "2023+ (holdout)"))}
    t = M.tested(wf).filter(pl.col("season") == season)
    curve = extra["curves"].get(season)
    aging = None
    if curve:
        aging = [{"label": n, "epa": [r(float(F.qb_x(g, y, "fbs") @ np.array(curve)), 3) for y in range(1, 6)]} for n, g in STARS]
    y = sim["home_win"].to_numpy()
    res = sim["result"].abs()
    return {"season": season, **pick, "current": {n: M.score(t.filter(f)) for n, f in ({"all": pl.lit(True)} | M.LEVELS).items() if t.filter(f).height},
            "aging": aging, "sim": {"games": sim.height, "seasons": [int(sim["season"].min()), int(sim["season"].max())],
                                    "pred_abs3": sim["p_abs3"].mean(), "actual_abs3": (res == 3).mean(), "pred_abs7": sim["p_abs7"].mean(),
                                    "actual_abs7": (res == 7).mean(), "logloss_sim": M.logloss(y, sim["p_sim"].to_numpy()),
                                    "logloss_logit": M.logloss(y, sim["p_logit"].to_numpy()), "logloss_blend": M.logloss(y, sim["p_blend"].to_numpy()),
                                    "total_sim": sim["sim_total"].mean(), "total": sim["total"].mean()}}


def compact(d):
    """Numpy arrays to lists of short numbers."""
    if isinstance(d, dict):
        return {k: compact(v) for k, v in d.items()}
    if isinstance(d, np.ndarray):
        whole = bool(np.all(d == np.round(d)))
        return d.astype(int).tolist() if whole else np.round(d, 5).tolist()
    return d


def write(name, data, indent=None):
    (OUT / name).write_text(json.dumps(data, indent=indent, separators=None if indent else (",", ":")), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("building ratings", flush=True)
    g, extra = F.build(write=True)
    season = int(g["season"].max())
    wf, coefs = fit_season(g, season)
    _, bias = M.bias_walk(wf, M.SETTINGS["bias_decay"], M.SETTINGS["bias_shrink"])
    sim = pl.read_csv(RESULTS / "sim_backtest.csv")
    print("fitting drive models", flush=True)
    _, dcov, _, rates_now = S.prepare()
    teams = team_rows(g, extra, coefs, bias, rates_now, season)
    now = datetime.now(ZoneInfo("America/New_York"))
    write("teams.json", teams)
    write("sim.json", compact(S.fit(dcov, season)))
    write("about.json", about_data(wf, season, extra, sim), 1)
    write("meta.json", {"updated_at": now.isoformat(timespec="seconds"), "season": season, "coefs": coefs, "w_logit": S.blend_weight(sim, season)}, 1)
    print(f"wrote {OUT}: {len(teams)} teams")


if __name__ == "__main__":
    main()
