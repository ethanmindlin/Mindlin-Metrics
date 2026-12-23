"""Builds the NFL pages' data: app/data/nfl/*.json.

    meta.json      update time, season, weeks, the current week, LAMAR's fitted coefficients
                   (stage 1, stage 2, logistic) and the logit/simulation blend weight
    teams.json     every team: name, logo, colors, record, current ratings and QB, and its
                   net rating split into offense, defense, QB and the Vegas adjustment
    games.json     every game this season: LAMAR's margin, the factors behind it, the Vegas line,
                   win probability, and the simulated margin distribution (centered on LAMAR)
    matchups.json  simulated margins for every home/away pairing, for the Game Simulator
    about.json     backtest, this season's record, coefficients, simulation calibration
    clutch.json    clutch ratings: teams this season and QBs with past seasons decayed (nfl/clutch.py)

The models are the ones used for this season in the walk-forward backtest (fit on 2016 to last
season), so the site shows exactly what the backtest scored.

Usage:
    python -m nfl.site                 # everything (about 5 minutes)
    python -m nfl.site --no-matchups   # keep the existing matchups.json
"""
import argparse
import json
import math
from collections import defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from nfl import clutch as C
from nfl import models as M
from nfl import simulate as S
from nfl.config import PROCESSED, ROOT
from nfl.features import RIDGE, read

OUT = ROOT / "app" / "data" / "nfl"
SIMS_GAME, SIMS_MATCHUP = 10_000, 4_000
W_PASS = 0.58
QB_FEATS = {"qb_diff": "qb_talent", "qb_yoe_diff": "qb_yoe", "qb_change_diff": "qb_vs_team"}
GROUPS = [  # breakdown rows: label, stage-1 features
    ("Offense", ["off_diff"]), ("Defense", ["def_diff"]),
    ("Success rate and special teams", ["succ_diff", "st_diff"]), ("Earlier Vegas lines", ["mkt_diff"]),
    ("Quarterback", list(QB_FEATS)),
    ("Rest", ["rest_diff", "short_diff", "bye_diff"]), ("Home field", ["home"]), ("Playoff game", ["playoff"]),
]


def r(x, n=3):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


# ---------------------------------------------------------------- models for this season

def fit_season(g, season):
    st = M.SETTINGS
    wf = M.walk_forward(g, st)
    cols = M.CORE + M.injury_cols(g)
    data = M.played(wf)
    tr = data.filter(pl.col("season") < season)
    m1 = M.base_model(st["alpha"]).fit(M.X(tr, cols), M.target(tr, st["margin_w"]))
    c1 = m1.named_steps["ridge"].coef_ / m1.named_steps["standardscaler"].scale_
    sd1 = M.X(tr, cols).std(axis=0)
    tr2 = tr.filter(pl.col("base").is_not_null())
    y = tr2["result"].to_numpy().astype(float)
    c2 = M.ols(M.X(tr2, M.STAGE2), M.target(tr2, st["margin_w"]))
    sd = float(np.sqrt(np.mean((y - M.X(tr2, M.STAGE2) @ c2) ** 2)))
    logit_cols = cols + ["div_base", "bias_diff"]
    lm = M.fractional_logit(M.X(tr2, logit_cols), tr2["home_win"].to_numpy(), st["logit_C"])
    cl = lm[-1].coef_[0] / lm[0].scale_
    return wf, {
        "stage1": {c: float(v) for c, v in zip(cols, c1)},
        "stage1_sd": {c: float(v) for c, v in zip(cols, sd1)},
        "stage2": {c: float(v) for c, v in zip(M.STAGE2, c2)},
        "logit": {c: float(v) for c, v in zip(logit_cols, cl)},
        "sd": sd, "train": [int(tr["season"].min()), int(tr["season"].max())], "n_train": tr.height,
    }


def team_bias(wf, season):
    """Each team's Vegas gap entering its next game (the same recursion as models.add_bias)."""
    st = M.SETTINGS
    sw, ww = defaultdict(float), defaultdict(float)
    done = wf.filter(pl.col("season") == season, pl.col("result").is_not_null(),
                     pl.col("vegas_home_margin").is_not_null(), pl.col("base").is_not_null()).sort("gameday")
    for _, games in done.group_by("gameday", maintain_order=True):
        for x in games.iter_rows(named=True):
            err = x["base"] - x["vegas_home_margin"]
            for t, e in ((x["home_team"], err), (x["away_team"], -err)):
                sw[t] = st["bias_decay"] * sw[t] + e
                ww[t] = st["bias_decay"] * ww[t] + 1
    return {t: sw[t] / (ww[t] + st["bias_shrink"]) for t in sw}


# ---------------------------------------------------------------- teams

def team_info():
    t = read("teams").filter(~pl.col("team_abbr").is_in(["OAK", "SD", "STL", "LAR"]))
    return {x["team_abbr"]: {"abbr": x["team_abbr"], "name": x["team_nick"], "full": x["team_name"],
                             "city": x["team_name"].removesuffix(" " + x["team_nick"]),
                             "logo": x["team_logo_espn"], "color": x["team_color"], "color2": x["team_color2"],
                             "conf": x["team_conf"], "division": x["team_division"]}
            for x in t.iter_rows(named=True)}


def records(sg):
    rec = defaultdict(lambda: [0, 0, 0])
    for x in sg.filter(pl.col("result").is_not_null()).sort("gameday").iter_rows(named=True):
        h, a, res = x["home_team"], x["away_team"], x["result"]
        rec[h][0 if res > 0 else 1 if res < 0 else 2] += 1
        rec[a][0 if res < 0 else 1 if res > 0 else 2] += 1
    return rec


def fmt_rec(w):
    return f"{w[0]}-{w[1]}" + (f"-{w[2]}" if w[2] else "")


def team_state(sg, qb_names, rates_by, stadium):
    """Current ratings: the pre-game ratings of each team's next game (its last game once the season ends)."""
    state = {}
    rows = sg.sort("gameday").iter_rows(named=True)
    for x in rows:
        for s in ("home", "away"):
            t = x[f"{s}_team"]
            if t in state and state[t]["_next"]:
                continue
            qb = x[f"{s}_qb_used"]
            rate = rates_by.get((x["game_id"], t), {})
            state[t] = {
                "_next": x["result"] is None,
                "off_pass": x[f"{s}_off_pass"], "off_run": x[f"{s}_off_run"],
                "def_pass": x[f"{s}_def_pass"], "def_run": x[f"{s}_def_run"],
                "mkt": x[f"{s}_mkt"], "succ": x[f"{s}_succ"], "st": x[f"{s}_st"],
                "qb_talent": x[f"{s}_qb_talent"], "qb_cpoe": x[f"{s}_qb_cpoe"], "qb_press_z": x[f"{s}_qb_press_z"],
                "qb_yoe": min(x[f"{s}_qb_yoe"], 10) if x[f"{s}_qb_yoe"] is not None else None,
                "qb_vs_team": x[f"{s}_qb_vs_team"], "qb": qb_names.get(qb, qb), "qb_id": qb,
                "pace": rate.get("pace"), "aggr": rate.get("aggr"), "rz_off": rate.get("rz_off"),
                "rz_def": rate.get("rz_def"), "pass_rate": x.get(f"{s}_pass_rate"),
                **stadium.get(t, {"dome": 0.0, "wind": 8.0}),
            }
    for v in state.values():
        v.pop("_next")
        for k in list(v):
            if isinstance(v[k], float) and math.isnan(v[k]):
                v[k] = None
    return state


def net_split(state, coefs, bias):
    """Points against a league-average team on a neutral field, by source."""
    c1, c2 = coefs["stage1"], coefs["stage2"]
    teams = list(state)
    comp = {t: {"off": W_PASS * (state[t]["off_pass"] or 0) + (1 - W_PASS) * (state[t]["off_run"] or 0),
                "def": W_PASS * (state[t]["def_pass"] or 0) + (1 - W_PASS) * (state[t]["def_run"] or 0)}
            for t in teams}
    mean = {k: np.mean([comp[t][k] for t in teams]) for k in ("off", "def")}
    rmean = {k: np.mean([state[t][k] or 0 for t in teams]) for k in RIDGE}
    qmean = {f: np.mean([state[t][col] or 0 for t in teams]) for f, col in QB_FEATS.items()}
    out = {}
    for t in teams:
        off = c2["base"] * c1["off_diff"] * (comp[t]["off"] - mean["off"])
        dfn = c2["base"] * c1["def_diff"] * (comp[t]["def"] - mean["def"])
        qb = c2["base"] * sum(c1[f] * ((state[t][col] or 0) - qmean[f]) for f, col in QB_FEATS.items())
        form, mkt = (c2["base"] * sum(c1[f"{k}_diff"] * ((state[t][k] or 0) - rmean[k]) for k in ks)
                     for ks in (("succ", "st"), ("mkt",)))
        vg = c2["bias_diff"] * bias.get(t, 0.0)
        out[t] = {"net": off + dfn + form + mkt + qb + vg, "off_pts": off, "def_pts": dfn, "form_pts": form, "mkt_pts": mkt,
                  "qb_pts": qb, "vegas_pts": vg}
    return out, mean


def with_injuries(split, state, coefs):
    """Adds to each team's points (net_split): rating, with today's injuries; healthy, with every injured starter back; and the injured
    with `back`, the points he adds when he alone returns. That is LAMAR's own prediction with him playing minus the one without him:
    his absence stops counting, and the return term counts for the games he missed. A starter gone for months adds little, because the
    team's ratings already come from games without him; credit for the return didn't make predictions better (MODEL_PLAN.md, 5).
    Both are measured against the average healthy team, like SHAQ's."""
    c1, base = coefs["stage1"], coefs["stage2"]["base"]
    c_back, c_new = c1.get("back_all_diff", 0.0), c1.get("new_all_diff", 0.0)
    now, hurt = defaultdict(float), defaultdict(list)
    path = PROCESSED / "injury_report.parquet"
    if path.exists():
        rep = pl.read_parquet(path)
        nxt = rep.sort(pl.col("game_id").str.split("_").list.get(1).cast(pl.Int32)).group_by("team", maintain_order=True).agg(pl.col("game_id").first())
        for x in rep.join(nxt, on=["team", "game_id"], how="semi").iter_rows(named=True):
            play = base * (c_back * x["w_back"] + c_new * x["w_new"])
            miss = base * c1.get(f"out_{x['key']}_diff", 0.0) * x["w"]
            now[x["team"]] += miss if x["out"] else play if x["back"] else 0.0
            if x["out"]:
                hurt[x["team"]].append({"name": x["name"], "pos": x["position"], "status": x["status"], "injury": x["injury"], "back": play - miss})
    path = PROCESSED / "hurt_qbs.parquet"
    if path.exists():
        def points(s):
            return base * sum(c1[f] * (min(s[col] or 0, 10) if col == "qb_yoe" else s[col] or 0) for f, col in QB_FEATS.items())
        best = {}
        for x in pl.read_parquet(path).iter_rows(named=True):
            gain = points(x) - points(state[x["team"]])
            if x["gsis_id"] != state[x["team"]]["qb_id"] and gain > best.get(x["team"], (0.0,))[0]:      # a better starter only: the best one plays
                best[x["team"]] = gain, x
        for t, (gain, x) in best.items():
            hurt[t].append({"name": x["name"], "pos": "QB", "status": x["status"], "injury": x["injury"], "back": gain})
    healthy = {t: s["net"] + now[t] + sum(p["back"] for p in hurt[t]) for t, s in split.items()}
    mean = float(np.mean(list(healthy.values())))
    for t, s in split.items():
        s.update(rating=s["net"] + now[t] - mean, healthy=healthy[t] - mean)
    return {t: sorted(({**p, "back": r(p["back"], 2)} for p in hurt[t]), key=lambda p: -p["back"]) for t in split}


# ---------------------------------------------------------------- games

def breakdown(x, coefs):
    c1, c2 = coefs["stage1"], coefs["stage2"]
    rows = []
    for label, feats in GROUPS:
        v = c2["base"] * sum(c1[f] * (x[f] or 0) for f in feats)
        rows.append([label, r(v, 2)])
    inj = [f for f in c1 if f.startswith(("out_", "back_", "new_"))]
    rows.append(["Injuries", r(c2["base"] * sum(c1[f] * (x[f] or 0) for f in inj), 2)])
    rows.append(["Divisional game", r(c2["div_base"] * (x["div_base"] or 0), 2)])
    rows.append(["Vegas gap", r(c2["bias_diff"] * (x["bias_diff"] or 0), 2)])
    return rows


TIER_NAME = {"1": "top", "2": "second-tier", "3": "third-tier"}
GRP_NAME = {"WR": "WR", "TE": "TE", "RB": "RB", "RUSH": "pass rusher", "OL": "OL", "LB": "LB", "DB": "DB"}


def injury_lists(coefs):
    """game_id -> team -> expected starters who are out, questionable, returning or new to the team, with
    what each is worth to his team's margin: stage 1 coefficient times stage 2's base coefficient, times
    his weight (out: w, the share of the team's rating built with him; returning: w_back, the games he
    missed; new: w_new, the games before he joined). Returns and new starters show from weight 0.25."""
    path = PROCESSED / "injury_report.parquet"
    if not path.exists():
        return {}
    c1, base = coefs["stage1"], coefs["stage2"]["base"]
    out = defaultdict(lambda: defaultdict(list))
    show = 0.25
    rep = pl.read_parquet(path).filter(
        pl.col("out") | pl.col("status").is_not_null()
        | (pl.col("back") & (pl.max_horizontal("w_back", "w_new") >= show)))
    for row in rep.iter_rows(named=True):
        if row["out"]:
            kind, weight, coef = "out", row["w"], c1.get(f"out_{row['key']}_diff", 0.0)
        elif row["back"] and max(row["w_back"], row["w_new"]) >= show:
            kind = "back" if row["w_back"] >= row["w_new"] else "new"
            weight = row["w_back"] if kind == "back" else row["w_new"]
            coef = c1.get(f"{kind}_all_diff", 0.0)
        else:
            kind, weight, coef = "questionable", None, 0.0
        grp, _, tier = row["key"].partition("_")
        out[row["game_id"]][row["team"]].append({
            "name": row["name"], "pos": row["position"], "status": row["status"], "injury": row["injury"], "kind": kind,
            "role": f"{TIER_NAME[tier]} {GRP_NAME[grp]}" if tier else f"starting {GRP_NAME[grp]}",
            "weight": r(weight, 2) if weight is not None else None,
            "worth": r(base * coef * weight, 2) if weight is not None else None})
    for teams in out.values():
        for lst in teams.values():
            lst.sort(key=lambda p: ({"out": 0, "questionable": 1, "back": 2, "new": 3}[p["kind"]], -abs(p["worth"] or 0)))
    return out


def hist(margins, weights=None, lim=60):
    m = np.clip(margins.astype(int), -lim, lim)
    p = np.bincount(m + lim, weights=weights, minlength=2 * lim + 1)
    nz = np.flatnonzero(p)
    lo, hi = nz.min(), nz.max()
    return {"lo": int(lo - lim), "p": [round(float(v), 5) for v in (p[lo:hi + 1] / p.sum())]}


def blend_weight(season):
    """Logit share of the win probability: chosen walk-forward on every simulation-backtest season before
    this one (nfl.simulate.blend_weight)."""
    path = M.RESULTS / "sim_backtest.csv"
    if not path.exists():
        return S.BLEND_DEFAULT
    return S.blend_weight(pl.read_csv(path), season)


def build_games(sg, wf_season, coefs, dm, rates_by, info, w_logit, rng):
    rec_all = records(sg)
    injuries = injury_lists(coefs)
    order = sg.sort(["gameday", "gametime"])
    running = defaultdict(lambda: [0, 0, 0])
    out = []
    for x in order.iter_rows(named=True):
        p = wf_season[x["game_id"]]
        final = p["final"]
        cov = S.side_covariates(x, rates_by)
        h, a = S.simulate_game(dm, cov, x["season"], x["game_type"], SIMS_GAME, rng)
        mg = (h - a).astype(int)
        w = S.tilt(mg, final)
        p_sim = float(w[mg > 0].sum() + 0.5 * w[mg == 0].sum())
        p_win = w_logit * p["p_logit"] + (1 - w_logit) * p_sim
        done = x["result"] is not None
        if done:
            res = x["result"]
            for t, sgn in ((x["home_team"], 1), (x["away_team"], -1)):
                running[t][0 if res * sgn > 0 else 1 if res * sgn < 0 else 2] += 1

        def side(s):
            t = x[f"{s}_team"]
            return {"abbr": t, "score": x[f"{s}_score"], "qb": p[f"{s}_qb"],
                    "injuries": None if done else injuries.get(x["game_id"], {}).get(t, []),
                    "record": fmt_rec(running[t] if done else rec_all[t]),
                    "rest": x[f"{s}_rest"]}
        out.append({
            "id": x["game_id"], "week": x["week"], "type": x["game_type"], "date": x["gameday"],
            "time": x["gametime"], "neutral": x["location"] == "Neutral", "div": bool(x["div"]),
            "roof": x["roof"], "stadium": x["stadium"],
            "home": side("home"), "away": side("away"), "final": done,
            "spread": r(final, 2), "base": r(p["base"], 2), "vegas": r(x["spread_line"], 1),
            "total_line": r(x["total_line"], 1), "sim_total": r(float((h + a) @ w), 1),
            "p_logit": r(p["p_logit"], 4), "p_sim": r(p_sim, 4), "p_win": r(p_win, 4),
            "p_vegas": r(p["p_vegas"], 4),
            "factors": breakdown(p, coefs), "dist": hist(mg, w),
        })
    return out


# ---------------------------------------------------------------- simulator matchups

def build_matchups(state, dm, season, rng):
    out = {}
    teams = sorted(state)
    for hm in teams:
        for aw in teams:
            if hm == aw:
                continue
            cov = []
            for t, o in ((hm, aw), (aw, hm)):
                cov.append({"off_pass": state[t]["off_pass"], "off_run": state[t]["off_run"],
                            "opp_def_pass": state[o]["def_pass"], "opp_def_run": state[o]["def_run"],
                            "qb": state[t]["qb_talent"], "aggr": state[t]["aggr"], "pace": state[t]["pace"] or 1.0,
                            "rz_off": state[t]["rz_off"], "rz_def": state[o]["rz_def"],
                            "dome": state[hm]["dome"], "wind": 0.0 if state[hm]["dome"] else state[hm]["wind"],
                            "cold": 0.0})
            h, a = S.simulate_game(dm, cov, season, "REG", SIMS_MATCHUP, rng)
            hh = hist(h - a)
            out[f"{hm}|{aw}"] = {"lo": hh["lo"], "n": [int(round(v * SIMS_MATCHUP)) for v in hh["p"]],
                                 "total": r(float((h + a).mean()), 1)}
    return out


# ---------------------------------------------------------------- about

def about_data(wf, season, coefs):
    bt = pl.read_csv(M.RESULTS / "backtest_by_season.csv", schema_overrides={"season": pl.String})
    rows = {x["season"]: x for x in bt.iter_rows(named=True)}
    cur = M.tested(wf).filter(pl.col("season") == season)
    pairs = [[r(f, 2), int(y)] for f, y in zip(cur["final"], cur["result"])]
    now = M.score(cur) if cur.height else {}
    sim = None
    path = M.RESULTS / "sim_backtest.csv"
    if path.exists():
        d = pl.read_csv(path)
        res = d["result"].to_numpy()
        sim = {"games": d.height, "seasons": [int(d["season"].min()), int(d["season"].max())],
               "pred_abs3": float(d["p_abs3"].mean()), "actual_abs3": float(np.mean(np.abs(res) == 3)),
               "pred_abs7": float(d["p_abs7"].mean()), "actual_abs7": float(np.mean(np.abs(res) == 7)),
               "pred_tie": float(d["p_tie"].mean()), "actual_tie": float(np.mean(res == 0)),
               "logloss_sim": M.logloss(d["home_win"].to_numpy(), d["p_sim"].to_numpy()),
               "logloss_logit": M.logloss(d["home_win"].to_numpy(), d["p_logit"].to_numpy()),
               "logloss_blend": (M.logloss(d["home_win"].to_numpy(), d["p_blend"].to_numpy())
                                 if "p_blend" in d.columns else None)}
    return {"season": season, "holdout": rows.get("2023+ (holdout)"), "tuning": rows.get("2019-2022 (tuning)"),
            "current": now, "pairs": pairs, "sim": sim}


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-matchups", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(11)
    OUT.mkdir(parents=True, exist_ok=True)
    g = pl.read_parquet(PROCESSED / "games.parquet")
    season = int(g["season"].max())
    print("fitting LAMAR", flush=True)
    wf, coefs = fit_season(g, season)
    sg = wf.filter(pl.col("season") == season).join(
        read("schedules").select("game_id", "stadium"), on="game_id", how="left")
    players = read("players", columns=["gsis_id", "display_name"])
    qb_names = dict(zip(players["gsis_id"], players["display_name"]))
    games, dcov, rates_by = S.prepare()
    sched = games.filter(pl.col("season") == season)
    stadium = {}
    for x in sched.group_by("home_team").agg(roof=pl.col("roof").mode().first(), wind=pl.col("wind").mean()).iter_rows(named=True):
        dome = 1.0 if x["roof"] in ("dome", "closed") else 0.0
        stadium[x["home_team"]] = {"dome": dome, "wind": 0.0 if dome else float(x["wind"] or 8.0)}
    info = team_info()
    bias = team_bias(wf, season)
    state = team_state(sg, qb_names, rates_by, stadium)
    split, comp_mean = net_split(state, coefs, bias)
    hurt = with_injuries(split, state, coefs)
    rec = records(sg)
    wf_season = {}
    for x in sg.iter_rows(named=True):
        x["home_qb"] = qb_names.get(x["home_qb_used"], x["home_qb_name"])
        x["away_qb"] = qb_names.get(x["away_qb_used"], x["away_qb_name"])
        wf_season[x["game_id"]] = x
    w_logit = blend_weight(season)

    teams = {}
    for t, s in state.items():
        teams[t] = {**info[t], "record": fmt_rec(rec[t]), "bias": r(bias.get(t, 0.0), 3),
                    **{k: r(v, 4) if isinstance(v, float) else v for k, v in s.items()},
                    **{k: r(v, 2) for k, v in split[t].items()}, "hurt": hurt[t]}
    print("fitting drive models", flush=True)
    dm = S.DriveModels(dcov, season)
    print("simulating this season's games", flush=True)
    game_rows = build_games(sg, wf_season, coefs, dm, rates_by, info,
                            w_logit, rng)
    upcoming = [x["week"] for x in game_rows if not x["final"]]
    now = datetime.now(ZoneInfo("America/New_York"))
    meta = {"updated_at": now.isoformat(timespec="seconds"), "season": season,
            "weeks": sorted({x["week"] for x in game_rows}),
            "current_week": min(upcoming) if upcoming else max(x["week"] for x in game_rows),
            "coefs": coefs, "w_logit": w_logit, "pass_weight": W_PASS,
            "league": {"off": comp_mean["off"], "def": comp_mean["def"]}}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (OUT / "teams.json").write_text(json.dumps(teams, indent=1), encoding="utf-8")
    (OUT / "games.json").write_text(json.dumps(game_rows, separators=(",", ":")), encoding="utf-8")
    (OUT / "about.json").write_text(json.dumps(about_data(wf, season, coefs), indent=1), encoding="utf-8")
    (OUT / "clutch.json").write_text(json.dumps(C.build(season, {t: s["qb_id"] for t, s in state.items()}), indent=1), encoding="utf-8")
    if not args.no_matchups or not (OUT / "matchups.json").exists():
        print("simulating every matchup", flush=True)
        mu = build_matchups(state, dm, season, rng)
        (OUT / "matchups.json").write_text(json.dumps(mu, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
