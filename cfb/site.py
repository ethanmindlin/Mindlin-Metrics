"""Builds the college football pages' data: app/data/cfb/*.json.

    meta.json    update time, season, LAMAR's fitted coefficients and the logit/simulation blend weight
    teams.json   every Division I team: record, results, current ratings, strength of schedule and QBs
    games.json   every Division I game this season: spread, win probability, lines, scores, by game week
    games/<week>.json  each game's margin distribution and the parts of its spread
    playoff.json  the 12-team field, results so far, and every possible matchup's win probability and sample scores
    sim.json     the drive models, which the site's Game Simulator runs live (app/cfb_sim.py)
    about.json   backtest, this season's record, the QB aging curve, simulation calibration

The models are the ones used for this season in the walk-forward backtest (fit on 2016 to last season).

Usage:
    python -m cfb.site
"""
import json
import multiprocessing
import os
import re
import unicodedata
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from cfb import features as F
from cfb import models as M
from cfb import simulate as S
from cfb.config import RAW, RESULTS, ROOT
from cfb.simulate import C

OUT = ROOT / "app" / "data" / "cfb"
SIMS_GAME = 4000
DIST = 45                 # margins past this are pooled at the ends
N_SCORES = 60             # sample scores kept per playoff matchup and winner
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


AP_NAMES = {"miami fl": "miami", "appalachian state": "app state", "southern miss": "southern mississippi", "louisiana monroe": "ul monroe"}


def add_ap(teams, season):
    """Put the latest AP rank on each team; returns the poll's date, or None without a poll."""
    path = RAW / "ap" / f"{season}.json"
    poll = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"date": None, "ranks": []}

    def key(name):
        s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower().replace("&", " and ")
        return " ".join(re.sub(r"[^a-z ]", " ", s.replace("'", "")).split())
    ids = {key(t["name"]): i for i, t in teams.items() if t["level"] == "FBS"}
    for t in teams.values():
        t["ap"] = None
    for rank, name in poll["ranks"]:
        k = key(name)
        i = ids.get(k) or ids.get(AP_NAMES.get(k))
        if i:
            teams[i]["ap"] = rank
        else:
            print(f"AP poll: no team matches {name!r}")
    return poll["date"]


# ---------------------------------------------------------------- game slate and playoff

def play_task(a):
    """Simulate a chunk of games: (key, sides, margin) -> win probability, total, margin distribution, or sample scores."""
    model, jobs, n, scores = a
    m, out = C.Model(model), {}
    for key, seed, sd, final, p_logit, w_logit in jobs:
        rng = np.random.default_rng(seed)          # the same game gives the same numbers every day
        h, w = C.simulate(m, sd, n, rng)
        mg = h - w
        wt = C.tilt(mg, final)
        p_sim = float(wt[mg > 0].sum())
        r1 = {"p_sim": p_sim, "p_win": w_logit * p_logit + (1 - w_logit) * p_sim}
        if scores:
            for name, won in (("home", mg > 0), ("away", mg < 0)):
                i = rng.choice(np.flatnonzero(won), N_SCORES, p=wt[won] / wt[won].sum())
                r1[name] = np.column_stack([h[i], w[i]]).astype(int).tolist()
        else:
            r1["sim_total"] = float((h + w) @ wt)
            r1["dist"] = np.bincount((np.clip(mg, -DIST, DIST) + DIST).astype(int), wt, 2 * DIST + 1).tolist()
        out[key] = r1
    return out


def play_all(model, jobs, scores=False):
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "POLARS_MAX_THREADS"):
        os.environ[k] = "1"
    n = max(1, min(4, os.cpu_count() or 2))
    size = max(1, len(jobs) // (3 * n) + 1)
    out = {}
    with ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn")) as ex:
        for part in ex.map(play_task, [(model, jobs[i:i + size], SIMS_GAME, scores) for i in range(0, len(jobs), size)]):
            out.update(part)
    return out


def week_names(sg):
    """Game week -> its label: the schedule's week number, week 0 for the early start, then the bowls and the playoff's end."""
    out = {}
    regular = sg.filter(~pl.col("season_type").eq("postseason"))
    weeks = {s: int(d["week"].mode().min()) for (s,), d in regular.group_by("slot")}
    first = [s for s in sorted(weeks) if weeks[s] == 1]
    for (s,), d in sg.group_by("slot"):
        if s in weeks:
            out[s] = "Week 0" if len(first) > 1 and s == first[0] else f"Week {weeks[s]}"
        else:
            day = d["gameday"].min()
            out[s] = "Playoff" if day.month == 1 and day.day > 5 else "Bowls"
    return out


def game_rows(wf, season, teams, extra, coefs, rates, model, w_logit):
    """The slate. A finished game shows its prediction from before kickoff; an upcoming one uses the teams' ratings as of now."""
    raw = pl.read_parquet(RAW / "schedules" / f"{season}.parquet").select(pl.col("game_id").cast(pl.Int64), "home_rank", "away_rank", "start_time_tbd")
    sg = wf.filter(pl.col("season") == season).join(raw, on="game_id", how="left").sort("when", "game_id")
    names, prof, won = week_names(sg), extra["prof"], defaultdict(lambda: [0, 0])
    rows, details, jobs = [], {}, []
    for x in sg.iter_rows(named=True):
        t = [teams.get(str(x[f"{s}_id"])) for s in ("home", "away")]
        if not all(t):
            continue
        final = x["result"] is not None
        if final:
            spread, p_logit, parts = C.margin({f: x[f] or 0.0 for f in M.CORE}, x["level_adj"], x["conf"], x["bias_diff"], coefs)
            sd = S.sides(x, rates)
            qb = [prof[x[f"{s}_qb"]]["name"] if x[f"{s}_qb"] in prof else None for s in ("home", "away")]
        else:
            q = [v["qbs"][0] if v["qbs"] else None for v in t]
            spread, p_logit, parts, _ = C.lamar(*t, *q, x["neutral"], x["home_rest"], x["away_rest"], {"coefs": coefs})
            sd = [C.side(t[0], t[1], q[0]), C.side(t[1], t[0], q[1])]
            qb = [v["name"] if v else None for v in q]
        gid = x["game_id"]
        both = []
        for i, s in enumerate(("home", "away")):
            tid = x[f"{s}_id"]
            if final:
                won[tid][int((x["result"] > 0) != (i == 0))] += 1
            both.append({"id": tid, "score": x[f"{s}_points"] if final else None, "rank": x[f"{s}_rank"], "record": f"{won[tid][0]}-{won[tid][1]}", "qb": qb[i]})
        rows.append({"id": gid, "slot": x["slot"], "date": str(x["gameday"]), "time": None if x["start_time_tbd"] else x["gametime"], "final": final,
                     "home": both[0], "away": both[1], "neutral": x["neutral"], "venue": x["venue"], "note": x["notes"], "spread": r(spread, 2),
                     "vegas": r(x["vegas_home_margin"], 2), "total_line": r(x["total_line"], 1), "p_logit": r(p_logit, 4)})
        details[gid] = [[a, r(b, 2)] for a, b in parts]
        jobs.append((gid, gid, sd, spread, p_logit, w_logit))
    sims = play_all(model, jobs)
    for g in rows:
        v = sims[g["id"]]
        g.update(p_win=r(v["p_win"], 4), p_sim=r(v["p_sim"], 4), sim_total=r(v["sim_total"], 1))
        details[g["id"]] = {"factors": details[g["id"]], "dist": {"lo": -DIST, "p": [r(p, 4) for p in v["dist"]]}}
    weeks = []
    for s in sorted(names):
        gs = [g for g in rows if g["slot"] == s]
        if gs:
            weeks.append({"slot": s, "label": names[s], "from": min(g["date"] for g in gs), "to": max(g["date"] for g in gs)})
    return {"weeks": weeks, "games": rows}, {w["slot"]: {str(g["id"]): details[g["id"]] for g in rows if g["slot"] == w["slot"]} for w in weeks}


CFP_ROUNDS = ["First Round", "Quarterfinal", "Semifinal", "National Championship"]


def playoff_data(games, season, teams, coefs, model, w_logit):
    """The College Football Playoff once its 12 teams are set, or None. The schedule's rankings are the committee's seeds."""
    seeds, played = {}, []
    for g in games:
        note = g["note"] or ""
        rnd = next((i for i, n in enumerate(CFP_ROUNDS) if note.startswith("College Football Playoff") and n in note), None)
        if rnd is None:
            continue
        for s in ("home", "away"):
            if g[s]["rank"]:
                seeds[g[s]["rank"]] = g[s]["id"]
        played.append((rnd, g))
    if sorted(seeds) != list(range(1, 13)):
        return None
    at = {t: s for s, t in seeds.items()}
    place = {}                                          # (round, seed) -> the game's place in the round
    for i, (a, b) in enumerate(C.FIRST_ROUND):
        for s in (a, b):
            place[0, s] = i
        for s in (a, b, C.BYES[i]):
            place[1, s], place[2, s], place[3, s] = i, i // 2, 0
    listed = []
    for rnd, g in played:
        h, a = at[g["home"]["id"]], at[g["away"]["id"]]
        if place.get((rnd, h)) != place.get((rnd, a)):
            print(f"playoff game {g['id']} ({h} v {a}) doesn't fit the 12-team bracket: no playoff page")
            return None
        bowl = re.search(r" at the (.+)$", g["note"])
        listed.append({"round": rnd, "place": place[rnd, h], "home": h, "away": a, "date": g["date"], "bowl": bowl.group(1) if bowl else None, "game": g["id"],
                       "score": [g["home"]["score"], g["away"]["score"]] if g["final"] else None, "p": g["p_win"]})
    T = {s: teams[str(t)] for s, t in seeds.items()}
    q = {s: t["qbs"][0] if t["qbs"] else None for s, t in T.items()}
    jobs = []
    for a in range(1, 13):
        for b in range(a + 1, 13):
            sd = [C.side(T[a], T[b], q[a]), C.side(T[b], T[a], q[b])]
            for first in (False, True):
                if first and (a, b) not in C.FIRST_ROUND:
                    continue
                spread, p_logit, _, _ = C.lamar(T[a], T[b], q[a], q[b], not first, 14, 14, {"coefs": coefs})
                jobs.append((f"{a}|{b}" + ("|first" if first else ""), season * 1000 + a * 20 + b, sd, spread, p_logit, w_logit))
    sims = play_all(model, jobs, scores=True)
    pairs = {k: {"p": r(v["p_win"], 4), "home": v["home"], "away": v["away"]} for k, v in sims.items()}
    for g in listed:                                    # a scheduled matchup shows the slate's number
        if g["score"] is None and g["round"] > 0:
            lo, hi = sorted((g["home"], g["away"]))
            pairs[f"{lo}|{hi}"]["p"] = r(g["p"] if g["home"] == lo else 1 - g["p"], 4)
    return {"season": season, "seeds": {str(s): int(t) for s, t in sorted(seeds.items())}, "games": listed, "pairs": pairs}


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
    _, dcov, rates, rates_now = S.prepare()
    model, w_logit = S.fit(dcov, season), S.blend_weight(sim, season)
    teams = team_rows(g, extra, coefs, bias, rates_now, season)
    ap_date = add_ap(teams, season)
    now = datetime.now(ZoneInfo("America/New_York"))
    write("teams.json", teams)
    write("sim.json", compact(model))
    print("simulating the slate", flush=True)
    slate, details = game_rows(wf, season, teams, extra, coefs, rates, model, w_logit)
    write("games.json", slate)
    (OUT / "games").mkdir(exist_ok=True)
    for f in (OUT / "games").glob("*.json"):            # last season's weeks
        if f.stem not in {str(s) for s in details}:
            f.unlink()
    for s, d in details.items():
        write(f"games/{s}.json", d)
    write("playoff.json", playoff_data(slate["games"], season, teams, coefs, model, w_logit))
    write("about.json", about_data(wf, season, extra, sim), 1)
    write("meta.json", {"updated_at": now.isoformat(timespec="seconds"), "season": season, "ap_date": ap_date, "coefs": coefs, "w_logit": w_logit}, 1)
    print(f"wrote {OUT}: {len(teams)} teams")


if __name__ == "__main__":
    main()
