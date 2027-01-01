"""Once a day: rebuild SHAQ's college basketball ratings and models, then the site's files.

    app/data/cbb/teams.json    every team: ratings, results and players (cbb/live.py adds injuries)
    site_data/cbb/state.json   the fitted model and the coming games, for cbb/live.py
    app/data/cbb/about.json    backtest, this season's record, the inputs' sizes

    python -m cbb.site
"""
import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from cbb import comp, live, models as M, players as P, prep, rapm
from cbb.config import RAW, current_season

# what the 3P luck on the site leaves out: points a game that the better team and the home team usually gain this way
# (2014-15 to 2025-26). Only the displayed stat: taking it out of the ratings' luck made predictions worse.
LUCK_GAP, LUCK_HOME = .126, .59      # per point of net rating difference; for playing at home
ROTATION = 13


def r(x, n=3):
    return None if x is None or x != x else round(float(x), n)


def sides(st):
    """Opponent-adjusted offense and defense (points per 100 above average; defense: points prevented) that add up to the net rating."""
    s, tg = st["s"], st["tg"]
    T, gi = len(s.teams), s.st["gi"]
    k = s.st["garb"] == 0
    t, o = s.st["team"][k], s.st["opp"][k]
    w = P.Settings().decay ** (s.st["day"].max() + 1 - s.st["day"][k])      # recent games count more, as in the net rating
    n, y = w * s.st["n"][k], w * s.st["pts"][k]
    mean = 100 * y.sum() / max(n.sum(), 1)
    e = 100 * y - n * (mean + P.HCA100 / 2 * s.st["home"][k])
    A, b = np.zeros((2 * T, 2 * T)), np.zeros(2 * T)
    for (i, si), (j, sj) in [((t, 1), (t, 1)), ((o + T, -1), (o + T, -1)), ((t, 1), (o + T, -1)), ((o + T, -1), (t, 1))]:
        np.add.at(A, (i, j), si * sj * n)
    np.add.at(b, t, e)
    np.add.at(b, o + T, -e)
    p = np.r_[st["prior"], st["prior"]] / 2
    x = p + np.linalg.solve(A + 4 * P.AVG_POSS * np.eye(2 * T), b - A @ p)
    off, de = x[:T], x[T:]
    gap = (st["r"] - off - de) / 2
    return off + gap, de + gap, mean


def names(y):
    """ESPN's names, colors and logos, and each team's conference."""
    d = pl.read_parquet(RAW / f"sched_{y}.parquet")
    out, conf = {}, {}
    for s in ("home", "away"):
        for x in d.select(f"{s}_id", f"{s}_location", f"{s}_name", f"{s}_abbreviation", f"{s}_color", f"{s}_alternate_color", f"{s}_logo",
                          f"{s}_conference_id").iter_rows():
            out[int(x[0])] = {"name": x[1], "mascot": x[2] or "", "abbr": x[3] or x[1][:4].upper(), "color": f"#{x[4] or '334455'}", "color2": f"#{x[5]}" if x[5] else None,
                              "logo": x[6], "conf_id": x[7]}
    for i, n in d.filter(pl.col("conference_competition"), pl.col("groups_name").is_not_null()).select("home_conference_id", "groups_short_name").unique().iter_rows():
        conf[i] = n
    return out, conf


def main():
    now = current_season()
    if pl.read_parquet(RAW / f"possessions_{now}.parquet", columns=["contest_id"]).is_empty():
        print(f"no {now} games yet: the pages keep last season")
        return
    prep.main()
    g, o, state, w = M.backtest()
    st = state[now]
    m = M.final_model(g, w, now)
    m["returns"] = [r(v) for v in st["returns"][1:]]      # chance a regular plays after missing 1, 2, 3... in a row
    s, tg = st["s"], st["tg"]
    cur = g.filter(pl.col("season") == now)
    c = np.array([m["stage1"][k] for k in M.STAGE1])
    cur = cur.with_columns(my=pl.Series(cur.with_columns(out=pl.col("exp")).select(M.STAGE1).to_numpy() @ c))
    _, bias = M.bias(cur.filter(pl.col("fin")))
    _, past = M.past(cur.filter(pl.col("fin")))
    info, conf = names(now)
    off, de, _ = sides(st)
    ros = {p: x for p, *x in s.roster.select("pid", "clean_name", "class", "position", "ht_inches", "grade").iter_rows()}
    last = {}
    day0 = s.games["game_date"].min()
    for p, d in zip(s.box["p"].tolist(), s.box["day"].tolist()):
        last[p] = d
    luck = P.shot_luck(s, tg["H"], len(s.games)) - LUCK_GAP * (st["r"][tg["H"]] - st["r"][tg["A"]]) - LUCK_HOME * tg["site"]
    usual = np.where(st["held"] > st["share"] + .005, st["held"], st["share"])      # minutes when available: more than `share` after missed games
    order = np.argsort(-usual)
    teams = {}
    fin = s.games.filter(pl.col("status_type_completed"))
    for i, t in enumerate(s.teams.tolist()):
        x = info.get(t, {"name": str(t), "mascot": "", "abbr": str(t), "color": "#334455", "color2": None, "logo": None, "conf_id": None})
        mine = [j for j in order if st["tm"][j] == i and s.pids[j] in ros and (usual[j] > .005 or st["val"][j] > 3)]
        res = []
        for gm in fin.filter((pl.col("home_id") == t) | (pl.col("away_id") == t)).iter_rows(named=True):
            h = gm["home_id"] == t
            me, opp = (gm["home_score"], gm["away_score"]) if h else (gm["away_score"], gm["home_score"])
            res.append({"opp": gm["away_id"] if h else gm["home_id"], "for": me, "against": opp, "date": gm["game_date"].isoformat(),
                        "site": "n" if gm["neutral_site"] else "h" if h else "a", "conf": gm["home_conference_id"] == gm["away_conference_id"]})
        w = sum(a["for"] > a["against"] for a in res)
        cw = [a["for"] > a["against"] for a in res if a["conf"]]
        q = st["recent"][i]
        teams[str(t)] = {
            "id": t, **{k: x[k] for k in ("name", "mascot", "abbr", "color", "color2", "logo")}, "conf": conf.get(x["conf_id"]) or "Independent",
            "record": f"{w}-{len(res) - w}", "conf_record": f"{sum(cw)}-{len(cw) - sum(cw)}", "n": int(st["ng"][i]), "net": r(st["r"][i]), "off": r(off[i]), "def": r(de[i]),
            "sos": r(st["sos"][i]), "mom": r(np.mean(q[-5:]) if len(q) >= 5 else 0.0), "tempo": r(st["pace"][i], 2), "bias": r(bias.get(t, 0.0)), "past": r(past.get(t, 0.0)),
            "pre": r(st["prior"][i]), "luck": r(np.mean(three_luck(luck, tg, i)) if st["ng"][i] else 0.0, 2), "games": res,
            "players": [{"name": ros[int(s.pids[j])][0], "cls": ros[int(s.pids[j])][1], "pos": ros[int(s.pids[j])][2], "grade": r(ros[int(s.pids[j])][4], 0),
                         "val": r(st["val"][j], 2), "share": r(st["share"][j], 4), **({"full": r(usual[j], 4)} if usual[j] > st["share"][j] else {}), "mpg": r(st["min"][j] / max(st["seen"][j], 1), 1), "gp": int(st["seen"][j]), "missed": int(st["gone"][j]),
                         **({"proj": r(st["mins0"][j])} if not st["seen"][j] and st["mins0"][j] > .1 else {}),
                         "last": (day0 + timedelta(days=int(last[j]))).isoformat() if j in last else None}
                        for j in mine[:ROTATION]]}
    odds = {x["game_id"]: x for x in o.filter(pl.col("season") == now, pl.col("fin")).select("game_id", "spread", "sd", "p_win").iter_rows(named=True)}
    s2 = m["stage2"]
    done = cur.filter(pl.col("fin"))
    bi, pa = (dict(zip(done["game_id"].to_list(), f(done)[0].tolist())) for f in (M.bias, M.past))
    rank = {x[0]: list(x[1:]) for x in pl.read_parquet(RAW / f"sched_{now}.parquet").select(pl.col("game_id").cast(pl.Int64), "home_current_rank", "away_current_rank").iter_rows()}
    games = []
    for x in cur.iter_rows(named=True):
        pre = None
        if x["fin"]:
            parts = [m["stage1"][k] * x[k] * s2["my"] for k in ("home", "net", "roster", "sos", "momentum")]
            parts += [m["stage1"]["out"] * x["exp"] * s2["my"], s2["bias"] * bi[x["game_id"]], s2["past"] * pa[x["game_id"]]]
            z = odds[x["game_id"]]
            pre = {"spread": r(z["spread"], 2), "sd": r(z["sd"], 2), "p": r(z["p_win"], 4), "parts": [r(v, 2) for v in parts]}
        when = datetime_et(x["date"])
        rk = [int(v) if v and v <= 25 else None for v in rank.get(x["game_id"], [None, None])]
        games.append({"id": x["game_id"], "date": (when.date() if when else x["game_date"]).isoformat(), "time": when.strftime("%H:%M") if when and when.hour >= 9 else None,
                      "home": x["home_id"], "away": x["away_id"], "neutral": bool(x["neutral_site"]), "score": [x["home_score"], x["away_score"]] if x["fin"] else None,
                      "vegas": x["line"], "note": x["notes_headline"], "rank": rk, "pre": pre})
    # a finished game keeps the prediction the site showed before it, injuries included
    for f in (live.OUT / "games").glob("*.json"):
        shown = {x["id"]: x for x in json.loads(f.read_text(encoding="utf-8")) if "out" in x and x["final"]}
        for x in games:
            if x["id"] in shown and x["pre"]:
                x["pre"] = {k: shown[x["id"]][k] for k in ("spread", "sd", "p", "parts", "out")}
    through = fin["game_date"].max().isoformat() if len(fin) else None
    live.write(live.STATE / "state.json", {"season": now, "through": through, "model": m, "games": []})
    live.write(live.OUT / "teams.json", teams)
    before = o.filter(pl.col("season") < now)
    seasons = [{"season": y, **M.accuracy(o.filter(pl.col("season") == y))} for y in range(before["season"].min(), now + 1)]
    f = o.filter(pl.col("season") == now, pl.col("fin"))
    k = M.walk(g, know_outs=True).filter(pl.col("season") < now, pl.col("season") >= before["season"].min())
    cal = before.filter(pl.col("fin"))
    pw = cal["p_win"].to_numpy()
    pf = np.maximum(pw, 1 - pw)
    win = ((cal["p_win"] > .5) == (cal["margin"] > 0)).to_numpy()
    bins = [{"lo": lo, "n": int(z.sum()), "said": r(pf[z].mean()), "won": r(win[z].mean())} for lo in (.5, .6, .7, .8, .9) for z in [(pf >= lo) & (pf < lo + .1 + 1e-9)]]
    live.write(live.OUT / "about.json", {"season": now, "total": M.accuracy(before), "seasons": seasons, "know_outs": M.accuracy(k),
                                         "pairs": [[r(a, 1), int(b)] for a, b in f.select("spread", "margin").iter_rows()], "calibration": bins,
                                         "teams": len(teams)})
    print(f"state: {len(teams)} teams, {len(games)} games ({len(done)} played, through {through}); this season {M.accuracy(f)}")
    live.main(games)
    try:
        rapm.main(now)
    except Exception as e:  # noqa: BLE001  (the predictions don't need it)
        print("RAPM leaderboard not updated:", type(e).__name__, e)
    try:
        comp.main(now)
    except Exception as e:  # noqa: BLE001
        print("player comparison not updated:", type(e).__name__, e)


def datetime_et(text):
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(ZoneInfo("America/New_York"))
    except (ValueError, AttributeError):
        return None


def three_luck(x, tg, i):
    """Points a game from both teams' threes going in more or less than the shooters' own rates, beyond what the opponents and home court explain."""
    return np.r_[x[(tg["H"] == i) & tg["fin"]], -x[(tg["A"] == i) & tg["fin"]]]


if __name__ == "__main__":
    main()
