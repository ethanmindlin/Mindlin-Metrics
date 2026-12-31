"""Runs cbb/players.py from the first season to the current one and returns what was known before every game.

    run(settings) -> (games: one row per game with each side's ratings, state: the latest season's ratings and players)
"""
from dataclasses import replace
from datetime import timedelta

import numpy as np
import polars as pl
from scipy import sparse

from cbb import players as P
from cbb.config import FIRST, PROCESSED, current_season

MAX_SHARE = .95          # most of a game anyone plays when teammates are out (app/cbb_model.py)
RETURNS = 8              # games missed in a row, counted separately up to here


def info_of(s, teams_last):
    """Class, height, recruiting and whether he changed teams, aligned to s.pids."""
    N = len(s.pids)
    i = np.searchsorted(s.pids, s.roster["pid"])
    cls, ht, team = np.full(N, 2.0), np.zeros(N), np.full(N, -1)
    cls[i] = [P.CLASS.get(c, 2) for c in s.roster["class"]]
    h = s.roster["ht_inches"].fill_null(0).to_numpy().astype(float)
    ht[i] = np.where((h > 60) & (h < 96), (h - 77) / 4, 0)
    team[i] = np.searchsorted(s.teams, s.roster["team_id"])
    # players missing from the rosters: the team they play for
    t0 = np.full(N, -1)
    t0[s.box["p"][::-1]] = s.box["t"][::-1]
    team = np.where(team < 0, t0, team)
    stars, known = np.zeros(N), np.zeros(N)
    if "grade" in s.roster.columns:
        g = s.roster["grade"].fill_nan(None)
        known[i] = g.is_not_null().to_numpy()
        stars[i] = ((g - 80) / 5).fill_null(0).to_numpy()
    tid = np.where(team >= 0, s.teams[np.maximum(team, 0)], -1)
    moved = np.array([teams_last.get(p, t) != t for p, t in zip(s.pids.tolist(), tid.tolist())], float)
    return {"class": cls, "ht": ht, "team": team, "stars": stars, "known": known, "moved": moved}


def run(st=P.Settings(), last_season=None, box_w=None, keep=()):
    last_season = last_season or current_season()
    bw = P.box_weights() if box_w is None else box_w
    hist = {}                     # pid -> (season, value, possessions, minutes share)
    tl, prog_hist = {}, {}        # pid -> team id last season; team id -> past ratings
    PX, Py, Pw, MX, My, Mw = [], [], [], [], [], []      # training rows: next-season value, next-season minutes
    TX, Ty = [], []               # training rows: preseason team rating
    out, state = [], {}
    came = np.zeros((RETURNS + 1, 2))      # regulars by team games missed in a row: [played the next one, all], earlier seasons
    for y in range(FIRST, last_season + 1):
        s = P.load(y)
        N, T = len(s.pids), len(s.teams)
        info = info_of(s, tl)
        prev = np.array([hist.get(p, (0, np.nan, 0.0, 0.0)) for p in s.pids.tolist()])
        back = np.where(np.isnan(prev[:, 1]), 0, y - prev[:, 0])
        last = {"v": prev[:, 1], "n": prev[:, 2], "back": back}
        pr = {t: v for t, v in prog_hist.items()}
        level = np.array([np.average(pr[t][-3:], weights=[1, 2, 3][-len(pr[t][-3:]):]) if t in pr else -8.0 for t in s.teams.tolist()])
        lastr = np.array([pr[t][-1] if t in pr else -8.0 for t in s.teams.tolist()])
        tm = np.maximum(info["team"], 0)
        # ---- projections
        old = lambda W: np.concatenate([w * st.train_decay ** (len(W) - 1 - i) for i, w in enumerate(W)])   # noqa: E731
        Xp = P.design(last, info, level[tm] / 5, st.stars)
        if PX:
            proj = Xp @ P.ridge(np.vstack(PX), np.concatenate(Py), old(Pw))
        else:
            proj = np.zeros(N)
        Xm = np.c_[np.ones(N), prev[:, 3], prev[:, 3] ** 2, np.isnan(prev[:, 1]), info["class"] / 4, proj - level[tm] / 5, info["moved"],
                   info["moved"] * prev[:, 3], np.where(np.isnan(prev[:, 1]), info["stars"] * st.stars, 0), level[tm] / 5]
        mins0 = np.clip(Xm @ P.ridge(np.vstack(MX), np.concatenate(My), old(Mw)), .002, .9) if MX else np.full(N, .3)
        # pre-season shares add up to five players a team; the ninth man on plays little
        order = np.lexsort((-mins0, tm))
        rank = np.empty(N, int)
        cnt = np.zeros(T, int)
        for i in order:
            rank[i] = cnt[tm[i]]
            cnt[tm[i]] += 1
        mins0 = np.where(info["team"] >= 0, mins0 * np.where(rank < 9, 1, .25), 0)
        tot = np.bincount(tm, mins0, T)
        mins0 = np.minimum(mins0 * 5 / np.maximum(tot, .1)[tm], 1)
        roster0 = np.bincount(tm, mins0 * proj, T)
        Xt = np.c_[np.ones(T), lastr, level, roster0]
        if len(TX) >= 2:
            prior = Xt @ P.ridge(np.vstack(TX), np.concatenate(Ty), old([np.ones(len(t)) for t in Ty]), 1.0)
        else:
            prior = .7 * lastr + 0
        prior = prior - prior.mean()
        # ---- through the season
        tg = P.team_games(s, st)
        end = int(s.day.max()) + 1
        lastday = int(s.day[tg["fin"]].max()) + 1 if tg["fin"].any() else 1
        edges = list(range(0, lastday + st.step, st.step))
        G = P.grams(s, st, edges)
        L = None
        cum = None
        cX, cn, cm = np.zeros((N, len(P.RATES))), np.zeros(N), np.zeros(N)
        Lg = P.league_rates(s.box["X"], s.box["poss"]) if y == FIRST else L_prev
        rows = {k: np.full(len(s.games), np.nan) for k in ("net_h", "net_a", "sos_h", "sos_a", "ros_h", "ros_a", "n_h", "n_a", "mom_h", "mom_a", "rest_h",
                                                          "rest_a", "raw_h", "raw_a", "pre_h", "pre_a", "miss_h", "miss_a", "x3_h", "x3_a", "pace_h", "pace_a", "out_h", "out_a", "nout_h", "nout_a", "newout_h", "newout_a", "exp_h", "exp_a")}
        seen, gone = np.zeros(N), np.zeros(N)      # games played; team games missed since the last one
        # minutes: weighted share of each team's games, newest most
        wm, wt = st.min_k * mins0, np.full(T, st.min_k)
        # a regular who misses games loses minutes above, so the roster rating counts who is playing now. This second copy holds his share
        # where it was: it takes over the day he plays again, and says how much of a game he'd be back for
        wh = wm.copy()
        lastplay = np.full(T, -99.0)
        val = proj.copy()
        bgi = s.box["gi"]
        starts = np.searchsorted(bgi, np.arange(len(s.games) + 1))
        recent = [[] for _ in range(T)]
        t3 = np.zeros((T, 4))
        pace_s, pace_n = np.full(T, 6 * P.AVG_POSS), np.full(T, 6.0)
        wi = 0
        came_y = np.zeros_like(came)
        returns = came[:, 0] / np.maximum(came[:, 1], 1)
        for d in sorted(set(s.day.tolist())):
            r, sos, ng = P.rate_teams(s, tg, prior, st, min(d, lastday))
            while wi < len(edges) - 1 and edges[wi] <= d and edges[wi] < lastday:     # refit on everything before this window
                if wi > 0:
                    A, b, x1, yw, ww = G[wi - 1]
                    cum = (A, b, x1, yw, ww) if cum is None else (cum[0] + A, cum[1] + b, cum[2] + x1, cum[3] + yw, cum[4] + ww)
                    m = (s.box["day"] >= edges[wi - 1]) & (s.box["day"] < edges[wi])
                    np.add.at(cX, s.box["p"][m], s.box["X"][m])
                    np.add.at(cn, s.box["p"][m], s.box["poss"][m])
                    val = fit_values(s, st, info, proj, r, cum, cX, cn, Lg, bw, tm)
                wi += 1
            today = np.flatnonzero(s.day == d)
            share = wm / wt[tm]
            held = wh / wt[tm]
            share = np.where(gone == 0, held, share)
            rv = np.bincount(tm, share * val, T) * 5 / np.maximum(np.bincount(tm, share, T), 1e-6)
            for i in today:
                for side, t in (("h", tg["H"][i]), ("a", tg["A"][i])):
                    rows[f"net_{side}"][i], rows[f"sos_{side}"][i], rows[f"ros_{side}"][i] = r[t], sos[t], rv[t]
                    rows[f"n_{side}"][i], rows[f"pre_{side}"][i] = ng[t], prior[t]
                    # no injury report needed: a regular who missed his team's last games will probably miss this one
                    away = (tm == t) & (held > st.out_min) & (seen >= 3) & (gone > 0)
                    k = np.minimum(gone, RETURNS).astype(int)
                    if away.any() and came[1, 1]:
                        rows[f"exp_{side}"][i] = without(np.where(away, held, share), val, tm == t, np.where(away, 1 - returns[k], 0.0)) - rv[t]
                    if tg["fin"][i] and starts[i + 1] - starts[i] >= 10:
                        reg = (tm == t) & (held > st.out_min) & (seen > 0)
                        plays = np.zeros(N, bool)
                        plays[s.box["p"][starts[i]:starts[i + 1]]] = True
                        np.add.at(came_y, k[away], np.c_[plays[away], np.ones(away.sum())])
                        out_now, back_now = reg & ~plays, reg & plays & (gone > 0)
                        if out_now.any() or back_now.any():
                            rows[f"out_{side}"][i] = without(np.where(back_now, held, share), val, tm == t, out_now) - rv[t]
                            rows[f"nout_{side}"][i] = out_now.sum()
                            rows[f"newout_{side}"][i] = (out_now & (gone == 0)).sum()
                    rows[f"rest_{side}"][i] = min(d - lastplay[t], 10)
                    q = recent[t]
                    rows[f"mom_{side}"][i] = np.mean(q[-5:]) if len(q) >= 5 else 0.0
                    rows[f"raw_{side}"][i] = np.mean(q) if q else 0.0
                    rows[f"x3_{side}"][i] = ((t3[t, 0] + 6 * 21) / (t3[t, 1] + 6 * 57) + (t3[t, 2] + 6 * 21) / (t3[t, 3] + 6 * 57)) * 100
                    rows[f"pace_{side}"][i] = pace_s[t] / pace_n[t]
            for i in today:
                if not tg["fin"][i]:
                    continue
                h, a = tg["H"][i], tg["A"][i]
                res = tg["net"][i] - P.HCA100 * tg["site"][i] - (r[h] - r[a])     # result against the ratings
                recent[h].append(res)
                recent[a].append(-res)
                lastplay[h] = lastplay[a] = d
                k = slice(starts[i], starts[i + 1])
                p, tt, mi = s.box["p"][k], s.box["t"][k], s.box["min"][k]
                pace_s[[h, a]] += tg["poss"][i]
                pace_n[[h, a]] += 1
                if len(p) < 10:
                    continue
                X3 = s.box["X"][k]
                for t, o in ((h, a), (a, h)):
                    t3[t, 0] += X3[tt == t, 2].sum()
                    t3[t, 1] += X3[tt == t, 1].sum()
                    t3[t, 2] += X3[tt == o, 2].sum()
                    t3[t, 3] += X3[tt == o, 1].sum()
                held = wh / wt[tm]
                hurt = ((tm == h) | (tm == a)) & (held > st.out_min) & (seen > 0)
                hurt[p] = False
                gone[(tm == h) | (tm == a)] += 1
                gone[p] = 0
                seen[p] += 1
                for t in (h, a):
                    on = tm == t
                    wm[on] *= st.min_decay
                    wh[on] *= st.min_decay
                    wt[t] = wt[t] * st.min_decay + 1
                    q = tt == t
                    tot = mi[q].sum() / 5
                    if tot > 0:
                        np.add.at(wm, p[q], mi[q] / tot)
                        np.add.at(wh, p[q], mi[q] / tot)
                wh[hurt] = (held * wt[tm])[hurt]
        came += came_y
        # ---- season totals: this year's own evidence, for training and for next year
        # next year's preseason starts from the whole season: weighing recent games more there made predictions worse
        r, sos, ng = P.rate_teams(s, tg, prior, st if y == last_season else replace(st, decay=1.0), lastday)
        for A, b, x1, yw, ww in G[max(wi - 1, 0):]:
            cum = (A, b, x1, yw, ww) if cum is None else (cum[0] + A, cum[1] + b, cum[2] + x1, cum[3] + yw, cum[4] + ww)
        cX[:] = 0
        cn[:] = 0
        np.add.at(cX, s.box["p"], s.box["X"])
        np.add.at(cn, s.box["p"], s.box["poss"])
        np.add.at(cm, s.box["p"], s.box["min"])
        val = fit_values(s, st, info, proj, r, cum, cX, cn, Lg, bw, tm)
        held = wh / wt[tm]
        share = np.where(gone == 0, held, wm / wt[tm])
        rv = np.bincount(tm, share * val, T) * 5 / np.maximum(np.bincount(tm, share, T), 1e-6)
        for i in np.flatnonzero(~tg["fin"]):       # games to come: everything known now
            for side, t in (("h", tg["H"][i]), ("a", tg["A"][i])):
                rows[f"net_{side}"][i], rows[f"sos_{side}"][i], rows[f"ros_{side}"][i], rows[f"n_{side}"][i] = r[t], sos[t], rv[t], ng[t]
        gp = np.maximum(ng[tm], 1)
        mshare = np.clip(cm / (gp * 40), 0, 1)
        out.append(s.games.with_columns(margin=pl.Series(tg["real"]), fin=pl.Series(tg["fin"]), poss=pl.Series(tg["poss"]),
                                        **{k: pl.Series(v) for k, v in rows.items()}))
        if y == last_season or y in keep:
            state[y] = {"s": s, "r": r, "sos": sos, "ng": ng, "prior": prior, "val": val, "proj": proj, "share": share, "held": held, "tm": tm, "info": info,
                        "poss": cn, "mshare": mshare, "tg": tg, "gone": gone, "seen": seen, "level": level, "roster0": roster0, "mins0": mins0, "recent": recent,
                        "box": cX, "pace": pace_s / pace_n, "t3": t3, "min": cm, "returns": returns}
        own = fit_values(s, st, info, None, r, cum, cX, cn, Lg, bw, tm)        # without the projection, so targets don't contain it
        PX.append(Xp)
        Py.append(own)
        Pw.append(np.where(cn > 0, cn / 1000, 0) * (info["team"] >= 0) * (y > FIRST))
        MX.append(Xm)
        My.append(mshare)
        Mw.append(np.where((info["team"] >= 0) & (y > FIRST), .1, 0.0))
        if y > FIRST + 1:
            TX.append(Xt)
            Ty.append(r)
        if y == FIRST:
            PX.clear(), Py.clear(), Pw.clear(), MX.clear(), My.clear(), Mw.clear()
        for i, p in enumerate(s.pids.tolist()):
            if cn[i] > 0:
                hist[p] = (y, val[i], cn[i], mshare[i])
                tl[p] = int(s.teams[tm[i]])
        for i, t in enumerate(s.teams.tolist()):
            prog_hist.setdefault(t, []).append(r[i])
        L_prev = P.league_rates(s.box["X"], s.box["poss"])
    return pl.concat(out, how="diagonal"), state


def without(share, val, team, out):
    """A team's roster rating with some players out (`out`: 0 plays, 1 doesn't, or his chance of missing the game). The others keep their
    minutes and split the missing ones by minutes x room to play more, squared: a man at 36 minutes can't take many, so most go to the
    bench. The same math as app/cbb_model.py's roster()."""
    w = np.where(team, share, 0.0) * 5 / max(share[team].sum(), 1e-6) * (1 - out)
    for _ in range(4):
        room = np.where(out > 0, 0, np.maximum(MAX_SHARE - w, 0))
        k = w * room ** 2
        if 5 - w.sum() < 1e-9 or k.sum() <= 0:
            break
        w = w + np.minimum((5 - w.sum()) * k / k.sum(), room)
    return float(w @ val) * 5 / max(w.sum(), 1e-6)


def fit_values(s, st, info, proj, r, cum, cX, cn, Lg, bw, tm):
    """Player values from everything so far: the prior blend, then the lineup regression."""
    T = len(s.teams)
    R = np.c_[P.rates(cX, cn, Lg), np.log((cn + 50) / 550)]
    bv = R @ bw
    q = np.bincount(tm, cn, T)
    team_bv = np.bincount(tm, cn * bv, T) / np.maximum(q, 1) * 5
    shift = np.where(q > 0, (r - team_bv) / 5, 0)
    bv = bv + shift[tm]
    prior = bv if proj is None else (st.proj_k * proj + cn * bv) / (st.proj_k + cn)
    A, b, x1, yw, ww = cum
    return P.solve(A.tocsr(), b - (yw / ww if ww else 0) * x1, prior, st.lam)
