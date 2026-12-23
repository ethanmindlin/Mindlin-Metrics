"""RAPM leaderboards for college basketball: every season since 2010-11, one season or up to three.

Points per 100 possessions a player adds against the average Division I player, on offense and on defense, given the nine others on the
floor: a ridge regression of every possession on its ten players. Each player starts at his box-score value, shifted so a team's players
add up to its opponent-adjusted offense and defense, and moves as far as the lineups support. The multiyear version adds the two seasons
before, each counting CARRY as much as the next. Unlike the values SHAQ predicts with (chain.py), nothing here comes from recruiting
grades or projections, so a one-season number uses that season only.

    python -m cbb.rapm            # this season and any finished one without a file -> app/data/cbb/rapm/<season>.json
    python -m cbb.rapm --test     # how well half of the games predict the other half, by penalty
"""
import json
import sys
from functools import lru_cache

import numpy as np
import polars as pl
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg

from cbb import players as P
from cbb.config import FIRST, PROCESSED, RAW, ROOT, current_season

OUT = ROOT / "app" / "data" / "cbb" / "rapm"
CARRY = .8               # weight of a season against the one after it
BACK = 2                 # seasons before this one in the multiyear version
PENALTY = 3000.0         # possessions pulling each side of a player toward his box-score value
TEAM_K = 200.0           # possessions pulling a team's offense and defense toward average
# conferences ESPN's schedules leave unnamed in 2010-11 to 2012-13
UNNAMED = {6: "Big South", 20: "OVC", 25: "Southland"}
# box-score totals in the file. Games count every opponent, so the averages match the official ones; RAPM uses only games between Division I teams
TOTALS = ["mins", "pts", "orb", "drb", "ast", "stl", "blk", "tov", "fgm", "fga", "tpm", "tpa", "ftm", "fta"]
LEAST = {"one": 150, "multi": 300}     # possessions on offense to be in the file


@lru_cache(maxsize=4)
def box_weights():
    o, d, _ = P.fit_box(range(2011, 2016))
    return np.asarray(o), np.asarray(d)


def solve(X, w, y, prior, pen):
    """prior + the ridge correction toward y's residuals, without forming the (players x players) matrix."""
    XT = X.T.tocsr()
    n = X.shape[1]
    d = np.asarray(X.multiply(X).T @ w).ravel() + pen
    M = LinearOperator((n, n), matvec=lambda v: XT @ (w * (X @ v)) + pen * v)
    x, info = cg(M, XT @ (w * (y - X @ prior)), rtol=1e-5, maxiter=500, M=LinearOperator((n, n), matvec=lambda v: v / d))
    if info:
        raise RuntimeError(f"no convergence after {info} steps")
    return prior + x


def season(y, games=None):
    """One season's possessions, box scores and teams; `games`: a mask of the games to use."""
    s = P.load(y)
    st, bx = s.st, s.box
    k = np.ones(len(st["n"]), bool) if games is None else games[st["gi"]]
    kb = np.ones(len(bx["p"]), bool) if games is None else games[bx["gi"]]
    H, A = np.searchsorted(s.teams, s.games["home_id"]), np.searchsorted(s.teams, s.games["away_id"])
    gi = st["gi"][k]
    home = st["team"][k] == H[gi]
    n = st["n"][k]
    w = n * np.where(st["garb"][k] == 1, P.Settings.garbage_w, 1.0)
    level = np.average(100 * st["pts"][k] / n, weights=w)
    t = 100 * st["pts"][k] / n - level - P.HCA100 / 2 * st["home"][k]
    X, poss = np.zeros((len(s.pids), len(P.RATES))), np.zeros(len(s.pids))
    np.add.at(X, bx["p"][kb], bx["X"][kb])
    np.add.at(poss, bx["p"][kb], bx["poss"][kb])
    off = np.zeros(len(s.pids))
    for i in range(5):
        np.add.at(off, st["off"][k][:, i], n)
    gp = np.bincount(bx["p"][kb], minlength=len(s.pids))
    return {"s": s, "off_t": np.where(home, H[gi], A[gi]), "def_t": np.where(home, A[gi], H[gi]), "off": st["off"][k], "def": st["def"][k], "w": w, "y": t,
            "X": X, "poss": poss, "on": off, "gp": gp, "gi": gi, "n": n}


def team_sides(d):
    """Each team's offense and defense (higher is better), adjusted for opponents."""
    T, m = len(d["s"].teams), len(d["w"])
    X = sparse.csr_matrix((np.tile([1.0, -1.0], m), np.c_[d["off_t"], d["def_t"] + T].ravel(), np.arange(0, 2 * m + 1, 2)), shape=(m, 2 * T))
    r = solve(X, d["w"], d["y"], np.zeros(2 * T), TEAM_K)
    return r[:T], r[T:]


def rapm(ds, pen=PENALTY):
    """RAPM from a list of seasons, oldest first: a frame with pid, games, poss, off, def and the box-score value of each side."""
    ids = np.unique(np.concatenate([d["s"].pids for d in ds]))
    N, bo, bd = len(ids), *box_weights()
    X, poss, on, gp = np.zeros((N, len(P.RATES))), np.zeros(N), np.zeros(N), np.zeros(N)
    at, wt = [np.searchsorted(ids, d["s"].pids) for d in ds], [CARRY ** (len(ds) - 1 - i) for i in range(len(ds))]
    lg = 0
    for d, a, c in zip(ds, at, wt):
        X[a] += c * d["X"]
        poss[a] += c * d["poss"]
        on[a] += d["on"]
        gp[a] += d["gp"]
        lg = lg + c * np.r_[d["X"].sum(0), d["poss"].sum()]
    R = np.c_[P.rates(X, poss, 100 * lg[:-1] / lg[-1]), np.log((poss + 50) / 550)]
    box = np.stack([R @ bo, R @ bd])
    # box scores don't know the opponents: move every team's players together until they add up to its adjusted ratings
    shift, tot = np.zeros((2, N)), np.zeros(N)
    for d, a, c in zip(ds, at, wt):
        T = len(d["s"].teams)
        for side, (who, team, r) in enumerate(zip(("off", "def"), ("off_t", "def_t"), team_sides(d))):
            tw = np.bincount(d[team], d["w"], T)
            have = np.bincount(d[team], d["w"] * box[side][a[d[who]]].sum(1), T) / np.maximum(tw, 1)
            gap = ((r - have) / 5)[d[team]]
            for i in range(5):
                np.add.at(shift[side], a[d[who][:, i]], c * d["w"] * gap)
                if not side:
                    np.add.at(tot, a[d[who][:, i]], c * d["w"])
    prior = (box + shift / np.maximum(tot, 1)).ravel()
    J = np.concatenate([np.c_[a[d["off"]], a[d["def"]] + N] for d, a in zip(ds, at)])
    m = len(J)
    Z = sparse.csr_matrix((np.tile(np.r_[np.ones(5), -np.ones(5)], m), J.ravel(), np.arange(0, 10 * m + 1, 10)), shape=(m, 2 * N))
    w, y = np.concatenate([c * d["w"] for d, c in zip(ds, wt)]), np.concatenate([d["y"] for d in ds])
    full = solve(Z, w, y, prior, pen)
    c = {"off": full[:N], "def": full[N:], "box_off": prior[:N], "box_def": prior[N:]}
    return pl.DataFrame({"pid": ids, "games": gp.astype(int), "poss": on, **{k: v - np.average(v, weights=np.maximum(on, 1e-9)) for k, v in c.items()}})


def test(years=(2014, 2018, 2022, 2026), pens=(1000, 2000, 3000, 5000, 8000, 15000)):
    """Error of each game's margin per 100 possessions in one half of a season's games, predicted from the other half."""
    rows = []
    for y in years:
        ng = len(P.load(y).games)
        half = np.random.default_rng(y).permutation(ng) % 2 == 0
        fit, new = season(y, half), season(y, ~half)
        past = [season(k) for k in range(y - BACK, y)]
        s, H = new["s"], None
        side = np.where(new["off_t"] == np.searchsorted(s.teams, s.games["home_id"])[new["gi"]], 1, -1)
        gn = np.bincount(new["gi"], new["n"], ng) / 2
        act = 100 * np.bincount(new["gi"], side * new["n"] * new["y"] / 100, ng) / np.maximum(gn, 1)

        def err(off, de):
            p = off[new["off"]].sum(1) - de[new["def"]].sum(1) if off.ndim == 1 and len(off) == len(s.pids) else off[new["off_t"]] - de[new["def_t"]]
            q = 100 * np.bincount(new["gi"], side * new["n"] * p / 100, ng) / np.maximum(gn, 1)
            return float(np.average((act - q)[gn > 40] ** 2) ** .5)
        rows.append({"season": y, "version": "nothing", "pen": 0, "err": err(np.zeros(len(s.pids)), np.zeros(len(s.pids)))})
        rows.append({"season": y, "version": "team ratings", "pen": 0, "err": err(*team_sides(fit))})
        for name, ds in (("one", [fit]), ("multi", [*past, fit])):
            for pen in pens:
                r = rapm(ds, pen)
                r = pl.DataFrame({"pid": s.pids}).join(r, on="pid", how="left")
                rows.append({"season": y, "version": name, "pen": pen, "err": err(r["off"].to_numpy(), r["def"].to_numpy())})
                if pen == pens[0]:
                    rows.append({"season": y, "version": name + " box", "pen": 0, "err": err(r["box_off"].to_numpy(), r["box_def"].to_numpy())})
    return pl.DataFrame(rows)


def box_totals(y):
    """{pid: [games, then TOTALS]} for one season."""
    ro = pl.read_parquet(PROCESSED / "players.parquet").filter(pl.col("season") == y)
    pid = dict(zip(zip(ro["team"], ro["player"]), ro["pid"]))
    b = pl.read_parquet(RAW / f"player_box_{y}.parquet", columns=["contest_id", "team", "player", *TOTALS]).unique(["contest_id", "team", "player"])
    b = b.with_columns(pl.col(TOTALS).fill_nan(0).fill_null(0)).filter(pl.sum_horizontal(TOTALS) > 0)
    b = b.group_by("team", "player").agg(pl.len().alias("g"), pl.col(TOTALS).sum())
    out = {}
    for t, n, *v in b.iter_rows():
        if (t, n) in pid:
            p = pid[t, n]
            out[p] = [a + c for a, c in zip(out[p], v)] if p in out else v
    return out


def build(y):
    """Writes one season's leaderboard."""
    from cbb.site import names, r
    ds = [season(k) for k in range(max(FIRST, y - BACK), y + 1)]
    now, s = ds[-1], ds[-1]["s"]
    box_t = np.zeros((len(s.pids), 2))         # the team he played most for (college players rarely change teams mid-season)
    for p, t, m in zip(s.box["p"].tolist(), s.box["t"].tolist(), s.box["min"].tolist()):
        if m > box_t[p, 1]:
            box_t[p] = t, m
    who = {p: x for p, *x in s.roster.select("pid", "clean_name", "class", "position").iter_rows()}
    one, multi = rapm(ds[-1:]), rapm(ds) if len(ds) > 1 else None

    def table(d, least):
        return {} if d is None else {p: [g, round(n), *(round(v, 2) for v in (o, e, o + e, bo + be))] for p, g, n, o, e, bo, be in
                                     d.filter(pl.col("poss") >= least).select("pid", "games", "poss", "off", "def", "box_off", "box_def").iter_rows()}
    a, b = table(one, LEAST["one"]), table(multi, LEAST["multi"])
    boxes = [box_totals(k) for k in range(max(FIRST, y - BACK), y + 1)]

    def stats(p, seasons):
        have = [b[p] for b in seasons if p in b]
        return [round(sum(v)) for v in zip(*have)] if have else None
    info, conf = names(y)
    conf = {**UNNAMED, **conf}
    rows, used = [], set()
    for i in np.flatnonzero(now["gp"] > 0).tolist():        # only players who played this season
        p = int(s.pids[i])
        if p in who and (p in a or p in b):
            t = int(s.teams[int(box_t[i, 0])])
            used.add(t)
            rows.append([p, who[p][0], t, (who[p][1] or "").replace("---", ""), who[p][2] or "", a.get(p), b.get(p), stats(p, boxes[-1:]) if p in a else None, stats(p, boxes) if p in b else None])
    rows.sort(key=lambda x: -((x[5] or x[6])[4]))
    teams = {str(t): [info[t][k] for k in ("name", "abbr", "color", "color2", "logo")] + [conf.get(info[t]["conf_id"]) or "Independent"] for t in sorted(used) if t in info}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{y}.json").write_text(json.dumps({"season": y, "years": len(ds), "span": ["games", "poss", "off", "def", "rapm", "box"], "stats": ["g", *TOTALS], "teams": teams, "players": rows},
                                              separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"RAPM {y}: {len(a)} players with one season, {len(b)} with up to {BACK + 1}; {len(teams)} teams")


def main(now=None):
    """This season, and any finished season whose file is missing or has no box scores."""
    now = now or current_season()
    for y in range(FIRST, now + 1):
        f = OUT / f"{y}.json"
        if y == now or not f.exists() or "stats" not in json.loads(f.read_text(encoding="utf-8")):
            build(y)


if __name__ == "__main__":
    if "--test" in sys.argv:
        with pl.Config(tbl_rows=-1):
            print(test())
    else:
        main()
