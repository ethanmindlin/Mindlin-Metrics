"""Player values and team ratings, season by season: everything known before a game comes only from earlier games.

Player value (points per 100 possessions a player adds to his team's margin, against an average Division I player):
  1. projection: last season's value moved along a class-year curve and regressed; freshmen start from their recruiting grade and
     the program they join (project)
  2. this season's box score rates, weighted by BOX_COEF and shifted so a team's players add up to its adjusted net rating
  3. lineups: a ridge regression on every possession (points ~ five on offense minus five on defense) pulls a player away from
     that blend only as far as results with him on the floor support (RAPM)
Because each season starts from the last one's values, the plus-minus is multi-season.

Team rating: margin per 100 possessions, adjusted for opponent and site by ridge regression, starting from a preseason rating.

    python -m cbb.players     # fits BOX_COEF on 2010-11 to 2014-15 and prints it
"""
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np
import polars as pl
from scipy import sparse
from scipy.sparse.linalg import cg

from cbb.config import FIRST, PROCESSED

RATES = ["pts", "fga", "tpa", "tpm", "fta", "ast", "tov", "orb", "drb", "stl", "blk", "pf"]
BOX_K = 300.0           # possessions pulling a rate toward the league's
HCA100 = 4.6            # home edge in points per 100 possessions, for ratings and lineups
AVG_POSS = 68.0
SHOT_DECAY = 0.8
CLASS = {"Fr.": 1, "So.": 2, "Jr.": 3, "Sr.": 4}


@dataclass(frozen=True)
class Settings:
    garbage_w: float = .3      # weight of garbage-time possessions
    lam: float = 1500.0        # ridge penalty on a player's distance from his prior, in possessions
    proj_k: float = 1000.0     # possessions of box score that count as much as the projection
    team_k: float = 4.0        # games the preseason team rating counts for
    decay: float = .99         # weight of a game per day of age, team ratings during a season (the finished season's rating counts all alike)
    cap: float = 0.0           # points past which a margin counts half (0: off)
    luck: float = 0.5          # share of 3-point luck removed from margins (1: all)
    ft_luck: float = 0.5       # the same for free throws
    mismatch: float = 0.0      # downweights games between teams far apart: weight 1 / (1 + (gap / mismatch)^2) (0: off)
    win_bonus: float = 0.0
    min_k: float = 3.0         # games the preseason minutes count for
    min_decay: float = .85     # weight of a game's minutes per team game since
    step: int = 7              # days between player refits
    train_decay: float = .8    # weight of a season's players per year of age when fitting the projections
    stars: bool = True
    out_min: float = .3        # share of a game that makes a regular, whose absences are measured


@dataclass
class Season:
    """One season's arrays, loaded once."""
    y: int
    games: pl.DataFrame
    teams: np.ndarray
    pids: np.ndarray
    roster: pl.DataFrame
    st: dict = field(default_factory=dict)
    box: dict = field(default_factory=dict)


@lru_cache(maxsize=None)
def load(y):
    g = pl.read_parquet(PROCESSED / "games.parquet").filter(pl.col("season") == y).sort("game_date", "game_id").with_row_index("gi")
    teams = np.array(sorted(set(g["home_id"]) | set(g["away_id"])))
    st = pl.read_parquet(PROCESSED / "stints" / f"{y}.parquet")
    b = pl.read_parquet(PROCESSED / "box" / f"{y}.parquet").with_columns(pl.exclude("pid", "game_id", "team_id").fill_null(0).cast(pl.Float64))
    b = b.filter(pl.col("team_id").is_in(teams))
    ro = pl.read_parquet(PROCESSED / "players.parquet").filter(pl.col("season") == y, pl.col("team_id").is_in(teams)).unique("pid", keep="first").sort("pid")
    slots = [f"{s}_p{i}" for s in ("home", "away") for i in range(1, 6)]
    pids = np.array(sorted(set(ro["pid"]) | set(b["pid"]) | set(np.unique(st.select(slots).to_numpy()))))
    day = (g["game_date"] - g["game_date"].min()).dt.total_days().to_numpy()
    st = st.join(g.select("game_id", "gi", "neutral_site", eh="home_id"), on="game_id")
    P = np.searchsorted(pids, st.select(slots).to_numpy())
    oh = st["off_home"].to_numpy()
    gi = st["gi"].to_numpy()
    s = Season(y, g, teams, pids, ro)
    # the lineup file's home team is the designated home team except in a few neutral-site games
    real = np.where(st["home_id"] == st["eh"], 1.0, -1.0) * ~st["neutral_site"].to_numpy()
    s.st = {"off": np.where(oh[:, None], P[:, :5], P[:, 5:]), "def": np.where(oh[:, None], P[:, 5:], P[:, :5]),
            "n": st["n"].to_numpy().astype(float), "pts": st["pts"].to_numpy().astype(float), "garb": st["garbage"].to_numpy(),
            "gi": gi, "day": day[gi], "home": np.where(oh, 1.0, -1.0) * real,
            "team": np.searchsorted(teams, np.where(oh, st["home_id"], st["away_id"])),
            "opp": np.searchsorted(teams, np.where(oh, st["away_id"], st["home_id"]))}
    b = b.join(g.select("game_id", "gi"), on="game_id").sort("gi")
    s.box = {"p": np.searchsorted(pids, b["pid"]), "t": np.searchsorted(teams, b["team_id"]), "gi": b["gi"].to_numpy(),
             "day": day[b["gi"].to_numpy()], "min": b["mins"].to_numpy(), "poss": b["o_poss"].to_numpy(), "X": b.select(RATES).to_numpy(),
             "ftm": b["ftm"].to_numpy()}
    s.day = day
    return s


# ---------------------------------------------------------------------------------------------- box-score value

def rates(X, poss, league):
    return 100 * (X + BOX_K / 100 * league) / (poss + BOX_K)[:, None] - league


def league_rates(X, poss):
    return 100 * X.sum(0) / poss.sum()


def fit_box(seasons):
    """Possession results on the ten players' box-score rates from the other half of the season's games: (offense, defense) weights."""
    A = b = None
    for y in seasons:
        s = load(y)
        L = league_rates(s.box["X"], s.box["poss"])
        half = s.games["gi"].to_numpy() % 2
        for h in (0, 1):
            m = half[s.box["gi"]] != h
            X = np.zeros((len(s.pids), len(RATES)))
            n = np.zeros(len(s.pids))
            np.add.at(X, s.box["p"][m], s.box["X"][m])
            np.add.at(n, s.box["p"][m], s.box["poss"][m])
            R = np.c_[rates(X, n, L), np.log((n + 50) / 550)]
            k = (half[s.st["gi"]] == h) & (s.st["garb"] == 0)
            Z = np.c_[R[s.st["off"][k]].sum(1), -R[s.st["def"][k]].sum(1), s.st["home"][k], np.ones(k.sum())]
            w = s.st["n"][k]
            t = 100 * s.st["pts"][k] / w
            A = (0 if A is None else A) + (Z * w[:, None]).T @ Z
            b = (0 if b is None else b) + Z.T @ (w * t)
    c = np.linalg.solve(A, b)
    k = len(RATES) + 1
    return c[:k], c[k:2 * k], c[2 * k:]


# (offense, defense) points per 100 for each unit of a per-100 rate above the league's; "load" is the log of his possessions
BOX_COEF = None


def box_weights():
    global BOX_COEF
    if BOX_COEF is None:
        o, d, _ = fit_box(range(2011, 2016))
        BOX_COEF = o + d
    return BOX_COEF


# ---------------------------------------------------------------------------------------------- team ratings

def team_games(s, st):
    """Margin per 100 possessions of every finished game with the settings' adjustments: (gi, home, away, net, possessions, site)."""
    n = len(s.games)
    w = np.where(s.st["garb"] == 1, st.garbage_w, 1.0)
    H = np.searchsorted(s.teams, s.games["home_id"])
    A = np.searchsorted(s.teams, s.games["away_id"])
    is_home = s.st["team"] == H[s.st["gi"]]
    pts = np.stack([np.bincount(s.st["gi"], w * s.st["pts"] * m, n) for m in (is_home, ~is_home)])
    pos = np.stack([np.bincount(s.st["gi"], w * s.st["n"] * m, n) for m in (is_home, ~is_home)])
    full = np.bincount(s.st["gi"], s.st["n"], n) / 2
    fin = s.games["status_type_completed"].to_numpy() & (s.games["home_score"].fill_null(0).to_numpy() > 0)
    real = (s.games["home_score"].fill_null(0) - s.games["away_score"].fill_null(0)).to_numpy().astype(float)
    has = (full > 40) & fin
    with np.errstate(all="ignore"):
        net = np.where(has, 100 * (pts[0] / pos[0] - pts[1] / pos[1]), 100 * real / AVG_POSS)
    poss = np.where(has, full, AVG_POSS)
    if st.luck:
        net = net - st.luck * 100 * shot_luck(s, H, n) / poss
    if st.ft_luck:
        net = net - st.ft_luck * 100 * shot_luck(s, H, n, "ft") / poss
    m = net * poss / 100
    if st.cap:
        m = np.where(np.abs(m) > st.cap, np.sign(m) * (st.cap + (np.abs(m) - st.cap) / 2), m)
    if st.win_bonus:
        m = m + st.win_bonus * np.sign(real)
    return {"H": H, "A": A, "net": 100 * m / poss, "poss": poss, "fin": fin, "real": real, "has": has,
            "site": np.where(s.games["neutral_site"].fill_null(False).to_numpy(), 0.0, 1.0)}


@lru_cache(maxsize=None)
def career(y):
    """{"three" or "ft": {pid: (attempts, makes) in the seasons before y, older ones counting less}}."""
    if y <= FIRST:
        return {"three": {}, "ft": {}}
    old, s = career(y - 1), load(y - 1)
    out = {}
    for kind, a, m in (("three", s.box["X"][:, RATES.index("tpa")], s.box["X"][:, RATES.index("tpm")]), ("ft", s.box["X"][:, RATES.index("fta")], s.box["ftm"])):
        n = len(s.pids)
        d = {p: (SHOT_DECAY * u, SHOT_DECAY * v) for p, (u, v) in old[kind].items()}
        for p, u, v in zip(s.pids.tolist(), np.bincount(s.box["p"], a, n).tolist(), np.bincount(s.box["p"], m, n).tolist()):
            if u:
                o = d.get(p, (0.0, 0.0))
                d[p] = (o[0] + SHOT_DECAY * u, o[1] + SHOT_DECAY * v)
        out[kind] = d
    return out


def shot_luck(s, H, n, kind="three"):
    """Points of each game's margin (home side) from threes (or free throws) going in more or less often than the shooters' own rates
    up to that game: this season and earlier ones (each one back counting SHOT_DECAY as much), regressed toward the league's."""
    b = s.box
    if kind == "three":
        a, m, k, v = b["X"][:, RATES.index("tpa")], b["X"][:, RATES.index("tpm")], 120.0, 3
    else:
        a, m, k, v = b["X"][:, RATES.index("fta")], b["ftm"], 40.0, 1
    lg = m.sum() / a.sum()
    order = np.lexsort((b["gi"], b["p"]))
    p, ca, cm = b["p"][order], np.cumsum(a[order]), np.cumsum(m[order])
    first = np.r_[True, p[1:] != p[:-1]]
    base = np.maximum.accumulate(np.where(first, np.arange(len(p)), 0))
    pa, pm = ca - a[order] - (ca - a[order])[base], cm - m[order] - (cm - m[order])[base]
    old = career(s.y)[kind]
    before = np.array([old.get(i, (0.0, 0.0)) for i in s.pids[p].tolist()]).reshape(-1, 2)
    pa, pm = pa + before[:, 0], pm + before[:, 1]
    exp = np.empty(len(p))
    exp[order] = (pm + k * lg) / (pa + k)
    side = np.where(b["t"] == H[b["gi"]], 1.0, -1.0)
    return np.bincount(b["gi"], v * (m - a * exp) * side, n)


def rate_teams(s, tg, prior, st, day, extra=None):
    """Opponent-adjusted net ratings from finished games before `day`, pulled toward the preseason rating, and strength of schedule."""
    k = tg["fin"] & (s.day < day)
    T = len(s.teams)
    if not k.any():
        return prior.copy(), np.zeros(T), np.zeros(T)
    h, a = tg["H"][k], tg["A"][k]
    w = st.decay ** (day - s.day[k])
    if st.mismatch:
        w = w / (1 + ((prior[h] - prior[a]) / st.mismatch) ** 2)
    y = tg["net"][k] - HCA100 * tg["site"][k]
    M = np.zeros((T, T))
    np.add.at(M, (h, h), w)
    np.add.at(M, (a, a), w)
    np.add.at(M, (h, a), -w)
    np.add.at(M, (a, h), -w)
    b = np.bincount(h, w * y, T) - np.bincount(a, w * y, T)
    r = prior + np.linalg.solve(M + st.team_k * np.eye(T), b - M @ prior)
    ng = np.bincount(h, minlength=T) + np.bincount(a, minlength=T)
    sos = (np.bincount(h, r[a], T) + np.bincount(a, r[h], T)) / np.maximum(ng, 1)
    return r, sos, ng


# ---------------------------------------------------------------------------------------------- lineups

def grams(s, st, edges):
    """Each refit window's share of the lineup regression's normal equations."""
    N = len(s.pids)
    w = s.st["n"] * np.where(s.st["garb"] == 1, st.garbage_w, 1.0)
    y = 100 * s.st["pts"] / s.st["n"] - HCA100 / 2 * s.st["home"]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = np.flatnonzero((s.st["day"] >= lo) & (s.st["day"] < hi))
        m = len(k)
        X = sparse.csr_matrix((np.tile(np.r_[np.full(5, .5), np.full(5, -.5)], m), np.c_[s.st["off"][k], s.st["def"][k]].ravel(),
                               np.arange(0, 10 * m + 1, 10)), shape=(m, N))
        W = w[k]
        XW = X.multiply(W[:, None]).tocsr()
        out.append((XW.T @ X, XW.T @ y[k], np.asarray(XW.sum(0)).ravel(), float(W @ y[k]), float(W.sum())))
    return out


def solve(A, b, prior, lam):
    d, _ = cg(A + lam * sparse.identity(len(prior), format="csr"), b - A @ prior, rtol=1e-4, maxiter=200)
    return prior + d


# ---------------------------------------------------------------------------------------------- from one season to the next

def design(last, info, prog, stars_on=True):
    """Regressors of a player's next-season value. `last` is his previous value (nan: new to Division I), `prog` his new team's level."""
    v, n, back = last["v"], last["n"], last["back"]
    has = ~np.isnan(v)
    v0 = np.where(has, v, 0.0)
    rel = np.where(has, n / (n + 500.0), 0.0)
    c = info["class"]
    st = info["stars"] if stars_on else np.zeros(len(c))
    known = info["known"] if stars_on else np.zeros(len(c))
    new = ~has
    X = np.c_[v0 * rel, v0 * (1 - rel) * has, rel, has & (c <= 2), has & (c == 3), has & (c >= 4), has & (back > 1), has * info["moved"],
              new & (c <= 1), new & (c > 1), new * prog, has * prog, new * st, new * np.maximum(st - 2, 0), new * known, has * st * (c <= 2), info["ht"]]
    return X.astype(float)


def ridge(X, y, w, k=50.0):
    p = k * np.eye(X.shape[1])
    return np.linalg.solve((X * w[:, None]).T @ X + p, X.T @ (w * y))
