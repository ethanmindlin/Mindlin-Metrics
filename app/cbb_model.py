"""SHAQ's college basketball math, shared by the site (Game Simulator) and the updaters (cbb/site.py, cbb/live.py).

A team is a dict with net, sos, mom (points per 100 possessions), tempo, n (games played), bias (points) and players
[{"val": points per 100, "share": share of a game he plays, ...}]. A regular who has missed games also has "full", the share he played before;
"share" shrinks with every game he misses, because the team's other numbers already come from games without him. The coefficients come from
cbb/models.py.
"""
import math

AVG_POSS = 68.0
MAX_SHARE = 0.95         # most of a game anyone plays when teammates are out
QUESTIONABLE = 0.5       # share of a questionable player's absence that counts


def ncdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def usual(p):
    """The share of a game a player plays when he's available."""
    return p.get("full") or p["share"]


def roster(players, out=(), back=()):
    """Roster rating: five players' worth of value, weighted by expected minutes. The minutes of players in `out` (indexes) go to the others
    by minutes x room to play more, squared: a man at 36 minutes can't take many, so most go to the bench. Players in `back` return to their
    usual minutes."""
    w = [usual(p) if i in back else p["share"] for i, p in enumerate(players)]
    t = sum(w)
    if t <= 0:
        return 0.0
    w = [0.0 if i in out else a * 5 / t for i, a in enumerate(w)]
    for _ in range(4 if out else 0):
        gap, room = 5 - sum(w), [max(MAX_SHARE - a, 0.0) for a in w]
        k = [a * b * b for a, b in zip(w, room)]
        if gap < 1e-9 or sum(k) <= 0:
            break
        w = [a + min(gap * c / sum(k), b) for a, b, c in zip(w, room, k)]
    return sum(a * p["val"] for a, p in zip(w, players)) * 5 / max(sum(w), 1e-6)


def loss(team, out=(), maybe=()):
    """Points per 100 possessions the team loses with these players out (negative). Questionable players count half. Anyone else on the
    injury list who has missed games is back at his usual minutes."""
    ps = team["players"]
    back = {i for i, p in enumerate(ps) if p.get("status") and i not in out and usual(p) > p["share"]}
    if not out and not maybe and not back:
        return 0.0
    full = roster(ps)
    sure = roster(ps, set(out), back) - full
    if not maybe:
        return sure
    both = roster(ps, set(out) | set(maybe), back) - full
    return sure + QUESTIONABLE * (both - sure)


def predict(home, away, neutral, m, loss_h=0.0, loss_a=0.0):
    """(home margin, its standard deviation, home win probability, [(factor, points to the home team)])."""
    c, s = m["stage1"], m["stage2"]
    pace = (home["tempo"] + away["tempo"] - AVG_POSS) / 100

    def d(k):
        return (home[k] - away[k]) * pace
    parts = [("Home court", c["home"] * (0 if neutral else 1)), ("Net rating", c["net"] * d("net")),
             ("Roster strength", c["roster"] * (roster(home["players"]) - roster(away["players"])) * pace),
             ("Strength of schedule", c["sos"] * d("sos")), ("Momentum", c["momentum"] * d("mom")),
             ("Injuries", c["out"] * (loss_h - loss_a) * pace)]
    rows = [(k, v * s["my"]) for k, v in parts] + [("Vegas bias", s["bias"] * (home["bias"] - away["bias"]))]
    spread = sum(v for _, v in rows)
    sd = spread_sd(m, spread, pace * 100, min(home["n"], away["n"]))
    return spread, sd, ncdf(spread / sd), rows


def spread_sd(m, spread, poss, n):
    """Typical miss: wider for fast teams, lopsided games and early in the season."""
    v = m["vol"]
    return math.sqrt(max(math.exp(v["const"] + v["tempo"] * (poss - AVG_POSS) / 5 + v["big"] * abs(spread) / 10 + v["few"] / (1 + n)) - 1, 1.0))


def addbacks(team, m, out=(), maybe=()):
    """{player index: points the team's rating gains if he alone comes back}. For a questionable player, the half that isn't counted yet."""
    now = rating(team, m, loss(team, out, maybe))
    return {i: rating(team, m, loss(team, [j for j in out if j != i], [j for j in maybe if j != i])) - now for i in (*out, *maybe)}


def rating(team, m, loss_=0.0):
    """Predicted margin against an average Division I team on a neutral court."""
    avg = {"net": 0.0, "sos": 0.0, "mom": 0.0, "tempo": AVG_POSS, "n": team["n"], "bias": 0.0, "players": [{"val": 0.0, "share": 1.0}]}
    return predict(team, avg, True, m, loss_)[0]
