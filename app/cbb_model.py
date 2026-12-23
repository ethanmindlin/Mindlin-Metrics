"""SHAQ's college basketball math, shared by the site (Game Simulator) and the updaters (cbb/site.py, cbb/live.py).

A team is a dict with net, sos, mom (points per 100 possessions), tempo, n (games played), bias (points) and players
[{"val": points per 100, "share": share of a game he plays, ...}]. The coefficients come from cbb/models.py.
"""
import math

AVG_POSS = 68.0
QUESTIONABLE = 0.5       # share of a questionable player's absence that counts


def ncdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def roster(players, out=()):
    """Roster rating: five players' worth of value, weighted by expected minutes. The minutes of players in `out` (indexes) go to the others
    in proportion to their own, up to 90% of a game each."""
    w = [0.0 if i in out else p["share"] for i, p in enumerate(players)]
    if not out:
        t = sum(w)
        return sum(a * p["val"] for a, p in zip(w, players)) * 5 / t if t > 0 else 0.0
    for _ in range(4):
        t = sum(w)
        if t <= 0:
            return 0.0
        w = [min(a * 5 / t, 0.9) for a in w]
    return sum(a * p["val"] for a, p in zip(w, players)) * 5 / max(sum(w), 1e-6)


def loss(team, out=(), maybe=()):
    """Points per 100 possessions the team loses with these players out (negative). Questionable players count half."""
    if not out and not maybe:
        return 0.0
    full = roster(team["players"])
    sure = roster(team["players"], set(out)) - full
    if not maybe:
        return sure
    both = roster(team["players"], set(out) | set(maybe)) - full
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


def rating(team, m, loss_=0.0):
    """Predicted margin against an average Division I team on a neutral court."""
    avg = {"net": 0.0, "sos": 0.0, "mom": 0.0, "tempo": AVG_POSS, "n": team["n"], "bias": 0.0, "players": [{"val": 0.0, "share": 1.0}]}
    return predict(team, avg, True, m, loss_)[0]
