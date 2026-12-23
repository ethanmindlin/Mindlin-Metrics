"""BURROW's drive-by-drive simulator (numpy only: the site runs it live for whichever two teams are picked).

The method is LAMAR's (nfl/simulate.py) on college drives. A drive starts where the last one left the ball and ends in one of
nine ways by a multinomial logistic regression on the offense's and defense's ratings, field position, score and clock;
drives that reach the 20 end by a second one. Lengths, kick distances and the next drive's start come from real
drives with the same ending. Overtime is college's: a possession each from the 25, two-point tries from the second one,
then alternating two-point plays, so no game ends tied. cfb/simulate.py fits the models and writes app/data/cfb/sim.json.
"""
import json

import numpy as np

A_CLASSES = ["RZ", "TD_LONG", "FGA", "PUNT", "TO", "OPPTD", "TOD", "SAF", "EOH"]
B_CLASSES = ["TD", "FGA", "TO", "TOD"]
STATE = ["start", "start2", "trail_late", "lead_late", "two_min", "late_tied", "late_down3", "late_down8", "late_up8"]
TEAM = ["off_pass", "off_run", "opp_def_pass", "opp_def_run", "edge", "qb", "aggr", "rz_off", "rz_def"]
EOH_WINDOW = 360          # seconds left in the half when a drive can run out the clock
OT_CLASSES = ["TD", "FG", "NONE"]


class Model:
    """The fitted numbers, from sim.json or straight from cfb/simulate.py."""

    def __init__(self, d):
        self.A, self.B, self.ot = ({k: (np.asarray(v, float) if k != "feats" else list(v)) for k, v in d[m].items()} for m in ("A", "B", "OT"))
        self.fg = np.asarray(d["fg"], float)
        self.kickoff = np.asarray(d["kickoff"], float)
        self.time_scale, self.hurry, self.xp, self.two = d["time_scale"], d["hurry"], d["xp"], d["two"]
        self.pools = {k: np.asarray(v, float) for k, v in d["pools"].items()}

    @classmethod
    def load(cls, path):
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def fg_prob(self, dist):
        d = np.asarray(dist, float) / 10
        return 1 / (1 + np.exp(-(self.fg[0] + self.fg[1] * d + self.fg[2] * d ** 2)))


def softmax(eta):
    e = np.exp(eta - eta.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def two_point_try(diff_after_td, late):
    """The usual chart: trailing by 2, 5, 9, 12 or 16, or leading by 1 or 5 (second half)."""
    return np.isin(diff_after_td, [-2, -5, -9, -12, -16, 1, 5]) & late


def simulate(m, sides, n=4000, rng=None):
    """Play one game n times. sides[s] (0 home, 1 away) holds side s's numbers when it has the ball: the TEAM features and
    pace. Returns home and away points."""
    rng = rng or np.random.default_rng()
    A, B = m.A, m.B

    def const(model, cov):
        z = np.array([0.0 if f in STATE else ((cov.get(f) or 0.0) - model["mu"][i]) / model["sd"][i] for i, f in enumerate(model["feats"])])
        return model["coef"] @ z + model["b"]

    cA, cB, cO = ([const(x, sides[s]) for s in (0, 1)] for x in (A, B, m.ot))
    stA, stB = ([f for f in STATE if f in x["feats"]] for x in (A, B))
    iA, iB = ([x["feats"].index(f) for f in st] for x, st in ((A, stA), (B, stB)))
    pace = np.array([sides[0].get("pace") or 1.0, sides[1].get("pace") or 1.0])

    def sample(p):
        return (p.cumsum(1) < rng.random(len(p))[:, None]).sum(1).clip(0, p.shape[1] - 1)

    def draw(key, names, cls, sbin, tm):
        """A real drive's length, kick distance and next start for each simulated one; also which came from two-minute drives."""
        out, real2 = np.empty((len(cls), 3)), np.zeros(len(cls), bool)
        code = cls * 40 + sbin * 2 + tm
        for c in np.unique(code):
            sel = np.flatnonzero(code == c)
            name, sb, two = names[c // 40], (c % 40) // 2, c % 2
            p = m.pools.get(f"{key}|{name}|2m{min(sb // 4, 2)}") if two else None
            if p is None:
                p = m.pools[f"{key}|{name}|{sb}"]
            else:
                real2[sel] = True
            out[sel] = p[rng.integers(0, len(p), len(sel))]
        return out[:, 0], out[:, 1], out[:, 2], real2

    def drive(off, start, diff, left, second):
        k = len(off)
        q4, late = second & (left <= 900), second & (left <= 300)
        st = {"start": start, "start2": (start / 100) ** 2, "trail_late": q4 & (diff <= -9), "lead_late": q4 & (diff >= 9),
              "two_min": left <= 120, "late_tied": late & (diff == 0), "late_down3": late & (diff >= -3) & (diff <= -1),
              "late_down8": late & (diff >= -8) & (diff <= -4), "late_up8": late & (diff >= 1) & (diff <= 8)}
        zs = np.column_stack([(st[f] - A["mu"][i]) / A["sd"][i] for f, i in zip(stA, iA)])
        pa = softmax(np.where(off[:, None] == 0, cA[0], cA[1]) + zs @ A["coef"][:, iA].T)
        pa[:, 8] *= left <= EOH_WINDOW
        a = sample(pa / pa.sum(1, keepdims=True))
        sbin = np.clip(start // 10, 0, 9).astype(int)
        tm = np.asarray(st["two_min"])
        secs, fgd, nxt, real2 = draw("a", A_CLASSES, a, sbin, tm)
        rz = np.flatnonzero(a == 0)
        td, fga = a == 1, a == 2
        opptd, saf = a == 5, a == 7
        if len(rz):
            zb = np.column_stack([(np.asarray(st[f])[rz] - B["mu"][i]) / B["sd"][i] for f, i in zip(stB, iB)])
            b = sample(softmax(np.where(off[rz, None] == 0, cB[0], cB[1]) + zb @ B["coef"][:, iB].T))
            secs[rz], fgd[rz], nxt[rz], real2[rz] = draw("b", B_CLASSES, b, sbin[rz], tm[rz])
            td[rz[b == 0]] = True
            fga[rz[b == 1]] = True
        hurry = st["trail_late"] | st["late_down3"] | st["late_down8"]
        milk = st["lead_late"] | st["late_up8"]
        secs = secs * np.where(real2, 1.0, m.time_scale * pace[off] * np.where(tm, 0.6, np.where(hurry, 0.8, np.where(milk, 1.15, 1.0))))
        secs[a == 8] = left[a == 8] + 1
        over = secs > left
        made = np.zeros(k, bool)
        i = np.flatnonzero(fga)
        made[i] = rng.random(len(i)) < m.fg_prob(np.clip(fgd[i], 18, 65))
        cut = over & ~((td | fga) & (secs * m.hurry <= left)) & ~(fga & (left >= 8))   # the half ends first
        td, made, opptd, saf = td & ~cut, made & ~cut, opptd & ~cut, saf & ~cut
        return 6 * td + 3 * made, 6 * opptd + 2 * saf, td, opptd, np.minimum(secs, left), nxt, cut

    def extra(scored, diff_after, late, pts):
        go = scored & two_point_try(diff_after, late)
        u = rng.random(len(pts))
        return pts + np.where(go & (u < m.two), 2, 0) + np.where(scored & ~go & (u < m.xp), 1, 0)

    score = np.zeros((2, n))
    first = (rng.random(n) < 0.5).astype(int)
    for half in (1, 2):
        poss = first.copy() if half == 1 else 1 - first
        start, left, live = rng.choice(m.kickoff, n), np.full(n, 1800.0), np.ones(n, bool)
        while live.any():
            i = np.flatnonzero(live)
            off = poss[i]
            diff = score[off, i] - score[1 - off, i]
            po, pd, td, otd, used, nxt, cut = drive(off, start[i], diff, left[i], half == 2)
            second = np.full(len(i), half == 2)
            score[off, i] += extra(td, diff + 6, second, po)
            score[1 - off, i] += extra(otd, -diff + 6, second, pd)
            left[i] -= used
            poss[i] = np.where(otd, off, 1 - off)
            start[i] = np.where(otd, rng.choice(m.kickoff, len(i)), nxt)
            live[i] = (left[i] > 0) & ~cut
    overtime(m, score, cO, rng)
    return score[0], score[1]


def overtime(m, score, const, rng):
    """A possession each from the 25; every touchdown is followed by a two-point try from the second overtime; from the
    third on, alternating two-point plays."""
    p = [softmax(c[None, :])[0] for c in const]
    for period in range(1, 60):
        i = np.flatnonzero(score[0] == score[1])
        if not len(i):
            return
        if period >= 3:
            for s in (0, 1):
                score[s, i] += 2 * (rng.random(len(i)) < np.clip(m.two + 0.35 * (p[s][0] - p[1 - s][0]), 0.1, 0.9))
            continue
        for s in (0, 1):
            u, v = rng.random(len(i)), rng.random(len(i))
            td = u < p[s][0]
            bonus = 2 * (v < m.two) if period == 2 else 1 * (v < m.xp)
            score[s, i] += np.where(td, 6 + bonus, np.where(u < p[s][0] + p[s][1], 3, 0))


def tilt(margins, target):
    """Weights w ~ exp(lam x margin) whose weighted mean margin is target: moves the center and keeps whole numbers."""
    m = np.asarray(margins, float)
    lam, w = 0.0, np.full(len(m), 1 / len(m))
    target = float(np.clip(target, m.min() + 1, m.max() - 1))
    for _ in range(60):
        z = lam * (m - m.mean())
        w = np.exp(z - z.max())
        w /= w.sum()
        mean = w @ m
        var = w @ (m - mean) ** 2
        if abs(mean - target) < 1e-4 or var <= 0:
            break
        lam += np.clip((target - mean) / var, -0.05, 0.05)
    return w
