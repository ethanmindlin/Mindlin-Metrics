"""Comparing player-seasons across eras, for Historical Comps, Comparisons and the skills on Player Rankings (NBA and CBB).

Reads the files nba_player_comp.py and cbb/comp.py write. Every stat is standardized against the players of three seasons (the one
before, the player's own and the one after). Two player-seasons can be compared if their estimated positions are at most one apart and
they share a primary skill; the distance between them is explained in distance().

Position: PG 1 to C 5. Rosters only list G, F and C, so players are ordered by listed position, height, assists, rebounds and blocks,
and each fifth of the league's minutes, smallest to biggest, is a position.

Primary skills, against the players of the same three seasons: first the skill a player has his highest percentile in among players of his
position, then the one he has his highest percentile in among all players (his next one if that's the same skill).
"""
import json
import re
import unicodedata
from functools import lru_cache

import numpy as np

POSITIONS = ["PG", "SG", "SF", "PF", "C"]
LISTED = {"G": 1.0, "G-F": 2.0, "F-G": 2.5, "F": 3.3, "F-C": 4.2, "C-F": 4.6, "C": 5.0}
SKILLS = [   # key, name, what it's made of
    ("play", "Playmaking", "assists per turnover and assists per game"),
    ("three", "3-Point Talent", "3-point talent and threes made per 36 minutes (Stretch Big for centers)"),
    ("perimeter", "Perimeter Defense", "steals per 36 minutes and defensive RAPM"),
    ("interior", "Interior Defense", "blocks per 36 minutes and defensive RAPM"),
    ("volume", "Volume Scoring", "shots per game and offensive RAPM"),
    ("rebound", "Rebounding", "offensive and defensive rebound rates"),
    ("rim", "Rim Finishing", "share of shots at the rim and how many go in"),
    ("mid", "Mid-Range Specialist", "share of shots from mid-range and how many go in"),
    ("efficient", "Scoring Efficiency", "true shooting percentage and offensive RAPM"),
    ("fouls", "Foul Drawing", "free throw attempts per shot and free throws made per 36 minutes")]
NAMES = {k: n for k, n, _ in SKILLS}
STATS = [   # key, label, format, description
    ("lean", "Off. lean", "+1", "Offensive RAPM minus defensive RAPM: above zero, more of his value is on offense."),
    ("ast_pct", "AST%", "pct", "Share of his teammates' baskets he assisted while on the floor."),
    ("reb_pct", "REB%", "pct", "Share of the available rebounds he got while on the floor."),
    ("rim_sh", "Rim", "pct", "Share of his shots taken at the rim."),
    ("mid_sh", "Mid", "pct", "Share of his shots that were twos away from the rim."),
    ("three_sh", "3PA", "pct", "Share of his shots that were threes."),
    ("talent", "3P talent", "+pct", "How much better a 3-point shooter he is than average, pulled toward average when he has few attempts."),
    ("impact", "Impact", "+1", "Points a game he adds, from RAPM and minutes.")]
MIX = ["rim_sh", "mid_sh", "three_sh"]
STYLE = ["lean", "ast_pct", "reb_pct", *MIX, "talent"]
PULL = 60                # league-average shots added to a shooting percentage before it's ranked
FEW_THREES = 20          # attempts below which 3-point talent is left out of the comparison


def plain(name):
    """A name without accents, punctuation or a suffix, to match two sources."""
    s = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower().replace("-", " ")
    return " ".join(w for w in re.sub(r"[^a-z ]", "", s).split() if w not in ("jr", "sr", "ii", "iii", "iv", "v"))


def spread(v, w, near):
    """Standard deviations of v from the mean of the players in `near` (w: which count)."""
    k = near & w & ~np.isnan(v)
    sd = v[k].std() if k.any() else 0
    return (v - v[k].mean()) / sd if sd else np.zeros(len(v))


def percentile(v, near):
    """Share of the players in `near` below each v."""
    return np.searchsorted(np.sort(v[near]), v) / max(near.sum(), 1)


class League:
    """Every qualified player-season in a folder of files. cfg: game (minutes), replacement (RAPM), mpg and share (least minutes a game, and
    share of the season's games)."""

    def __init__(self, files, game, replacement, mpg, share):
        rows, self.teams = [], {}
        self.current = None
        for si, f in enumerate(files):
            d = json.loads(f.read_text(encoding="utf-8"))
            self.teams[d["season"]] = {int(i): t for i, t in d.get("teams", {}).items()}
            i = {c: j for j, c in enumerate(d["cols"])}
            self.current = None if d["final"] else d["season"]
            rows += [(si, d["season"], *r) for r in d["players"] if r[i["min"]] >= mpg * r[i["g"]] and r[i["g"]] >= share * d["games"]]
        cols = ["si", "season", *d["cols"]]
        c = {k: np.array([r[j] for r in rows], dtype=object if k in ("season", "name", "abbr", "cls", "listed") else float) for j, k in enumerate(cols)}
        self.c, self.n = c, len(rows)
        self.seasons = list(self.teams)[::-1]
        mins, shots = c["min"], np.maximum(c["fga"], 1)
        m36 = 36 / mins

        def pct(made, tried):
            return (made + PULL * np.nansum(made) / np.nansum(tried)) / (tried + PULL)
        rim, mid = np.nan_to_num(c["rim"]), np.nan_to_num(c["mid"])
        known = np.maximum(rim + mid + c["tpa"], 1)
        c.update(mpg=mins / c["g"], lean=c["off"] - c["def"], reb_pct=(c["orb_pct"] + c["drb_pct"]) / 2, rim_sh=rim / known, mid_sh=mid / known,
                 three_sh=c["tpa"] / known, impact=(c["rapm"] - replacement) * mins / c["g"] / game)
        tal = np.where(np.isnan(c["talent"]), np.nanmin(c["talent"]), c["talent"])
        c["talent"] = np.where(c["tpa"] >= FEW_THREES, c["talent"], np.nan)
        g = c["g"]                                                             # for Comparisons and Player Rankings
        c.update({k: c[t] / g for k, t in (("ppg", "pts"), ("rpg", "reb"), ("apg", "ast"), ("spg", "stl"), ("bpg", "blk"), ("topg", "tov"))},
                 ts=c["pts"] / (2 * (shots + .44 * c["fta"])), efg=(c["fgm"] + .5 * c["tpm"]) / shots, fg=c["fgm"] / shots, ftr=c["fta"] / shots,
                 ato=c["ast"] / np.maximum(c["tov"], 1), tp=np.where(c["tpa"] >= FEW_THREES, c["tpm"] / np.maximum(c["tpa"], 1), np.nan),
                 ft=np.where(c["fta"] >= 10, c["ftm"] / np.maximum(c["fta"], 1), np.nan), fgapg=c["fga"] / g,
                 **{f"{k}36": c[k] * m36 for k in ("stl", "blk", "tpm", "ftm")},
                 **{f"{k}_pct": np.where(v >= 10, c[f"{k}_m"] / np.maximum(v, 1), np.nan) for k, v in (("rim", rim), ("mid", mid))})
        parts = {"play": [np.log((c["ast"] + 5) / (c["tov"] + 5)), c["ast"] / c["g"]], "three": [np.where(c["tpa"] >= FEW_THREES, tal, np.minimum(tal, 0)), c["tpm"] * m36],
                 "perimeter": [c["stl"] * m36, c["def"]], "interior": [c["blk"] * m36, c["def"]], "volume": [c["fga"] / c["g"], c["off"]],
                 "rebound": [c["orb_pct"], c["drb_pct"]], "rim": [c["rim_sh"], pct(np.nan_to_num(c["rim_m"]), rim)],
                 "mid": [c["mid_sh"], pct(np.nan_to_num(c["mid_m"]), mid)],
                 "efficient": [c["pts"] / (2 * (shots + .44 * c["fta"])), c["off"]], "fouls": [c["fta"] / shots, c["ftm"] * m36]}
        si, now = c["si"], len(files) - 1 if self.current else -9
        every = np.ones(self.n, bool)
        self.pos, order = np.zeros(self.n, int), np.zeros(self.n)
        size = {"ast": c["ast_pct"], "reb": c["reb_pct"], "blk": c["blk"] * m36}
        lst = np.array([LISTED.get(p, 3.3) for p in c["listed"]])
        self.z = {k: np.zeros(self.n) for k, *_ in STATS}
        self.pct = np.zeros((2, self.n, len(SKILLS)))                         # percentile in each skill at his position, and among everyone
        self.score = np.zeros((2, self.n, len(SKILLS)))                       # the same in standard deviations, for the Skills rankings
        # seasons are standardized together with the ones beside them; the one in progress doesn't count for the others
        near = {s: (np.abs(si - s) <= 1) & ((si != now) | (s == now)) for s in np.unique(si)}
        self.near = {self.seasons[::-1][int(s)]: pool for s, pool in near.items()}
        self.order, self.scale = order, {}
        for s, pool in near.items():
            mine = si == s
            a = {k: spread(v, every, pool) for k, v in size.items()}
            order[mine] = (1.1 * spread(lst, every, pool) + 1.1 * spread(c["height"], every, pool) - .7 * a["ast"] + .4 * a["reb"] + .3 * a["blk"])[mine]
            i = np.flatnonzero(mine)[np.argsort(order[mine], kind="stable")]
            w = mins[i]
            self.pos[i] = np.minimum(5 * (np.cumsum(w) - w / 2) / w.sum(), 4.99).astype(int)
            for k, *_ in STATS:
                self.z[k][mine] = spread(c[k], every, pool)[mine]
        for s, pool in near.items():
            for p in (None, *range(5)):
                whole = p is None
                at = every if whole else self.pos == p
                mine, group, w = (si == s) & at, pool & at, int(whole)
                for j, (k, *_) in enumerate(SKILLS):
                    v = sum(spread(x, every, group) for x in parts[k])
                    self.pct[w][mine, j] = percentile(v, group)[mine]
                    self.score[w][mine, j] = spread(v, every, group)[mine]
        rank = self.pct + 1e-6 * self.score                                   # standard deviations break ties at the top
        first = rank[0].argmax(1)
        np.put_along_axis(rank[1], first[:, None], -np.inf, axis=1)
        self.top = np.stack([first, rank[1].argmax(1)], axis=1)
        self.has = np.zeros((self.n, len(SKILLS) + 1), bool)
        self.tag = self.top.copy()                                            # a center's 3-point talent is a skill of its own
        self.tag[(self.pos == 4)[:, None] & (self.top == 1)] = len(SKILLS)
        np.put_along_axis(self.has, self.tag, True, axis=1)
        self.key = [f"{c['season'][i]}|{int(c['team'][i])}|{c['name'][i]}" for i in range(self.n)]
        self.at = {k: i for i, k in enumerate(self.key)}
        self.by_id = {(s, int(n)): i for i, (s, n) in enumerate(zip(c["season"], c["id"])) if n}
        self.person = self.people()

    def people(self):
        """A number for each player. The NBA's ids; in college, the same name within two seasons and two class years."""
        ids = self.c["id"].astype(int)
        if ids.any():
            return ids
        year = {"Fr.": 1, "So.": 2, "Jr.": 3, "Sr.": 4}
        out, last = np.zeros(self.n, int), {}
        for i in np.argsort(self.c["si"], kind="stable"):
            s = self.c["si"][i]
            entry = s - year.get(self.c["cls"][i], 2.5)
            seen = last.setdefault(self.c["name"][i], [])
            same = next((x for x in seen if 0 < s - x[0] <= 2 and abs(entry - x[1]) <= 2), None)
            if same is None:
                same = [s, entry, i + 1]
                seen.append(same)
            same[0], out[i] = s, same[2]
        return out

    def z_of(self, k, v, season):
        """v in standard deviations from the average of stat k around a season, or over every season (None)."""
        if (k, season) not in self.scale:
            x = self.c[k] if season is None else self.c[k][self.near[season]]
            x = x[~np.isnan(x)]
            self.scale[k, season] = float(x.mean()), float(x.std()) or 1.0
        mean, sd = self.scale[k, season]
        return (float(v) - mean) / sd

    def skill_names(self, i):
        return [n for n, _ in self.skills(i)]

    def skills(self, i):
        """[(name, what it's based on)], the one for his position first."""
        who = (f"{POSITIONS[self.pos[i]]}s", "all players")
        return [("Stretch Big" if t == len(SKILLS) else SKILLS[t][1], f"Better than {min(int(100 * self.pct[w][i, j]), 99)}% of {who[w]}")
                for w, (t, j) in enumerate(zip(self.tag[i], self.top[i]))]

    def distance(self, i, mode, custom=(), pool=None):
        """Every player-season's gap to player-season i in standard deviations. Play style is the root mean square of six gaps: offensive lean,
        assist rate, rebound rate, shot mix (its three shares together), 3-point talent, and primary skills (0 if both match, 1 if one does).
        Success is Impact. Overall gives the two equal weight. pool: another League to measure to, each player against his own league."""
        pool = pool or self

        def gap(k):
            return (pool.z[k] - self.z[k][i]) ** 2

        def rms(parts):
            a = np.array(parts)
            return np.sqrt(np.nanmean(a, axis=0))
        if mode == "custom":
            return rms([gap(k) for k in custom or STYLE] + [np.zeros(pool.n)] * 0)
        if mode == "success":
            return np.sqrt(gap("impact"))
        shared = (pool.has & self.has[i]).sum(1)
        style = rms([gap("lean"), gap("ast_pct"), gap("reb_pct"), np.mean([gap(k) for k in MIX], axis=0), gap("talent"), (2.0 - shared) ** 2])
        return style if mode == "style" else np.sqrt((style ** 2 + gap("impact")) / 2)

    def similar(self, i, mode, n=15, custom=(), among=None, pool=None):
        """[(player-season, distance)], closest first, each player once and never himself. among: which player-seasons to look at (a mask).
        pool: another League to look in; its own numbers for the players are returned, and he can turn up in it himself."""
        other, pool = pool is not None, pool or self
        ok = (np.abs(pool.pos - self.pos[i]) <= 1) & (pool.has & self.has[i]).any(1)
        if not other:
            ok &= self.person != self.person[i]
        if among is not None:
            ok &= among
        d = np.nan_to_num(self.distance(i, mode, custom, pool), nan=np.inf)
        out, seen = [], set()
        for j in np.flatnonzero(ok)[np.argsort(d[ok], kind="stable")]:
            if pool.person[j] not in seen:
                seen.add(pool.person[j])
                out.append((int(j), float(d[j])))
                if len(out) == n:
                    break
        return out


@lru_cache(maxsize=2)
def load(folder, stamp, **cfg):
    return League(sorted(folder.glob("*.json")), **cfg)


SKILL_CHOICES = [*NAMES.values(), "Stretch Big"]
NBA = {"game": 48, "replacement": -2.0, "mpg": 12, "share": .3}      # Impact as on Player Rankings
CBB = {"game": 40 / .7, "replacement": 0.0, "mpg": 12, "share": .4}      # about 70 possessions a game


def league(folder, cfg):
    files = sorted(folder.glob("*.json"))
    return load(folder, max(f.stat().st_mtime_ns for f in files), **cfg) if files else None
