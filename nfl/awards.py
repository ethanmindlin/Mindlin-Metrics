"""NFL award models: MVP, Offensive and Defensive Player of the Year, Offensive and Defensive Rookie of the Year.

A conditional logistic regression per award: within a season each candidate has a score, b . x (position dummies,
EPA per play, box-score stats and team success), and his chance of winning is exp(score) over the sum for the
season's candidates. b is fit to the AP winners since 1999. The MVP's share of the vote is known too, so a close
MVP race counts as evidence for the field as well as the winner; for the other awards only the winner is used.

    python -m nfl.awards fit      yearly, after the awards: read new winners and All-Pros, refit, rebuild past seasons
                                  -> site_data/nfl_award_model.json, app/data/nfl/awards_past.json
    python -m nfl.awards build    every update: this season's ladders with the saved weights
                                  -> app/data/nfl/awards.json

Every past season is scored by a model that never saw it. Scores are then scaled by how much of the season has
been played: past seasons are rebuilt as they stood after each of several weeks and the scale that best predicts
the eventual winners is kept. Favorites above 50% are then trimmed (see chances).
"""
import argparse
import csv
import html
import json
import re
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl

from nfl import award_data as D
from nfl.config import ROOT

OUT = ROOT / "app" / "data" / "nfl"
MODEL = ROOT / "site_data" / "nfl_award_model.json"
WINNERS = ROOT / "site_data" / "nfl_award_winners.csv"
HALF_LIFE = 10       # seasons: a season this far away counts half
LADDER = 20
WEEKS = [2, 4, 6, 8, 10, 12, 14, 16]     # past seasons are rebuilt after these weeks

POS_OFF = [("is_qb", "Quarterback"), ("is_rb", "Running back"), ("is_te", "Tight end")]     # against a wide receiver
POS_DEF = [("is_edge", "Edge rusher"), ("is_dt", "Defensive tackle"), ("is_db", "Defensive back")]   # against a linebacker
OFF = [("epa_play_z", "EPA per play"), ("yards_z", "Yards"), ("all_tds_z", "Touchdowns"), ("turnovers_z", "Turnovers"),
       ("win_pct", "Team win %")]
DEF = [("sacks_z", "Sacks"), ("ints_z", "Interceptions"), ("pd_z", "Passes defended"), ("ff_z", "Forced fumbles"),
       ("tackles_z", "Tackles"), ("dtd_z", "Defensive TDs"), ("win_pct", "Team win %"), ("team_def_z", "Team defense (EPA/play allowed)")]
AWARDS = {   # inputs and ridge penalty
    "mvp": (POS_OFF + OFF, 0.1),
    "opoy": (POS_OFF + OFF + [("big", "Scrimmage yards past a 1,500 pace")], 0.1),
    "dpoy": (POS_DEF + DEF + [("all_pro", "All-Pro teams, last 3 seasons")], 1.0),
    "oroy": (POS_OFF + OFF, 0.1),
    "droy": (POS_DEF + DEF + [("pick", "Draft position")], 0.5),
}
SHOW = {"off": ["epa_play", "epa", "yards", "all_tds", "turnovers"],
        "def": ["def_sacks", "def_interceptions", "def_pass_defended", "def_fumbles_forced", "tackles", "def_tds", "def_epa"]}
WIKI = {"mvp": ("AP_NFL_Most_Valuable_Player", 0), "opoy": ("AP_NFL_Offensive_Player_of_the_Year", 0),
        "dpoy": ("AP_NFL_Defensive_Player_of_the_Year", 0), "oroy": ("AP_NFL_Offensive_Rookie_of_the_Year", 0),
        "droy": ("AP_NFL_Offensive_Rookie_of_the_Year", 1)}     # page, which of its season tables


# Wikipedia's name -> nflverse's, where they differ
ALIAS = {"Patrick Surtain II": "Pat Surtain", "Darius Leonard": "Shaquille Leonard"}


# ---------------------------------------------------------------- winners and All-Pros

def key(name):
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", re.sub(r"\s+(jr|sr|ii|iii|iv)\.?$", "", name))


def wiki(page):
    req = urllib.request.Request(f"https://en.wikipedia.org/wiki/{page}", headers={"User-Agent": "nfl-award-winners/1.0"})
    return urllib.request.urlopen(req, timeout=60).read().decode("utf-8")


def clean(x, gap=""):
    """Text of a piece of HTML, tags replaced by gap."""
    x = re.sub(r"<[^>]+>", gap, re.sub(r"<(style|sup).*?</\1>", "", x, flags=re.S))
    return re.sub(r"\s+", " ", html.unescape(x)).strip()


def wiki_winner(page, table, season):
    """(name, vote share or None) of a season's winner from Wikipedia's list."""
    text = wiki(page)
    tables = []
    for t in re.findall(r"<table[^>]*wikitable.*?</table>", text, re.S):
        rows = [[clean(x) for x in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", r, re.S)] for r in re.findall(r"<tr.*?</tr>", t, re.S)]
        if rows and rows[0][:2] == ["Season", "Player"]:
            tables.append(rows)
    row = next((r for r in tables[table] if r[0] == str(season)), None)
    if row is None:
        raise ValueError("not listed on Wikipedia yet")
    votes = next((re.match(r"([\d.]+) ?of (\d+)", x.replace("+1⁄2", ".5")) for x in row[2:] if re.match(r"[\d.+⁄]+ ?of \d+", x)), None)
    return re.sub(r"\s*(\(\d+\)|[\^†‡*#§]+)$", "", row[1]), round(float(votes[1]) / float(votes[2]), 3) if votes else None


def all_pros(season):
    """[(name, 1 or 2)]: the AP's first- and second-team defenders, from Wikipedia."""
    text = wiki(f"{season}_All-Pro_Team")
    label = r"^((Free|Strong|Inside|Outside|Middle|Left|Right|Edge|Interior|Defensive|Slot|Flex) )*" \
            r"(Cornerback|Safety|Linebacker|End|Tackle|Back|Rusher|Lineman) "
    found = {}
    for t in re.findall(r"<table.*?</table>", text, re.S):
        t = clean(t, " ")
        if "First team" not in t or not re.search("cornerback", t, re.I):
            continue
        for name, picks in re.findall(r"([A-Z][\w.'’\-]*(?: [A-Z][\w.'’\-]*)+) ?, [^()]+? ?\(([^)]*)\)", t):
            picks = [x.strip() for x in picks.split(",")]
            team = 1 if any(re.fullmatch(r"AP(-?1)?(-?t)?", x) for x in picks) else 2 if any(re.match(r"AP-?2", x) for x in picks) else 0
            if team:
                name = re.sub(label, "", name, flags=re.I)
                found[name] = min(team, found.get(name, 2))
    return list(found.items())


def add_all_pros(d, season):
    """Add a finished season's All-Pro defenders if they are missing (they feed the next three seasons' DPOY model)."""
    with D.ALL_PROS.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if any(int(r["season"]) == season for r in rows):
        return
    try:
        picks = all_pros(season)
        if not 18 <= len(picks) <= 40:
            raise ValueError(f"{len(picks)} defenders read, about 24 expected")
        defenders = d.filter(pl.col("season") == season, ~pl.col("pos").is_in(D.OFFENSE)).sort("games", descending=True)
        ids = {}
        for i, n in zip(defenders["player_id"], defenders["name"]):
            ids.setdefault(key(n), i)
        missing = [n for n, _ in picks if key(ALIAS.get(n, n)) not in ids]
        if len(missing) > 3:
            raise ValueError("no stats found for " + ", ".join(missing))
        new = [{"season": season, "team": t, "player": n, "player_id": ids[key(ALIAS.get(n, n))]} for n, t in picks if n not in missing]
    except Exception as e:      # noqa: BLE001 - the models still work without the newest season
        print(f"no {season} All-Pros added ({type(e).__name__}: {e}); add them to {D.ALL_PROS.name} by hand", flush=True)
        return
    with D.ALL_PROS.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(new[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows + new)
    print(f"added {len(new)} All-Pro defenders for {season}" + (f"; not found: {', '.join(missing)}" if missing else ""), flush=True)


def read_winners():
    with WINNERS.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def add_winners(d, season):
    """Add a finished season's winners if they are missing. All five or none, so a season is never half known."""
    rows = read_winners()
    if any(int(r["season"]) == season for r in rows):
        return
    new = []
    try:
        for a, (page, table) in WIKI.items():
            name, share = wiki_winner(page, table, season)
            name = ALIAS.get(name, name)
            p = pool(a, d.filter(pl.col("season") == season))
            hit = [i for i, x in zip(p["player_id"], p["name"]) if key(x) == key(name)]
            if len(hit) != 1:
                raise ValueError(f"{a}: {name} matches {len(hit)} candidates")
            new.append({"season": season, "award": a, "player": name, "player_id": hit[0], "share": "" if share is None else share})
    except Exception as e:      # noqa: BLE001 - the ladders still work without the newest season
        print(f"no {season} winners added ({type(e).__name__}: {e}); add them to {WINNERS.name} by hand", flush=True)
        return
    with WINNERS.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows + new)
    print("added", ", ".join(f"{r['award']} {r['player']}" for r in new), flush=True)


# ---------------------------------------------------------------- model

def pool(award, d):
    """Who can win it. Rookies need less playing time than veterans."""
    c, g = pl.col, pl.col("team_games")
    offense = c("pos").is_in(D.OFFENSE)
    if award in ("mvp", "opoy"):
        return d.filter(offense, "regular")
    if award == "oroy":
        return d.filter(offense, "rookie", c("plays") >= 5 * g)
    if award == "dpoy":
        return d.filter(~offense, "regular")
    return d.filter(~offense, "rookie", c("games") >= 0.5 * g, c("tackles") + 4 * c("def_sacks") >= g)


def matrix(award, p):
    return p.select(k for k, _ in AWARDS[award][0]).to_numpy().astype(float)


def target(award, p, winners):
    """Each candidate's share of the vote (the winner alone, except for MVP) and whether he won."""
    won = {(int(r["season"]), r["player_id"]): float(r["share"] or 1) for r in winners if r["award"] == award}
    y = np.array([won.get(k, 0.0) for k in zip(p["season"], p["player_id"])])
    if (y > 0).sum() != len(won):
        raise ValueError(f"{award}: {len(won) - (y > 0).sum()} past winners are not candidates")
    return y


def train(X, y, season, l2, around=None):
    """Ridge conditional logit. y: vote shares; what is left of 1 went to players who didn't win."""
    from scipy.optimize import minimize
    mean, sd = X.mean(0), X.std(0) + 1e-9
    X = (X - mean) / sd
    ss, at = np.unique(season, return_index=True)       # rows are sorted by season
    seg = np.searchsorted(ss, season)
    w = 0.5 ** (np.abs(ss - (ss.max() if around is None else around)) / HALF_LIFE)
    won, rest = (y > 0) * 1.0, 1 - np.add.reduceat(y, at)

    def loss(b):
        s = X @ b
        e = np.exp(s - np.maximum.reduceat(s, at)[seg])
        p = e / np.add.reduceat(e, at)[seg]
        pw = np.add.reduceat(p * won, at)
        q = np.clip(1 - pw, 1e-9, 1)
        f = -(w[seg] * y * np.log(p + 1e-300)).sum() - (w * rest * np.log(q)).sum() + l2 * b @ b
        g = -X.T @ (w[seg] * (y - p * (1 - rest)[seg])) + X.T @ ((w * rest / q)[seg] * p * (won - pw[seg]))
        return f, g + 2 * l2 * b
    b = minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x
    return {"mean": mean.tolist(), "sd": sd.tolist(), "coef": b.tolist()}


def score(m, X):
    return (X - np.array(m["mean"])) / np.array(m["sd"]) @ np.array(m["coef"])


def chances(s, scale, trim=1.0):
    """Win chances. The part of a favorite's chance above 50% is multiplied by trim, and the rest of the field
    gets what he loses: untrimmed, players given 80% or more won about three times in four."""
    e = np.exp(scale * (s - s.max()))
    p = e / e.sum()
    i, top = int(p.argmax()), p.max()
    if trim < 1 and 0.5 < top < 1:
        new = 0.5 + trim * (top - 0.5)
        p *= (1 - new) / (1 - top)
        p[i] = new
    return p


def scale_at(scales, played):
    """Scale for a share of the season played, straight lines between the fitted points."""
    return float(np.interp(played, [x for x, _ in scales], [c for _, c in scales]))


def best_scale(races):
    """races: (scores, who won). One scale for all of them, by the winners' log likelihood."""
    grid = np.arange(0.1, 1.51, 0.02)
    ll = [sum(np.log(chances(s, c)[w].sum() + 1e-12) for s, w in races) for c in grid]
    return round(float(grid[int(np.argmax(ll))]), 2)


def best_trim(races):
    """races: (scores, who won, scale)."""
    grid = np.arange(0.2, 1.01, 0.05)
    ll = [sum(np.log(chances(s, c, k)[w].sum() + 1e-12) for s, w, c in races) for k in grid]
    return round(float(grid[int(np.argmax(ll))]), 2)


def ladder(award, p, chance, won=None):
    side = "off" if award in ("mvp", "opoy", "oroy") else "def"
    order = np.argsort(-chance, kind="stable")
    rows = []
    for rank, i in enumerate(order, 1):
        w = won is not None and bool(won[i])
        if rank > LADDER and not w:
            continue
        r = p.row(int(i), named=True)
        out = {"rank": rank, "id": r["player_id"], "name": r["name"], "team": r["team"], "pos": r["pos"], "gp": r["games"],
               "rec": f"{r['w']}-{r['l']}" + (f"-{r['t']}" if r["t"] else ""), "win_pct": round(r["win_pct"], 3),
               "pic": (r["headshot"] or "").removeprefix("https://static.www.nfl.com/image/"), "chance": round(float(chance[i]), 4)}
        if award == "dpoy":
            out["all_pro"] = r["all_pro"]
        out.update({k: round(r[k], 3 if k in ("epa_play", "def_epa") else 1) for k in SHOW[side]})
        if w:
            out["won"] = True
        rows.append(out)
    return rows


# ---------------------------------------------------------------- commands

def fit():
    season = D.latest_season()
    week = D.load(season)
    d = D.build(week)
    # a season is finished once every team has played its full schedule
    if d.filter(pl.col("season") == season)["team_games"].min() >= 16:
        add_winners(d, season)
        add_all_pros(d, season)
    winners = read_winners()
    last = max(int(r["season"]) for r in winners)
    d = d.filter(pl.col("season") <= last)
    with ThreadPoolExecutor(4) as ex:
        snaps = dict(zip(WEEKS, ex.map(lambda t: D.build(week.filter(pl.col("season") <= last), t), WEEKS)))
    seasons = range(D.FIRST, last + 1)
    models, full, races = {}, {}, {t: [] for t in WEEKS + [99]}
    for a, (inputs, l2) in AWARDS.items():
        p = pool(a, d)
        X, y, se = matrix(a, p), target(a, p, winners), p["season"].to_numpy()
        models[a] = {"inputs": [k for k, _ in inputs], **train(X, y, se, l2)}
        ids = {(int(r["season"]), r["player_id"]) for r in winners if r["award"] == a}
        early = {t: (q := pool(a, snaps[t]), matrix(a, q), q["season"].to_numpy(),
                     np.array([k in ids for k in zip(q["season"], q["player_id"])])) for t in WEEKS}
        for s in seasons:
            m = train(X[se != s], y[se != s], se[se != s], l2, around=s)
            full[a, s] = (p.filter(se == s), score(m, X[se == s]), y[se == s] > 0)
            races[99].append(full[a, s][1:])
            for t, (_, Xt, st, wt) in early.items():
                if wt[st == s].any():       # an eventual winner who wasn't playing yet can't be scored
                    races[t].append((score(m, Xt[st == s]), wt[st == s]))
    scales = [[round(min(t / 18, 1), 3), best_scale(races[t])] for t in WEEKS + [99]]
    trim = best_trim([(*r, c) for t, (_, c) in zip(races, scales) for r in races[t]])
    past = {str(s): {a: ladder(a, full[a, s][0], chances(full[a, s][1], scales[-1][1], trim), full[a, s][2]) for a in AWARDS} for s in seasons}
    MODEL.write_text(json.dumps({"seasons": [D.FIRST, last], "half_life": HALF_LIFE, "scales": scales, "trim": trim, "models": models}, indent=1), encoding="utf-8")
    (OUT / "awards_past.json").write_text(json.dumps(past, separators=(",", ":")), encoding="utf-8")
    for a in AWARDS:
        rank = [next(r["rank"] for r in past[str(s)][a] if r.get("won")) for s in seasons]
        print(f"{a}: winner ranked first in {rank.count(1)} of {len(rank)}, top three in {sum(r <= 3 for r in rank)}", flush=True)
    print("scale by share of the season:", scales, "trim", trim)
    # how often players given each chance went on to win, over every week above (for the methodology text)
    done = [(chances(x, c, trim), w) for t, (_, c) in zip(races, scales) for x, w in races[t]]
    q, w = (np.concatenate([x[i] for x in done]) for i in (0, 1))
    for lo, hi in ((.05, .2), (.2, .35), (.35, .5), (.5, .65), (.65, 1)):
        k = (q >= lo) & (q < hi)
        print(f"given {lo:.0%}-{hi:.0%}: {k.sum()} players, average {q[k].mean():.0%}, won {w[k].mean():.0%}")


def build():
    saved = json.loads(MODEL.read_text(encoding="utf-8"))
    season = D.latest_season()
    d = D.build(D.load(season)).filter(pl.col("season") == season)
    played = d.unique("team")["team_games"].mean()
    length = 17 if season >= 2021 else 16
    scale = scale_at(saved["scales"], played / length)
    ladders = {}
    for a, m in saved["models"].items():
        p = pool(a, d)
        ladders[a] = ladder(a, p, chances(score(m, matrix(a, p)), scale, saved["trim"])) if p.height else []
    weights = {a: [[label, round(c, 3)] for (_, label), c in zip(AWARDS[a][0], m["coef"])] for a, m in saved["models"].items()}
    out = {"season": season, "games": round(played, 1), "fit_seasons": saved["seasons"], "half_life": saved["half_life"],
           "awards": ladders, "weights": weights}
    (OUT / "awards.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(f"{season}, {played:.1f} games, scale {scale:.2f}: " + ", ".join(
        f"{a} {r[0]['name']} {r[0]['chance']:.0%}" for a, r in ladders.items() if r), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["fit", "build"])
    {"fit": fit, "build": build}[ap.parse_args().command]()
