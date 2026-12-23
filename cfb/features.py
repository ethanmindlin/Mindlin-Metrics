"""Build LAMAR's pre-game features: one row per Division I game -> data/cfb/processed/games.parquet.

LAMAR = Logistic And Monte-carlo Adjusted Ratings, the NFL model's method on college games. Design: cfb/MODEL_PLAN.md.
Every feature uses only games played before the week of the game it describes.

Feature groups (home minus away where it says _diff):
  ratings   every team's rating solved at once from the whole Division I schedule (weighted ridge), so who a
            team played counts as much as the result: final margin, closing spreads, EPA per play (pass and run,
            offense and defense), success rate
  preseason what each rating starts the season at: last year's ratings, roster recruiting talent (transfers
            included), returning production and a new coach, weighted by how they predicted earlier seasons
  qb        the starter's EPA per dropback against the defenses he faced, on top of what a QB of his
            recruiting grade and year in school usually does (the aging curve)
  common    results against opponents both teams have played this season, beyond what the ratings say
  context   home (0 at neutral sites), rest, conference game, postseason, closing line

FCS-only games have play-by-play from 2022. Before that an FCS team has only its scores, so the ratings from plays
and lines enter the model as differences from what the score rating implies: with no plays, that difference is 0.

Usage:
    python -m cfb.features
"""
import re
import unicodedata
from collections import defaultdict

import numpy as np
import polars as pl

from cfb.config import FIRST_PBP, PROCESSED, RAW

# team ratings: ridge weight of the preseason rating (in games) and half-life of a result in weeks
# (tuned on 2019-2022 by cfb/models.py --tune; results/cfb/tuned.json)
RIDGE = {"score": (3.0, 40.0), "mkt": (0.7, 5.0), "pass": (3.0, 30.0), "run": (3.0, 30.0), "succ": (3.0, 30.0)}
CLIP = 28.0                  # a final margin counts at most this far from what the preseason ratings expected
GARBAGE_W = 0.25             # weight on plays with win probability outside 10-90%
W_PASS = 0.5                 # share of plays that are dropbacks, for one offense (defense) number from two
PRIOR_FROM = 2017            # first season whose preseason ratings are fitted; earlier ones carry CARRY of last year
CARRY = 0.7

QB_K = 250.0                 # dropbacks of the recruiting-and-age prior mixed into every QB
QB_DECAY = 0.7               # weight of a QB's past season relative to the one after it
UNRATED = 74.0               # composite grade given to a QB with no recruiting profile
COMMON_K = 8.0               # shared opponents of "no difference" mixed into the common-opponent feature
REST_CAP = 14
METRICS = ("score", "mkt", "pass", "run", "succ")
D1 = ("fbs", "fcs")


def read(name, first=0, columns=None):
    files = sorted(p for p in (RAW / name).glob("*.parquet") if p.stem == "all" or int(p.stem) >= first)
    return pl.concat([pl.read_parquet(f, columns=columns) for f in files], how="diagonal_relaxed")


# ---------------------------------------------------------------- schedule and closing lines

def lines():
    """game_id -> closing spread as a home margin, and total: play-by-play files, then the matchup files (which
    also have upcoming FBS games)."""
    a = (pl.concat([pl.read_parquet(f, columns=["game_id", "spread", "over_under"]).unique("game_id") for f in
                    sorted((RAW / "pbp").glob("*.parquet"))], how="vertical_relaxed"))
    b = read("matchup", columns=["game_id", "spread", "over_under"])
    both = (pl.concat([d.with_columns(pl.col("game_id").cast(pl.Int64), pl.col("spread", "over_under").cast(pl.Float64))
                       for d in (a, b)], how="vertical_relaxed"))
    return both.group_by("game_id", maintain_order=True).agg(
        vegas_home_margin=-pl.col("spread").drop_nulls().first(), total_line=pl.col("over_under").drop_nulls().first())


def load_schedule():
    """Every game with a Division I team. Opponents from lower divisions share one team per division."""
    s = read("schedules", columns=["game_id", "season", "season_type", "week", "start_date", "completed", "neutral_site",
                                   "conference_game", "venue", "home_id", "home_team", "home_division", "home_conference",
                                   "home_points", "away_id", "away_team", "away_division", "away_conference", "away_points",
                                   "notes", "playoff_round_name"])
    when = pl.col("start_date").str.to_datetime(time_zone="UTC", strict=False).dt.convert_time_zone("America/New_York")
    s = s.with_columns(pl.col("game_id").cast(pl.Int64), when=when)
    for side in ("home", "away"):
        d1 = pl.col(f"{side}_division").is_in(D1)
        s = s.with_columns(
            pl.when(d1).then(pl.col(f"{side}_id").cast(pl.Int64)).when(pl.col(f"{side}_division") == "ii").then(-2)
            .otherwise(-3).alias(f"{side}_id"), pl.col(f"{side}_division").fill_null("other"))
    tie = (pl.col("home_points") == pl.col("away_points")).fill_null(False)    # canceled games are listed 0-0
    played = pl.col("completed").fill_null(False) & pl.col("home_points").is_not_null()
    return (s.filter(~tie, pl.col("when").is_not_null())
            .with_columns(result=pl.when(played).then(pl.col("home_points") - pl.col("away_points")).cast(pl.Float64),
                          gameday=pl.col("when").dt.date(), gametime=pl.col("when").dt.strftime("%H:%M"),
                          neutral=pl.col("neutral_site").fill_null(False), conf=pl.col("conference_game").fill_null(False),
                          # the 2020 FCS season was played in spring 2021 and is filed under the postseason
                          post=(pl.col("season_type") == "postseason") & ((pl.col("season") != 2020) | (pl.col("home_division") == "fbs")))
            .with_columns(home_win=pl.when(pl.col("result").is_not_null()).then((pl.col("result") > 0).cast(pl.Float64)),
                          # Tuesday-to-Monday game weeks: all of a week's games see the same ratings
                          slot=(pl.col("gameday").cast(pl.Int32) - 5) // 7)
            .join(lines(), on="game_id", how="left").sort(["when", "game_id"]))


# ---------------------------------------------------------------- team-game stats from plays

def scrimmage(p):
    """Runs and dropbacks with EPA, with team ids and the garbage-time weight."""
    return (p.filter((pl.col("rush") == 1) | (pl.col("pass") == 1), pl.col("EPA").is_not_null(),
                     pl.col("play_type").str.contains("Two Point|2pt").fill_null(False).not_())
            .with_columns(pl.col("game_id").cast(pl.Int64),
                          off=pl.when(pl.col("pos_team") == pl.col("home")).then(pl.col("home_team_id")).otherwise(pl.col("away_team_id")).cast(pl.Int64),
                          kind=pl.when(pl.col("pass") == 1).then(pl.lit("pass")).otherwise(pl.lit("run")),
                          w=pl.when(pl.col("wp_before").is_between(0.1, 0.9)).then(1.0).otherwise(GARBAGE_W)))


def team_game_stats(files=None):
    """(game_id, off team id) -> weighted pass and run EPA per play and success rate; games with 40+ plays a side."""
    out = []
    for f in files or sorted((RAW / "pbp").glob("*.parquet")):
        p = scrimmage(pl.read_parquet(f))
        w = pl.col("w")

        def rate(col, kind=None):
            keep = pl.lit(True) if kind is None else pl.col("kind") == kind
            return (pl.col(col).cast(pl.Float64) * w).filter(keep).sum() / w.filter(keep).sum()
        out.append(p.group_by("game_id", "off").agg(
            plays=pl.len(), n_pass=(pl.col("kind") == "pass").sum(), **{"pass": rate("EPA", "pass"), "run": rate("EPA", "run")},
            succ=rate("epa_success")).filter(pl.col("plays") >= 30))
    return pl.concat(out)


# ---------------------------------------------------------------- roster inputs for the preseason ratings

def roster_inputs():
    """(season, team id) -> recruiting talent, returning production and first-year coach."""
    d = defaultdict(dict)
    for r in read("talent").iter_rows(named=True):
        d[(r["season"], int(r["team_id"]))]["talent"] = r["talent_composite"]
    for r in read("matchup").sort("game_id").iter_rows(named=True):
        for s in ("home", "away"):
            x = d[(r["season"], int(r[f"{s}_team_id"]))]
            for k, c in (("ret_off", "off_rtprod"), ("ret_def", "def_rtprod")):
                if r[f"{s}_{c}"] is not None:
                    x.setdefault(k, r[f"{s}_{c}"])
            if r[f"{s}_hc_tenure"] is not None:
                x.setdefault("new_hc", float(r[f"{s}_hc_tenure"] == 0))
    return d


# tested and dropped (2019-2022): net transfer talent (the roster's talent already has the transfers) and the rating two years ago
PRIOR_FEATS = ["last", "last_score", "talent", "ret_off", "ret_def", "new_hc", "fbs", "one"]


class Preseason:
    """What a team's rating should start a season at. For each metric: a ridge regression of teams' final ratings in
    earlier seasons on what was known before those seasons."""

    def __init__(self, inputs, drop=()):
        self.inputs, self.drop = inputs, set(drop)
        self.final = {k: {} for k in METRICS}      # metric -> (season, team) -> rating at season's end
        self.rows = {k: [] for k in METRICS}       # metric -> (features, final rating, season)
        self.coef = {}

    def last(self, k, team, season):
        for s in range(season - 1, season - 3, -1):    # a skipped season (2020-21): the one before it
            if (s, team) in self.final[k]:
                return self.final[k][(s, team)]
        return None

    def x(self, k, team, season, div):
        i = self.inputs.get((season, team), {})
        sc = self.last("score", team, season)
        pool = {"fbs": 0.0, "fcs": -28.0}.get(div, -45.0)
        sc = pool if sc is None else sc
        own = self.last(k, team, season)
        slope = self.slope(k)
        own = sc * slope if own is None else own
        v = {"last": own / slope, "last_score": sc, "talent": self.z(season, team, "talent", div),
             "ret_off": (i.get("ret_off", 0.6) - 0.6) * (div == "fbs"), "ret_def": (i.get("ret_def", 0.6) - 0.6) * (div == "fbs"),
             "new_hc": i.get("new_hc", 0.0), "fbs": float(div == "fbs"), "one": 1.0}
        return np.array([0.0 if f in self.drop else v[f] for f in PRIOR_FEATS])

    def slope(self, k):
        """Units of the metric per point of score rating."""
        return {"score": 1.0, "mkt": 1.0, "pass": 0.0165, "run": 0.0105, "succ": 0.0062}[k]

    def z(self, season, team, key, div):
        if (season, "z") not in self.inputs:
            v = np.array([x[key] for (s, t), x in self.inputs.items() if s == season and isinstance(t, int) and x.get(key) is not None])
            self.inputs[(season, "z")] = {"mu": v.mean() if len(v) else 0.0, "sd": v.std() if len(v) else 1.0}
        s = self.inputs[(season, "z")]
        val = self.inputs.get((season, team), {}).get(key)
        return 0.0 if val is None and div == "fbs" else (-0.8 if val is None else (val - s["mu"]) / s["sd"])

    def fit(self, season):
        """Fit on seasons before this one."""
        self.coef = {}
        if season < PRIOR_FROM:
            return
        for k in METRICS:
            rows = [r for r in self.rows[k] if 2015 <= r[2] < season]
            if len(rows) < 200:
                continue
            X, y = np.array([r[0] for r in rows]), np.array([r[1] for r in rows]) / self.slope(k)
            pen = np.array([3.0 if f in ("last", "last_score") else 10.0 if f in ("talent", "fbs") else 0.0 if f == "one" else 5.0 for f in PRIOR_FEATS])
            sd = X.std(0) + 1e-9
            pen = pen * np.where(np.array(PRIOR_FEATS) == "one", 1, sd ** 2) + 1e-6
            self.coef[k] = np.linalg.solve(X.T @ X + np.diag(pen), X.T @ y)

    def rating(self, k, team, season, div):
        x = self.x(k, team, season, div)
        if k in self.coef:
            return float(x @ self.coef[k]) * self.slope(k)
        base = {"fbs": 0.0, "fcs": -28.0}.get(div, -45.0)
        return (base + CARRY * (x[0] - base)) * self.slope(k)

    def finish(self, k, season, ratings, div_of):
        for t, v in ratings.items():
            if t < 0:
                continue
            if season > min((s for s, _ in self.final[k]), default=9999):
                self.rows[k].append((self.x(k, t, season, div_of[t]), v, season))
        for t, v in ratings.items():
            self.final[k][(season, t)] = v


# ---------------------------------------------------------------- team ratings

def solve(X, y, w, lam, prior):
    """Weighted ridge toward the prior: argmin sum w (y - Xb)^2 + sum lam (b - prior)^2."""
    Xw = X * w[:, None]
    return prior + np.linalg.solve(Xw.T @ X + np.diag(lam), Xw.T @ (y - X @ prior))


def team_ratings(sched, stats, drop=()):
    """home_/away_ ratings before each game's week. score and mkt: points better than an average FBS team. off_*/def_*:
    EPA per play (success rate) above what an average FBS defense (offense) allows; def is what the team allows,
    so lower is better."""
    pre = Preseason(roster_inputs(), drop)
    st = {(g, o): r for g, o, *r in stats.select("game_id", "off", "pass", "run", "succ").iter_rows()}
    n_all = sched.height
    cols = {f"{s}_{k}": np.full(n_all, np.nan) for s in ("home", "away") for k in
            ("score", "mkt", "off_pass", "def_pass", "off_run", "def_run", "off_succ", "def_succ", "pre", "n_plays", "n_mkt", "games")}
    history = {}                 # season -> team -> final row, for the site
    base = np.arange(n_all)
    seasons = sched["season"].to_numpy()
    for season in sorted(set(seasons.tolist())):
        ix = base[seasons == season]
        g = sched[ix.tolist()] if len(ix) else None
        h, a = g["home_id"].to_numpy(), g["away_id"].to_numpy()
        teams = sorted(set(h) | set(a))
        pos = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        hi, ai = np.array([pos[t] for t in h]), np.array([pos[t] for t in a])
        div_of = dict(zip(h.tolist(), g["home_division"].to_list())) | dict(zip(a.tolist(), g["away_division"].to_list()))
        slot, res = g["slot"].to_numpy(), g["result"].to_numpy().astype(float)
        mkt = g["vegas_home_margin"].to_numpy().astype(float)
        field = (~g["neutral"]).to_numpy().astype(float)
        gid = g["game_id"].to_list()
        pre.fit(season)
        prior = {k: np.array([pre.rating(k, t, season, div_of[t]) for t in teams]) for k in METRICS}
        fbs = np.array([div_of[t] == "fbs" for t in teams])
        for k in METRICS:        # FBS average = 0
            prior[k] = prior[k] - prior[k][fbs].mean()
        two = {}                 # EPA and success: one row per offense
        for j, k in enumerate(("pass", "run", "succ")):
            rows = [(r, o, d, sgn * field[r], v[j], slot[r]) for r in range(len(gid)) for o, d, sgn, v in
                    ((hi[r], ai[r], 1, st.get((gid[r], h[r]))), (ai[r], hi[r], -1, st.get((gid[r], a[r]))))
                    if v is not None and v[j] is not None and not np.isnan(v[j]) and not np.isnan(res[r])]
            two[k] = [np.array(c) for c in zip(*rows)] if rows else None
        league = {"pass": 0.01, "run": 0.0, "succ": 0.41}

        def rate(cut):
            """Every rating from games before slot `cut`."""
            out = {}
            for k, y in (("score", res), ("mkt", mkt)):
                lam, half = RIDGE[k]
                tr = np.flatnonzero((slot < cut) & ~np.isnan(y) & ~np.isnan(res))
                X = np.zeros((len(tr), n + 1))
                r = np.arange(len(tr))
                X[r, hi[tr]] += 1
                X[r, ai[tr]] -= 1
                X[r, n] = field[tr]
                p0 = np.r_[prior["mkt" if k == "mkt" else "score"], 2.6]
                yy = y[tr]
                if k == "score":
                    e = X @ p0
                    yy = e + np.clip(yy - e, -CLIP, CLIP)
                b = solve(X, yy, 0.5 ** ((cut - slot[tr]) / half), np.r_[np.full(n, lam), 30.0], p0)
                out[k] = b[:n]
                out[f"n_{k}"] = np.bincount(np.r_[hi[tr], ai[tr]], minlength=n)
            for k in ("pass", "run", "succ"):
                lam, half = RIDGE[k]
                p0 = np.r_[prior[k] / 2, -prior[k] / 2, 0.01, league[k]]
                if two[k] is None:
                    b, cnt = p0, np.zeros(n)
                else:
                    _, o, d, fl, y, sl = two[k]
                    tr = np.flatnonzero(sl < cut)
                    o, d = o[tr].astype(int), d[tr].astype(int)
                    X = np.zeros((len(tr), 2 * n + 2))
                    r = np.arange(len(tr))
                    X[r, o] += 1
                    X[r, n + d] += 1
                    X[r, 2 * n] = fl[tr]
                    X[r, 2 * n + 1] = 1
                    b = solve(X, y[tr], 0.5 ** ((cut - sl[tr]) / half), np.r_[np.full(2 * n, lam), 200.0, 10.0], p0)
                    cnt = np.bincount(o, minlength=n)
                out[f"off_{k}"], out[f"def_{k}"] = b[:n] - b[:n][fbs].mean(), b[n:2 * n] - b[n:2 * n][fbs].mean()
                out[f"n_{k}"] = cnt
            return out

        for cut in sorted(set(slot.tolist())):
            now = np.flatnonzero(slot == cut)
            b = rate(cut)
            for side, who in (("home", hi), ("away", ai)):
                w = who[now]
                for k in ("score", "mkt", "off_pass", "def_pass", "off_run", "def_run", "off_succ", "def_succ"):
                    cols[f"{side}_{k}"][ix[now]] = b[k][w]
                cols[f"{side}_pre"][ix[now]] = prior["score"][w]
                cols[f"{side}_n_plays"][ix[now]] = b["n_pass"][w]
                cols[f"{side}_n_mkt"][ix[now]] = b["n_mkt"][w]
                cols[f"{side}_games"][ix[now]] = b["n_score"][w]
        end = rate(int(slot.max()) + 1)
        for k in METRICS:
            v = end[k] if k in ("score", "mkt") else end[f"off_{k}"] - end[f"def_{k}"]
            seen = end[f"n_{k}"] >= 4
            pre.finish(k, season, {t: float(v[i]) for i, t in enumerate(teams) if seen[i]}, div_of)
        history[season] = {t: {k: float(end[k][i]) for k in end} | {"pre": float(prior["score"][i])} for i, t in enumerate(teams)}
    out = pl.DataFrame({"game_id": sched["game_id"], **{k: v for k, v in cols.items()}})
    return out, history, pre


# ---------------------------------------------------------------- QB talent

def norm(name):
    s = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", s)
    return re.sub(r"[^a-z]", "", s)


def dropbacks():
    """One row per dropback: game, offense, order in the game, QB id (or name) and EPA."""
    out = []
    ids = ["completion_player_id", "incompletion_player_id", "interception_thrown_player_id", "sack_taken_player_id"]
    names = [c.removesuffix("_id") for c in ids]
    for f in sorted((RAW / "pbp").glob("*.parquet")):
        p = scrimmage(pl.read_parquet(f)).filter(pl.col("kind") == "pass")
        p = p.with_columns(*[pl.col(c).cast(pl.Float64, strict=False).cast(pl.Int64) for c in ids],
                           *[pl.when(pl.col(c) == "").then(None).otherwise(pl.col(c)).alias(c) for c in names])
        out.append(p.select("game_id", "off", pl.col("game_play_number").alias("n"), "EPA", "wp_before",
                            qid=pl.coalesce(ids), qname=pl.coalesce(names)).with_columns(season=pl.lit(int(f.stem)))
                   .filter(pl.col("qname").is_not_null() | pl.col("qid").is_not_null()))
    d = pl.concat(out, how="vertical_relaxed")
    # plays with a name but no id: the id that name has elsewhere on that team
    known = d.drop_nulls(["qid", "qname"]).group_by("off", "qname").agg(alt=pl.col("qid").mode().first())
    d = d.join(known, on=["off", "qname"], how="left")
    made_up = pl.concat_str([pl.lit("n:"), pl.col("off").cast(pl.String), pl.lit(":"), pl.col("qname")])
    return d.with_columns(qb=pl.coalesce(pl.coalesce("qid", "alt").cast(pl.String), made_up)).drop("alt")


def qb_profiles(drop):
    """qb -> name, recruiting grade, stars, and the first season he was in college."""
    r = read("rosters").with_columns(id=pl.col("athlete_id").cast(pl.String))
    ros = (r.sort("season").group_by("id").agg(first=pl.col("season").min(), fn=pl.col("first_name").last(), ln=pl.col("last_name").last(),
                                               qbpos=(pl.col("position") == "QB").any()))
    ros = {x["id"]: x for x in ros.iter_rows(named=True)}
    rec = defaultdict(list)
    for x in read("recruits").iter_rows(named=True):
        rec[norm(x["player_name"])].append(x)
    prof = {}
    names = drop.group_by("qb").agg(name=pl.col("qname").drop_nulls().mode().first(), first=pl.col("season").min(), n=pl.len())
    for x in names.iter_rows(named=True):
        ro = ros.get(x["qb"])
        name = f"{ro['fn']} {ro['ln']}" if ro and ro["fn"] and ro["ln"] else x["name"]
        first = min(x["first"], ro["first"]) if ro else x["first"]
        best = None
        for c in rec.get(norm(name), []) + (rec.get(norm(x["name"]), []) if x["name"] and norm(x["name"]) != norm(name) else []):
            gap = first - c["season"]
            if not -1 <= gap <= 3 and not (first <= FIRST_PBP and 0 <= gap <= 5):
                continue
            key = (c["position"] in ("QB", "DUAL", "PRO"), c["position"] == "ATH", -abs(gap))
            if best is None or key > best[0]:
                best = (key, c)
        if best and not (best[0][0] or best[0][1]) and abs(first - best[1]["season"]) > 1:
            best = None
        c = best[1] if best else None
        prof[x["qb"]] = {"name": name, "grade": float(c["grade"]) if c and c["grade"] else None,
                         "stars": int(c["stars"]) if c and c["stars"] else None,
                         "start": min(first, c["season"]) if c else first, "is_qb": bool(ro and ro["qbpos"])}
    return prof


def qb_x(grade, year, div):
    """Inputs of the recruiting-and-age prior: recruiting grade, year in college (freshman = 1) and division."""
    y = int(np.clip(year, 1, 5))
    g = ((grade if grade is not None else UNRATED) - 85.0) / 5.0
    return np.array([1.0, g, max(g, 0.0), float(y >= 2), float(y >= 3), float(y >= 4), float(y >= 5), float(div == "fcs"),
                     max(g, 0) * float(y <= 1)])


def qb_talent(sched, ratings, drop, prof):
    """Each game's starting QBs and their talent (EPA per dropback against an average FBS defense) before the game.

    Talent = prior(grade, year in college) + how far he has been above or below that prior: his dropbacks this season,
    past seasons decayed, and QB_K dropbacks at the prior. A returning QB therefore keeps his own record and moves
    up the curve a year. The prior is refit before every season on earlier QB-seasons."""
    dv = {}      # (game, offense) -> pass rating of the defense it faced
    for r in sched.select("game_id", "home_id", "away_id").join(ratings.select("game_id", "home_def_pass", "away_def_pass"), on="game_id").iter_rows():
        dv[(r[0], r[1])], dv[(r[0], r[2])] = r[4], r[3]
    qg = defaultdict(list)       # (game, team) -> [(qb, first play, n, epa)]
    agg = drop.group_by("game_id", "off", "qb").agg(first=pl.col("n").min(), n=pl.len(), epa=pl.col("EPA").clip(-5, 5).sum())
    for r in agg.sort("first").iter_rows():
        qg[(r[0], r[1])].append(r[2:])
    season_n = defaultdict(float)
    for g, o, q, _, n, _ in agg.join(sched.select("game_id", "season"), on="game_id").select("season", "off", "qb", "first", "n", "epa").iter_rows():
        season_n[(g, o, q)] += n

    def starter(gid, team, season):
        """The first real passer: listed at QB or with 15+ dropbacks that season (skips trick plays)."""
        lst = qg.get((gid, team), [])
        ok = [x for x in lst if prof[x[0]]["is_qb"] or season_n[(season, team, x[0])] >= 15]
        return (ok or lst or [(None,)])[0][0]

    past = defaultdict(list)     # qb -> [(season, dropbacks, sum of adjusted EPA, prior then)]
    cur = defaultdict(lambda: [0.0, 0.0])
    rows_fit, coef, curves = [], None, {}
    last_qb, team_lvl, season_seen, out = {}, {}, None, []
    div_now = {}

    def prior(q, season, div):
        p = prof.get(q) or {"grade": None, "start": season}
        x = qb_x(p["grade"], season - p["start"] + 1, div)
        return float(x @ coef) if coef is not None else -0.02 - 0.05 * (div == "fcs")

    def talent(q, season, div):
        n = e = 0.0
        for s, ns, dev in past[q]:
            w = QB_DECAY ** (season - s)
            n += w * ns
            e += w * dev
        c = cur.get((q, season), (0.0, 0.0))
        p = prior(q, season, div)
        return p + (e + c[1] - c[0] * p) / (n + c[0] + QB_K), n + c[0], p

    def close(season):
        for (q, s), (n, e) in list(cur.items()):
            if s == season and n > 0:
                d = div_now.get(q, "fbs")
                p = prof.get(q)
                past[q].append((s, n, e - n * prior(q, s, d)))
                if n >= 60 and p:
                    rows_fit.append((qb_x(p["grade"], s - p["start"] + 1, d), e / n, n))

    def refit():
        if len(rows_fit) < 100:
            return None
        X, y, w = (np.array(v) for v in zip(*rows_fit))
        w = w / (w + 150.0)
        pen = np.diag([1e-6, 0.5, 0.5, 2, 2, 2, 2, 0.5, 4])
        return np.linalg.solve((X * w[:, None]).T @ X + pen, (X * w[:, None]).T @ y)

    for g in sched.filter(pl.col("season") >= FIRST_PBP).iter_rows(named=True):
        season = g["season"]
        if season != season_seen:
            if season_seen is not None:
                close(season_seen)
                coef = refit()
                if coef is not None:
                    curves[season] = coef.tolist()
            season_seen = season
        rec = {"game_id": g["game_id"]}
        done = g["result"] is not None
        for s in ("home", "away"):
            team, div = g[f"{s}_id"], g[f"{s}_division"]
            q = starter(g["game_id"], team, season) if done else last_qb.get((team, season))
            if q is None:
                rec |= {f"{s}_qb": None, f"{s}_qb_talent": None, f"{s}_qb_vs_team": None, f"{s}_qb_n": None, f"{s}_qb_prior": None}
                continue
            t, n, p = talent(q, season, div)
            lvl = team_lvl.get(team)
            rec |= {f"{s}_qb": q, f"{s}_qb_talent": t, f"{s}_qb_vs_team": 0.0 if lvl is None else t - lvl, f"{s}_qb_n": n, f"{s}_qb_prior": p}
        out.append(rec)
        if not done:
            continue
        for s in ("home", "away"):
            team, div = g[f"{s}_id"], g[f"{s}_division"]
            adj = dv.get((g["game_id"], team), 0.0)
            for q, _, n, e in qg.get((g["game_id"], team), []):
                c = cur[(q, season)]
                c[0] += n
                c[1] += e - n * adj
                div_now[q] = div
            q = rec[f"{s}_qb"]
            if q is not None:
                last_qb[(team, season)] = q
                lvl = team_lvl.get(team)
                team_lvl[team] = rec[f"{s}_qb_talent"] if lvl is None else 0.75 * lvl + 0.25 * rec[f"{s}_qb_talent"]
    # every QB with a dropback this season, as of now: team -> its QBs, the usual starter first
    now, team_of = defaultdict(list), {}
    for (s, o, q), n in season_n.items():
        if s == season_seen and n > team_of.get(q, (0, 0))[0]:
            team_of[q] = (n, o)
    for q, (n, o) in team_of.items():
        t, _, p = talent(q, season_seen, div_now.get(q, "fbs"))
        now[o].append({"id": q, "talent": t, "prior": p, "dropbacks": int(n), "year": season_seen - prof[q]["start"] + 1,
                       "starter": q == last_qb.get((o, season_seen)), "level": team_lvl.get(o, t)})
    for v in now.values():
        v.sort(key=lambda x: (not x["starter"], -x["dropbacks"]))
    return pl.DataFrame(out, infer_schema_length=None), curves, dict(now)


# ---------------------------------------------------------------- opponents in common

def common_opponents(sched, ratings):
    """For each game: how much better the home team did than the away team against opponents both have played this season
    (margins at a neutral site, capped at 35), minus what their score ratings say, shrunk by COMMON_K."""
    hfa = 2.6
    log = defaultdict(lambda: defaultdict(list))      # (season, team) -> opponent -> margins
    r = ratings.select("game_id", "home_score", "away_score")
    s = sched.join(r, on="game_id").sort(["slot", "game_id"])
    out = []
    for _, games in s.group_by("season", "slot", maintain_order=True):
        for g in games.iter_rows(named=True):
            A, B = log[(g["season"], g["home_id"])], log[(g["season"], g["away_id"])]
            both = [o for o in A if o in B and o > 0]
            d = [np.mean(A[o]) - np.mean(B[o]) for o in both]
            n = len(both)
            raw = float(np.mean(d)) if n else 0.0
            out.append((g["game_id"], n, raw, (raw - (g["home_score"] - g["away_score"])) * n / (n + COMMON_K) if n else 0.0))
        for g in games.iter_rows(named=True):
            if g["result"] is None:
                continue
            m = float(np.clip(g["result"] - hfa * (not g["neutral"]), -35, 35))
            log[(g["season"], g["home_id"])][g["away_id"]].append(m)
            log[(g["season"], g["away_id"])][g["home_id"]].append(-m)
    return pl.DataFrame(out, schema=["game_id", "n_common", "common_raw", "common_diff"], orient="row")


# ---------------------------------------------------------------- rest

def rest(sched):
    last, rows = {}, []
    for g in sched.iter_rows(named=True):
        rec = {"game_id": g["game_id"]}
        for s in ("home", "away"):
            prev = last.get((g[f"{s}_id"], g["season"]))
            rec[f"{s}_rest"] = REST_CAP if prev is None else min(REST_CAP, (g["gameday"] - prev).days)
            if g["result"] is not None:
                last[(g[f"{s}_id"], g["season"])] = g["gameday"]
        rows.append(rec)
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- assemble

def build(write=True, verbose=True, drop=(), last=9999, cache={}):   # noqa: B006 - the cache is deliberate (tuning reruns)
    if not cache:
        cache["sched"], cache["stats"], cache["drop"] = load_schedule(), team_game_stats(), dropbacks()
        cache["prof"], cache["rest"] = qb_profiles(cache["drop"]), rest(cache["sched"])
    sched = cache["sched"].filter(pl.col("season") <= last)
    ratings, history, pre = team_ratings(sched, cache["stats"], drop)
    qb, curves, qb_now = qb_talent(sched, ratings, cache["drop"], cache["prof"])
    g = (sched.join(ratings, on="game_id").join(qb, on="game_id", how="left").join(common_opponents(sched, ratings), on="game_id")
         .join(cache["rest"], on="game_id"))
    g = add_diffs(g)
    if write:
        PROCESSED.mkdir(parents=True, exist_ok=True)
        g.write_parquet(PROCESSED / "games.parquet")
    if verbose:
        print(f"{g.height:,} games, {g['season'].min()}-{g['season'].max()}")
    return g, {"history": history, "pre": pre, "curves": curves, "prof": cache["prof"], "qb_now": qb_now}


SLOPE_EPA = 60.0     # points of margin per 1 EPA/play of net rating (only sets the scale of the features)


SLOPE_SUCC = 160.0   # the same for success rate


def add_diffs(g):
    def d(c):
        return pl.col(f"home_{c}") - pl.col(f"away_{c}")
    g = g.with_columns(score_diff=d("score"), pre_diff=d("pre"),
                       off_epa=W_PASS * d("off_pass") + (1 - W_PASS) * d("off_run"),
                       def_epa=-(W_PASS * d("def_pass") + (1 - W_PASS) * d("def_run")),
                       succ_net=d("off_succ") - d("def_succ"))
    # play and line ratings count as differences from the score rating; 0 without data for both teams
    plays = (pl.col("home_n_plays") > 0) & (pl.col("away_n_plays") > 0)
    lined = (pl.col("home_n_mkt") > 0) & (pl.col("away_n_mkt") > 0)
    return g.with_columns(
        off_diff=pl.when(plays).then(pl.col("off_epa") * SLOPE_EPA - pl.col("score_diff") / 2).otherwise(0.0),
        def_diff=pl.when(plays).then(pl.col("def_epa") * SLOPE_EPA - pl.col("score_diff") / 2).otherwise(0.0),
        succ_diff=pl.when(plays).then(pl.col("succ_net") * SLOPE_SUCC - pl.col("score_diff")).otherwise(0.0),
        mkt_diff=pl.when(lined).then(d("mkt") - pl.col("score_diff")).otherwise(0.0),
        qb_diff=d("qb_talent").fill_null(0.0), qb_change_diff=d("qb_vs_team").fill_null(0.0),
        rest_diff=d("rest").cast(pl.Float64),
        bye_diff=(pl.col("home_rest").is_between(11, 14) & (pl.col("home_games") > 0)).cast(pl.Float64)
        - (pl.col("away_rest").is_between(11, 14) & (pl.col("away_games") > 0)).cast(pl.Float64),
        gap_diff=pl.col("score_diff").sign() * (pl.col("score_diff").abs() - 25).clip(0, None),
        home=(~pl.col("neutral")).cast(pl.Float64), conf=pl.col("conf").cast(pl.Float64), post=pl.col("post").cast(pl.Float64),
        home_fcs=((~pl.col("neutral")) & (pl.col("home_division") == "fcs")).cast(pl.Float64))


if __name__ == "__main__":
    build()
