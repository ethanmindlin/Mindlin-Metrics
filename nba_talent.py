"""3-point talent and shot quality for the Player Rankings page.

Expected 3P% of a shot = shot quality + the shooter's talent, both from games before it.

Shot quality: the league make rate on that shot, from a logistic regression on its distance, corner, pull-up or
step-back, time left in the possession and the quarter, transition, after a timeout, and home court. It is fit
on the three seasons before, with the shooters' talent as an extra input that is then set to average: good
shooters take the hard shots, so without that the hard shots look easier than they are. It moves with the
league's make rate during the season.

Talent: his makes above shot quality, a game HALF_LIFE days back counting half as much, playoffs included,
regressed K attempts toward what players like him shoot: his 3PA rate, free throws, mid-range jumpers and NBA
playing time (WEIGHTS, fit to predict shots over the next 200 days).

Labels that give the result away are left out: scorers mostly wrote "pull-up" and "step-back" on makes until about
2021 (52% of labeled pull-ups went in in 2015-16, 33% in 2025-26), so they count only from LABELS_FROM on, and
"bank" and "assisted" exist only for makes. Heaves (35+ feet, or flagged) are not counted.

Walk-forward (Dec 2026; settings picked on 2017-18 to 2023-24, checked on 2024-25 to 2026-27), against the method
in features.py: squared error saved per shot over a flat 36%, x1e5: 85.7 -> 143.6. A player's 3P% over the season
ahead: RMSE 3.547 -> 3.525 points, where luck alone is 2.94. Talent on its own against his later makes above
shot quality: correlation .501 -> .512 before the season, .501 -> .492 after 60 days: about even. Tried and left
out: separate pull-up and catch-and-shoot talent, height, age, shot distance, last-month form.

features.py keeps its own, simpler version for the game model, whose weights were fit with it.

Play-by-play comes from SportsDataverse (sportsdataverse.org, CC BY 4.0), like the possessions in nba_rapm.py.

Usage:
    python nba_talent.py prior   # once a season, before it starts: site_data/three_prior.json (run by season.py;
                                 # downloads every season since 2014-15, about 270 MB, needs scikit-learn)
"""
import json
import sys

import numpy as np
import pandas as pd

from config import CURRENT_SEASON, ROOT, season_start
from nba_rapm import DEF, FIRST, OFF, OUT, fetch

PRIOR = ROOT / "site_data" / "three_prior.json"
LABELS_FROM = 2021
HALF_LIFE = 300
K = 450.0
WEIGHTS = {"one": -.01004, "rate": .01862, "ft": .09376, "mid": .20339, "poss": .00456}
DRIFT = 6000.0        # attempts of evidence before the season's own make rate counts half
# decayed totals behind talent: name -> half-life in days
TOTALS = {"n": HALF_LIFE, "r": HALF_LIFE, "att": 500, "poss": 500, "fta": 1500, "ftm": 1500, "mida": 1200, "midm": 1200}
COLS = ["game_id", "period", "person_id", "team_id", "x_legacy", "y_legacy", "shot_value", "action_type",
        "event_type", "is_made_shot", "is_free_throw", "description", "seconds_remaining", "seconds_into_possession",
        "possession_start_type", "is_pullup", "is_step_back", "is_end_period_heave", "is_ato"]


def shot_X(t):
    """Shot-quality inputs, one row per three."""
    d = (np.hypot(t.x_legacy, t.y_legacy) / 10).clip(21.5, 40)
    left, used = t.seconds_remaining.clip(0, 30), t.seconds_into_possession.clip(0, 24)
    live = t.possession_start_type.isin(["after_live_ball_turnover", "after_def_rebound"])
    corner = (t.y_legacy < 92.5) & (t.x_legacy.abs() >= 215)
    known = t.season >= LABELS_FROM
    dribble = (t.is_pullup | t.is_step_back) & known
    return pd.DataFrame({
        "dist": d, "dist2": (d - 25).clip(lower=0) ** 2, "dist_24": (d - 24.5).clip(lower=0), "corner": corner,
        "fast": live & (used < 7), "live": live, "ato": t.is_ato.astype(str) == "True", "home": t.team_id == t.home_team_id,
        "late": (used - 17).clip(lower=0), "quick": (4 - used).clip(lower=0), "late22": (used - 22).clip(lower=0),
        "late23": used >= 23.5, "end1": left <= 1, "end3": left <= 3, "end10": left <= 10, "end29": left <= 29,
        "end10_long": (left <= 10) & (d > 27), "dribble": dribble, "stepback": t.is_step_back & known,
        "dribble_corner": dribble & corner}).astype(float)


def load(start):
    """One season's threes, and per player-game: possessions, free throws and mid-range jumpers. None if the
    season's files aren't posted yet."""
    fetch(start, names=("possessions", "schedule", "pbp"))
    paths = {k: OUT / f"{k}_{start}.parquet" for k in ("possessions", "schedule", "pbp")}
    if not all(p.exists() for p in paths.values()):
        return None
    sched = pd.read_parquet(paths["schedule"], columns=["game_id", "game_date", "home_team_id"]).drop_duplicates("game_id")
    d = pd.read_parquet(paths["pbp"], columns=COLS)
    d = d[d.game_id.str[2].isin(["2", "4", "5"]) & (d.person_id > 0)].merge(sched, on="game_id")
    d["date"], d["season"] = pd.to_datetime(d.game_date), start
    d["person_id"] = d.person_id.astype("int64")
    d["made"] = d.is_made_shot.astype(int)
    dist = np.hypot(d.x_legacy, d.y_legacy) / 10
    shot = d.event_type.isin(["made_shot", "missed_shot"])
    t = d[shot & (d.shot_value == 3) & (dist >= 21) & (dist < 35) & ~d.is_end_period_heave].reset_index(drop=True)
    key = ["game_id", "person_id"]
    mid = d[shot & (d.shot_value == 2) & (dist >= 10)].groupby(key).made.agg(mida="size", midm="sum")
    ft = d[d.is_free_throw]
    ft = ft.assign(made=~ft.description.str.contains("MISS")).groupby(key).made.agg(fta="size", ftm="sum")
    p = pd.read_parquet(paths["possessions"], columns=["game_id", "count_as_possession"] + OFF + DEF)
    p = p[p.count_as_possession].melt(id_vars="game_id", value_vars=OFF + DEF, value_name="person_id").dropna()
    p["person_id"] = p.person_id.astype("int64")
    g = p.groupby(key).size().rename("poss").to_frame().join([mid, ft]).fillna(0).reset_index()
    g = g.merge(d[["game_id", "date"]].drop_duplicates("game_id"), on="game_id")
    return t, g.assign(season=start)


def base_quality(t, model):
    return 1 / (1 + np.exp(-(model["intercept"] + shot_X(t)[list(model["coef"])] @ np.array(list(model["coef"].values())))))


def quality(t, model):
    """League make rate on each three: the model, plus the season's drift from it on the days before. Also
    returns the drift after the last day."""
    q = base_quality(t, model)
    day = pd.DataFrame({"s": t.season, "d": t.date, "r": t.made - q}).groupby(["s", "d"]).r.agg(["sum", "size"])
    total = day.groupby(level=0).cumsum()
    before = total - day
    drift = before["sum"] / (before["size"] + DRIFT)
    q = q + drift.reindex(pd.MultiIndex.from_arrays([t.season, t.date])).to_numpy()
    return q, float(total["sum"].iloc[-1] / (total["size"].iloc[-1] + DRIFT))


def days(dates):
    return (pd.to_datetime(dates) - pd.Timestamp("2014-10-01")).dt.days.to_numpy(float)


def player_games(t, g, q):
    """One row per player-game, in order, with his threes, makes above quality and the rest of TOTALS."""
    a = t.assign(q=q, r=t.made - q).groupby(["game_id", "person_id"]).agg(n=("made", "size"), q=("q", "sum"), r=("r", "sum"))
    g = g.merge(a, left_on=["game_id", "person_id"], right_index=True, how="left").fillna({"n": 0, "q": 0, "r": 0})
    return g.assign(att=g.n).sort_values(["person_id", "date", "game_id"]).reset_index(drop=True)


def talent(s):
    """Talent from decayed totals (a table with TOTALS' columns)."""
    rate = np.log(100 * (s.att + 3) / (s.poss + 3 / .052) / 5.2)
    mean = (WEIGHTS["one"] + WEIGHTS["rate"] * rate + WEIGHTS["ft"] * ((s.ftm + .76 * 25) / (s.fta + 25) - .76)
            + WEIGHTS["mid"] * ((s.midm + .40 * 120) / (s.mida + 120) - .40) + WEIGHTS["poss"] * np.log1p(s.poss / 1000))
    return (s.r + K * mean) / (s.n + K)


def before(g, prior=None, ref=0.0):
    """Decayed totals before each player-game. prior: totals by player as of day `ref`."""
    pid, x = g.person_id.to_numpy(), days(g.date)
    first = np.r_[True, pid[1:] != pid[:-1]]
    start = np.maximum.accumulate(np.where(first, np.arange(len(g)), 0))
    out = {}
    for c, h in TOTALS.items():
        w = np.exp2((x - x.min()) / h)
        v = g[c].to_numpy(float) * w
        cum = np.cumsum(v)
        out[c] = (cum - v - np.where(start > 0, cum[start - 1], 0.0)) / w
        if prior is not None:
            out[c] = out[c] + prior[c].reindex(pid).fillna(0).to_numpy() * np.exp2((ref - x) / h)
    return pd.DataFrame(out, index=g.index)


def after(g, day, prior=None, ref=0.0):
    """Decayed totals by player as of `day`, after all of g."""
    x = days(g.date)
    s = pd.DataFrame({c: g[c].to_numpy(float) * np.exp2((x - day) / h) for c, h in TOTALS.items()}).groupby(g.person_id.to_numpy()).sum()
    if prior is not None:
        s = s.add(prior * np.array([np.exp2((ref - day) / h) for h in TOTALS.values()]), fill_value=0)
    return s


def fit_quality(t, skill):
    """Logistic regression with the shooter's talent as an input, returned at average talent."""
    from sklearn.linear_model import LogisticRegression
    X = shot_X(t).assign(talent=skill)
    mu, sd = X.mean(), X.std() + 1e-9
    m = LogisticRegression(max_iter=200).fit(((X - mu) / sd).to_numpy(), t.made)
    coef = pd.Series(m.coef_[0], X.columns) / sd
    coef = coef.drop("talent")
    return {"intercept": float(m.intercept_[0] - (coef * mu[coef.index]).sum()), "coef": coef.to_dict()}


def write_prior(start):
    """site_data/three_prior.json: this season's shot-quality model and every player's totals before it."""
    parts = [load(y) for y in range(FIRST, start)]
    t, g = pd.concat([p[0] for p in parts], ignore_index=True), pd.concat([p[1] for p in parts], ignore_index=True)
    skill = np.zeros(len(t))
    key = pd.MultiIndex.from_frame(t[["game_id", "person_id"]])
    for _ in range(3):   # talent needs quality and quality needs talent: three rounds settle it
        q = np.full(len(t), np.nan)
        for y in range(FIRST, start):
            train, now = t.season.between(max(FIRST, y - 3), max(FIRST, y - 1)), t.season == y
            q[now] = quality(t[now], fit_quality(t[train], skill[train]))[0]
        pg = player_games(t, g, q)
        s = pd.Series(talent(before(pg)).to_numpy(), index=pd.MultiIndex.from_frame(pg[["game_id", "person_id"]]))
        skill = s.reindex(key).fillna(0).to_numpy()
    recent = t.season >= start - 3
    model = fit_quality(t[recent], skill[recent])
    ref = pd.Timestamp(f"{start}-10-01")
    tot = after(pg, days(pd.Series([ref]))[0])
    tot = tot[tot.poss > 20]
    PRIOR.write_text(json.dumps({"season": start, "ref": str(ref.date()), "model": model, "columns": list(TOTALS),
                                 "players": {str(i): [round(float(v), 2) for v in r] for i, r in zip(tot.index, tot.to_numpy())}},
                                separators=(",", ":")), encoding="utf-8")
    print(f"{len(tot)} players -> {PRIOR}")


def season_talent(start):
    """This season by player: x (expected 3P% of the threes he took, going into each game), quality, talent and
    now (expected 3P% on his mix of threes, next game), or None without this season's prior or play-by-play."""
    if not PRIOR.exists():
        return None
    saved = json.loads(PRIOR.read_text(encoding="utf-8"))
    data = load(start) if saved["season"] == start else None
    if data is None or data[0].empty:
        return None
    t, g = data
    prior = pd.DataFrame.from_dict({int(k): v for k, v in saved["players"].items()}, orient="index", columns=saved["columns"])
    ref = days(pd.Series([saved["ref"]]))[0]
    q, drift = quality(t, saved["model"])
    pg = player_games(t, g, q)
    pg["x"] = pg.q + pg.n * talent(before(pg, prior, ref))
    s = pg.groupby("person_id")[["n", "q", "x"]].sum()
    out = pd.DataFrame({"x": s.x / s.n, "quality": s.q / s.n}).where(s.n > 0)
    out["talent"] = talent(after(pg, days(pg.date).max() + 1, prior, ref)).reindex(out.index)
    # his own mix of threes at the league's level now
    out["now"] = base_quality(t, saved["model"]).groupby(t.person_id).mean() + drift + out.talent
    out.attrs["through"] = str(t.date.max().date())
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["prior"]:
        write_prior(season_start(CURRENT_SEASON))
    else:
        sys.exit(__doc__)
