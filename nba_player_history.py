"""Past seasons for the NBA Player Rankings page: box scores, RAPM and 3-point shooting, 1996-97 on.

    python nba_player_history.py        # finished seasons with no file yet (run by season.py)
    python nba_player_history.py all    # rebuild every one

Writes app/data/players/<season>.json. Needs every season's play-by-play and possessions since 1996-97 (about 700 MB,
cached in data/raw/possessions/) and scikit-learn. The same methods as this season's pages:

RAPM: nba_rapm.leaders(), one season and three (from 1998-99, the first with two before it). Its settings were picked on
2014-15 on. Checked on older ones (Dec 2026): ratings from every other game day of a season, predicting the margins of the
rest, average miss over 1996-97, 1998-99, ... 2012-13: no ratings 12.7, plus-minus alone 11.6, with the box-score start 11.4.

3 Point: nba_talent.py, walk-forward from 1996-97: each season's shot quality is fit on the three before it, and talent
only knows games already played. 1996-97 has nothing before it, so its shot quality is fit on itself and talent starts from
zero. Two changes for older seasons: a player's 3PA rate is measured against his league's (NBA teams shot a third as many
threes in 2000), and pull-ups are blank before 2021-22, when scorers started labeling them on misses too.

Box scores: regular-season totals from the official game logs, over the same season or three as the RAPM. site_build.py runs
add_box() too, which fills in any file without them (game logs only, 16 MB for every season).
"""
import json
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

import nba_rapm
import nba_talent as T
import sdv_pull
from config import CURRENT_SEASON, ROOT, season_start, season_str

FIRST = 1996
OUT = ROOT / "app" / "data" / "players"
KEEP = ["game_id", "person_id", "team_id", "home_team_id", "date", "season", "made", "x_legacy", "y_legacy", "seconds_remaining",
        "seconds_into_possession", "possession_start_type", "is_ato", "is_pullup", "is_step_back"]


# box-score totals in the files, and their columns in the game logs
TOTALS = {"mins": "min", "pts": "pts", "orb": "oreb", "drb": "dreb", "ast": "ast", "stl": "stl", "blk": "blk", "tov": "tov", "fgm": "fgm",
          "fga": "fga", "tpm": "fg3m", "tpa": "fg3a", "ftm": "ftm", "fta": "fta"}
STATS = ["g", *TOTALS]


def totals(logs):
    """{player id: STATS} over the regular-season games in a season's game logs."""
    p = logs[logs.game_id.str[2] == "2"].drop_duplicates(["game_id", "player_id"])
    g = p.groupby("player_id")
    t = g[list(TOTALS.values())].sum()
    return {int(i): [int(n), *(round(float(v)) for v in row)] for i, n, row in zip(t.index, g.size(), t.to_numpy())}


@lru_cache(4)
def season_totals(season):
    """The same for a finished season."""
    return totals(sdv_pull.read("player_logs", season))


def combined(player, seasons):
    """One player's STATS over several seasons' totals, or None if he has no regular-season game in them."""
    have = [t[player] for t in seasons if player in t]
    return [sum(v) for v in zip(*have)] if have else None


def add_box():
    """Adds box scores to the finished seasons' files that have none."""
    for f in sorted(OUT.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if "stats" in d:
            continue
        start = season_start(d["season"])
        seasons = [season_totals(season_str(y)) for y in range(max(FIRST, start - 2), start + 1)]
        # a row: id, name, team id, team, RAPM over one season and three, then the box scores that go with each
        d["rapm"] = [[*r[:6], combined(r[0], seasons[-1:]) if r[4] else None, combined(r[0], seasons) if r[5] else None] for r in d["rapm"]]
        out = {"season": d.pop("season"), "span": d.pop("span"), "stats": STATS, **d}
        f.write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        print(f"{out['season']}: box scores for {sum(bool(r[6]) for r in d['rapm'])} of {len(d['rapm'])} players", flush=True)


def box(season):
    """Names, teams (the last one he played for) and regular-season threes."""
    p = sdv_pull.read("player_logs", season).drop_duplicates(["game_id", "player_id"]).sort_values("game_date")
    who = p.groupby("player_id")[["player_name", "team_id", "team_abbreviation"]].last()
    reg = p[p.season_type == "regular-season"].groupby("player_id")
    return who, reg.agg(games=("game_id", "size"), fg3m=("fg3m", "sum"), fg3a=("fg3a", "sum"))


def rapm(start, who):
    rows = {}
    for span, back in (("season", 0), ("three", 2)):
        if start - back < FIRST:
            continue
        d = nba_rapm.leaders(start, back, FIRST)
        if span == "season":
            here = d.index
        for i, t in d[d.index.isin(here) & d.index.isin(who.index)].iterrows():
            rows.setdefault(int(i), {})[span] = [int(t.games), int(round(t.poss)), *(round(float(v), 2) for v in (
                t.off, t["def"], t.rapm, t.box_off + t.box_def, t.rapm - t.box_off - t.box_def))]
    return rows


def threes(last):
    """{start: table by player} for every season through `last`."""
    parts = [T.load(y) for y in range(FIRST, last + 1)]
    t = pd.concat([p[0][KEEP] for p in parts], ignore_index=True)
    g = pd.concat([p[1] for p in parts], ignore_index=True)
    del parts
    # threes per possession on the floor, against 2014-15's, the first season WEIGHTS was fit on
    rate = t.groupby("season").size() / g.groupby("season").poss.sum()
    era = (rate[nba_rapm.FIRST] / rate).clip(lower=1)
    skill, key = np.zeros(len(t)), pd.MultiIndex.from_frame(t[["game_id", "person_id"]])
    season = t.season.to_numpy()
    for _ in range(3):   # talent needs quality and quality needs talent: three rounds settle it
        q, models = np.full(len(t), np.nan), {}
        for y in range(FIRST, last + 1):
            train, now = (season >= max(FIRST, y - 3)) & (season <= max(FIRST, y - 1)), season == y
            model = T.fit_quality(t[train], skill[train])
            q[now], drift = T.quality(t[now], model)
            models[y] = model, drift
        pg = T.player_games(t, g, q)
        pg["att"] = pg.n * pg.season.map(era)
        before = T.talent(T.before(pg)).to_numpy()
        skill = pd.Series(before, index=pd.MultiIndex.from_frame(pg[["game_id", "person_id"]])).reindex(key).fillna(0).to_numpy()
    pg["x"] = pg.q + pg.n * before
    t["dist"] = np.hypot(t.x_legacy, t.y_legacy) / 10
    t["corner"] = (t.y_legacy < 92.5) & (t.x_legacy.abs() >= 215)
    t["pullup"] = (t.is_pullup.fillna(False).astype(bool) | t.is_step_back.fillna(False).astype(bool)).astype(float).where(season >= T.LABELS_FROM)

    def detail(s):
        d = s.groupby("person_id").agg(dist=("dist", "mean"), corner=("corner", "mean"), pullup=("pullup", "mean"), shots=("made", "size"))
        return d
    out, totals, ref = {}, None, 0.0
    for y in range(FIRST, last + 1):
        mine = pg[pg.season == y]
        end = T.days(mine.date).max() + 1
        totals = T.after(mine, end, totals, ref)
        ref = end
        s = mine[mine.game_id.str[2] == "2"].groupby("person_id")[["n", "q", "x"]].sum()
        model, drift = models[y]
        shots = t[season == y]
        d = pd.DataFrame({"x": s.x / s.n, "quality": s.q / s.n}).where(s.n > 0)
        d["talent"] = T.talent(totals).reindex(d.index)
        d["now"] = T.base_quality(shots, model).groupby(shots.person_id).mean() + drift + d.talent
        out[y] = d.join(detail(shots)).join(detail(t[season < y]).add_prefix("past_"))
        tal = d.talent * s.n
        print(f"  {season_str(y)}: expected {s.x.sum() / s.n.sum():.4f}, shot quality {s.q.sum() / s.n.sum():.4f}, made "
              f"{shots[shots.game_id.str[2] == '2'].made.mean():.4f}, average talent {tal.sum() / s.n.sum():+.4f}", flush=True)
    return out


SPAN = ["games", "poss", "off", "def", "rapm", "box", "adj"]
THREE = ["games", "fg3a", "fg3m", "pct", "xpct", "diff", "above", "now", "quality", "skill", "dist", "corner", "pullup", "shots",
         "past_dist", "past_corner", "past_pullup", "past_shots"]


def write(start, shooting):
    season = season_str(start)
    who, made = box(season)
    ident = lambda i: [int(i), who.player_name[i], int(who.team_id[i]), who.team_abbreviation[i]]
    num = lambda v, n: None if pd.isna(v) else round(float(v), n)
    shooters = []
    for i, m in made[made.fg3a > 0].iterrows():
        r = shooting.loc[i] if i in shooting.index else pd.Series(np.nan, index=shooting.columns)
        a, k = int(m.fg3a), int(m.fg3m)
        x = r.x if pd.notna(r.x) else k / a      # only heaves: nothing to expect
        shooters.append(ident(i) + [int(m.games), a, k, num(k / a, 4), num(x, 4), num(k / a - x, 4), num(k - x * a, 1),
                                    num(r.now if pd.notna(r.now) else x, 4), num(r.quality, 4), num(r.talent, 4), num(r.dist, 1),
                                    num(r.corner, 3), num(r.pullup, 3), num(r.shots, 0), num(r.past_dist, 1), num(r.past_corner, 3),
                                    num(r.past_pullup, 3), num(r.past_shots, 0)])
    spans = [ident(i) + [s.get("season"), s.get("three")] for i, s in rapm(start, who).items()]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{season}.json").write_text(json.dumps({"season": season, "span": SPAN, "three": THREE, "rapm": spans, "threes": shooters},
                                                   separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"{season}: {len(spans)} players with RAPM, {len(shooters)} shooters", flush=True)


def main():
    now = season_start(CURRENT_SEASON)
    todo = [y for y in range(FIRST, now) if "all" in sys.argv or not (OUT / f"{season_str(y)}.json").exists()]
    if todo:
        shooting = threes(now - 1)
        nba_rapm.load, nba_rapm.box_totals = lru_cache(4)(nba_rapm.load), lru_cache(4)(nba_rapm.box_totals)   # each is used three times
        for y in todo:
            write(y, shooting[y])
    add_box()


if __name__ == "__main__":
    main()
