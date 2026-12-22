"""Lineup-based player values: regularized adjusted plus-minus (RAPM) on top of the box-score value.

A ridge regression on every possession: points scored (per 100) ~ the five players on offense minus
the five on defense. Each player's prior is his box-score value (features.py), so he only moves away
from it as far as his teams' results with him on the floor, given who else was on it, support.

For a date, only games before it count: this season's possessions in full, plus the three seasons
before (playoffs included), each season back counting CARRY as much.

Walk-forward (Dec 2026, settings picked on 2018-19 to 2022-23 only): out-of-sample RMSE of the site's line
on 2023-24 to 2026-27, which the choice never saw, 13.740 -> 13.701.
Tried and left out: removing 3-point and free-throw luck from the possessions (worse).

Possessions with lineups come from SportsDataverse (sportsdataverse.org, CC BY 4.0), one Parquet file
a season from GitHub, which cloud servers can reach. They are cached in data/raw/possessions/.

Usage:
    python nba_rapm.py      # refresh this season's possessions (and fetch any missing season)
"""
import numpy as np
import pandas as pd

from config import CURRENT_SEASON, RAW, season_start

BASE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
FILES = {"possessions": "nba_stats_possessions/nba_possessions_{}.parquet",
         "schedule": "nba_stats_schedules/nba_schedule_{}.parquet"}
OUT = RAW / "possessions"
FIRST = 2014          # 2014-15 is the first season with lineups
SEASONS_BACK = 3
CARRY = 0.8           # weight of a season relative to the one after it
PENALTY = 2000.0      # ridge penalty, in possessions of evidence, pulling a player to his box-score value
GARBAGE_W = 0.3       # weight of garbage-time possessions
HOME = 1.1            # points per 100 the home offense gains (and the road offense loses)
DEFAULT = -2.0        # replacement level, for players without a value yet

OFF = [f"off_player_{i}" for i in range(1, 6)]
DEF = [f"def_player_{i}" for i in range(1, 6)]
SIGN = np.r_[np.full(5, 0.5), np.full(5, -0.5)]   # a rating counts on both ends, half on each


def fetch(start, refresh=False):
    """Download one season's files unless they are cached. A failed refresh keeps the saved copy."""
    import requests
    OUT.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        path = OUT / f"{name}_{start}.parquet"
        if path.exists() and not refresh:
            continue
        try:
            r = requests.get(f"{BASE}/{url.format(start + 1)}", timeout=120)
            r.raise_for_status()
        except requests.RequestException as e:
            if not path.exists():
                if start == season_start(CURRENT_SEASON):   # not posted yet, in the season's first days
                    print(f"  {name} {start}: not available ({type(e).__name__})")
                    continue
                raise
            print(f"  {name} {start}: refresh failed ({type(e).__name__}); using the saved copy")
            continue
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(r.content)
        tmp.replace(path)


def load(start):
    """One season's possessions, summed over each game's distinct ten-man lineups."""
    fetch(start)
    if not all((OUT / f"{name}_{start}.parquet").exists() for name in FILES):
        return None      # this season before its first file: past seasons alone are used
    d = pd.read_parquet(OUT / f"possessions_{start}.parquet",
                        columns=["game_id", "offense_team_id", "points", "count_as_possession",
                                 "is_garbage_time"] + OFF + DEF)
    d = d[d.game_id.str[2].isin(["2", "4", "5"])]     # regular season, playoffs, play-in
    g = (d.groupby(["game_id", "offense_team_id", "is_garbage_time"] + OFF + DEF, sort=False)
         .agg(pts=("points", "sum"), n=("count_as_possession", "sum")).reset_index())
    g = g[(g.n > 0) & (g[OFF + DEF] > 0).all(axis=1)]
    s = pd.read_parquet(OUT / f"schedule_{start}.parquet", columns=["game_id", "game_date", "home_team_id"])
    g = g.merge(s.drop_duplicates("game_id"), on="game_id")
    g["date"] = pd.to_datetime(g.game_date)
    g["start"] = start
    return g


def adjust(snap, season, prior_val):
    """Pre-game RAPM for every row of the player snapshot (features.py), aligned to its index.

    snap needs player_id, date and value (the box-score value before that date)."""
    from scipy.linalg import solve
    from scipy.sparse import csr_matrix, diags
    start = season_start(season)
    seasons = [load(y) for y in range(max(FIRST, start - SEASONS_BACK), start + 1)]
    st = pd.concat([d for d in seasons if d is not None], ignore_index=True)
    st = st[(st.start < start) | (st.game_id.str[2] == "2")]
    # scoring level by season; this season's isn't known in advance, so last season's stands in
    level = 100 * st.groupby("start").pts.sum() / st.groupby("start").n.sum()
    level[start] = level[start - 1]
    n = (st.n * np.where(st.is_garbage_time, GARBAGE_W, 1.0)).to_numpy(float)
    y = (100 * st.pts / st.n - st.start.map(level)
         - HOME * np.where(st.offense_team_id == st.home_team_id, 1, -1)).to_numpy(float)

    players = np.unique(np.r_[st[OFF + DEF].to_numpy().ravel(), snap.player_id.to_numpy()])
    J = np.searchsorted(players, st[OFF + DEF].to_numpy())
    N = len(players)

    def normal_eq(rows):
        k = len(rows)
        X = csr_matrix((np.tile(SIGN, k), J[rows].ravel(), np.arange(0, 10 * k + 1, 10)), shape=(k, N))
        return (X.T @ diags(n[rows]) @ X).toarray(), X.T @ (n[rows] * y[rows])

    starts, dates = st.start.to_numpy(), st.date.to_numpy()
    A, r = np.zeros((N, N)), np.zeros(N)
    for s in range(max(FIRST, start - SEASONS_BACK), start):
        a, b = normal_eq(np.flatnonzero(starts == s))
        A += CARRY ** (start - s) * a
        r += CARRY ** (start - s) * b
    box = np.array([prior_val.get(int(p), DEFAULT) for p in players])   # updated as each team plays
    out = pd.Series(np.nan, index=snap.index)
    done = np.datetime64("1900-01-01")
    for day, q in snap.groupby("date"):
        day = np.datetime64(day)
        new = np.flatnonzero((starts == start) & (dates >= done) & (dates < day))
        done = day
        if len(new):
            a, b = normal_eq(new)
            A += a
            r += b
        i = np.searchsorted(players, q.player_id.to_numpy())
        box[i] = q.value.to_numpy()
        M = A.copy()
        M[np.diag_indices(N)] += PENALTY
        out[q.index] = (box + solve(M, r - A @ box, assume_a="pos", check_finite=False, overwrite_a=True))[i]
    return out


if __name__ == "__main__":
    now = season_start(CURRENT_SEASON)
    for s in range(now - SEASONS_BACK, now + 1):   # features.py fetches older seasons when it needs them
        fetch(s, refresh=s == now)
    d = load(now)
    print(f"[{CURRENT_SEASON}] " + ("no possessions yet" if d is None else
          f"possessions for {d.game_id.nunique()} games, through {d.date.max():%Y-%m-%d}"))
