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

leaders() is the Player Rankings page's version: this season, or three seasons, with offense and defense
rated separately. Each side starts at a box-score value for that side (BOX_COEF: possession results regressed
on the ten players' box-score rates from the other half of the season's games, 2014-15 to 2018-19). It isn't the
value the game model uses. Average miss on the margin of later games (RMSE, 2024-25 and 2025-26; settings picked
on 2018-19 to 2023-24): no ratings 16.8, plus-minus alone 15.2 this season / 14.9 three seasons, with the
box-score start 14.5 / 14.5.

Usage:
    python nba_rapm.py      # refresh this season's possessions (and fetch any missing season)
"""
import numpy as np
import pandas as pd

from config import CURRENT_SEASON, RAW, season_start

BASE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
FILES = {"possessions": "nba_stats_possessions/nba_possessions_{}.parquet",
         "schedule": "nba_stats_schedules/nba_schedule_{}.parquet",
         "pbp": "nba_stats_pbp/nba_play_by_play_{}.parquet"}   # box scores for leaders(), and nba_talent.py
LINEUPS = ("possessions", "schedule")
OUT = RAW / "possessions"
FIRST = 2014          # first season the models use; the files go back to 1996-97 (nba_player_history.py)
SEASONS_BACK = 3
CARRY = 0.8           # weight of a season relative to the one after it
PENALTY = 2000.0      # ridge penalty, in possessions of evidence, pulling a player to his box-score value
GARBAGE_W = 0.3       # weight of garbage-time possessions
HOME = 1.1            # points per 100 the home offense gains (and the road offense loses)
DEFAULT = -2.0        # replacement level, for players without a value yet

# leaders(): points per 100 possessions for each unit of a per-100 rate above the league's (offense, defense);
# "load" is the log of his possessions. Rates are shrunk BOX_K possessions toward the league's.
BOX_COEF = {"pts": (.508, -.032), "fga": (-.374, -.107), "fg3a": (.544, -.150), "fg3m": (-.911, .439),
            "fta": (-.015, .041), "ast": (.360, .137), "tov": (-.593, -.388), "oreb": (.501, -.077),
            "dreb": (-.056, .412), "stl": (.160, 1.103), "blk": (-.270, 1.035), "pf": (-.260, .075),
            "load": (.917, 1.024)}
BOX_K = 300.0
SIDE_PENALTY = 4500.0   # like PENALTY, for each side

OFF = [f"off_player_{i}" for i in range(1, 6)]
DEF = [f"def_player_{i}" for i in range(1, 6)]
SIGN = np.r_[np.full(5, 0.5), np.full(5, -0.5)]   # a rating counts on both ends, half on each


def fetch(start, refresh=False, names=LINEUPS):
    """Download one season's files unless they are cached. A failed refresh keeps the saved copy."""
    import requests
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        url = FILES[name]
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
    if not all((OUT / f"{name}_{start}.parquet").exists() for name in LINEUPS):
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


def box_totals(start):
    """One season's box-score totals per player-game, from play-by-play."""
    fetch(start, names=("pbp",))
    path = OUT / f"pbp_{start}.parquet"
    if not path.exists():
        return None
    d = pd.read_parquet(path, columns=[
        "game_id", "person_id", "team_id", "player_name", "player_name_i", "shot_value", "action_type", "event_type",
        "is_steal", "is_block", "is_rebound", "is_offensive_rebound", "is_turnover", "is_foul", "is_technical",
        "is_assisted", "assist_player_name", "is_made_shot", "is_free_throw", "description"] + OFF)
    d = d[d.game_id.str[2].isin(["2", "4", "5"])]
    p = d[(d.person_id > 0) & (d.person_id < 1e8)]   # bigger ids are teams
    shot = p.event_type.isin(["made_shot", "missed_shot"]) & p.shot_value.isin([2, 3]) & (p.action_type != "Heave")
    made, three = shot & p.is_made_shot, shot & (p.shot_value == 3)
    b = pd.DataFrame({
        "pts": made * p.shot_value + (p.is_free_throw & ~p.description.str.contains("MISS")), "fga": shot,
        "fg3a": three, "fg3m": made & three, "fta": p.is_free_throw, "tov": p.is_turnover,
        "oreb": p.is_offensive_rebound, "dreb": p.is_rebound & ~p.is_offensive_rebound, "stl": p.is_steal,
        "blk": p.is_block, "pf": p.is_foul & ~p.is_technical}).astype(float)
    b = b.groupby([p.game_id, p.person_id.astype("int64")]).sum()

    # assists give only a name, without accents: match it to the scorer's teammates, on the floor first
    def plain(s):
        return s.fillna("").str.normalize("NFKD").str.encode("ascii", "ignore").str.decode("ascii").str.lower().str.strip()
    a = d.loc[d.is_assisted, ["game_id", "team_id", "assist_player_name", "person_id"] + OFF].reset_index(drop=True)
    a["name"], a["shot"] = plain(a.assist_player_name), a.index
    who = p[["game_id", "team_id", "person_id", "player_name", "player_name_i"]].drop_duplicates(["game_id", "person_id"])
    who = pd.concat([who.assign(name=plain(who[c])) for c in ("player_name", "player_name_i")])
    who = who.rename(columns={"person_id": "by"})[["game_id", "team_id", "name", "by"]].drop_duplicates()
    m = a.merge(who, on=["game_id", "team_id", "name"])
    m = m[m.by != m.person_id]
    m["on"] = (m[OFF].to_numpy() == m.by.to_numpy()[:, None]).any(axis=1)
    m = m.sort_values("on", ascending=False).drop_duplicates("shot")
    b["ast"] = m.groupby(["game_id", m.by.astype("int64").rename("person_id")]).size().reindex(b.index).fillna(0).astype(float)
    return b.reset_index()


def leaders(start, back=0, first=FIRST):
    """Offense, defense and total RAPM by player over this season and the `back` seasons before it (each
    counting CARRY as much as the next). Points per 100 possessions against the average player; on defense,
    higher is better. Columns: poss, games, off, def, rapm, and box_off/box_def, where each side starts.
    None if a season's files aren't available."""
    from scipy.linalg import solve
    from scipy.sparse import csr_matrix, diags
    st, poss, box = [], 0, 0
    for s in range(max(first, start - back), start + 1):
        d, b = load(s), box_totals(s)
        if d is None or b is None:
            return None
        k = CARRY ** (start - s)
        level = 100 * d.pts.sum() / d.n.sum()
        d["w"] = k * d.n * np.where(d.is_garbage_time, GARBAGE_W, 1.0)
        d["y"] = 100 * d.pts / d.n - level - HOME * np.where(d.offense_team_id == d.home_team_id, 1, -1)
        on = d.melt(id_vars=["game_id", "n"], value_vars=OFF + DEF, value_name="player_id")
        g = on.groupby("player_id").agg(n=("n", "sum"), games=("game_id", "nunique"))
        tot = pd.DataFrame({"poss": g.n / 2, "wposs": k * g.n / 2, "games": g.games})
        poss = tot if isinstance(poss, int) else poss.add(tot, fill_value=0)
        b = k * b[b.game_id.isin(set(d.game_id))].groupby("person_id")[[c for c in BOX_COEF if c != "load"]].sum()
        box = b if isinstance(box, int) else box.add(b, fill_value=0)
        st.append(d)
    st = pd.concat(st, ignore_index=True)
    ids = np.unique(st[OFF + DEF].to_numpy())
    poss, box = poss.reindex(ids), box.reindex(ids).fillna(0)
    lg = 100 * box.sum() / poss.wposs.sum()
    rate = (100 * box + BOX_K * lg).div(poss.wposs + BOX_K, axis=0) - lg
    load_ = np.log(poss.wposs + 50)
    rate["load"] = load_ - load_.mean()
    prior = np.concatenate([rate[list(BOX_COEF)] @ np.array([c[i] for c in BOX_COEF.values()]) for i in (0, 1)])

    N, m = len(ids), len(st)
    J = np.searchsorted(ids, st[OFF + DEF].to_numpy())
    J[:, 5:] += N
    X = csr_matrix((np.tile(np.r_[np.ones(5), -np.ones(5)], m), J.ravel(), np.arange(0, 10 * m + 1, 10)), shape=(m, 2 * N))
    w = st.w.to_numpy()
    M = (X.T @ diags(w) @ X).toarray()
    M[np.diag_indices(2 * N)] += SIDE_PENALTY
    full = prior + solve(M, X.T @ (w * (st.y.to_numpy() - X @ prior)), assume_a="pos")
    out = pd.DataFrame({"poss": poss.poss, "games": poss.games}, index=ids)
    for name, v in (("off", full[:N]), ("def", full[N:]), ("box_off", prior[:N]), ("box_def", prior[N:])):
        out[name] = v - np.average(v, weights=poss.wposs)   # 0 = the average player on the floor
    out["rapm"] = out.off + out["def"]
    return out


if __name__ == "__main__":
    now = season_start(CURRENT_SEASON)
    for s in range(now - SEASONS_BACK, now + 1):   # features.py fetches older seasons when it needs them
        fetch(s, refresh=s == now, names=tuple(FILES) if s > now - 3 else LINEUPS)
    d = load(now)
    print(f"[{CURRENT_SEASON}] " + ("no possessions yet" if d is None else
          f"possessions for {d.game_id.nunique()} games, through {d.date.max():%Y-%m-%d}"))
