"""Build point-in-time (pre-game) features for every regular-season game.

Every feature for a game on date d uses only games played before d, so the
walk-forward backtest in models.py never sees the future.

Output: data/processed/games.csv, one row per game from the home team's view:
    margin = home points - away points, and every *_edge / *_diff column is
    home minus away (for four factors: (home off + away def) - (away off + home def)).

Usage:
    python features.py
"""
import json

import numpy as np
import pandas as pd

import nba_rapm
from config import ALL_SEASONS, CURRENT_SEASON, PROCESSED, RAW, ROOT, SEASONS, season_start

# --- tunable settings -------------------------------------------------------
PRIOR_GAMES = 10       # weight of last season's team ratings at the start of a season, in games
PRIOR_REGRESS = 0.6    # share of last season's deviation from league average carried forward
DECAY = 0.97           # per-game decay for the "decay" ratings (half-life ~23 games)
ADJ_ALPHA = 10.0       # ridge penalty (in games) pulling adjusted net ratings toward the prior
REPLACEMENT = -2.0     # replacement-level BPM
PLAYER_PRIOR_MIN = 400  # minutes of weight on a player's prior BPM
# A player's prior BPM: his past seasons weighted by minutes, each season back counting BPM_DECAY as
# much, moved along an experience curve (BPM_CURVE), then regressed BPM_K minutes toward BPM_MEAN.
# Fit on predicting next-season BPM (error 2.15 -> 1.91 vs. last season alone, regressed to
# replacement); in the walk-forward backtest RMSE 13.441 -> 13.435 (Dec 2026).
BPM_DECAY = 0.5
BPM_K = 250.0
BPM_MEAN = -1.0
# cumulative BPM change by NBA season (1 = rookie), delta method on players with 500+ minutes both years
BPM_CURVE = np.array([0, 1.06, 1.77, 1.95, 2.01, 2.05, 1.87, 1.69, 1.66, 0.93, 0.42, 0.08,
                      -0.73, -1.31, -2.08, -2.69])
TEAM_MINUTES = 240.0   # regulation player-minutes per team, filled by the depth chart in rvor
ROTATION_MPG = 12.0    # players below this (last-10 MPG) are ignored for availability
RECENT_TEAM_GAMES = 15  # a player must have played for the team within this many team games to count as "out"

EAST = {"ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND", "MIA", "MIL", "NYK", "ORL",
        "PHI", "TOR", "WAS"}
LATE_GAMES = 20        # standings incentives switch on with this many games left
TANK_BOTTOM = 5        # bottom-N league record counts as lottery position
ELIM_GB = 4.0          # late in the season, this many games behind the last spot counts as out
RACE_GB = 3.0          # within this many games of a seed line counts as a race

# Luck-adjusted 3-pointers: each shooter's expected 3P% before the game, from his past seasons
# (each one back counts X3_DECAY as much) plus this season so far, regressed X3_K attempts toward a
# mean that rises with his 3PA per 36. Made threes are replaced by attempts x expected 3P% in the
# "xoff"/"xdef" ratings the net rating uses. Tuned on player-game makes, then tested walk-forward
# (Dec 2026): out-of-sample RMSE 13.464 -> 13.441. Free throws tested the same way: no gain.
# From 2019-20 on, each three also gets a league make probability from its shot detail (distance,
# corner, pull-up, fastbreak, second chance), and the shooter's skill is measured above the quality of
# his own shots, so a change in his shot mix moves his expected makes: RMSE 13.435 -> 13.432.
X3_DECAY = 0.8
X3_K = 250.0
X3_VOL = 0.03          # expected 3P% per unit of log(3PA per 36)
X3_VOL_REF = 4.5       # league-typical 3PA per 36, and the volume prior's rate
X3_VOL_MIN = 300.0     # minutes of that prior rate in the volume estimate
# cumulative 3P% change by NBA season (1 = rookie): young shooters improve, then a slow decline
X3_CURVE = np.array([0, .007, .015] + [.015] * 7 + [.015 - .004 * k for k in range(1, 7)])
HISTORY = RAW / "history"
SHOTS = RAW / "cdn_threes"   # every three with its shot detail, from nba_threes.py
SHOTS_FIRST = "2019-20"      # cdn.nba.com has shot detail from this season on

# Core box-score coefficients of BPM 2.0 (per 100 possessions). The position and
# offensive-role terms are left out; the team adjustment below re-centres each
# team's players so their minutes-weighted sum equals the team's net rating.
BPM_COEF = {"adj_pts": 0.860, "fga": -0.560, "fta": -0.246, "fg3m": 0.389, "ast": 0.580,
            "tov": -0.964, "oreb": 0.613, "dreb": 0.116, "stl": 1.369, "blk": 1.327,
            "pf": -0.367}

# (name, numerator, denominator, scale). Defensive versions are what opponents did.
RATES = [
    ("off", "pts", "poss_avg", 100), ("def", "opp_pts", "poss_avg", 100),
    ("eoff", "e_off_pts", "poss_avg", 100), ("edef", "e_def_pts", "poss_avg", 100),
    ("efg", "efg_num", "fga", 100), ("d_efg", "opp_efg_num", "opp_fga", 100),
    ("tov", "tov", "tov_den", 100), ("d_tov", "opp_tov", "opp_tov_den", 100),
    ("orb", "oreb", "orb_den", 100), ("d_orb", "opp_oreb", "opp_orb_den", 100),
    ("ftr", "ftm", "fga", 100), ("d_ftr", "opp_ftm", "opp_fga", 100),
    ("xoff", "pts_x", "poss_avg", 100), ("xdef", "opp_pts_x", "poss_avg", 100),  # 3P luck-adjusted
    ("r3", "fg3a", "fga", 100), ("d_r3", "opp_fg3a", "opp_fga", 100),   # share of shots from 3: volatility, not the spread
]


def _read(path):
    return pd.read_csv(path, dtype={"GAME_ID": str})


# --- team game table --------------------------------------------------------
SYNTHETIC_PREFIX = "00299"  # game ids of placeholder games used to read each team's current state


def _add_synthetic(b, a, date):
    """Append one placeholder game per team on `date`, with zero stats.

    Every feature for a game uses only earlier games, so the placeholder rows carry each
    team's state after its last real game: what a game today or later would be predicted
    from. Pairings are arbitrary and nothing after the placeholder date is used.
    """
    teams = b.drop_duplicates("TEAM_ID").sort_values("TEAM_ID")[["TEAM_ID", "TEAM_ABBREVIATION"]].to_numpy()
    half = len(teams) // 2
    day = pd.Timestamp(date).strftime("%Y-%m-%dT00:00:00")
    stats = [c for c in b.columns if c not in ("GAME_ID", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_DATE",
                                                "MATCHUP", "SEASON_YEAR", "TEAM_NAME", "WL")]
    rows_b, rows_a = [], []
    for k in range(half):
        (hid, hab), (aid, aab) = teams[k], teams[k + half]
        gid = f"{SYNTHETIC_PREFIX}{k:05d}"
        for tid, ab, matchup in ((hid, hab, f"{hab} vs. {aab}"), (aid, aab, f"{aab} @ {hab}")):
            rows_b.append({"GAME_ID": gid, "TEAM_ID": tid, "TEAM_ABBREVIATION": ab, "GAME_DATE": day,
                           "MATCHUP": matchup, **{c: 0 for c in stats}, "MIN": 240})
            rows_a.append({"GAME_ID": gid, "TEAM_ID": tid, "POSS": 0, "E_OFF_RATING": 0, "E_DEF_RATING": 0})
    return (pd.concat([b, pd.DataFrame(rows_b)], ignore_index=True),
            pd.concat([a, pd.DataFrame(rows_a)], ignore_index=True))


def team_games(season, synthetic_date=None):
    b = _read(RAW / "team_logs" / f"{season}_base.csv")
    a = _read(RAW / "team_logs" / f"{season}_advanced.csv")
    b = b[b.GAME_ID.str[2] == "2"]  # regular season only
    if synthetic_date is not None:
        b, a = _add_synthetic(b, a, synthetic_date)
    keep = ["GAME_ID", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_DATE", "MATCHUP", "MIN", "PTS", "FGM", "FGA", "FG3M", "FG3A",
            "FTM", "FTA", "OREB", "DREB", "TOV", "AST", "STL", "BLK", "PF"]
    t = b[keep].rename(columns=str.lower)
    adv = a[["GAME_ID", "TEAM_ID", "POSS", "E_OFF_RATING", "E_DEF_RATING"]].rename(columns=str.lower)
    t = t.merge(adv, on=["game_id", "team_id"], how="left")
    t["date"] = pd.to_datetime(t.game_date.str[:10])
    t["home"] = t.matchup.str.contains("vs.").astype(int)
    # Neutral-site games (NBA Cup semis in Las Vegas, Mexico City, Paris) show "@" for both
    # teams. Flag them and make the lower team id the nominal home side.
    t["neutral"] = (t.groupby("game_id").home.transform("sum") == 0).astype(int)
    first = t.groupby("game_id").team_id.transform("min") == t.team_id
    t.loc[(t.neutral == 1) & first, "home"] = 1
    opp_cols = ["team_id", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "tov", "poss"]
    opp = t[["game_id"] + opp_cols].rename(columns={c: f"opp_{c}" for c in opp_cols})
    t = t.merge(opp, on="game_id")
    t = t[t.team_id != t.opp_team_id].copy()
    t["season"] = season
    t["margin"] = t.pts - t.opp_pts
    t["poss_avg"] = (t.poss + t.opp_poss) / 2
    t["e_off_pts"] = t.e_off_rating * t.poss_avg / 100
    t["e_def_pts"] = t.e_def_rating * t.poss_avg / 100
    t["efg_num"] = t.fgm + 0.5 * t.fg3m
    t["opp_efg_num"] = t.opp_fgm + 0.5 * t.opp_fg3m
    t["tov_den"] = t.fga + 0.44 * t.fta + t.tov
    t["opp_tov_den"] = t.opp_fga + 0.44 * t.opp_fta + t.opp_tov
    t["orb_den"] = t.oreb + t.opp_dreb
    t["opp_orb_den"] = t.opp_oreb + t.dreb
    t = t.sort_values(["team_id", "date"]).reset_index(drop=True)
    t["team_idx"] = t.groupby("team_id").cumcount()
    return t


def _curve(exp):
    return X3_CURVE[np.clip(np.asarray(exp, int), 1, len(X3_CURVE)) - 1]


def _bcurve(exp):
    return BPM_CURVE[np.clip(np.asarray(exp, int), 1, len(BPM_CURVE)) - 1]


def bpm_prior_values(state, start):
    """Each player's prior BPM for the season starting in `start`, from the carried state
    {id: [sum of weight x BPM, sum of weight, last season, experience then]} (weight = minutes x decay)."""
    out = {}
    for pid, (wb, w, s, e) in state.items():
        d = BPM_DECAY ** (start - 1 - s)
        out[pid] = float((d * (wb + w * (_bcurve(e + start - s) - _bcurve(e))) + BPM_K * BPM_MEAN)
                         / (d * w + BPM_K))
    return out


def bpm_state_next(state, finals, start, rookie=None):
    """Carry the BPM state through the season starting in `start`. finals: {id: (BPM, minutes)}."""
    rookie = rookie or {}
    nxt = {pid: v for pid, v in state.items() if start - v[2] <= 6}
    for pid, (b, m) in finals.items():
        if pid in state:
            wb, w, s, e = state[pid]
            d = BPM_DECAY ** (start - s)
            en = e + start - s
            wb, w = d * (wb + w * (_bcurve(en) - _bcurve(e))), d * w
        else:
            wb = w = 0.0
            en = start - min(rookie.get(int(pid), start), start) + 1
        nxt[int(pid)] = [float(wb + m * b), float(w + m), start, int(en)]
    return nxt


def first_seasons():
    """Each player's first NBA season (start year), from the history pickles, for the 3P% curve."""
    first = {}
    for f in sorted(HISTORY.glob("*_plogs.pkl")):
        y = int(f.name[:4])
        d = pd.read_pickle(f)
        for pid in d.loc[d.MIN > 0, "PLAYER_ID"].unique():
            first.setdefault(int(pid), y)
    return first


def _shot_X(d):
    dist = d.distance.clip(21, 40).fillna(25)
    return np.column_stack([dist, (dist - 25).clip(lower=0) ** 2, d.corner, d.pullup, d.fastbreak,
                            d.second_chance, (d.distance > 35).astype(int)])


def load_shots(season):
    """Every three of the season with its shot detail (nba_threes.py), or None before 2019-20."""
    d = SHOTS / season
    rows = [r for f in sorted(d.glob("*.json")) for r in json.loads(f.read_text())] if d.exists() else []
    if not rows:
        return None
    s = pd.DataFrame(rows)
    s["game_id"] = s.game_id.astype(str)
    area = s.area.fillna("") if "area" in s else pd.Series("", index=s.index)
    if "x" in s:  # corner from the area label, else court position (see nba_threes.py)
        box = (np.minimum(s.x, 100 - s.x) < 15.5) & (np.minimum(s.y, 100 - s.y) < 7)
        s["corner"] = np.where(area != "", area.str.contains("Corner"), box).astype(int)
    return s


def write_shot_profiles(before_start, path=None):
    """site_data/shot_profiles.json: each player's threes in past seasons (each season back counting
    X3_DECAY as much): average distance, corner share, pull-up share and attempts. For the Player Rankings
    page's comparison with this season (the cloud keeps only this season's shot detail)."""
    path = path or ROOT / "site_data" / "shot_profiles.json"
    parts = []
    for season in ALL_SEASONS:
        y = season_start(season)
        d = load_shots(season) if y < before_start else None
        if d is not None:
            parts.append(d[["player_id", "distance", "corner", "pullup"]].assign(w=X3_DECAY ** (before_start - 1 - y)))
    if not parts:
        return
    d = pd.concat(parts, ignore_index=True).dropna(subset=["distance"])
    d = d[d.distance < 35]  # end-of-quarter heaves would swamp the average
    for c in ("distance", "corner", "pullup"):
        d[c + "_w"] = d[c] * d.w
    g = d.groupby("player_id")
    agg = g[["distance_w", "corner_w", "pullup_w", "w"]].sum()
    out = {str(int(pid)): {"dist": round(r.distance_w / r.w, 2), "corner": round(r.corner_w / r.w, 3),
                           "pullup": round(r.pullup_w / r.w, 3), "n": int(n)}
           for (pid, r), n in zip(agg.iterrows(), g.size())}
    path.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")


def fit_shot_model(through_start):
    """League make probability per three from shot detail, fit on every season through `through_start`.
    Returns [intercept, *coefficients], or None without shot data."""
    from sklearn.linear_model import LogisticRegression
    shots = []
    for season in ALL_SEASONS:
        d = load_shots(season) if season_start(season) <= through_start else None
        if d is None:
            continue
        # train only on player-games whose play-by-play matches the box score (some 2019-20 games
        # have no shot results)
        box = _read(RAW / "player_logs" / f"{season}_base.csv").rename(columns=str.lower)
        pg = d.groupby(["game_id", "player_id"]).made.agg(["size", "sum"])
        j = pg.join(box.set_index(["game_id", "player_id"])[["fg3a", "fg3m"]], how="inner")
        ok = j[(j["size"] == j.fg3a) & (j["sum"] == j.fg3m)].index
        shots.append(d.set_index(["game_id", "player_id"]).loc[lambda x: x.index.isin(ok)].reset_index())
    if not shots:
        return None
    d = pd.concat(shots, ignore_index=True)
    m = LogisticRegression(C=10, max_iter=1000).fit(_shot_X(d), d.made)
    return [float(m.intercept_[0]), *map(float, m.coef_[0])]


def shot_quality(season, p, model):
    """Per player-game sum of the league make probability of his threes (qsum), and has_q = 1 where the
    play-by-play matches his box score (attempts and makes)."""
    shots = load_shots(season) if model is not None else None
    if shots is None:
        return pd.Series(np.nan, index=p.index), pd.Series(0, index=p.index)
    z = model[0] + _shot_X(shots) @ np.array(model[1:])
    shots["q"] = 1 / (1 + np.exp(-z))
    pg = shots.groupby(["game_id", "player_id"]).agg(qsum=("q", "sum"), a=("made", "size"), m=("made", "sum"))
    j = p[["game_id", "player_id", "fg3a", "fg3m"]].join(pg, on=["game_id", "player_id"])
    has = (j.a == j.fg3a) & (j.m == j.fg3m)
    return j.qsum.where(has), has.astype(int)


def expected_threes(t, p, prior3, start, rookie=None, season=None):
    """Adds x3pm / opp_x3pm (expected made threes) and the luck-adjusted points pts_x / opp_pts_x to t,
    and to p each game's x3pm plus x3p_now, the player's expected 3P% after his latest game (for the
    site). Returns the 3P priors for next season.

    A player-game's expected makes = the league make probability of each of his threes given its shot
    detail (distance, corner, pull-up, fastbreak, second chance; _shot_X) + his attempts x his
    skill, his makes above the quality of his shots: past seasons decayed X3_DECAY, moved along
    X3_CURVE, plus this season so far, regressed X3_K attempts toward a volume-based mean. Games
    without shot detail (before 2019-20, or a play-by-play that doesn't match the box score) count
    every three at last season's league 3P%.

    prior3: {"lg": last season's league 3P%, "off": last season's league skill per attempt,
    "shot_model": [intercept, *coefs] fit on earlier seasons, "players": {id: [skill makes, attempts,
    minutes, season, exp]}}."""
    q = p.sort_values(["player_id", "date", "game_id"])
    lg_now = q.fg3m.sum() / max(q.fg3a.sum(), 1)
    lg = prior3.get("lg") or lg_now
    off = prior3.get("off", 0.0)
    model = prior3.get("shot_model")
    if season is not None and model is None and season_start(season) >= season_start(SHOTS_FIRST):
        model = fit_shot_model(start)   # first season with shot detail: fit on itself
    qsum, has_q = shot_quality(season, q, model) if season is not None else (None, None)
    q["qsum"] = q.fg3a * lg if qsum is None else qsum.where(has_q == 1, q.fg3a * lg)
    q["res"] = q.fg3m - q.qsum
    rookie = rookie or {}
    players = prior3.get("players", {})
    pm, pa, pmin, pexp = {}, {}, {}, {}
    for pid in q.player_id.unique():
        st = players.get(int(pid))
        if st is None:
            pexp[pid] = start - min(rookie.get(int(pid), start), start) + 1
            pm[pid] = pa[pid] = pmin[pid] = 0.0
            continue
        m, a, mins, s, e = st
        w = X3_DECAY ** (start - 1 - s)
        pexp[pid] = e + start - s
        pm[pid] = w * (m + a * (_curve(pexp[pid]) - _curve(e)))
        pa[pid], pmin[pid] = w * a, w * mins
    g = q.groupby("player_id")
    ca = g.fg3a.cumsum() - q.fg3a
    cr = g.res.cumsum() - q.res
    cmin = g["min"].cumsum() - q["min"]
    PA, PM, PMIN = q.player_id.map(pa), q.player_id.map(pm), q.player_id.map(pmin)
    rate = 36 * (PA + ca + X3_VOL_MIN * X3_VOL_REF / 36) / (PMIN + cmin + X3_VOL_MIN)
    mean = off + X3_VOL * (np.log(rate) - np.log(X3_VOL_REF))
    q["x3pm"] = q.qsum + q.fg3a * (PM + cr + X3_K * mean) / (PA + ca + X3_K)
    x = q.groupby(["game_id", "team_id"]).x3pm.sum()
    key = pd.MultiIndex.from_frame(t[["game_id", "team_id"]])
    okey = pd.MultiIndex.from_frame(t[["game_id", "opp_team_id"]])
    t["x3pm"] = pd.Series(x.reindex(key).to_numpy(), index=t.index).fillna(t.fg3m)
    t["opp_x3pm"] = pd.Series(x.reindex(okey).to_numpy(), index=t.index).fillna(t.opp_fg3m)
    t["pts_x"] = t.pts - 3 * (t.fg3m - t.x3pm)
    t["opp_pts_x"] = t.opp_pts - 3 * (t.opp_fg3m - t.opp_x3pm)

    p["x3pm"] = q.x3pm
    p["qsum"] = q.qsum

    tot = q.groupby("player_id").agg(r=("res", "sum"), a=("fg3a", "sum"), mins=("min", "sum"),
                                     qs=("qsum", "sum"))
    TA, TR = tot.index.map(pa) + tot.a, tot.index.map(pm) + tot.r
    rate = 36 * (TA + X3_VOL_MIN * X3_VOL_REF / 36) / (tot.index.map(pmin) + tot.mins + X3_VOL_MIN)
    skill = (TR + X3_K * (off + X3_VOL * (np.log(rate) - np.log(X3_VOL_REF)))) / (TA + X3_K)
    # expected 3P% now: the average quality of his threes this season plus his skill
    avg_q = np.where(tot.a > 0, tot.qs / tot.a.clip(lower=1), lg)
    p["x3p_now"] = p.player_id.map(pd.Series(np.asarray(avg_q + skill), index=tot.index))
    # 3P talent: how far he beats the league make rate on the same shots, per attempt
    p["x3_skill"] = p.player_id.map(pd.Series(np.asarray(skill), index=tot.index))

    # next season's priors: everyone's state after this season
    nxt = dict(players)
    for pid, r in tot.iterrows():
        nxt[int(pid)] = [float(X3_DECAY * pm[pid] + r.r), float(X3_DECAY * pa[pid] + r.a),
                         float(X3_DECAY * pmin[pid] + r.mins), start, int(pexp[pid])]
    nxt = {k: v for k, v in nxt.items() if start - v[3] <= 4}  # drop players gone 5+ seasons
    # the shot model for next season: refit with this season added (not needed during the season)
    next_model = model if season == CURRENT_SEASON else (fit_shot_model(start) or model)
    return {"lg": float(lg_now), "off": float(tot.r.sum() / max(tot.a.sum(), 1)),
            "shot_model": next_model, "players": nxt}


def season_rates(t):
    """Full-season rate per team, plus league average, for priors."""
    nums = [r[1] for r in RATES]
    dens = [r[2] for r in RATES]
    g = t.groupby("team_id")[sorted(set(nums + dens))].sum()
    team = pd.DataFrame({name: sc * g[n] / g[d] for name, n, d, sc in RATES})
    tot = t[sorted(set(nums + dens))].sum()
    league = pd.Series({name: sc * tot[n] / tot[d] for name, n, d, sc in RATES})
    per_game_den = {d: t[d].mean() for d in dens}
    return team, league, per_game_den


def pregame_rates(t, prev, lam, suffix):
    """Decayed pre-game rates for every team-game, seeded with last season's prior."""
    nums = [r[1] for r in RATES]
    dens = [r[2] for r in RATES]
    scales = np.array([r[3] for r in RATES], float)
    N = t[nums].to_numpy(float)
    D = t[dens].to_numpy(float)
    outN = np.zeros_like(N)
    outD = np.zeros_like(D)
    for team_id, idx in t.groupby("team_id").indices.items():
        sN = np.zeros(len(RATES))
        sD = np.zeros(len(RATES))
        if prev is not None:
            team_prev, league_prev, den_pg = prev
            if team_id in team_prev.index:
                rate = league_prev + PRIOR_REGRESS * (team_prev.loc[team_id] - league_prev)
            else:
                rate = league_prev
            sD = np.array([den_pg[d] for d in dens]) * PRIOR_GAMES
            sN = rate[[r[0] for r in RATES]].to_numpy() / scales * sD
        for i in idx:  # idx is in date order within the team
            outN[i], outD[i] = sN, sD
            sN = lam * sN + N[i]
            sD = lam * sD + D[i]
    with np.errstate(invalid="ignore", divide="ignore"):
        R = scales * outN / outD
    return pd.DataFrame(R, columns=[f"{r[0]}_{suffix}" for r in RATES], index=t.index)


def rest_momentum(t):
    out = pd.DataFrame(index=t.index)
    prev_date = t.groupby("team_id").date.shift(1)
    rest = (t.date - prev_date).dt.days
    out["rest"] = rest.fillna(4).clip(upper=4)
    out["b2b"] = (rest == 1).astype(int)
    g = t.groupby("team_id")
    for col in ["margin", "poss_avg"]:
        out[f"cum_{col}"] = g[col].cumsum() - t[col]
        out[f"l10_{col}"] = g[col].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum())
    net_season = 100 * out.cum_margin / out.cum_poss_avg
    net_l10 = 100 * out.l10_margin / out.l10_poss_avg
    out["net_raw"] = net_season  # season-to-date, no prior (used to calibrate BPM)
    out["momentum"] = np.where(t.team_idx >= 5, net_l10 - net_season, 0.0)
    return out[["rest", "b2b", "net_raw", "momentum"]]


def sos_adjnet(t, prior_net):
    """Strength of schedule and ridge-adjusted net rating, solved fresh each game day."""
    teams = sorted(t.team_id.unique())
    ix = {tid: i for i, tid in enumerate(teams)}
    n = len(teams)
    prior = np.array([prior_net.get(tid, 0.0) for tid in teams])
    C = np.zeros((n, n))
    pf, pa, pp = np.zeros(n), np.zeros(n), np.zeros(n)
    k_poss = PRIOR_GAMES * 100.0
    XtX = np.zeros((n + 1, n + 1))
    Xty = np.zeros(n + 1)
    # weak prior on home court (~2.5 pts per 100) keeps the first game day solvable
    pen = np.diag(np.r_[np.full(n, ADJ_ALPHA), 1.0])
    home_prior = 2.5
    rows = []
    games = t[t.home == 1]
    for d, gd in games.groupby("date"):
        net = 100 * (pf - pa + prior / 100 * k_poss) / (pp + k_poss)
        cnt = C.sum(1)
        sos = np.where(cnt > 0, C @ net / np.maximum(cnt, 1), 0.0)
        adj = np.linalg.solve(XtX + pen, Xty + np.r_[ADJ_ALPHA * prior, home_prior])[:n]
        for g in gd.itertuples():
            h, a = ix[g.team_id], ix[g.opp_team_id]
            rows.append((g.game_id, g.team_id, sos[h], adj[h]))
            rows.append((g.game_id, g.opp_team_id, sos[a], adj[a]))
        for g in gd.itertuples():
            if not g.poss_avg:  # placeholder game (no result)
                continue
            h, a = ix[g.team_id], ix[g.opp_team_id]
            C[h, a] += 1
            C[a, h] += 1
            pf[h] += g.pts; pa[h] += g.opp_pts; pp[h] += g.poss_avg
            pf[a] += g.opp_pts; pa[a] += g.pts; pp[a] += g.poss_avg
            x = np.zeros(n + 1)
            x[h], x[a], x[n] = 1, -1, 1
            y = 100 * (g.pts - g.opp_pts) / g.poss_avg
            XtX += np.outer(x, x)
            Xty += x * y
    out = pd.DataFrame(rows, columns=["game_id", "team_id", "sos", "adjnet"])
    return t[["game_id", "team_id"]].merge(out, on=["game_id", "team_id"], how="left").set_index(t.index)


def standings_features(t, season, current=False):
    """Late-season incentives from point-in-time conference standings.

    eliminated : mathematically out of the last postseason spot (10th from 2020-21, else 8th),
                 or more than ELIM_GB games behind it with <= LATE_GAMES left
    tank       : bottom-5 league record with <= LATE_GAMES left (lottery incentive)
    race       : not eliminated, not safe, within RACE_GB games of a seed line (6/7 or 10/11
                 from 2020-21, else 8/9), with <= LATE_GAMES left
    secure     : clinched a guaranteed playoff spot (top 6 from 2020-21, else top 8),
                 with <= LATE_GAMES left (rest risk)
    """
    from config import season_start
    play_in = season_start(season) >= 2020
    last_spot = 10 if play_in else 8
    safe_spot = 6 if play_in else 8
    teams = sorted(t.team_id.unique())
    ix = {tid: i for i, tid in enumerate(teams)}
    n = len(teams)
    abbr = t.groupby("team_id").team_abbreviation.last()
    east = np.array([abbr[tid] in EAST for tid in teams])
    total = t.groupby("team_id").size().reindex(teams).to_numpy()
    if current:
        total = np.full(n, 82)
    w, l = np.zeros(n), np.zeros(n)
    rows = []
    for d, gd in t.groupby("date"):
        rem = total - w - l
        maxw = w + rem
        elim, secure, tank = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
        pct = np.where(w + l > 0, w / np.maximum(w + l, 1), 0.5)
        league_rank = pct.argsort().argsort()  # 0 = worst record
        late = rem <= LATE_GAMES
        dist = np.full(n, np.inf)  # games from the nearest seed line (6/7 or 10/11)
        net_wins = w - l
        for conf in (east, ~east):
            idx = np.where(conf)[0]
            order = idx[np.argsort(-pct[idx], kind="stable")]
            pos = {i: r for r, i in enumerate(order)}
            for i in idx:
                others = idx[idx != i]
                # at least last_spot teams already have more wins than i can reach,
                # or (late) more than ELIM_GB games behind the last spot
                gb_last = (net_wins[order[last_spot - 1]] - net_wins[i]) / 2
                elim[i] = ((w[others] > maxw[i]).sum() >= last_spot) or (late[i] and gb_last > ELIM_GB)
                # i already has more wins than enough teams can reach
                secure[i] = (maxw[others] < w[i]).sum() >= len(idx) - safe_spot
                for spot in {safe_spot, last_spot}:
                    other = order[spot] if pos[i] < spot else order[spot - 1]
                    dist[i] = min(dist[i], abs(net_wins[i] - net_wins[other]) / 2)
        tank = late & (league_rank < TANK_BOTTOM)
        race = late & ~elim & ~secure & (dist <= RACE_GB)
        for g in gd.itertuples():
            i = ix[g.team_id]
            rows.append((g.game_id, g.team_id, int(elim[i]), int(tank[i]), int(race[i]),
                         int(secure[i] & late[i])))
        for g in gd[gd.home == 1].itertuples():
            h, a = ix[g.team_id], ix[g.opp_team_id]
            if g.margin > 0:
                w[h] += 1; l[a] += 1
            else:
                w[a] += 1; l[h] += 1
    out = pd.DataFrame(rows, columns=["game_id", "team_id", "eliminated", "tank", "race", "secure"])
    return t[["game_id", "team_id"]].merge(out, on=["game_id", "team_id"], how="left").set_index(t.index)


# --- players: box-score BPM approximation and availability ------------------
def player_frame(season, t, lg_pps):
    p = _read(RAW / "player_logs" / f"{season}_base.csv").rename(columns=str.lower)
    p = p[(p.game_id.str[2] == "2") & (p["min"] > 0)].copy()
    p["date"] = pd.to_datetime(p.game_date.str[:10])
    p = p.merge(t[["game_id", "team_id", "poss_avg", "min"]].rename(columns={"min": "gmin"}),
                on=["game_id", "team_id"])
    p["pposs"] = p.poss_avg * p["min"] / p.gmin
    tsa = p.fga + 0.44 * p.fta
    p["adj_pts"] = p.pts - lg_pps * tsa + tsa
    p["contrib"] = sum(coef * p[col] for col, coef in BPM_COEF.items())
    p = p.sort_values(["player_id", "team_id", "date"]).reset_index(drop=True)
    g = p.groupby(["player_id", "team_id"])
    p["c_contrib"] = g.contrib.cumsum()
    p["c_poss"] = g.pposs.cumsum()
    p["c_min"] = g["min"].cumsum()
    p["c_games"] = g.cumcount() + 1
    p["mpg"] = g["min"].transform(lambda s: s.rolling(10, min_periods=1).mean())
    p["first_date"] = g.date.transform("min")
    return p


def player_features(t, p, prior_val, season):
    """Inactive impact, addback and roster strength per team-game; final values for next season."""
    tg = t[["game_id", "team_id", "date", "team_idx"]].copy()
    net_raw = t["net_raw"]
    tg["net_raw"] = net_raw.fillna(0.0)
    stints = p.groupby(["player_id", "team_id"]).first_date.first().reset_index()
    snap = tg.merge(stints, on="team_id")
    snap = snap[snap.first_date < snap.date].sort_values("date")
    cum = p[["player_id", "team_id", "date", "c_contrib", "c_poss", "c_min", "c_games", "mpg"]]
    cum = cum.rename(columns={"date": "last_date"}).sort_values("last_date")
    snap = pd.merge_asof(snap, cum, left_on="date", right_on="last_date",
                         by=["player_id", "team_id"], allow_exact_matches=False)
    snap = snap.dropna(subset=["c_poss"])
    # the player's most recent team (anywhere) before this date
    last_team = p[["player_id", "date", "team_id"]].rename(
        columns={"team_id": "cur_team", "date": "lt_date"}).sort_values("lt_date")
    snap = pd.merge_asof(snap.sort_values("date"), last_team, left_on="date", right_on="lt_date",
                         by="player_id", allow_exact_matches=False)

    snap["raw"] = 100 * snap.c_contrib / snap.c_poss
    tot_min = snap.groupby(["game_id", "team_id"]).c_min.transform("sum")
    share = 5 * snap.c_min / tot_min
    adj = (snap.net_raw - (snap.raw * share).groupby([snap.game_id, snap.team_id]).transform("sum")) / 5
    snap["bpm"] = snap.raw + adj
    prior = snap.player_id.map(prior_val).fillna(REPLACEMENT)
    snap["value"] = (snap.bpm * snap.c_min + prior * PLAYER_PRIOR_MIN) / (snap.c_min + PLAYER_PRIOR_MIN)
    snap["box"] = snap["value"]
    if season in SEASONS:   # move each box-score value by what his lineups' results support (nba_rapm.py)
        snap["value"] = nba_rapm.adjust(snap, season, prior_val)

    played = set(zip(p.game_id, p.player_id))
    snap["played"] = [(g, pl) in played for g, pl in zip(snap.game_id, snap.player_id)]
    # team game index of the cutoff date and of the stint's first game
    idx_by_date = t.set_index(["team_id", "date"]).team_idx
    snap["first_idx"] = idx_by_date.reindex(
        pd.MultiIndex.from_arrays([snap.team_id, snap.first_date])).to_numpy()
    dates_by_idx = t.set_index(["team_id", "team_idx"]).date
    cutoff_idx = (snap.team_idx - RECENT_TEAM_GAMES).clip(lower=0)
    snap["cutoff_date"] = dates_by_idx.reindex(
        pd.MultiIndex.from_arrays([snap.team_id, cutoff_idx])).to_numpy()

    rot = snap.mpg >= ROTATION_MPG
    impact = (snap.value - REPLACEMENT) * snap.mpg / 48
    in_pool = rot & (snap.cur_team == snap.team_id) & (snap.last_date >= snap.cutoff_date)
    snap["inactive"] = np.where(in_pool & ~snap.played, impact, 0.0)
    team_games = (snap.team_idx - snap.first_idx).clip(lower=1)
    missed = ((team_games - snap.c_games) / team_games).clip(lower=0)
    snap["addback"] = np.where(rot & snap.played, impact * missed, 0.0)

    feats = snap.groupby(["game_id", "team_id"])[["inactive", "addback"]].sum()

    # roster strength: value of the players who actually played, minutes scaled to 240
    pl = p[["game_id", "team_id", "player_id"]].merge(
        snap[["game_id", "team_id", "player_id", "value", "mpg"]],
        on=["game_id", "team_id", "player_id"], how="left")
    pl["value"] = pl.value.fillna(pl.player_id.map(prior_val).fillna(REPLACEMENT))
    pl["mpg"] = pl.mpg.fillna(15.0)
    pl["w"] = pl.mpg / pl.groupby(["game_id", "team_id"]).mpg.transform("sum") * 5
    pl["rv"] = pl.value * pl.w
    roster = pl.groupby(["game_id", "team_id"]).rv.sum().rename("roster")
    feats = feats.join(roster, how="outer")
    # value over replacement with a depth chart: the 240 minutes go to the players in order of
    # minutes per game (each up to his own mpg); minutes nobody covers go to replacement level
    pl = pl.sort_values(["game_id", "team_id", "mpg"], ascending=[True, True, False])
    before = pl.groupby(["game_id", "team_id"]).mpg.cumsum() - pl.mpg
    pl["alloc"] = (TEAM_MINUTES - before).clip(lower=0, upper=pl.mpg)
    pl["vor"] = (pl.value - REPLACEMENT) * pl.alloc / 48
    feats = feats.join(pl.groupby(["game_id", "team_id"]).vor.sum().rename("rvor"), how="outer")

    out = t[["game_id", "team_id"]].merge(feats.reset_index(), on=["game_id", "team_id"], how="left")
    out = out.fillna({"inactive": 0.0, "addback": 0.0}).set_index(t.index)

    # season-final BPM per player -> prior for next season
    final = p.groupby(["player_id", "team_id"]).last().reset_index()
    final["raw"] = 100 * final.c_contrib / final.c_poss
    team_net = (100 * t.groupby("team_id").margin.sum() / t.groupby("team_id").poss_avg.sum())
    tot = final.groupby("team_id").c_min.transform("sum")
    final["share"] = 5 * final.c_min / tot
    final["bpm"] = final.raw + (final.team_id.map(team_net) -
                                (final.raw * final.share).groupby(final.team_id).transform("sum")) / 5
    agg = final.assign(w=final.bpm * final.c_min).groupby("player_id")[["w", "c_min"]].sum()
    bpm = agg.w / agg.c_min
    finals = {int(pid): (float(b), float(m)) for pid, b, m in zip(agg.index, bpm, agg.c_min)}
    snap["in_pool"] = in_pool
    snap["recent"] = (snap.cur_team == snap.team_id) & (snap.last_date >= snap.cutoff_date)
    return out[["inactive", "addback", "roster", "rvor"]], finals, snap


# --- assemble ---------------------------------------------------------------
def no_fans(dates, season):
    if season == "2020-21":
        return np.ones(len(dates), int)
    if season == "2019-20":
        return (dates >= pd.Timestamp("2020-07-30")).astype(int).to_numpy()
    return np.zeros(len(dates), int)


PRIORS_FILE = ROOT / "site_data" / "priors.json"   # tracked in git so the cloud update can use it


def season_features(season, priors, synthetic_date=None, rookie=None):
    """Every pre-game feature for one season, given the priors carried from the season before.

    Returns (team-game table, player snapshot, priors for the next season).
    """
    prev, prior_net, player_prior, lg_pps_prev, prior3, bpm_state = priors
    t = team_games(season, synthetic_date)
    real = ~t.game_id.str.startswith(SYNTHETIC_PREFIX)
    lg_pps = t.pts.sum() / (t.fga + 0.44 * t.fta).sum()
    print(f"[{season}] {real.sum() // 2} games", flush=True)
    p = player_frame(season, t, lg_pps_prev or lg_pps)
    prior3_next = expected_threes(t, p, prior3, season_start(season), rookie, season)
    team_rates, league_rates, den_pg = season_rates(t[real])

    feats = [t]
    feats.append(pregame_rates(t, prev, 1.0, "sd"))
    feats.append(pregame_rates(t, prev, DECAY, "dc"))
    rm = rest_momentum(t)
    feats.append(rm)
    t["net_raw"] = rm.net_raw
    with np.errstate(invalid="ignore", divide="ignore"):
        feats.append(sos_adjnet(t, prior_net)[["sos", "adjnet"]])
    feats.append(standings_features(t, season, current=season == CURRENT_SEASON)[
        ["eliminated", "tank", "race", "secure"]])
    pf, finals, snap = player_features(t, p, player_prior, season)
    bpm_state_new = bpm_state_next(bpm_state, finals, season_start(season), rookie)
    player_prior_next = bpm_prior_values(bpm_state_new, season_start(season) + 1)
    feats.append(pf)
    tt = pd.concat(feats, axis=1)
    tt = tt.loc[:, ~tt.columns.duplicated()]

    net_prev = team_rates["off"] - team_rates["def"]
    next_priors = ((team_rates, league_rates, den_pg), (PRIOR_REGRESS * net_prev).to_dict(),
                   player_prior_next, lg_pps, prior3_next, bpm_state_new)
    return tt, snap, p, next_priors


def save_priors(priors, path=PRIORS_FILE):
    (team_rates, league_rates, den_pg), prior_net, player_prior, lg_pps, prior3, bpm_state = priors
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "team_rates": {str(k): v for k, v in team_rates.to_dict(orient="index").items()},
        "league_rates": league_rates.to_dict(), "den_pg": den_pg,
        "prior_net": {str(k): v for k, v in prior_net.items()},
        "player_prior": {str(k): v for k, v in player_prior.items()}, "lg_pps": lg_pps,
        "three_prior": {**{k: v for k, v in prior3.items() if k != "players"},
                        "players": {str(k): v for k, v in prior3["players"].items()}},
        "bpm_state": {str(k): v for k, v in bpm_state.items()}}))


def load_priors(path=PRIORS_FILE):
    d = json.loads(path.read_text())
    team_rates = pd.DataFrame.from_dict({int(k): v for k, v in d["team_rates"].items()}, orient="index")
    prev = (team_rates, pd.Series(d["league_rates"]), d["den_pg"])
    return (prev, {int(k): v for k, v in d["prior_net"].items()},
            {int(k): v for k, v in d["player_prior"].items()}, d["lg_pps"],
            {**{k: v for k, v in d["three_prior"].items() if k != "players"},
             "players": {int(k): v for k, v in d["three_prior"]["players"].items()}},
            {int(k): v for k, v in d["bpm_state"].items()})


def current_state(synthetic_date):
    """Current-season features with placeholder games on `synthetic_date` (see _add_synthetic)."""
    return season_features(CURRENT_SEASON, load_priors(), synthetic_date)


def build():
    priors = (None, {}, {}, None, {}, {})
    rookie = first_seasons()
    all_games = []
    for season in ALL_SEASONS:
        if season == CURRENT_SEASON:
            save_priors(priors)
            write_shot_profiles(season_start(season))
        tt, _, _, priors = season_features(season, priors, rookie=rookie)
        if season in SEASONS:
            all_games.append(to_game_rows(tt, season))

    games = pd.concat(all_games, ignore_index=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    games.to_csv(PROCESSED / "games.csv", index=False)
    print(f"wrote {len(games)} games to {PROCESSED / 'games.csv'}")
    return games


def to_game_rows(tt, season):
    h = tt[tt.home == 1].set_index("game_id")
    a = tt[tt.home == 0].set_index("game_id").reindex(h.index)
    g = pd.DataFrame(index=h.index)
    g["season"] = season
    g["date"] = h.date
    g["home_id"] = h.team_id
    g["away_id"] = a.team_id
    g["margin"] = h.margin
    g["home_court"] = 1 - h.neutral
    g["no_fans"] = no_fans(h.date, season) * g.home_court
    g["games_played_min"] = np.minimum(h.team_idx, a.team_idx)
    for sfx in ["sd", "dc"]:
        # net rating with made threes replaced by expected makes (see X3_*)
        g[f"net_edge_{sfx}"] = (h[f"xoff_{sfx}"] - h[f"xdef_{sfx}"]) - (a[f"xoff_{sfx}"] - a[f"xdef_{sfx}"])
        g[f"raw_net_edge_{sfx}"] = (h[f"off_{sfx}"] - h[f"def_{sfx}"]) - (a[f"off_{sfx}"] - a[f"def_{sfx}"])
        g[f"enet_edge_{sfx}"] = (h[f"eoff_{sfx}"] - h[f"edef_{sfx}"]) - (a[f"eoff_{sfx}"] - a[f"edef_{sfx}"])
        for f in ["efg", "tov", "orb", "ftr"]:
            g[f"{f}_edge_{sfx}"] = (h[f"{f}_{sfx}"] + a[f"d_{f}_{sfx}"]) - (a[f"{f}_{sfx}"] + h[f"d_{f}_{sfx}"])
    g["adjnet_edge"] = h.adjnet - a.adjnet
    g["sos_diff"] = h.sos - a.sos
    # both teams' 3-point shares, their own and their opponents': how volatile the game is (site_model.py)
    g["threes"] = h.r3_dc + h.d_r3_dc + a.r3_dc + a.d_r3_dc
    g["b2b_diff"] = h.b2b - a.b2b
    g["rest_diff"] = h.rest - a.rest
    g["inactive_diff"] = h.inactive - a.inactive
    g["addback_diff"] = h.addback - a.addback
    g["roster_edge"] = h.roster - a.roster
    g["rvor_edge"] = h.rvor - a.rvor
    g["momentum_diff"] = h.momentum - a.momentum
    for f in ["eliminated", "tank", "race", "secure"]:
        g[f"{f}_diff"] = h[f] - a[f]
    return g.reset_index()


if __name__ == "__main__":
    build()
