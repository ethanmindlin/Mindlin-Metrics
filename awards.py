"""Award Leaders: MVP, DPOY, ROTY, 6MOY and MIP ladders, 1996-97 on.

    python awards.py pull      # past seasons: voting (basketball-reference.com -> site_data/award_votes.csv)
                               # and box scores (SportsDataverse, sdv_pull.py; works in the cloud)
    python awards.py frame     # one row per player-season with every candidate feature
                               # -> data/processed/award_players.csv
    python awards.py fit       # fit the five models; past-season ladders -> app/data/awards_past.json,
                               # model -> site_data/award_model.json (once a season, by season.py)
    python awards.py build     # this season's ladders -> app/data/awards.json (works in the cloud)

Method (chosen from leave-one-season-out tests): a ballot model. Within a season each candidate gets a
score, b . x. A voter names players in turn, each time with chances proportional to exp(score) among
those not named yet, and the projected share is the expected share of ballot points (10-7-5-3-1 for
MVP, 5-3-1 for the others). The b are fit so those expected shares match past voting, with a season 10
years older counting half as much. Box-score "wow" stats are z-scores within the season's candidates.

Every feature is a rate or a share of the team's games, so a ladder built in December uses the same
scale as a full season. How much can still change is handled by CONFIDENCE: scores are scaled down
early in the season, by the amount that made past ladders built at that point match the final vote.
The chance to win uses the same scores: exp(k . score), shared out over the candidates.

Tested leaving each season out, all five awards and 30 seasons (Dec 2026 upgrade; before -> after):
winners picked 90 -> 94 of 149 at the end of the season, 72 -> 85 of 144 after 55 games, 62 -> 63 of 149
after 29; error of the vote shares .123 -> .111, .132 -> .125, .148 -> .145. New inputs were picked on
seasons before 2015-16 only. Tried and left out: more DPOY inputs (share of the team's defensive WAR,
minutes, scoring, age: worse on 2015-16 on), age, draft pick, voter fatigue, team improvement, on-court +/-.

MIP also knows a lottery pick's second season: voters expect those players to jump, and none has won since 1996-97.
Leaving each season out it cut the error of the vote shares (cross-entropy) 2.714 -> 2.650, better in 24 of 29 seasons
(t 3.9), and 2.660 -> 2.601, 12 of 15, training on earlier seasons only. Tried and left out: a lottery pick in any season
(2.716 alone, 2.657 with it), and a top-3 pick in any season (2.655) or his second (2.654).
"""
import json
import re
import sys
import time
import unicodedata

import numpy as np
import pandas as pd

import sdv_pull
from config import CURRENT_SEASON, PROCESSED, RAW, REQUEST_SLEEP, ROOT, season_start, season_str

CACHE = RAW / "awards"
SITE = ROOT / "site_data"
MODEL_FILE = SITE / "award_model.json"
VOTES = SITE / "award_votes.csv"           # every past season's votes, so only a new season is looked up
PREV_FILE = SITE / "award_prev.csv"        # last season's player stats (MIP changes, DPOY last year)
VETERANS = SITE / "award_veterans.csv"     # everyone who played before this season (rookie test)
OUT = ROOT / "app" / "data" / "awards.json"
OUT_PAST = ROOT / "app" / "data" / "awards_past.json"
HALF_LIFE = 10       # seasons
SEASON_GAMES = 82
L2 = 0.05            # ridge penalty on the weights
CONTENDERS = 35      # players per season who count in the fit, besides those with votes
MIN_GAMES = 65       # award eligibility from 2023-24: 20+ minute games, plus up to two of 15-20 minutes
INJURY_GAMES = 62    # ...or 62 and a season-ending injury, so past voting includes some 62-64 players
RULE_FROM = 2023
RULE_AWARDS = {"mvp", "dpoy", "smoy", "mip"}   # not Rookie of the Year
# (games played, factor on the scores for vote shares, for the chance to win); 0 at 0 games is assumed
CONFIDENCE = np.array([[0, 0, 0], [12, .50, .56], [29, .68, .79], [42, .76, .89], [55, .86, .96], [70, .97, 1.07],
                       [82, .97, 1.11]])
BALLOT = {"mvp": [10, 7, 5, 3, 1], "dpoy": [5, 3, 1], "roy": [5, 3, 1], "smoy": [5, 3, 1], "mip": [5, 3, 1]}
LADDER = 20
FIRST = 1996
LAST_PAST = season_start(CURRENT_SEASON) - 1
AWARDS = {"mvp": "MVP", "dpoy": "DPOY", "roy": "ROTY", "smoy": "6MOY", "mip": "MIP"}
BBREF_SLEEP = 4.0   # basketball-reference asks for no more than 20 requests a minute
LOG_COLS = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "GAME_ID", "GAME_DATE", "WL", "MIN", "FGM", "FGA",
            "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB", "AST", "TOV", "STL", "BLK", "PF", "PTS",
            "PLUS_MINUS"]

# Core box-score coefficients of BPM 2.0 (per 100 possessions), as in features.py. The defensive part
# is steals, blocks, defensive rebounds and fouls; the rest is offense.
BPM_COEF = {"adj_pts": 0.860, "fga": -0.560, "fta": -0.246, "fg3m": 0.389, "ast": 0.580,
            "tov": -0.964, "oreb": 0.613, "dreb": 0.116, "stl": 1.369, "blk": 1.327, "pf": -0.367}
DEF_KEYS = ["dreb", "stl", "blk", "pf"]
REPLACEMENT = -2.0
WINS_PER_POINT = 2.7   # basketball-reference's VORP to wins conversion


def cached(name, make, sleep=REQUEST_SLEEP):
    path = CACHE / f"{name}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    for attempt in range(6):
        try:
            out = make()
            break
        except Exception as e:  # noqa: BLE001 - both sites time out now and then
            print(f"  {name}: {type(e).__name__}, retry {attempt + 1}")
            time.sleep(5 * (attempt + 1))
    else:
        raise SystemExit(f"no answer for {name}")
    CACHE.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(out, path)
    time.sleep(sleep)
    return out


# ------------------------------------------------------------------------ voting
# basketball-reference name -> stats.nba.com name, where they differ beyond accents and suffixes
ALIASES = {"stevesmith": "stevensmith", "isaacaustin": "ikeaustin", "ronaldmurray": "flipmurray"}


def norm_name(s):
    s = unicodedata.normalize("NFKD", str(s).replace("ı", "i")).encode("ascii", "ignore").decode()
    s = re.sub(r"\s+(jr|sr|ii|iii|iv)\.?$", "", s.lower().strip())
    s = re.sub(r"[^a-z]", "", s)
    return ALIASES.get(s, s)


def voting_page(end_year):
    import requests

    def get():
        r = requests.get(f"https://www.basketball-reference.com/awards/awards_{end_year}.html", timeout=30)
        r.raise_for_status()
        return r.content.decode("utf-8")
    return cached(f"bbref_awards_{end_year}", get, sleep=BBREF_SLEEP)


def voting(end_year):
    """Vote shares for the five awards in one season: award, player, share (points / max), won. From the
    tracked file when it has the season, otherwise from basketball-reference (and then saved)."""
    season = season_str(end_year - 1)
    have = pd.read_csv(VOTES) if VOTES.exists() else pd.DataFrame(columns=["season", "award", "player", "share", "won"])
    if (have.season == season).any():
        return have[have.season == season].copy()
    v = parse_votes(voting_page(end_year), end_year)
    missing = set(AWARDS) - set(v.award)
    if missing:
        raise SystemExit(f"{season}: no votes found for {sorted(missing)}")
    pd.concat([have, v[have.columns]]).sort_values(["season", "award"], kind="stable").to_csv(VOTES, index=False)
    return v


def parse_votes(html, end_year):
    try:   # pages cached before the utf-8 fix were decoded as latin-1
        html = html.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    html = html.replace("<!--", "").replace("-->", "")   # some tables sit in comments
    rows = []
    for key in AWARDS:
        m = re.search(rf'<table[^>]*id="{key}".*?</table>', html, re.S)
        if not m:
            continue
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", m.group(0), re.S):
            cell = {k: re.sub(r"<[^>]+>", "", v).strip()
                    for k, v in re.findall(r'data-stat="(\w+)"[^>]*>(.*?)</t[dh]>', tr, re.S)}
            if not re.fullmatch(r"[\d.]+", cell.get("award_share", "")) or not cell.get("player"):
                continue
            rows.append({"award": key, "player": cell["player"], "tm": cell.get("team_id", ""),
                         "bbref_id": (re.findall(r'data-append-csv="([^"]+)"', tr) or [''])[0],
                         "share": float(cell["award_share"]), "first": float(cell.get("votes_first") or 0),
                         "won": cell.get("rank", "").rstrip("T") == "1"})
    v = pd.DataFrame(rows)
    v["season"] = season_str(end_year - 1)
    return v


# ------------------------------------------------------------------------ box scores
def logs(season):
    local = RAW / "player_logs" / f"{season}_base.csv"
    if local.exists():
        df = pd.read_csv(local, usecols=LOG_COLS, dtype={"GAME_ID": str})
    else:
        df = sdv_pull.player_games(season)[LOG_COLS]
    df = df[df.MIN > 0].copy()
    df["GAME_ID"] = df.GAME_ID.astype(str).str.zfill(10)
    return df


def bench_games(season):
    """Games each player came off the bench."""
    g = sdv_pull.player_games(season)
    return g[(g.MIN > 0) & ~g.STARTER.fillna(False).astype(bool)].groupby("PLAYER_ID").size().rename("bench_gp")


def veterans_before_first():
    """Players of the first seasons who had already played in the NBA before 1996-97 (their years of
    experience on the team rosters), so nobody's return counts as a rookie season."""
    out = set()
    for y in range(FIRST, FIRST + 4):
        r = sdv_pull.read("rosters", season_str(y))
        exp = pd.to_numeric(r.exp.replace("R", 0), errors="coerce")
        out |= set(r.player_id[exp > y - FIRST])
    return out


def pull():
    for y in range(FIRST, LAST_PAST + 1):
        s = season_str(y)
        print(s)
        voting(y + 1)
        logs(s)
        bench_games(s)
    veterans_before_first()


# ------------------------------------------------------------------------ features
def team_table(lg):
    """Team totals per game from the player logs: possessions, points for and against, wins."""
    t = lg.groupby(["GAME_ID", "TEAM_ID"]).agg(
        fga=("FGA", "sum"), fta=("FTA", "sum"), oreb=("OREB", "sum"), tov=("TOV", "sum"), pts=("PTS", "sum"),
        fgm=("FGM", "sum"), win=("WL", lambda s: s.iloc[0] == "W"), date=("GAME_DATE", "first")).reset_index()
    t["poss"] = t.fga + 0.44 * t.fta - t.oreb + t.tov
    opp = t[["GAME_ID", "TEAM_ID", "pts", "poss"]].rename(
        columns={"TEAM_ID": "opp_id", "pts": "opp_pts", "poss": "opp_poss"})
    t = t.merge(opp, on="GAME_ID")
    t = t[t.TEAM_ID != t.opp_id].copy()
    t["poss_avg"] = (t.poss + t.opp_poss) / 2
    return t


def season_frame(season, lg, bench=None, as_of=None):
    """One row per player: every candidate feature for the award models, using games before as_of."""
    if as_of is not None:
        lg = lg[pd.to_datetime(lg.GAME_DATE.str[:10]) < pd.Timestamp(as_of)]
    t = team_table(lg)
    teams = t.groupby("TEAM_ID").agg(games=("GAME_ID", "size"), wins=("win", "sum"), pts=("pts", "sum"),
                                     opp_pts=("opp_pts", "sum"), poss=("poss_avg", "sum"))
    teams["win_pct"] = teams.wins / teams.games
    teams["net"] = 100 * (teams.pts - teams.opp_pts) / teams.poss
    teams["drtg"] = 100 * teams.opp_pts / teams.poss
    lg_drtg = teams.opp_pts.sum() / teams.poss.sum() * 100
    lg_pps = lg.PTS.sum() / (lg.FGA.sum() + 0.44 * lg.FTA.sum())

    p = lg.merge(t[["GAME_ID", "TEAM_ID", "poss_avg"]], on=["GAME_ID", "TEAM_ID"])
    p["pposs"] = p.poss_avg * p.MIN / 48
    tsa = p.FGA + 0.44 * p.FTA
    p["adj_pts"] = p.PTS - lg_pps * tsa + tsa
    low = p.rename(columns=str.lower)
    p["contrib"] = sum(c * low[k] for k, c in BPM_COEF.items())
    p["dcontrib"] = sum(BPM_COEF[k] * low[k] for k in DEF_KEYS)
    p["g20"] = p.MIN >= 20
    p["g15"] = (p.MIN >= 15) & (p.MIN < 20)

    # per player and team, so the team adjustment uses the team he played for
    agg = {k: (k, "sum") for k in ["MIN", "PTS", "REB", "AST", "STL", "BLK", "DREB", "TOV", "FGA", "FTA",
                                   "FG3M", "PLUS_MINUS", "contrib", "dcontrib", "pposs", "g20", "g15"]}
    pt = p.groupby(["PLAYER_ID", "TEAM_ID"]).agg(gp=("GAME_ID", "size"), **agg).reset_index()
    pt = pt.merge(teams, left_on="TEAM_ID", right_index=True, suffixes=("", "_t"))
    pt["raw"] = 100 * pt.contrib / pt.pposs
    pt["draw"] = 100 * pt.dcontrib / pt.pposs
    # team adjustment: re-centre each team's players so their minutes-weighted BPM equals team net
    # rating (and DBPM its defense relative to the league)
    tm_min = pt.groupby("TEAM_ID").MIN.transform("sum")
    share = 5 * pt.MIN / tm_min
    pt["bpm"] = pt.raw + (pt.net - (pt.raw * share).groupby(pt.TEAM_ID).transform("sum")) / 5
    pt["dbpm"] = pt.draw + ((lg_drtg - pt.drtg) - (pt.draw * share).groupby(pt.TEAM_ID).transform("sum")) / 5
    pt["obpm"] = pt.bpm - pt.dbpm

    def wavg(g, col):
        return np.average(g[col], weights=g.MIN) if g.MIN.sum() > 0 else np.nan
    rows = []
    for pid, g in pt.groupby("PLAYER_ID"):
        last = g.sort_values("gp").iloc[-1]
        r = {"player_id": pid, "team_id": int(last.TEAM_ID), "gp": int(g.gp.sum()),
             "g20": int(g.g20.sum()), "g15": int(g.g15.sum()), "min": g.MIN.sum(),
             "team_games": int(g.games.max()), "pposs": g.pposs.sum()}
        for k in ["PTS", "REB", "AST", "STL", "BLK", "DREB", "TOV", "FGA", "FTA", "FG3M", "PLUS_MINUS"]:
            r[k.lower()] = g[k].sum()
        for k in ["bpm", "obpm", "dbpm"]:
            r[k] = wavg(g, k)
        r["team_w"], r["team_l"] = int(last.wins), int(last.games - last.wins)
        r["win_pct"] = wavg(g, "win_pct")
        r["team_net"] = wavg(g, "net")
        r["team_drtg_rel"] = wavg(g, "drtg") - lg_drtg
        rows.append(r)
    f = pd.DataFrame(rows)
    f["min_share"] = (f["min"] / (48 * f.team_games)).clip(upper=1)   # share of his team's minutes
    f["season"] = season
    gp = f.gp.clip(lower=1)
    for k in ["pts", "reb", "ast", "stl", "blk", "dreb", "tov"]:
        f[k + "_pg"] = f[k] / gp
    f["stocks_pg"] = f.stl_pg + f.blk_pg
    f["mpg"] = f["min"] / gp
    f["pm100"] = 100 * f.plus_minus / f.pposs.clip(lower=1)
    f["ts"] = f.pts / (2 * (f.fga + 0.44 * f.fta)).clip(lower=1)
    # wins above replacement over a full 82 games at his current rate and share of minutes
    # (basketball-reference's VORP x 2.7 wins, without the games-played factor)
    f["war"] = WINS_PER_POINT * (f.bpm - REPLACEMENT) * f.min_share
    f["dwar"] = WINS_PER_POINT * (f.dbpm - REPLACEMENT / 2) * f.min_share
    f["avail"] = f.gp / f.team_games
    if bench is not None:
        f["bench_gp"] = f.player_id.map(bench).fillna(0)
    names = lg.groupby("PLAYER_ID").PLAYER_NAME.last()
    f["name"] = f.player_id.map(names)
    return f


def frame():
    out, seen = [], veterans_before_first()
    for y in range(FIRST, LAST_PAST + 1):
        s = season_str(y)
        f = season_frame(s, logs(s), bench_games(s))
        # a rookie's first season with a game played (a year lost to injury after the draft does not count)
        f["rookie"] = ~f.player_id.isin(seen)
        seen |= set(f.player_id)
        try:
            v = voting(y + 1)
        except (OSError, SystemExit) as e:   # basketball-reference did not answer (requests' errors are OSErrors)
            if y != LAST_PAST:
                raise
            print(f"::warning::no award votes for {s} ({e}); the award model keeps its earlier fit")
            v = pd.DataFrame(columns=["award", "player", "share", "won"])
        f["voted"] = len(v) > 0
        f["key"] = f.name.map(norm_name)
        for award in AWARDS:
            va = v[v.award == award].copy()
            va["key"] = va.player.map(norm_name)
            f = f.merge(va[["key", "share", "won"]].rename(columns={"share": f"{award}_share", "won": f"{award}_won"}),
                        on="key", how="left")
            miss = set(va.key) - set(f.key)
            if miss:
                print(f"  {s} {award}: no box score match for {sorted(miss)}")
            f[f"{award}_share"] = f[f"{award}_share"].fillna(0.0)
            f[f"{award}_won"] = f[f"{award}_won"].fillna(False).astype(bool)
        out.append(f)
        print(s, len(f))
    df = pd.concat(out, ignore_index=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED / "award_players.csv", index=False)
    return df


# ------------------------------------------------------------------------ models
BOX = ["pts_pg_z", "reb_pg_z", "ast_pg_z", "stocks_pg_z"]
DEF_BOX = ["blk_pg_z", "stl_pg_z", "dreb_pg_z"]
FEATURES = {
    "mvp": ["war", "win_pct", "avail"] + BOX,
    "dpoy": ["dwar", "win_pct", "team_drtg_rel", "dpoy_share_prev"] + DEF_BOX,
    "roy": ["war", "win_pct", "avail"] + BOX,
    "smoy": ["war", "win_pct", "bench_frac", "min_share"] + BOX,
    "mip": ["war_chg", "pts_pg_chg", "pts_pg_up", "mpg_chg", "min_share", "win_pct", "mvp_ever", "lottery_soph"],
}
LABELS = {"war": "WAR", "win_pct": "Team win %", "avail": "Games available", "pts_pg_z": "Points (z)",
          "reb_pg_z": "Rebounds (z)", "ast_pg_z": "Assists (z)", "stocks_pg_z": "Steals + blocks (z)",
          "dwar": "Defensive WAR", "team_drtg_rel": "Team def. rating vs. league",
          "dpoy_share_prev": "Last season's DPOY share", "blk_pg_z": "Blocks (z)", "stl_pg_z": "Steals (z)",
          "dreb_pg_z": "Defensive rebounds (z)", "war_chg": "Change in WAR", "pts_pg_chg": "Change in points",
          "mpg_chg": "Change in minutes", "mvp_share_prev": "Last season's MVP share",
          "bench_frac": "Share of games off the bench", "min_share": "Share of team minutes",
          "pts_pg_up": "Points vs. best past season", "mvp_ever": "Ever had MVP votes",
          "lottery_soph": "Lottery pick in his second season"}
PREV_COLS = ["pts_pg", "mpg", "war", "bpm", "dbpm", "gp", "dpoy_share", "mvp_share",
             "pts_pg_best", "mvp_ever",   # these two: over his career through that season
             "lottery_rookie"]            # a lottery pick in his first season
PRIOR_MIN = 400      # minutes of weight on last season's BPM (steadies the early-season numbers)


def add_prev(f, prev):
    """Last season's numbers next to this season's: MIP changes and last year's DPOY vote."""
    pv = prev[["player_id"] + PREV_COLS].drop_duplicates("player_id").set_index("player_id")
    for c in PREV_COLS:
        f[c + "_prev"] = f.player_id.map(pv[c])
    f["dpoy_share_prev"] = f.dpoy_share_prev.fillna(0.0)
    f["mvp_share_prev"] = f.mvp_share_prev.fillna(0.0)
    # BPM blended with last season's (replacement level for newcomers), worth PRIOR_MIN minutes, so a
    # hot month does not read as an all-time season; WAR follows from the blended BPM
    w = f["min"] / (f["min"] + PRIOR_MIN)
    f["bpm"] = w * f.bpm + (1 - w) * f.bpm_prev.fillna(REPLACEMENT)
    f["dbpm"] = w * f.dbpm + (1 - w) * f.dbpm_prev.fillna(0.0)
    f["obpm"] = f.bpm - f.dbpm
    f["war"] = WINS_PER_POINT * (f.bpm - REPLACEMENT) * f.min_share
    f["dwar"] = WINS_PER_POINT * (f.dbpm - REPLACEMENT / 2) * f.min_share
    for c in ["pts_pg", "mpg", "war", "bpm"]:
        f[c + "_chg"] = f[c] - f[c + "_prev"]
    f["pts_pg_up"] = f.pts_pg - f.pts_pg_best_prev
    f["mvp_ever"] = f.mvp_ever_prev.fillna(0.0)
    f["lottery_soph"] = f.lottery_rookie_prev.fillna(0.0)
    if "bench_gp" in f:
        f["bench_frac"] = f.bench_gp / f.gp.clip(lower=1)
    return f


def add_career(df):
    """Each player's best points per game (20+ game seasons) and whether he has had MVP votes, through
    each season."""
    df = df.sort_values("season", kind="stable").copy()
    best = df.pts_pg.where(df.gp >= 20)
    df["pts_pg_best"] = best.groupby(df.player_id).cummax().groupby(df.player_id).ffill()
    df["mvp_ever"] = (df.mvp_share > 0).astype(float).groupby(df.player_id).cummax()
    return df


def lottery_picks():
    """Everyone drafted in the lottery since 1996: 13 picks, 14 once there were 30 teams (2004)."""
    out = set()
    for y in range(FIRST, LAST_PAST + 1):
        d = sdv_pull.read("draft", season_str(y))
        out |= set(d.person_id[d.overall_pick.between(1, 13 if y < 2004 else 14)].astype(int))
    return out


def counted_games(f):
    return f.g20 + np.minimum(f.g15, 2)


def pool(award, d, live=False):
    """Each award's candidates. From 2023-24 a player needs 65 counted games: the live ladder drops anyone
    who can no longer reach them; past seasons keep 62+ (the season-ending-injury exception)."""
    d = d[(d.mpg >= 12) & (d.avail >= 0.25)] if award == "roy" else d[(d.mpg >= 12) & (d.avail >= 0.5)]
    if award in RULE_AWARDS:
        rule = d.season.str[:4].astype(int) >= RULE_FROM
        left = (SEASON_GAMES - d.team_games).clip(lower=0)
        d = d[~rule | (counted_games(d) + left >= (MIN_GAMES if live else INJURY_GAMES))]
    if award == "roy":
        return d[d.rookie]
    if award == "smoy":
        return d[d.bench_gp > d.gp / 2]
    if award == "mip":   # no MIP winner since 1996-97 had MVP votes the season before
        return d[(d.gp_prev >= 20) & (d.mvp_share_prev == 0)]
    return d[d.mpg >= 20]


def prepare(award, d, live=False):
    d = pool(award, d, live).dropna(subset=[c for c in FEATURES[award] if not c.endswith("_z")]).copy()
    for c in [c[:-2] for c in FEATURES[award] if c.endswith("_z")]:
        g = d.groupby("season")[c]
        d[c + "_z"] = (d[c] - g.transform("mean")) / g.transform("std")
    return d


def ballot(award, season):
    """Points for each place on that season's ballot. Before 2002-03 only the MVP ballot had more than one name."""
    pts = np.zeros(5)
    k = BALLOT[award] if award == "mvp" or season_start(season) >= 2002 else [1]
    pts[:len(k)] = k
    return pts


# A voter naming players in turn with chances p is a race: player i finishes at a random (exponential) time
# with rate p_i, and places go in order of finish. Expected points then need one integral over time.
# MAX_GAP keeps a runaway favorite from pushing everyone else past the end of the time grid.
MAX_GAP = 18.0
RACE_T = np.exp(np.linspace(np.log(2e-3), np.log(2e10), 56))
RACE_DT = RACE_T * np.log(RACE_T[1] / RACE_T[0])


def ballot_share(s, pts):
    """Expected share of all ballot points for players with scores s (..., players); pts (..., places).
    Players with a score of -inf are padding."""
    s = np.asarray(s, float)
    p = np.where(np.isfinite(s), np.exp(np.maximum(s - s.max(-1, keepdims=True), -MAX_GAP)), 0.0)
    p /= p.sum(-1, keepdims=True)
    e = np.exp(-p[..., None, :] * RACE_T[:, None])     # chance he has not finished by each time
    n, places = p.shape[-1], pts.shape[-1]
    first = np.zeros(e.shape[:-1] + (n, places))       # chances that 0, 1, 2.. of the players before i have finished
    first[..., 0, 0] = 1.0
    for i in range(1, n):
        x, prev = e[..., i - 1, None], first[..., i - 1, :]
        first[..., i, :] = prev * x
        first[..., i, 1:] += prev[..., :-1] * (1 - x)
    rest = np.broadcast_to(np.asarray(pts, float)[..., None, :], e.shape[:-1] + (places,)).copy()
    q = np.zeros(p.shape)
    for i in range(n - 1, -1, -1):                     # rest: expected points given how many already finished
        x = e[..., i]
        q[..., i] = p[..., i] * (x * (first[..., i, :] * rest).sum(-1) @ RACE_DT)
        nxt = rest * x[..., None]
        nxt[..., :-1] += rest[..., 1:] * (1 - x[..., None])
        rest = nxt
    return q / q.sum(-1, keepdims=True)


def fit_softmax(X, y, seasons, w, l2):
    """Plain vote split, share ~ exp(score): the starting point for fit_ballot."""
    from scipy.optimize import minimize
    groups = [np.where(seasons == s)[0] for s in np.unique(seasons)]

    def nll(b):
        s = X @ b
        tot, grad = 0.0, np.zeros(len(b))
        for g in groups:
            e = np.exp(s[g] - s[g].max())
            p = e / e.sum()
            tot -= w[g[0]] * (y[g] * np.log(p + 1e-300)).sum()
            grad -= w[g[0]] * (X[g].T @ (y[g] - p))
        return tot + l2 * b @ b, grad + 2 * l2 * b
    return minimize(nll, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x


def fit_ballot(award, X, y, seasons, w, l2, start):
    """Weights whose expected ballot shares best match the vote shares y (cross-entropy, by season)."""
    from scipy.optimize import minimize
    score0, ss = X @ start, np.unique(seasons)
    rows = []
    for s in ss:    # the contenders and everyone with votes; the rest get next to nothing
        g = np.where(seasons == s)[0]
        g = g[np.argsort(-score0[g])]
        rows.append(np.r_[g[:CONTENDERS], [i for i in g[CONTENDERS:] if y[i] > 0]].astype(int))
    n = max(map(len, rows))
    idx = np.array([np.r_[r, np.full(n - len(r), -1)] for r in rows])
    real = idx >= 0
    Xs, ys = X[idx], np.where(real, y[idx], 0.0)
    ws, pts = np.array([w[r[0]] for r in rows]), np.array([ballot(award, s) for s in ss])
    step = 1e-4

    def loss(b):
        bs = np.vstack([b, b + step * np.eye(len(b))])           # b, then each weight nudged in turn
        s = np.where(real, np.einsum("snk,bk->bsn", Xs, bs), -np.inf)
        q = ballot_share(s, np.broadcast_to(pts, (len(bs),) + pts.shape))
        v = -(ws * (ys * np.log(q + 1e-12)).sum(-1)).sum(-1) + l2 * (bs ** 2).sum(-1)
        return v[0], (v[1:] - v[0]) / step
    return minimize(loss, start, jac=True, method="L-BFGS-B", options={"maxiter": 60, "ftol": 1e-7}).x


def train(award, d, start=None):
    """Standardization and weights from these seasons. start: weights to begin the search from."""
    d = d[d.groupby("season")[f"{award}_share"].transform("sum") > 0]
    X = d[FEATURES[award]].to_numpy(float)
    mu, sd = X.mean(0), X.std(0)
    y = (d[f"{award}_share"] / d.groupby("season")[f"{award}_share"].transform("sum")).to_numpy()
    yr = d.season.str[:4].astype(int)
    w = 0.5 ** ((yr.max() - yr) / HALF_LIFE).to_numpy()
    X, seasons = (X - mu) / sd, d.season.to_numpy()
    if start is None:
        start = fit_softmax(X, y, seasons, w, L2)
    b = fit_ballot(award, X, y, seasons, w, L2, np.asarray(start))
    return {"features": FEATURES[award], "mean": mu.tolist(), "sd": sd.tolist(), "coef": b.tolist()}


def score(model, d):
    """Each candidate's score (d: one season)."""
    X = (d[model["features"]].to_numpy(float) - np.array(model["mean"])) / np.array(model["sd"])
    return X @ np.array(model["coef"])


def project(s, award, season, games=SEASON_GAMES):
    """Projected share of the final ballot points and chance to win, from scores built after `games` games."""
    k_share, k_win = (np.interp(games, CONFIDENCE[:, 0], CONFIDENCE[:, i]) for i in (1, 2))
    s = np.asarray(s) - np.max(s)
    win = np.exp(k_win * s)
    return ballot_share(k_share * s, ballot(award, season)), win / win.sum()


def ladder_rows(award, d, s, season, games=SEASON_GAMES, actual=None):
    proj, win = project(s, award, season, games)
    d = d.assign(proj=proj, win=win)
    if actual is not None:
        d = d.assign(actual=actual)
    d = d.sort_values("proj", ascending=False).reset_index(drop=True)
    d["rank"] = np.arange(1, len(d) + 1)
    keep = d.head(LADDER)
    if actual is not None:   # the real winner and top vote-getters always appear
        keep = pd.concat([keep, d[(d[f"{award}_won"]) | (d.actual.rank(ascending=False) <= 5)]]).drop_duplicates("player_id")
    out = []
    for _, r in keep.iterrows():
        row = {"id": int(r.player_id), "name": r["name"], "team_id": int(r.team_id), "rank": int(r["rank"]),
               "rec": f"{int(r.team_w)}-{int(r.team_l)}", "gp": int(r.gp), "proj": round(float(r.proj), 4),
               "win": round(float(r.win), 4)}
        for k in ["mpg", "pts_pg", "reb_pg", "ast_pg", "stl_pg", "blk_pg", "dreb_pg", "stocks_pg", "ts", "bpm",
                  "dbpm", "war", "dwar", "team_drtg_rel", "win_pct"]:
            row[k] = round(float(r[k]), 3)
        if award == "mip":
            for k in ["pts_pg_chg", "mpg_chg", "war_chg", "pts_pg_prev", "pts_pg_up"]:
                row[k] = round(float(r[k]), 3)
        if award == "smoy":
            row["bench_gp"] = int(r.bench_gp)
        if award == "dpoy":
            row["dpoy_share_prev"] = round(float(r.dpoy_share_prev), 3)
        if actual is not None:
            row["actual"] = round(float(r.actual), 4)
            row["won"] = bool(r[f"{award}_won"])
        else:
            row["counted"] = int(counted_games(r))
            row["games_left"] = int(max(SEASON_GAMES - r.team_games, 0))
        out.append(row)
    return out


def team_names():
    h = json.loads((ROOT / "app" / "data" / "history.json").read_text(encoding="utf-8"))
    return {t["key"]: {"abbr": t["abbr"], "name": t["name"]} for t in h["teams"]}


def attach_teams(rows, season, names):
    for r in rows:
        t = names.get(f"{season}|{r['team_id']}", {})
        r["abbr"], r["team"] = t.get("abbr", ""), t.get("name", "")
    return rows


def fit():
    df = add_career(pd.read_csv(PROCESSED / "award_players.csv"))
    df["lottery_rookie"] = (df.rookie & df.player_id.isin(lottery_picks())).astype(float)
    prev = df.assign(season=df.season.map(lambda s: season_str(season_start(s) + 1)))
    parts = []
    for s, f in df.groupby("season"):
        parts.append(add_prev(f.copy(), prev[prev.season == s]))
    df = pd.concat(parts, ignore_index=True)
    last = df[df.season == df.season.max()]
    last[["player_id"] + PREV_COLS].to_csv(PREV_FILE, index=False)
    pd.Series(sorted(df.player_id.unique()), name="player_id").to_csv(VETERANS, index=False)
    if not df.voted.all():   # only last season's stats are new; run again once its votes can be read
        return
    names = team_names()
    models, past = {}, {}
    for award in AWARDS:
        d = prepare(award, df)
        models[award] = train(award, d)
        for s in sorted(d.season.unique()):
            m = train(award, d[d.season != s], models[award]["coef"])   # out of sample: this season's votes unseen
            te = d[d.season == s]
            # basketball-reference's share is points / maximum points; as a share of all ballot points:
            pts = ballot(award, s)
            actual = te[f"{award}_share"].to_numpy() * pts[0] / pts.sum()
            rows = attach_teams(ladder_rows(award, te, score(m, te), s, actual=actual), s, names)
            past.setdefault(s, {})[award] = rows
        done = [s for s in past if award in past[s]]
        hits = sum(next(r for r in past[s][award] if r["rank"] == 1)["won"] for s in done)
        print(f"{award}: picked the winner in {hits} of {len(done)} seasons")
    MODEL_FILE.write_text(json.dumps({"half_life": HALF_LIFE, "seasons": [df.season.min(), df.season.max()],
                                      "models": models, "labels": LABELS}, indent=1), encoding="utf-8")
    OUT_PAST.write_text(json.dumps(past, separators=(",", ":")), encoding="utf-8")


def bench_current(lg):
    """Games off the bench this season, from the box scores' starter flags (cdn.nba.com)."""
    from cdn_pull import fetch_box
    n = {}
    for gid in sorted(lg.GAME_ID.unique()):
        g = fetch_box(gid)
        if not g:
            continue
        for side in ("homeTeam", "awayTeam"):
            for pl in g[side]["players"]:
                if pl.get("played") == "1" and pl.get("starter") != "1":
                    n[pl["personId"]] = n.get(pl["personId"], 0) + 1
    return pd.Series(n, name="bench_gp")


def build():
    spec = json.loads(MODEL_FILE.read_text(encoding="utf-8"))
    lg = logs(CURRENT_SEASON)
    f = season_frame(CURRENT_SEASON, lg, bench_current(lg))
    f["rookie"] = ~f.player_id.isin(pd.read_csv(VETERANS).player_id)
    f = add_prev(f, pd.read_csv(PREV_FILE))
    names = team_names()
    # each award's fitted weights (per standard deviation of the input), for the page's methodology
    weights = {a: sorted(([LABELS[k], round(c, 3)] for k, c in zip(m["features"], m["coef"])), key=lambda x: -abs(x[1]))
               for a, m in spec["models"].items()}
    games = float(f.groupby("team_id").team_games.max().median())   # played by a typical team
    out = {"season": CURRENT_SEASON, "games": int(lg.GAME_ID.nunique()), "awards": {}, "weights": weights,
           "half_life": spec["half_life"], "fit_seasons": spec["seasons"]}
    for award in AWARDS:
        d = prepare(award, f, live=True)
        rows = ladder_rows(award, d, score(spec["models"][award], d), CURRENT_SEASON, games) if len(d) else []
        out["awards"][award] = attach_teams(rows, CURRENT_SEASON, names)
    OUT.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print("awards:", {a: r[0]["name"] for a, r in out["awards"].items() if r})


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "pull":
        pull()
    elif cmd == "frame":
        frame()
    elif cmd == "fit":
        fit()
    elif cmd == "build":
        build()
    else:
        print(__doc__)
