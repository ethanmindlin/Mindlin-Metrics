"""Past seasons' raw data from SportsDataverse's public files, so the yearly refit runs in the cloud.

stats.nba.com does not answer from cloud servers such as GitHub Actions. SportsDataverse
(github.com/sportsdataverse, CC BY 4.0) posts the same box scores, shots, season stats and rosters,
plus ESPN's closing spreads, as GitHub release files. This script turns them into the files
pull_data.py, history.py pull, awards.py pull and vegas.py would make on a PC:

  logs(season)      data/raw/team_logs/<season>_base.csv and _advanced.csv, player_logs/<season>_base.csv
  plogs(season)     data/raw/history/<season>_plogs.pkl (who played in each season since 1996-97)
  lines(seasons)    data/processed/lines.csv (closing spreads)
  history(season)   adds a finished season to site_data/history_*.csv and heights.csv

As in cdn_pull.py, possessions are a formula (POSS_COEF), not the NBA's play-by-play count.

Usage:
    python sdv_pull.py            # logs for every finished season the game model uses, and the lines
    python sdv_pull.py history 2025-26   # add a finished season to the History page's files
"""
import re
import sys

import numpy as np
import pandas as pd
import requests

import nba_rapm
from cdn_pull import POSS_COEF
from config import ALL_SEASONS, CURRENT_SEASON, PROCESSED, RAW, ROOT, season_start, season_str

BASE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
OUT = RAW / "sdv"
SITE = ROOT / "site_data"
FILES = {"player_logs": "nba_stats_player_game_logs/player_game_logs_{}.parquet",
         "player_box": "nba_stats_player_boxscores/player_boxscores_{}.parquet",
         "team_box": "nba_stats_team_boxscores/team_boxscores_{}.parquet",
         "team_stats": "nba_stats_team_season_stats/team_season_stats_{}.parquet",
         "shots": "nba_stats_shots/shots_{}.parquet",
         "rosters": "nba_stats_rosters/rosters_{}.parquet",
         "draft": "nba_stats_draft/draft_{}.parquet",      # the draft before the season
         "espn_pbp": "espn_nba_pbp/play_by_play_{}.parquet"}
FIRST = 1996
ESPN_ABBR = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}


def read(kind, season, columns=None):
    """One SportsDataverse file (cached) for a season like '2025-26'; their files use the end year."""
    path = OUT / f"{kind}_{season}.parquet"
    if not path.exists():
        r = requests.get(f"{BASE}/{FILES[kind].format(season_start(season) + 1)}", timeout=180)
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)
    return pd.read_parquet(path, columns=columns)


def mmss(s):
    """'45:15' -> 45.25"""
    x = s.fillna("0:0").replace("", "0:0").str.split(":", expand=True).astype(float)
    return x[0] + x[1] / 60


def player_games(season, kind="regular-season"):
    """Player game logs with stats.nba.com's column names, exact minutes and a starter flag."""
    p = read("player_logs", season)
    p = p[p.season_type == kind].drop_duplicates(["game_id", "player_id"])
    b = read("player_box", season, ["game_id", "team_id", "person_id", "minutes"])
    # each team's first five rows are its starters (true of every game since 2017-18, when they are also labelled)
    b = b.assign(exact=mmss(b.minutes), starter=b.groupby(["game_id", "team_id"]).cumcount() < 5)
    p = p.merge(b.rename(columns={"person_id": "player_id"})[["game_id", "player_id", "exact", "starter"]]
                .drop_duplicates(["game_id", "player_id"]), on=["game_id", "player_id"], how="left")
    p["min"] = p.exact.where(p.exact > 0, p["min"].astype(float))
    p["game_date"] = p.game_date.astype(str).str[:10] + "T00:00:00"
    p["season_year"] = season
    return p.drop(columns=["exact", "season", "season_type"]).rename(columns=str.upper)


def team_turnovers(season):
    """Turnovers charged to the team, not a player (shot clock, 5 and 8 seconds), per game and team. The box
    scores leave them out; with them the totals equal the NBA's."""
    start = season_start(season)
    nba_rapm.fetch(start, names=("pbp",))
    d = pd.read_parquet(nba_rapm.OUT / f"pbp_{start}.parquet", columns=["game_id", "person_id", "event_type"])
    d = d[(d.event_type == "turnover") & (d.person_id >= 1610612737)]   # the team's id stands in for the player's
    return d.groupby([d.game_id, d.person_id.astype("int64").rename("team_id")]).size()


def logs(season):
    """The three raw game-log files of one finished season."""
    p = player_games(season)
    t = read("team_box", season)
    t = t[t.game_id.isin(p.GAME_ID)].drop_duplicates(["game_id", "team_id"])
    who = p.drop_duplicates(["GAME_ID", "TEAM_ID"])[["GAME_ID", "TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME",
                                                      "GAME_DATE", "MATCHUP", "WL"]]
    names = {"field_goals_made": "FGM", "field_goals_attempted": "FGA", "three_pointers_made": "FG3M",
             "three_pointers_attempted": "FG3A", "free_throws_made": "FTM", "free_throws_attempted": "FTA",
             "rebounds_offensive": "OREB", "rebounds_defensive": "DREB", "rebounds_total": "REB",
             "assists": "AST", "steals": "STL", "blocks": "BLK", "turnovers": "TOV", "fouls_personal": "PF",
             "points": "PTS", "game_id": "GAME_ID", "team_id": "TEAM_ID"}
    t = t.assign(MIN=(mmss(t.minutes) / 5).round(1)).rename(columns=names)
    t = who.merge(t[[*names.values(), "MIN"]], on=["GAME_ID", "TEAM_ID"])
    t.insert(0, "SEASON_YEAR", season)
    extra = team_turnovers(season).reindex(pd.MultiIndex.from_frame(t[["GAME_ID", "TEAM_ID"]])).fillna(0)
    if not extra.sum():
        raise SystemExit(f"{season}: no team turnovers in the play-by-play")
    t["TOV"] = t.TOV + extra.to_numpy().astype(int)
    if (t.groupby("GAME_ID").size() != 2).any() or t.GAME_ID.nunique() != p.GAME_ID.nunique():
        raise SystemExit(f"{season}: some games are missing a team's box score")
    g = t.groupby("GAME_ID")
    t["PLUS_MINUS"] = 2 * t.PTS - g.PTS.transform("sum")
    est = t.FGA + t.TOV + 0.44 * t.FTA - t.OREB
    opp_est, opp_pts = est.groupby(t.GAME_ID).transform("sum") - est, t.PTS - t.PLUS_MINUS
    poss = sum(POSS_COEF[k] * g[k.upper()].transform("sum") for k in ("fga", "fta", "oreb", "tov"))
    adv = t[["SEASON_YEAR", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "MATCHUP", "WL", "MIN"]].assign(
        POSS=(poss + POSS_COEF["min"] * g.MIN.transform("first")).round(1),
        E_OFF_RATING=(100 * t.PTS / est).round(1), E_DEF_RATING=(100 * opp_pts / opp_est).round(1))
    for path, d in ((RAW / "team_logs" / f"{season}_base.csv", t), (RAW / "team_logs" / f"{season}_advanced.csv", adv),
                    (RAW / "player_logs" / f"{season}_base.csv", p.drop(columns="STARTER"))):
        path.parent.mkdir(parents=True, exist_ok=True)
        d.to_csv(path, index=False)
    print(f"  {season}: {t.GAME_ID.nunique()} games")


def plogs(season):
    path = RAW / "history" / f"{season}_plogs.pkl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        player_games(season)[["PLAYER_ID", "MIN"]].to_pickle(path)


def lines(seasons):
    """Closing spreads from ESPN's play-by-play files, matched on date and teams."""
    out = []
    for s in seasons:
        d = read("espn_pbp", s, ["game_id", "game_date", "home_team_abbrev", "away_team_abbrev", "home_team_spread",
                                 "game_spread_available"]).drop_duplicates("game_id")
        d = d[d.game_spread_available.astype(bool) & d.home_team_spread.notna()]
        d["date"] = pd.to_datetime(d.game_date.astype(str).str[:10])
        t = pd.read_csv(RAW / "team_logs" / f"{s}_base.csv", dtype={"GAME_ID": str})
        t["date"] = pd.to_datetime(t.GAME_DATE.str[:10])
        t["home"] = t.MATCHUP.str.contains("vs.")
        g = t[["GAME_ID", "date", "TEAM_ABBREVIATION", "TEAM_ID"]].merge(
            t[["GAME_ID", "TEAM_ABBREVIATION", "TEAM_ID", "home"]], on="GAME_ID", suffixes=("_a", "_h"))
        g = g[g.TEAM_ID_a != g.TEAM_ID_h]
        for c in ("home_team_abbrev", "away_team_abbrev"):
            d[c] = d[c].replace(ESPN_ABBR)
        m = d.merge(g, left_on=["date", "home_team_abbrev", "away_team_abbrev"],
                    right_on=["date", "TEAM_ABBREVIATION_h", "TEAM_ABBREVIATION_a"])
        # at neutral sites ESPN's home team may not be ours (features.py: the lower team id)
        neutral = ~m.GAME_ID.map(t.groupby("GAME_ID").home.any())
        flip = np.where(neutral & (m.TEAM_ID_h > m.TEAM_ID_a), -1, 1)
        out.append(pd.DataFrame({"game_id": m.GAME_ID.astype(int), "vegas_home_margin": m.home_team_spread * flip,
                                 "source": "espn"}))
        print(f"  {s}: closing lines for {len(m)} of {t.GAME_ID.nunique()} games")
    d = pd.concat(out).drop_duplicates("game_id")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    d.to_csv(PROCESSED / "lines.csv", index=False)
    return d


def height_inches(h):
    m = re.match(r"(\d+)-(\d+)", str(h))
    return 12 * int(m.group(1)) + int(m.group(2)) if m else np.nan


def history(season):
    """Add one finished season to the History page's tracked files."""
    import history as H
    H.CACHE.mkdir(parents=True, exist_ok=True)
    r = read("rosters", season)
    new = pd.DataFrame({"player_id": r.player_id, "inches": r.height.map(height_inches)}).dropna()
    have = pd.read_csv(H.HEIGHTS)
    new = new[~new.player_id.isin(have.player_id)].drop_duplicates("player_id")
    hts = pd.concat([have, new]).sort_values("player_id")
    hts.to_csv(H.HEIGHTS, index=False)

    s = read("shots", season)
    s = s[s.season_type_id.astype(str) == "2"]
    dist = np.hypot(s.x_legacy, s.y_legacy) / 10
    zone = np.select([s.shot_value == 3, dist <= 4], ["three", "rim"], "mid")
    z = pd.crosstab(s.team_id, zone, normalize="index")
    st = read("team_stats", season)
    st = st[st.season_type == "regular-season"]
    adv = st[(st.measure_type == "advanced") & (st.per_mode == "totals")].set_index("team_id")
    base = st[(st.measure_type == "base") & (st.per_mode == "totals")].set_index("team_id")
    abbr = player_games(season).drop_duplicates("TEAM_ID").set_index("TEAM_ID").TEAM_ABBREVIATION
    d = pd.DataFrame({"season": season, "abbr": abbr, "name": adv.team_name, "w": adv.w.astype(int), "l": adv.l.astype(int),
                      "rim": z.rim, "mid": z.mid, "three": z.three, "pace": adv.pace, "ast_pct": adv.ast_pct,
                      "height": H.minutes_height(H.season_minutes(season), hts), "ortg": adv.off_rating,
                      "drtg": adv.def_rating, "net": adv.net_rating, "efg": adv.efg_pct, "tov_pct": adv.tm_tov_pct,
                      "oreb_pct": adv.oreb_pct, "ft_rate": base.fta / base.fga})
    d = d.rename_axis("team_id").reset_index()
    d[H.RAW_COLS] = d[H.RAW_COLS].astype(float).round(5)

    # playoff rounds and champion, by history.playoff_runs from the playoff game logs
    po = player_games(season, "playoffs").drop_duplicates(["GAME_ID", "TEAM_ID"])
    if len(po):
        po[["TEAM_ID", "GAME_ID", "GAME_DATE", "WL"]].to_pickle(H.CACHE / f"{season}_po.pkl")
        runs = H.playoff_runs(season)
        if runs.champion.sum() != 1:
            raise SystemExit(f"{season}: no single champion in the playoff logs")
    else:
        raise SystemExit(f"{season}: no playoff games posted")
    for path, add in ((H.PAST, d), (H.ROSTERS, H.roster(season)), (H.PLAYOFFS, runs)):
        old = pd.read_csv(path)
        pd.concat([old[old.season != season], add[old.columns]]).to_csv(path, index=False)
    print(f"  history: added {season} ({len(d)} teams, {len(new)} new heights)")


def main():
    past = [s for s in ALL_SEASONS if s != CURRENT_SEASON]
    for s in past:
        logs(s)
    for y in range(FIRST, season_start(CURRENT_SEASON)):
        plogs(season_str(y))
    lines(past)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "history":
        history(sys.argv[2])
    else:
        main()
