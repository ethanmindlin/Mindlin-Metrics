"""Rebuild the current season's raw game logs from the NBA's live box scores (cdn.nba.com).

stats.nba.com does not answer from cloud servers such as GitHub Actions, but the box scores
behind nba.com's game pages do. This script turns them into the same files pull_data.py
writes, so site_build.py runs unchanged in the cloud:

  data/raw/team_logs/<season>_base.csv      team box score per game
  data/raw/team_logs/<season>_advanced.csv  POSS, E_OFF_RATING, E_DEF_RATING
  data/raw/player_logs/<season>_base.csv    every player who played

Differences from stats.nba.com:
  - E_OFF_RATING / E_DEF_RATING use the NBA's own estimate, 100 x points / (FGA + TOV +
    0.44 x FTA - OREB), and match stats.nba.com exactly.
  - POSS on stats.nba.com is counted from play-by-play; here it is a formula fit on 2022-23 to
    2026-27 (error about 1.5 possessions a game, no bias), the same for both teams.

The schedule (site_data/schedule.csv) is refreshed from cdn.nba.com too, so moved games,
NBA Cup matchups and TV changes arrive without stats.nba.com; finished games get their score.

Box scores are cached under data/raw/cdn_box/<season>/ (kept between cloud runs by the
workflow's cache), so a run only fetches games that finished since the last one.

Usage:
    python cdn_pull.py
"""
import json
import re
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from config import CURRENT_SEASON, RAW, ROOT

SITE = ROOT / "site_data"
SCHEDULE = SITE / "schedule.csv"
BOX = RAW / "cdn_box" / CURRENT_SEASON
ET = ZoneInfo("America/New_York")
SCHEDULE_URL = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json"
# possessions per team from both teams' totals (see the module docstring)
POSS_COEF = {"fga": 0.469, "fta": 0.2101, "oreb": -0.4945, "tov": 0.4649, "min": 0.1036}

def minutes(iso):
    """'PT32M57.00S' -> 32.95"""
    m = re.match(r"PT(\d+)M([\d.]+)S", iso or "")
    return int(m.group(1)) + float(m.group(2)) / 60 if m else 0.0


def fetch_box(game_id):
    """Final box score (cached), or None if the game has not finished."""
    from nba_api.live.nba.endpoints import boxscore
    path = BOX / f"{game_id}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    for attempt in range(3):
        try:
            game = boxscore.BoxScore(game_id, timeout=30).get_dict()["game"]
            break
        except Exception as e:  # noqa: BLE001  not posted yet, or a network hiccup
            if attempt == 2:
                print(f"  {game_id}: no box score ({type(e).__name__})")
                return None
            time.sleep(3 * (attempt + 1))
    time.sleep(0.3)
    if game.get("gameStatus") != 3:
        return None
    BOX.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(game), encoding="utf-8")
    return game


STAT_MAP = {"FGM": "fieldGoalsMade", "FGA": "fieldGoalsAttempted", "FG3M": "threePointersMade",
            "FG3A": "threePointersAttempted", "FTM": "freeThrowsMade", "FTA": "freeThrowsAttempted",
            "OREB": "reboundsOffensive", "DREB": "reboundsDefensive", "AST": "assists",
            "STL": "steals", "BLK": "blocks", "PF": "foulsPersonal", "PTS": "points"}


_NAMES = None


def player_name(pid, fallback):
    """stats.nba.com spelling (nba_api's bundled player list), so names match the other files
    and the injury report; the box score's own spelling otherwise ('Nikola Jokic' vs 'Jokić')."""
    global _NAMES
    if _NAMES is None:
        from nba_api.stats.static import players
        _NAMES = {p["id"]: p["full_name"] for p in players.get_players()}
    return _NAMES.get(pid, fallback)


def game_rows(game, date, neutral):
    """Team-base, team-advanced and player rows for one finished game."""
    home, away = game["homeTeam"], game["awayTeam"]
    day = f"{date}T00:00:00"
    teams, adv, players = [], [], []
    tot = {}
    for side, t, o in (("home", home, away), ("away", away, home)):
        s = t["statistics"]
        row = {"SEASON_YEAR": CURRENT_SEASON, "TEAM_ID": t["teamId"], "TEAM_ABBREVIATION": t["teamTricode"],
               "TEAM_NAME": f"{t['teamCity']} {t['teamName']}", "GAME_ID": game["gameId"], "GAME_DATE": day,
               "MATCHUP": (f"{t['teamTricode']} @ {o['teamTricode']}" if neutral or side == "away"
                           else f"{t['teamTricode']} vs. {o['teamTricode']}"),
               "WL": "W" if t["score"] > o["score"] else "L",
               "MIN": round(minutes(s["minutes"]) / 5, 1),
               **{k: s[v] for k, v in STAT_MAP.items()},
               "TOV": s["turnoversTotal"], "REB": s["reboundsOffensive"] + s["reboundsDefensive"],
               "PLUS_MINUS": t["score"] - o["score"]}
        teams.append(row)
        for p in t["players"]:
            st = p["statistics"]
            mins = minutes(st.get("minutes"))
            if p.get("played") != "1" or mins <= 0:
                continue
            players.append({
                "SEASON_YEAR": CURRENT_SEASON, "PLAYER_ID": p["personId"], "PLAYER_NAME": player_name(p["personId"], p["name"]),
                "TEAM_ID": t["teamId"], "TEAM_ABBREVIATION": t["teamTricode"], "GAME_ID": game["gameId"],
                "GAME_DATE": day, "MATCHUP": row["MATCHUP"], "WL": row["WL"], "MIN": round(mins, 2),
                **{k: st[v] for k, v in STAT_MAP.items()}, "TOV": st["turnovers"],
                "REB": st["reboundsOffensive"] + st["reboundsDefensive"],
                "PLUS_MINUS": st.get("plusMinusPoints", 0.0)})
        for k in ("FGA", "FTA", "OREB", "TOV"):
            tot[k] = tot.get(k, 0) + row[k]
    game_min = teams[0]["MIN"]
    poss = (POSS_COEF["fga"] * tot["FGA"] + POSS_COEF["fta"] * tot["FTA"] + POSS_COEF["oreb"] * tot["OREB"]
            + POSS_COEF["tov"] * tot["TOV"] + POSS_COEF["min"] * game_min)
    est = [r["FGA"] + r["TOV"] + 0.44 * r["FTA"] - r["OREB"] for r in teams]
    for i, r in enumerate(teams):
        adv.append({"SEASON_YEAR": CURRENT_SEASON, "TEAM_ID": r["TEAM_ID"], "TEAM_ABBREVIATION": r["TEAM_ABBREVIATION"],
                    "GAME_ID": r["GAME_ID"], "GAME_DATE": day, "MATCHUP": r["MATCHUP"], "WL": r["WL"],
                    "MIN": r["MIN"], "POSS": round(poss, 1),
                    "E_OFF_RATING": round(100 * r["PTS"] / est[i], 1),
                    "E_DEF_RATING": round(100 * teams[1 - i]["PTS"] / est[1 - i], 1)})
    return teams, adv, players


def league_schedule():
    """(season, regular-season schedule, teams) as the NBA posts them now, in schedule.csv's columns."""
    from nba_api.library.http import STATS_HEADERS
    r = requests.get(SCHEDULE_URL, timeout=60, headers={"User-Agent": STATS_HEADERS["User-Agent"],
                                                        "Referer": "https://www.nba.com/"})
    r.raise_for_status()
    league = r.json()["leagueSchedule"]
    rows, teams = [], {}
    for day in league["gameDates"]:
        for g in day["games"]:
            h, a = g["homeTeam"], g["awayTeam"]
            if g["gameId"][2] != "2" or not h["teamId"] or not a["teamId"]:   # matchup not set yet
                continue
            tv = (g.get("broadcasters") or {}).get("nationalBroadcasters") or \
                 (g.get("broadcasters") or {}).get("nationalTvBroadcasters") or []
            rows.append({"game_id": g["gameId"], "date": g["gameDateEst"][:10],
                         "tip_et": g["gameDateTimeEst"][:16].replace("T", " "), "tip_utc": g["gameDateTimeUTC"],
                         "status": int(g["gameStatus"]), "neutral": int(bool(g.get("isNeutral"))),
                         "home_id": h["teamId"], "away_id": a["teamId"],
                         "home_score": h.get("score") or 0, "away_score": a.get("score") or 0,
                         "arena": g.get("arenaName"), "city": f"{g.get('arenaCity')}, {g.get('arenaState') or ''}",
                         "tv": tv[0].get("broadcasterDisplay", "") if tv else ""})
            for t in (h, a):
                teams.setdefault(t["teamId"], {"team_id": t["teamId"], "abbr": t["teamTricode"],
                                               "city": t["teamCity"], "name": t["teamName"]})
    return league["seasonYear"], pd.DataFrame(rows).drop_duplicates("game_id"), pd.DataFrame(teams.values())


def refresh_schedule():
    """The posted schedule in place of the saved one; the saved one stays if anything looks off."""
    old = pd.read_csv(SCHEDULE, dtype={"game_id": str})
    try:
        season, new, _ = league_schedule()
    except Exception as e:  # noqa: BLE001
        print(f"schedule not refreshed: {type(e).__name__}: {e}")
        return old
    if season != CURRENT_SEASON or len(new) < 0.98 * len(old):
        print(f"schedule not refreshed: posted one has {len(new)} games of {season}")
        return old
    m = old.merge(new, on="game_id", suffixes=("", "_new"))
    moved = (m.tip_utc != m.tip_utc_new) | (m.home_id != m.home_id_new) | (m.away_id != m.away_id_new)
    print(f"schedule: {len(new)} games ({len(set(new.game_id) - set(old.game_id))} new, "
          f"{len(set(old.game_id) - set(new.game_id))} dropped, {moved.sum()} moved, "
          f"{(m.tv.fillna('') != m.tv_new).sum()} TV changes, {(m.neutral != m.neutral_new).sum()} neutral changes)")
    return new[old.columns]


def main():
    sched = refresh_schedule()
    today = datetime.now(ET).date().isoformat()
    todo = sched[sched.date <= today]
    teams, adv, players = [], [], []
    for r in todo.itertuples():
        game = fetch_box(r.game_id)
        if game is None:
            continue
        t, a, p = game_rows(game, r.date, int(r.neutral))
        teams += t
        adv += a
        players += p
        i = sched.index[sched.game_id == r.game_id][0]
        sched.loc[i, ["status", "home_score", "away_score"]] = (3, game["homeTeam"]["score"], game["awayTeam"]["score"])
    if not teams:
        raise SystemExit("no finished games found")
    for path, rows in ((RAW / "team_logs" / f"{CURRENT_SEASON}_base.csv", teams),
                       (RAW / "team_logs" / f"{CURRENT_SEASON}_advanced.csv", adv),
                       (RAW / "player_logs" / f"{CURRENT_SEASON}_base.csv", players)):
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(path, index=False)
    sched.to_csv(SCHEDULE, index=False)
    print(f"{len(teams) // 2} finished games, {len(players)} player rows, through "
          f"{max(t['GAME_DATE'] for t in teams)[:10]}")


if __name__ == "__main__":
    main()
