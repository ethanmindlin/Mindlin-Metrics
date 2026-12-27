"""Daily: build the current season's model inputs for the website -> site_data/state.json.

Needs the current season's raw data (pull_data.py --seasons <current> --refresh-current)
and site_data/priors.json + model.json (features.py and site_model.py).

For every regular-season game this season (played and scheduled) it stores
  base     my line without the roster term (all other stage-1 features x coefficients)
  players  per side: id, name, value (per-100 BPM estimate), mpg, and for played games
           whether he played; the site recomputes the roster term from whoever is checked
Played games use the same pre-game features as the backtest. Scheduled games use each
team's state after its last game (placeholder games, see features._add_synthetic) plus
the schedule (home court, back-to-backs).

Usage:
    python site_build.py              # home PC, after pull_data.py
    python site_build.py --no-stats   # cloud, after cdn_pull.py
"""
import json
import sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests

import nba_player_history
import nba_rapm
import nba_talent
from config import CURRENT_SEASON, RAW, REQUEST_SLEEP, ROOT, season_start, season_str
from features import REPLACEMENT, SYNTHETIC_PREFIX, current_state, load_priors, load_shots, to_game_rows

SITE = ROOT / "site_data"
ET = ZoneInfo("America/New_York")
SCHEDULE = ROOT / "site_data" / "schedule.csv"   # tracked, so the cloud has it (cdn_pull.py updates scores)


def fetch_schedule(use_stats=True):
    from nba_api.stats.endpoints import scheduleleaguev2
    import time
    for attempt in range(4 if use_stats else 0):
        try:
            s = scheduleleaguev2.ScheduleLeagueV2(league_id="00", season=CURRENT_SEASON, timeout=60).get_data_frames()[0]
            break
        except Exception as e:  # noqa: BLE001
            print(f"  schedule attempt {attempt + 1} failed: {type(e).__name__}")
            time.sleep(REQUEST_SLEEP * 5 * (attempt + 1))
    else:
        if SCHEDULE.exists():
            print("  using cached schedule")
            return pd.read_csv(SCHEDULE, dtype={"game_id": str})
        raise RuntimeError("could not fetch the schedule")
    s = s[s.gameId.str[2] == "2"]
    tv = s.get("nationalBroadcasters_0_broadcasterDisplay", pd.Series("", index=s.index)).fillna("")
    out = pd.DataFrame({
        "game_id": s.gameId, "date": s.gameDateEst.str[:10],
        "tip_et": s.gameDateTimeEst.str[:16].str.replace("T", " "),
        "tip_utc": s.gameDateTimeUTC, "status": s.gameStatus.astype(int),
        "neutral": s.isNeutral.astype(str).str.lower().eq("true").astype(int),
        "home_id": s.homeTeam_teamId.astype(int), "away_id": s.awayTeam_teamId.astype(int),
        "home_score": s.homeTeam_score, "away_score": s.awayTeam_score,
        "arena": s.arenaName, "city": s.arenaCity + ", " + s.arenaState.fillna(""), "tv": tv,
    })
    teams = pd.concat([
        s[["homeTeam_teamId", "homeTeam_teamTricode", "homeTeam_teamCity", "homeTeam_teamName"]].set_axis(
            ["team_id", "abbr", "city", "name"], axis=1),
        s[["awayTeam_teamId", "awayTeam_teamTricode", "awayTeam_teamCity", "awayTeam_teamName"]].set_axis(
            ["team_id", "abbr", "city", "name"], axis=1)]).drop_duplicates("team_id")
    SCHEDULE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(SCHEDULE, index=False)
    teams.to_csv(SCHEDULE.with_name("teams.csv"), index=False)
    return out


def base_line(X, coef):
    """Stage-1 prediction without the roster term."""
    return sum(coef[f] * X[f].astype(float) for f in coef if f != "rvor_edge")


def player_entry(r, names):
    return {"id": int(r.player_id), "name": names.get(int(r.player_id), str(r.player_id)),
            "value": round(float(r.value), 2), "mpg": round(float(r.mpg), 1)}


def current_entry(r, names):
    """A player on a team's current list: also games played for the team this season, his last
    game, and whether he has played within the recent window (False = long absence)."""
    return {**player_entry(r, names), "gp": int(r.c_games), "last": str(pd.Timestamp(r.last_date).date()),
            "recent": bool(r.recent)}


def write_threes(p, names):
    """app/data/threes.json: each player's 3P% this season against what his shots were expected to
    make (the pre-game expected 3P% the model uses), and his expected 3P% now."""
    p = p.sort_values("date")
    g = p.groupby("player_id")
    d = pd.DataFrame({"fg3m": g.fg3m.sum(), "fg3a": g.fg3a.sum(), "x3pm": g.x3pm.sum(),
                      "x3p_now": g.x3p_now.last(), "team_id": g.team_id.last(), "games": g.size()})
    d["qsum"] = g.qsum.sum()
    d["skill"] = g.x3_skill.last()
    d = d[d.fg3a > 0]
    # shot detail: this season (nba_threes.py) and his past seasons (features.write_shot_profiles)
    shots = load_shots(CURRENT_SEASON)
    if shots is not None:
        sh = shots[shots.distance < 35].groupby("player_id")
        detail = pd.DataFrame({"dist": sh.distance.mean(), "corner": sh.corner.mean(),
                               "pullup": sh.pullup.mean(), "n": sh.size()})
    else:
        detail = pd.DataFrame(columns=["dist", "corner", "pullup", "n"])
    prof_path = SITE / "shot_profiles.json"
    past = json.loads(prof_path.read_text()) if prof_path.exists() else {}

    def shot(pid):
        cur = detail.loc[pid] if pid in detail.index else None
        before = past.get(str(int(pid)))
        out = {}
        if cur is not None:
            out.update(dist=round(float(cur.dist), 1), corner=round(float(cur.corner), 3),
                       pullup=round(float(cur.pullup), 3), shots=int(cur.n))
        if before:
            out.update(past_dist=before["dist"], past_corner=before["corner"], past_pullup=before["pullup"],
                       past_shots=before["n"])
        return out
    rows = [{"id": int(pid), "name": names.get(pid, str(pid)), "team_id": int(r.team_id),
             "games": int(r.games), "fg3a": int(r.fg3a), "fg3m": int(r.fg3m),
             "pct": round(r.fg3m / r.fg3a, 4), "xpct": round(r.x3pm / r.fg3a, 4),
             "diff": round((r.fg3m - r.x3pm) / r.fg3a, 4), "above": round(float(r.fg3m - r.x3pm), 1),
             "now": round(float(r.x3p_now), 4),
             # league make rate for his mix of threes (last season's league 3P% where no shot detail)
             "quality": round(float(r.qsum / r.fg3a), 4), "skill": round(float(r.skill), 4),
             **shot(pid)} for pid, r in d.iterrows()]
    better_talent(rows)
    out = ROOT / "app" / "data" / "threes.json"
    out.write_text(json.dumps({"season": CURRENT_SEASON, "players": rows}, separators=(",", ":")),
                   encoding="utf-8")


def better_talent(rows):
    """Replace the game model's expected 3P% and talent (features.py) in rows with nba_talent.py's. Its
    play-by-play can run a game behind the box scores, so its per-shot rates are applied to every attempt."""
    try:
        d = nba_talent.season_talent(season_start(CURRENT_SEASON))
    except requests.RequestException as e:
        print(f"  3P talent: play-by-play not available ({type(e).__name__})")
        d = None
    if d is None:
        print("  3P talent: using the game model's version")
        return
    for r in rows:
        if r["id"] not in d.index:
            continue
        t = d.loc[r["id"]]
        r["skill"] = round(float(t.talent), 4)
        if pd.notna(t.x):
            above = r["fg3m"] - t.x * r["fg3a"]
            r.update(xpct=round(float(t.x), 4), diff=round(float(above / r["fg3a"]), 4), above=round(float(above), 1),
                     now=round(float(t.now), 4), quality=round(float(t.quality), 4))


def rapm_spans(rows):
    """Add each player's offense and defense RAPM (nba_rapm.leaders) to rows, as r["spans"]: "season" for this
    season, "three" for this season and the two before it."""
    for span, back in (("season", 0), ("three", 2)):
        try:
            d = nba_rapm.leaders(season_start(CURRENT_SEASON), back)
        except requests.RequestException as e:
            print(f"  RAPM {span}: files not available ({type(e).__name__})")
            d = None
        if d is None:
            continue
        for r in rows:
            if r["id"] in d.index:
                t = d.loc[r["id"]]
                r.setdefault("spans", {})[span] = {
                    "games": int(t.games), "poss": int(round(t.poss)), "off": round(float(t.off), 2),
                    "def": round(float(t["def"]), 2), "rapm": round(float(t.rapm), 2),
                    "box": round(float(t.box_off + t.box_def), 2),
                    "adj": round(float(t.rapm - t.box_off - t.box_def), 2)}


def model_sides(rows):
    """Split each player's model value (r["rapm"]) into offense and defense: nba_rapm.leaders over the same seasons rates the
    sides separately, and what its total misses of the model value (0.95 correlation) is shared evenly, so the two add up to it."""
    try:
        d = nba_rapm.leaders(season_start(CURRENT_SEASON), nba_rapm.SEASONS_BACK)
    except requests.RequestException as e:
        print(f"  RAPM model value, offense and defense: files not available ({type(e).__name__})")
        return
    if d is None:
        return
    for r in rows:
        if r["id"] in d.index:
            t = d.loc[r["id"]]
            r["off"] = round(float(t.off + (r["rapm"] - t.rapm) / 2), 2)
            r["def"] = round(r["rapm"] - r["off"], 2)


def box_scores(rows):
    """Add each player's regular-season box-score totals to rows, as r["stats"]: this season, and the three his "three" RAPM covers."""
    H, start = nba_player_history, season_start(CURRENT_SEASON)
    now = H.totals(pd.read_csv(RAW / "player_logs" / f"{CURRENT_SEASON}_base.csv", dtype={"GAME_ID": str}).rename(columns=str.lower))
    try:
        H.add_box()      # past seasons without box scores
        before = [H.season_totals(season_str(y)) for y in (start - 2, start - 1)]
    except requests.RequestException as e:
        print(f"  past box scores: files not available ({type(e).__name__})")
        before = None
    for r in rows:
        r["stats"] = {"season": H.combined(r["id"], [now])}
        if before is not None:
            r["stats"]["three"] = H.combined(r["id"], [*before, now])


def write_rapm(cs, p, names, through):
    """app/data/rapm.json: every player's RAPM (the value the model uses), the box-score value it
    starts from, and his impact: points a game over a replacement player in his minutes, which is
    what he adds to roster strength. cs has one row per player, on his current team."""
    season = p.groupby("player_id").agg(games=("game_id", "size"), minutes=("min", "sum"))
    rows = [{"id": int(r.player_id), "name": names.get(r.player_id, str(r.player_id)), "team_id": int(r.team_id),
             "games": int(season.games[r.player_id]), "min": round(float(season.minutes[r.player_id])),
             "mpg": round(float(r.mpg), 1), "rapm": round(float(r.value), 2), "box": round(float(r.box), 2),
             "adj": round(float(r.value - r.box), 2),
             "impact": round(float((r.value - REPLACEMENT) * r.mpg / 48), 2)} for r in cs.itertuples()]
    rapm_spans(rows)
    model_sides(rows)
    box_scores(rows)
    out = ROOT / "app" / "data" / "rapm.json"
    out.write_text(json.dumps({"season": CURRENT_SEASON, "through": str(through), "stats": nba_player_history.STATS, "players": rows},
                              separators=(",", ":")), encoding="utf-8")


def main():
    model = json.loads((SITE / "model.json").read_text())
    coef = model["stage1"]["coef"]
    no_stats = "--no-stats" in sys.argv   # cloud: stats.nba.com is unreachable, use cdn_pull.py output
    sched = fetch_schedule(use_stats=not no_stats)

    today = datetime.now(ET).date()
    logs = pd.read_csv(RAW / "team_logs" / f"{CURRENT_SEASON}_base.csv", usecols=["GAME_DATE"])
    last_logged = pd.to_datetime(logs.GAME_DATE.str[:10]).max().date()
    synthetic = max(today, last_logged + timedelta(days=1))
    tt, snap, p, _ = current_state(synthetic)
    real = ~tt.game_id.str.startswith(SYNTHETIC_PREFIX)
    names = p.drop_duplicates("player_id").set_index("player_id").player_name.to_dict()
    player_prior = load_priors()[2]

    # ---- played games: the backtest's own features
    g = to_game_rows(tt[real], CURRENT_SEASON)
    g["base"] = base_line(g, coef)
    played_base = g.set_index("game_id").base
    played_vol = g.set_index("game_id").threes - g.threes.mean()   # 3-point shares against the league (site_model.py)

    # players of played games: everyone who played, plus recent rotation players who sat
    s = snap[snap.game_id.isin(g.game_id)]
    pl = p[["game_id", "team_id", "player_id"]].merge(
        s[["game_id", "team_id", "player_id", "value", "mpg"]], how="left")
    pl["value"] = pl.value.fillna(pl.player_id.map(player_prior).fillna(REPLACEMENT))
    pl["mpg"] = pl.mpg.fillna(15.0)
    pl["played"] = True
    sat = s[s.in_pool & ~s.played][["game_id", "team_id", "player_id", "value", "mpg"]].assign(played=False)
    pl = pd.concat([pl, sat], ignore_index=True)
    played_players = {k: sorted(({**player_entry(r, names), "played": bool(r.played)}
                                 for r in grp.itertuples()), key=lambda d: -d["mpg"])
                      for k, grp in pl.groupby(["game_id", "team_id"])}

    # ---- season ratings with 3-point luck taken out (features.py, X3_*), per 100 possessions
    sums = tt[real].groupby("team_id")[["pts", "opp_pts", "pts_x", "opp_pts_x", "poss_avg"]].sum()
    season_x = pd.DataFrame({"ortg": 100 * sums.pts_x / sums.poss_avg,
                             "drtg": 100 * sums.opp_pts_x / sums.poss_avg})
    season_x["net"] = season_x.ortg - season_x.drtg
    season_x["luck"] = 100 * (sums.pts - sums.opp_pts) / sums.poss_avg - season_x.net
    write_threes(p, names)

    # ---- each team's current state (placeholder rows)
    cur = tt[~real].set_index("team_id")
    cur["vol"] = cur.r3_dc + cur.d_r3_dc - (cur.r3_dc + cur.d_r3_dc).mean()
    cur["net"] = cur.xoff_dc - cur.xdef_dc  # 3P luck-adjusted (features.py, X3_*)
    # everyone whose latest team is this one: the recent rotation plus long absences (e.g. injured
    # since October), flagged so the site can leave them out by default until they return
    cs = snap[snap.game_id.str.startswith(SYNTHETIC_PREFIX) & (snap.cur_team == snap.team_id)]
    healthy = {tid: sorted((current_entry(r, names) for r in grp.itertuples()),
                           key=lambda d: (not d["recent"], -d["mpg"]))
               for tid, grp in cs.groupby("team_id")}
    write_rapm(cs, p, names, last_logged)

    # ---- every scheduled game
    sched = sched.sort_values("tip_utc").reset_index(drop=True)
    sched["date_ts"] = pd.to_datetime(sched.date)
    long = pd.concat([sched[["game_id", "date_ts", "home_id"]].rename(columns={"home_id": "team_id"}),
                      sched[["game_id", "date_ts", "away_id"]].rename(columns={"away_id": "team_id"})])
    long = long.sort_values(["team_id", "date_ts"])
    long["b2b"] = (long.date_ts - long.groupby("team_id").date_ts.shift(1)).dt.days.eq(1).astype(int)
    b2b = long.set_index(["game_id", "team_id"]).b2b

    # records entering each game, from results so far
    res = tt[real & (tt.home == 1)][["game_id", "team_id", "opp_team_id", "margin"]]
    res = pd.concat([res.assign(win=res.margin > 0, loc="home"),
                     res.rename(columns={"team_id": "opp_team_id", "opp_team_id": "team_id"})
                        .assign(win=res.margin < 0, loc="away")])
    result_by = res.set_index(["game_id", "team_id"])

    def record_before(team_id, before_ts, loc):
        r = res[(res.team_id == team_id) & (res.game_id.map(sched.set_index("game_id").date_ts) < before_ts)]
        rl = r[r["loc"] == loc]
        return [int(r.win.sum()), int((~r.win).sum()), int(rl.win.sum()), int((~rl.win).sum())]

    games = []
    for r in sched.itertuples():
        played = r.game_id in played_base.index
        entry = {"game_id": r.game_id, "date": r.date, "tip_et": r.tip_et, "tip_utc": r.tip_utc,
                 "status": int(r.status), "neutral": int(r.neutral), "home_id": int(r.home_id),
                 "away_id": int(r.away_id), "arena": r.arena, "city": r.city,
                 "tv": r.tv if isinstance(r.tv, str) else "", "played": played}
        if played:
            entry["base"] = round(float(played_base[r.game_id]), 4)
            entry["vol"] = round(float(played_vol[r.game_id]), 3)
            entry["home_score"] = int(r.home_score)
            entry["away_score"] = int(r.away_score)
            entry["players"] = {side: played_players.get((r.game_id, getattr(r, f"{side}_id")), [])
                                for side in ("home", "away")}
        else:
            h, a = cur.loc[r.home_id], cur.loc[r.away_id]
            x = {"net_edge_dc": h.net - a.net, "home_court": 1 - r.neutral, "no_fans": 0,
                 "b2b_diff": b2b.get((r.game_id, r.home_id), 0) - b2b.get((r.game_id, r.away_id), 0),
                 "sos_diff": h.sos - a.sos, "momentum_diff": h.momentum - a.momentum,
                 **{f"{f}_diff": h[f] - a[f] for f in ("eliminated", "tank", "race", "secure")}}
            entry["base"] = round(float(sum(coef[f] * x[f] for f in x)), 4)
            entry["vol"] = round(float(h.vol + a.vol), 3)
            entry["players"] = None  # each team's current roster: teams[<id>]["players"]
        entry["home_record"] = record_before(r.home_id, r.date_ts, "home")
        entry["away_record"] = record_before(r.away_id, r.date_ts, "away")
        games.append(entry)

    # ---- power-ranking inputs: every non-roster term against a league-average team, neutral court
    comp = pd.DataFrame({
        "net_edge_dc": cur.net, "sos_diff": cur.sos, "momentum_diff": cur.momentum})
    comp = comp - comp.mean()
    teams_csv = pd.read_csv(SCHEDULE.with_name("teams.csv")).set_index("team_id")
    teams = {}
    for tid in cur.index:
        w, l, hw, hl = record_before(tid, pd.Timestamp("2100-01-01"), "home")
        _, _, aw, al = record_before(tid, pd.Timestamp("2100-01-01"), "away")
        teams[str(tid)] = {
            "abbr": teams_csv.loc[tid, "abbr"], "city": teams_csv.loc[tid, "city"],
            "name": teams_csv.loc[tid, "name"], "record": [w, l], "home": [hw, hl], "away": [aw, al],
            "rank_base": round(float(sum(coef[f] * comp.loc[tid, f] for f in comp.columns)), 4),
            "net": round(float(cur.loc[tid, "net"]), 2),
            # season-long, 3P luck-adjusted (luck = actual net rating minus the adjusted one)
            "season_x": {k: round(float(season_x.loc[tid, k]), 2) for k in season_x.columns}
            if tid in season_x.index else None,
            # the model's team inputs, for the game simulator
            "feat": {f: round(float(cur.loc[tid, f]), 4)
                     for f in ("net", "sos", "momentum", "eliminated", "tank", "race", "secure", "vol")},
            # recency-weighted per-100 rates (offense, and what opponents did = defense)
            "stats": {f: round(float(cur.loc[tid, f"{f}_dc"]), 2)
                      for f in ("off", "def", "xoff", "xdef", "efg", "d_efg", "tov", "d_tov", "orb", "d_orb", "ftr", "d_ftr")},
            "players": healthy.get(tid, []),
        }

    state = {"season": CURRENT_SEASON, "built_at": datetime.now(ET).isoformat(timespec="seconds"),
             "state_date": str(synthetic), "last_game_in_data": str(last_logged),
             "coef_roster": coef["rvor_edge"], "teams": teams, "games": games}
    SITE.mkdir(exist_ok=True)
    (SITE / "state.json").write_text(json.dumps(state, separators=(",", ":")))
    n_played = sum(gm["played"] for gm in games)
    print(f"state: {len(games)} games ({n_played} played), data through {last_logged}, "
          f"state as of {synthetic} -> {SITE / 'state.json'}")


if __name__ == "__main__":
    main()
