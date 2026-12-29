"""Live: refresh Vegas lines, the injury report and scores, then write the site's predictions.

Runs every ~30 minutes (GitHub Actions or Windows Task Scheduler). It only uses nba.com's
CDN endpoints (live odds, live scoreboard, injury report PDFs), not stats.nba.com, so it
works from cloud servers, plus ESPN's team rosters for trades. Inputs: site_data/state.json and model.json (daily build).

Kept between runs (tracked in git):
  site_data/lines.csv      latest line per game, frozen at tip-off (= closing line)
  site_data/injuries.csv   latest pre-tip injury report rows per game and team
  site_data/rosters.json   ESPN's rosters: a traded player moves before he plays for his new team
Output:
  app/data/meta.json, rankings.json and games/<date>.json (one file per game date, so a
  run that changes only today's games commits only today's file)

How a game is predicted:
  final    -> players who actually played, the closing line if one was collected
  today    -> latest line, Out/Doubtful players from the latest injury report
  future   -> latest line if one is posted; Out/Doubtful players from each team's most
              recent report until the game's own report is out
  Every spread is SHAQ: c*my_line + d*team_bias (+ c * roster coef x change from
  toggles). The Vegas line is shown next to it, and feeds the team bias once a game is final.

Usage:
    python site_live.py            # fetch odds, injuries and scores, then predict
    python site_live.py --offline  # predict from what is already saved
"""
import argparse
import json
import math
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import CURRENT_SEASON, RAW, ROOT, season_start

SITE = ROOT / "site_data"
OUT = ROOT / "app" / "data"
ET = ZoneInfo("America/New_York")
REPLACEMENT = -2.0  # replacement-level value, as in features.py
DEFAULT_OUT = {"Out", "Doubtful"}
BACK = {"Available", "Probable"}   # statuses that clear a long-absent player
ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/"
SEASON_START = f"{season_start(CURRENT_SEASON)}-08-01"


# ---------------------------------------------------------------- inputs

def update_lines(games, snapshots):
    """Keep, per game, the latest snapshot taken before tip-off (median of US books if any)."""
    path = SITE / "lines.csv"
    cols = ["game_id", "vegas_home_margin", "books", "as_of"]
    old = pd.read_csv(path, dtype={"game_id": str}) if path.exists() else pd.DataFrame(columns=cols)
    if snapshots is None or snapshots.empty:
        return old
    s = snapshots.dropna(subset=["home_spread"]).copy()
    s["game_id"] = s.game_id.astype(str).str.zfill(10)
    s["collected_at"] = pd.to_datetime(s.collected_at, utc=True)
    tips = pd.Series({g["game_id"]: pd.Timestamp(g["tip_utc"]) for g in games})
    s = s[s.game_id.isin(tips.index)]
    s = s[s.collected_at < s.game_id.map(tips)]
    if s.empty:
        return old
    last = s[s.collected_at == s.groupby("game_id").collected_at.transform("max")]
    us = last[last.country == "US"]
    use = pd.concat([us, last[~last.game_id.isin(us.game_id)]])
    new = use.groupby("game_id").agg(home_spread=("home_spread", "median"), books=("book", "nunique"),
                                     as_of=("collected_at", "max")).reset_index()
    new["vegas_home_margin"] = -new.home_spread
    new["as_of"] = new.as_of.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    both = pd.concat([old, new[cols]]).sort_values("as_of").drop_duplicates("game_id", keep="last")
    both.to_csv(path, index=False)
    return both


def update_injuries(games, teams, reports):
    """Keep, per game and team, the rows of the latest report released before tip-off."""
    path = SITE / "injuries.csv"
    cols = ["game_id", "team_id", "player_id", "player_name", "status", "reason", "report_time"]
    old = pd.read_csv(path, dtype={"game_id": str}) if path.exists() else pd.DataFrame(columns=cols)
    if reports is None or reports.empty:
        return old
    abbr = {int(k): v["abbr"] for k, v in teams.items()}
    key = {(g["date"], abbr[g["home_id"]], abbr[g["away_id"]]): g for g in games}
    r = reports.copy()
    r["report_time"] = pd.to_datetime(r.report_time)
    r["g"] = [key.get((str(d), h, a)) for d, h, a in zip(r.game_date, r.home_abbr, r.away_abbr)]
    r = r[r.g.notna() & (r.status != "Not Yet Submitted")]
    r["game_id"] = r.g.map(lambda g: g["game_id"])
    r["tip"] = r.g.map(lambda g: pd.Timestamp(g["tip_et"]))
    r = r[r.report_time < r.tip]
    if r.empty:
        return old
    r["report_time"] = r.report_time.dt.strftime("%Y-%m-%d %H:%M")
    both = pd.concat([old, r[cols]], ignore_index=True)
    latest = both.groupby(["game_id", "team_id"]).report_time.transform("max")
    both = both[both.report_time == latest].drop_duplicates(["game_id", "team_id", "player_name"])
    both.to_csv(path, index=False)
    return both


def name_key(name):
    """A name without accents, punctuation or suffix: spellings differ between sources."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s))


def fetch_rosters(teams):
    """{team id: player names} from ESPN. Raises unless all 30 teams come back complete."""
    import requests

    def get(path):
        r = requests.get(ESPN + path, timeout=20)
        r.raise_for_status()
        return r.json()

    ids = {t["name"]: tid for tid, t in teams.items()}
    espn = [t["team"] for t in get("teams")["sports"][0]["leagues"][0]["teams"]]
    with ThreadPoolExecutor(6) as ex:
        lists = list(ex.map(lambda t: get(f"teams/{t['id']}/roster")["athletes"], espn))
    out = {ids[t["name"]]: sorted(a["fullName"] for a in ps) for t, ps in zip(espn, lists)}
    if set(out) != set(teams) or min(map(len, out.values())) < 10:
        raise ValueError("incomplete rosters")
    return dict(sorted(out.items()))


def current_teams(rosters):
    """{name_key: team id}, leaving out any name on two rosters."""
    where = {}
    for tid, names in rosters.items():
        for n in names:
            where.setdefault(name_key(n), set()).add(int(tid))
    return {k: next(iter(v)) for k, v in where.items() if len(v) == 1}


def move_players(state, where):
    """Put every player on the team that has him now. The daily build knows only the team he last played
    for. Players on no roster stay where they are. Returns {player id: new team id}."""
    teams, moved = state["teams"], {}
    for tid, t in teams.items():
        for p in list(t["players"]):
            new = where.get(name_key(p["name"]), int(tid))
            if new != int(tid) and p["id"] not in moved:
                t["players"].remove(p)
                teams[str(new)]["players"].append({**p, "gp": 0})   # gp: games for this team
                moved[p["id"]] = new
                print(f"  {p['name']}: {t['abbr']} -> {teams[str(new)]['abbr']}")
    for tid in set(moved.values()):
        teams[str(tid)]["players"].sort(key=lambda p: (not p.get("recent", True), -p["mpg"]))
    return moved


def move_rankings(moved):
    """The same in the Player Rankings files the daily build wrote."""
    for f in (OUT / "rapm.json", OUT / "threes.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        for r in d["players"]:
            r["team_id"] = moved.get(r["id"], r["team_id"])
        _write(f, d)


def latest_reports(injuries, where):
    """Each team's most recent injury report. A traded player's status goes with him until his new team reports."""
    if not len(injuries):
        return injuries
    last = injuries.groupby("team_id").report_time.max()
    rows = injuries[injuries.report_time == injuries.team_id.map(last)].copy()
    new = [where.get(name_key(n), int(t)) for n, t in zip(rows.player_name, rows.team_id)]
    keep = [n == t or n not in last.index or last[n] < when for n, t, when in zip(new, rows.team_id, rows.report_time)]
    rows["team_id"] = new
    return rows[keep]


def fetch_live():
    """Odds snapshot, latest injury report and today's scoreboard (all nba.com CDN)."""
    import requests
    import collect_injuries as ci
    from collect_odds import snapshot
    from nba_api.live.nba.endpoints import scoreboard

    out = {}
    try:
        out["odds"] = snapshot()
    except Exception as e:  # noqa: BLE001
        print(f"odds failed: {type(e).__name__}: {e}")
    try:
        path = ci.latest(requests.Session())
        out["report"] = ci.save_parsed(path)[0] if path else None
    except Exception as e:  # noqa: BLE001
        print(f"injury report failed: {type(e).__name__}: {e}")
    try:
        out["scoreboard"] = scoreboard.ScoreBoard().get_dict()["scoreboard"]["games"]
    except Exception as e:  # noqa: BLE001
        print(f"scoreboard failed: {type(e).__name__}: {e}")
    return out


def local_history():
    """Odds snapshots and parsed injury reports saved on this computer (seeds past games)."""
    odds_files = sorted((RAW / "odds" / "live").glob("*.csv"))
    odds = (pd.concat([pd.read_csv(f, dtype={"game_id": str}) for f in odds_files], ignore_index=True)
            if odds_files else None)
    parsed = sorted((RAW / "injuries" / "parsed").glob("*.csv"))
    parsed = [f for f in parsed if f.stem.split("_")[1] >= SEASON_START]
    reports = pd.concat([pd.read_csv(f) for f in parsed], ignore_index=True) if parsed else None
    return odds, reports


# ---------------------------------------------------------------- prediction

def roster(players, out_ids):
    """Value over replacement on a depth chart (features.py, rvor): the 240 minutes go to the
    available players in order of minutes per game, each up to his own mpg; minutes nobody
    covers go to a replacement-level player (worth 0 here)."""
    avail = sorted((p for p in players if p["id"] not in out_ids), key=lambda p: -p["mpg"])
    left, total = 240.0, 0.0
    for p in avail:
        mins = min(p["mpg"], left)
        total += (p["value"] - REPLACEMENT) * mins / 48
        left -= mins
    return total


def ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def game_sd(model, vol):
    """SD of the final margin around the spread: wider when the teams take and give up more threes (site_model.py)."""
    return model["no_line"]["sd"] * math.exp(model.get("vol", {}).get("coef", 0.0) / 2 * (vol or 0.0))


def record_str(rec, final_result=None):
    w, l, sw, sl = rec
    if final_result is not None:  # show the record after a finished game
        w, l = (w + 1, l) if final_result else (w, l + 1)
        sw, sl = (sw + 1, sl) if final_result else (sw, sl + 1)
    return f"{w}-{l}", f"{sw}-{sl}"


def predict(state, model, lines, injuries, scoreboard=None, where=None):
    teams = state["teams"]
    coef_r = state["coef_roster"]
    c, d = model["no_line"]["coef"]["my_line"], model["no_line"]["coef"]["bias_diff"]
    decay, shrink = model["bias"]["decay"], model["bias"]["shrink"]
    now_et = datetime.now(ET).replace(tzinfo=None)
    today = now_et.date().isoformat()

    line = lines.set_index("game_id").vegas_home_margin.to_dict() if len(lines) else {}
    inj = {}
    for r in injuries.itertuples():
        val = (r.status, r.reason if isinstance(r.reason, str) else "",
               int(r.player_id) if pd.notna(r.player_id) else None)
        inj.setdefault(r.game_id, {})[(int(r.team_id), r.player_name)] = val
        if pd.notna(r.player_id):   # match by id too: name spellings differ between sources
            inj[r.game_id][(int(r.team_id), int(r.player_id))] = val
    live = {g["gameId"]: g for g in (scoreboard or [])}
    # each team's most recent report (whatever game it was for): the default for games whose own
    # report is not out yet, e.g. tomorrow's slate
    team_last = {}
    recent_reports = latest_reports(injuries, where or {})
    for r in recent_reports.itertuples():
        val = (r.status, r.reason if isinstance(r.reason, str) else "",
               int(r.player_id) if pd.notna(r.player_id) else None)
        tid = int(r.team_id)
        team_last[(tid, r.player_name)] = val
        if pd.notna(r.player_id):
            team_last[(tid, int(r.player_id))] = val
    # when each (team, player) first appeared on an injury report, to spot returns from long absences
    listed = {}
    for r in injuries.itertuples():
        k = (int(r.team_id), r.player_name)
        listed[k] = min(listed.get(k, r.report_time), r.report_time)

    bias_s = {int(t): 0.0 for t in teams}
    bias_w = {int(t): 0.0 for t in teams}
    out_games = []
    for g in sorted(state["games"], key=lambda g: g["tip_utc"]):
        gid, hid, aid = g["game_id"], g["home_id"], g["away_id"]
        lv = live.get(gid)
        status = g["status"] if not lv else lv["gameStatus"]
        home_score = g.get("home_score") if not lv else lv["homeTeam"]["score"]
        away_score = g.get("away_score") if not lv else lv["awayTeam"]["score"]
        if g["played"]:
            category = "final"
        elif g["date"] < today:
            category = "final" if status == 3 else "future"
        elif g["date"] == today:
            category = "today"
        else:
            category = "future"

        sides = {}
        game_inj = inj.get(gid, {})
        for side, tid in (("home", hid), ("away", aid)):
            plist = g["players"][side] if g["players"] else teams[str(tid)]["players"]
            reported = any(t == tid for t, _ in game_inj)   # this team's report is in
            src = game_inj if reported or category == "final" else team_last
            rows = []
            for pl in plist:
                st, reason, _ = src.get((tid, pl["id"]), src.get((tid, pl["name"]), ("", "", None)))
                if category == "final" and g["played"]:
                    out = not pl.get("played", True)
                elif not pl.get("recent", True):
                    # long absence: out unless the report clears him, or he was on an earlier
                    # report and has dropped off this one (back from injury)
                    first = listed.get((tid, pl["name"]))
                    returned = st in BACK or (category == "today" and reported and not st
                                              and first is not None and first < g["tip_et"])
                    out = not returned
                else:
                    out = st in DEFAULT_OUT
                rows.append({**pl, "status": st, "reason": reason, "out": out})
            sides[side] = rows

        def edge(rows_h, rows_a):
            return (roster(rows_h, {p["id"] for p in rows_h if p["out"]})
                    - roster(rows_a, {p["id"] for p in rows_a if p["out"]}))

        r_edge = edge(sides["home"], sides["away"])

        def worth(rows):
            """Points of team roster value a player adds by playing, given everyone else's default."""
            out_ids = {p["id"] for p in rows if p["out"]}
            for p in rows:
                p["worth"] = round(coef_r * (roster(rows, out_ids - {p["id"]})
                                             - roster(rows, out_ids | {p["id"]})), 2)
        worth(sides["home"])
        worth(sides["away"])
        my_line = g["base"] + coef_r * r_edge
        bias_diff = (bias_s[hid] / (bias_w[hid] + shrink)) - (bias_s[aid] / (bias_w[aid] + shrink))
        vegas = line.get(gid)   # shown only; not part of the spread
        spread, k, sd = c * my_line + d * bias_diff, c, round(game_sd(model, g.get("vol")), 2)

        # the season's bias learns from finished games that had a line
        if category == "final" and g["played"] and line.get(gid) is not None:
            err = my_line - line[gid]
            for tid, e in ((hid, err), (aid, -err)):
                bias_s[tid] = decay * bias_s[tid] + e
                bias_w[tid] = decay * bias_w[tid] + 1

        result = None
        if category == "final" and home_score is not None:
            result = home_score > away_score
        hrec, hsplit = record_str(g["home_record"], result if category == "final" else None)
        arec, asplit = record_str(g["away_record"], (not result) if result is not None else None)
        th, ta = teams[str(hid)], teams[str(aid)]
        out_games.append({
            "id": gid, "date": g["date"], "tip_et": g["tip_et"], "category": category, "status": int(status),
            "status_text": (lv or {}).get("gameStatusText", ""),
            "arena": g["arena"], "city": g["city"], "tv": g["tv"], "neutral": g["neutral"],
            "home": {"id": hid, "abbr": th["abbr"], "city": th["city"], "name": th["name"], "record": hrec,
                     "split": f"{hsplit} {'Neutral' if g['neutral'] else 'Home'}", "score": home_score},
            "away": {"id": aid, "abbr": ta["abbr"], "city": ta["city"], "name": ta["name"], "record": arec,
                     "split": f"{asplit} Away", "score": away_score},
            "vegas": None if vegas is None else round(float(vegas), 1),
            "my_line": round(my_line, 2), "bias_diff": round(bias_diff, 2), "spread": round(spread, 2),
            "k": k, "sd": sd, "edge0": round(r_edge, 4), "win_prob": round(ncdf(spread / sd), 4),
            "players": sides,
        })

    # power rankings: predicted margin against a league-average team on a neutral court.
    # "Rating" takes out everyone listed Out or Doubtful on the team's most recent injury report
    # (whichever game it was for) and long absences the report has not cleared; "Healthy" assumes
    # everyone on the team plays, long absences included.
    latest, cleared = {}, set()
    last_time = injuries.groupby("team_id").report_time.max() if len(injuries) else pd.Series(dtype=str)
    for r in recent_reports.itertuples():
        if r.status in DEFAULT_OUT:
            latest.setdefault(int(r.team_id), []).append(r)
        elif r.status in BACK:
            cleared.add((int(r.team_id), r.player_name))
    rows = []
    for tid, t in teams.items():
        tid = int(tid)
        listed = latest.get(tid, [])
        ids = {int(r.player_id) for r in listed if pd.notna(r.player_id)}
        names = {r.player_name for r in listed}
        out_ids = {p["id"] for p in t["players"] if p["id"] in ids or p["name"] in names
                   or (not p.get("recent", True) and (tid, p["name"]) not in cleared)}
        by_id = {p["id"]: p for p in t["players"]}
        by_name = {p["name"]: p for p in t["players"]}
        now = roster(t["players"], out_ids)

        def back(pl):
            """Points the team's rating gains when he alone returns. Below zero for a player worth less than the minutes he'd take."""
            return round(c * coef_r * (roster(t["players"], out_ids - {pl["id"]}) - now), 2)

        def info(r):
            pl = by_id.get(int(r.player_id)) if pd.notna(r.player_id) else None
            pl = pl or by_name.get(r.player_name)
            # gp 0 = has not played for this team this season
            return {"name": r.player_name, "status": r.status,
                    "mpg": round(pl["mpg"], 1) if pl else 0.0, "gp": pl.get("gp", 0) if pl else 0,
                    "back": back(pl) if pl else None}
        # long absences the report doesn't mention are out too
        away = [{"name": p["name"], "status": "Long absence", "mpg": round(p["mpg"], 1), "gp": p.get("gp", 0), "back": back(p)}
                for p in t["players"] if p["id"] in out_ids and p["id"] not in ids and p["name"] not in names]
        out_list = sorted([info(r) for r in listed] + away, key=lambda p: -p["mpg"])
        rows.append({"id": tid, "abbr": t["abbr"], "city": t["city"], "name": t["name"],
                     "record": f"{t['record'][0]}-{t['record'][1]}", "net": t["net"],
                     # season ratings with 3-point luck taken out, and the luck (actual net - adjusted)
                     "season_x": t.get("season_x"),
                     # SD of its games against an average opponent
                     "volatility": round(game_sd(model, t.get("feat", {}).get("vol")), 1),
                     "rank_base": t["rank_base"], "roster_now": now,
                     "roster_full": roster(t["players"], set()),
                     "bias": bias_s[tid] / (bias_w[tid] + shrink),
                     "out": out_list,
                     "report": str(last_time[tid]) if tid in last_time.index else None})
    rk = pd.DataFrame(rows)
    # both columns are measured against the average healthy team, so injuries can only lower a rating
    for col, src in (("rating", "roster_now"), ("rating_healthy", "roster_full")):
        rk[col] = (c * (rk.rank_base + coef_r * (rk[src] - rk.roster_full.mean()))
                   + d * (rk.bias - rk.bias.mean())).round(2)
    rk = rk.sort_values("rating", ascending=False).reset_index(drop=True)
    rk["rank"] = rk.index + 1
    rankings = rk[["rank", "id", "abbr", "city", "name", "record", "rating", "rating_healthy", "net",
                   "season_x", "volatility", "bias", "out", "report"]].round({"bias": 2}).to_dict(orient="records")
    for r in rankings:
        if not isinstance(r["report"], str):
            r["report"] = None

    # game simulator: each team's model inputs, rates and roster with default availability
    # (the same rule as upcoming games: Out/Doubtful on the latest report, long absences out)
    sim = {}
    for tid, t in teams.items():
        ti = int(tid)
        plist = []
        for pl in t["players"]:
            st, _, _ = team_last.get((ti, pl["id"]), team_last.get((ti, pl["name"]), ("", "", None)))
            out = (st not in BACK) if not pl.get("recent", True) else (st in DEFAULT_OUT)
            plist.append({**pl, "status": st, "out": out})
        sim[tid] = {"id": ti, "abbr": t["abbr"], "city": t["city"], "name": t["name"],
                    "record": t["record"], "home": t["home"], "away": t["away"],
                    "feat": t.get("feat", {}), "stats": t.get("stats", {}),
                    "bias": round(bias_s[ti] / (bias_w[ti] + shrink), 3), "players": plist}

    # About page: SHAQ (the model without Vegas, with the team-bias term) on this
    # season's finished games
    pairs, n_line = [], 0
    for g in out_games:
        if g["category"] == "final" and g["status"] == 3 and g["home"]["score"] is not None:
            pairs.append([round(c * g["my_line"] + d * g["bias_diff"], 1),
                          int(g["home"]["score"] - g["away"]["score"])])
            n_line += g["vegas"] is not None
    err = np.array([p - a for p, a in pairs], float) if pairs else np.zeros(0)
    picks = [(p > 0) == (a > 0) for p, a in pairs if p != 0]
    about = {
        "season": state["season"], "n": len(pairs), "n_with_line": int(n_line),
        "rmse": round(float(np.sqrt((err ** 2).mean())), 2) if len(err) else None,
        "mae": round(float(np.abs(err).mean()), 2) if len(err) else None,
        "mean_error": round(float(err.mean()), 2) if len(err) else None,
        "picked_pct": round(100 * sum(picks) / len(picks), 1) if picks else None,
        "stage1": model["stage1"], "no_line": model["no_line"], "vol": model.get("vol"), "trained_through": model["trained_through"],
        "pairs": pairs,
    }

    return {"updated_at": datetime.now(ET).isoformat(timespec="minutes"), "season": state["season"],
            "state_built_at": state["built_at"], "coef_roster": coef_r, "today": today,
            "model": {"no_line": model["no_line"],
                      "stage1": model["stage1"]["coef"], "vol": model.get("vol", {"coef": 0.0})},
            "games": out_games, "rankings": rankings, "sim": sim, "about": about}


def _write(path, obj):
    """Write JSON only if it changed, so unchanged files make no git diff."""
    text = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def write_site(pred):
    by_date = {}
    for g in pred["games"]:
        by_date.setdefault(g["date"], []).append(g)
    for d, games in by_date.items():
        _write(OUT / "games" / f"{d}.json", games)
    _write(OUT / "rankings.json", pred["rankings"])
    _write(OUT / "teams.json", pred["sim"])
    _write(OUT / "about.json", pred["about"])
    meta = {k: v for k, v in pred.items() if k not in ("games", "rankings", "sim", "about")}
    meta["dates"] = sorted(by_date)
    _write(OUT / "meta.json", meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="don't fetch; predict from saved data")
    args = ap.parse_args()
    state = json.loads((SITE / "state.json").read_text())
    model = json.loads((SITE / "model.json").read_text())

    odds, reports = local_history()
    live = {} if args.offline else fetch_live()
    if live.get("odds") is not None:
        odds = pd.concat([odds, live["odds"].assign(game_id=live["odds"].game_id.astype(str))]) \
            if odds is not None else live["odds"]
    if live.get("report") is not None:
        reports = pd.concat([reports, live["report"]]) if reports is not None else live["report"]
    lines = update_lines(state["games"], odds)
    injuries = update_injuries(state["games"], state["teams"], reports)

    path = SITE / "rosters.json"
    if not args.offline:
        try:
            _write(path, fetch_rosters(state["teams"]))
        except Exception as e:  # noqa: BLE001
            print(f"rosters failed, using the last saved ones: {type(e).__name__}: {e}")
    where = current_teams(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else {}
    move_rankings(move_players(state, where))

    pred = predict(state, model, lines, injuries, live.get("scoreboard"), where)
    write_site(pred)
    today = [g for g in pred["games"] if g["date"] == pred["today"]]
    print(f"{len(lines)} lines, {injuries.game_id.nunique() if len(injuries) else 0} games with injury rows; "
          f"today {len(today)} games -> {OUT}")
    for g in today:
        print(f"  {g['away']['abbr']} @ {g['home']['abbr']}: spread {g['spread']:+.1f} ("
              f"vegas {g['vegas']}, my {g['my_line']:+.1f}), home win {g['win_prob']:.0%}")


if __name__ == "__main__":
    main()
