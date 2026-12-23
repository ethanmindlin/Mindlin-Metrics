"""Every season's team ratings, for the past seasons and All Time views of the Team Rankings pages.

    python team_history.py nba|nfl|cbb|cfb          this season, and finished seasons that aren't in the file yet
    python team_history.py nba all                  rebuild every season

Each sport's daily update runs its own. Finished seasons go to team_seasons.json in the sport's data folder, this one to
team_season.json.

First seasons: NBA 1993-94 (ESPN's scores; the NBA's game logs start in 1996-97), college basketball 2001-02 and college football
2001 (ESPN's schedules; 2003 for FCS), NFL 1999 (nflverse). All are the first with every game.

Rating: a ridge regression of every game's margin (playoffs included) on the two teams and home court. It is the points a team was
better than that season's average team on a neutral court, given its schedule. Offense and defense split it with a second
regression, on the points both teams scored. In basketball offense and defense are per 100 possessions, where box scores exist.
LAM pulls each team toward average like that many extra even games. Picked by predicting held-out games (five folds, every season,
Dec 2026; average miss with it / with none): NBA 12.24 / 12.26, CBB 10.90 / 10.91, NFL 13.28 / 13.60, CFB 15.69 / 15.88. Counting
blowouts for less made every sport worse.

It isn't the rating on the current season's page, which looks ahead (injuries, last season, closing lines) instead of back.

All Time (app/team_seasons.py) standardizes NBA and CBB ratings: rating / standard deviation of teams' ratings, averaged over nearby
seasons. The spread shifts by era there: a wide or narrow one tends to carry over to the next season (correlation 0.42 and 0.34; under
0.5% and 2% by chance). One season's own spread isn't used because it depends on how many great and awful teams there happened to be:
in the NBA two equals as good as the best team would take 17% off its rating. In CFB and the NFL the spread varies no more than if teams
were dealt to seasons at random (0.59 against 0.69 points, 0.39 against 0.49) and doesn't carry over, so those ratings are compared as
they are.
"""
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
APP = ROOT / "app" / "data"
SDV = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
LAM = {"nba": 6.0, "cbb": 1.0, "nfl": 5.0, "cfb": 1.0}
FIRST = {"nba": 1994, "cbb": 2002, "nfl": 1999, "cfb": 2001}         # basketball seasons by the year they end
COLS = {"nba": ["id", "name", "abbr", "w", "l", "rating", "off", "def", "sos", "pace", "finish"],
        "cbb": ["id", "conf", "w", "l", "rating", "off", "def", "sos", "pace", "finish"],
        "nfl": ["id", "name", "w", "l", "t", "rating", "off", "def", "sos", "o_pass", "o_run", "d_pass", "d_run", "qb", "starts", "finish"],
        "cfb": ["id", "level", "conf", "w", "l", "rating", "off", "def", "sos", "o_pass", "o_run", "d_pass", "d_run", "finish"]}


# ---------------------------------------------------------------- ratings

def ridge(X, y, pen, w=None):
    Xw = X if w is None else X * w[:, None]
    return np.linalg.solve(Xw.T @ X + np.diag(pen), Xw.T @ y)


def rate(h, a, field, hp, ap, T, lam, low=None):
    """Offense and defense of T teams, in points above average. h, a: each game's teams; field: 1 with a home court; low: teams of
    a lower level, which have their own average."""
    low = np.zeros(T) if low is None else low.astype(float)
    r, n = np.arange(len(h)), len(h)
    out = []
    for y, sgn in ((hp - ap, -1), (hp + ap, 1)):         # the margin gives offense + defense, the total offense - defense
        X = np.zeros((n, T + 2))
        X[r, h] += 1
        X[r, a] += sgn
        X[:, T] = field if sgn < 0 else 1
        X[:, T + 1] = low[h] + sgn * low[a]
        b = ridge(X, y - (0 if sgn < 0 else y.mean()), np.r_[np.full(T, lam), 1e-6, 1e-6])
        out.append(b[:T] + b[T + 1] * low)
    main = low == 0
    both, gap = (v - v[main].mean() for v in out)
    return (both + gap) / 2, (both - gap) / 2


def per_play(off, dfn, field, y, n, T, lam=5.0, low=None):
    """Offense and defense per play (defense: prevented) from one row per offense and game; n plays each."""
    r, k = np.arange(len(y)), len(y)
    low = np.zeros(T) if low is None else low.astype(float)
    X = np.zeros((k, 2 * T + 4))
    X[r, off], X[r, T + dfn], X[:, 2 * T], X[:, 2 * T + 1], X[:, 2 * T + 2], X[:, 2 * T + 3] = 1, -1, field, 1, low[off], -low[dfn]
    b = ridge(X, y, np.r_[np.full(2 * T, lam), 1e-6, 1e-6, 1e-6, 1e-6], n / n.mean())
    main = low == 0
    o, d = b[:T] + b[2 * T + 2] * low, b[T:2 * T] + b[2 * T + 3] * low
    return o - o[main].mean(), d - d[main].mean()


def season_table(sport, g, low=None, poss=None):
    """{team: values} from one season's games: arrays home, away, field, hp, ap (and possessions)."""
    teams, ix = np.unique(np.r_[g["home"], g["away"]], return_inverse=True)
    n, T = len(g["home"]), len(teams)
    h, a = ix[:n], ix[n:]
    hp, ap = g["hp"].astype(float), g["ap"].astype(float)
    lo = None if low is None else np.array([t in low for t in teams])
    o, d = rate(h, a, g["field"], hp, ap, T, LAM[sport], lo)
    rating = o + d
    sos = np.bincount(np.r_[h, a], rating[np.r_[a, h]], T) / np.bincount(np.r_[h, a], minlength=T)
    out = {t: {"rating": rating[i], "off": o[i], "def": d[i], "sos": sos[i]} for i, t in enumerate(teams.tolist())}
    if poss is not None:                          # offense and defense per 100 possessions instead
        k = ~np.isnan(poss)
        for v in out.values():
            v.update({"off": None, "def": None, "pace": None})
        if k.mean() > .8:
            o, d = rate(h[k], a[k], g["field"][k], 100 * hp[k] / poss[k], 100 * ap[k] / poss[k], T, LAM[sport])
            cnt = np.bincount(np.r_[h[k], a[k]], minlength=T)
            pace = np.bincount(np.r_[h[k], a[k]], np.r_[poss[k], poss[k]], T) / np.maximum(cnt, 1)
            for i, t in enumerate(teams.tolist()):
                if cnt[i] >= .5 * np.sum(ix == i):
                    out[t].update({"off": o[i], "def": d[i], "pace": pace[i]})
    return out


def pack(sport, table, main=None):
    """A season as the site's file has it: rows in COLS order and the standard deviation of its teams' ratings."""
    use = [v for t, v in table.items() if main is None or t in main]
    sd = {k: round(float(np.std([v[k] for v in use if v[k] is not None], ddof=1)), 3) for k in ("rating", "off", "def") if any(v[k] is not None for v in use)}
    digits = {"o_pass": 3, "o_run": 3, "d_pass": 3, "d_run": 3, "pace": 1}

    def val(k, v):
        return v if v is None or isinstance(v, str) else int(v) if isinstance(v, (int, np.integer)) else round(float(v), digits.get(k, 2))
    rows = [[val(k, {"id": t, **v}.get(k)) for k in COLS[sport]] for t, v in sorted(table.items(), key=lambda x: -x[1]["rating"])]
    return {"sd": sd, "rows": rows}


def rounds(games, names):
    """{team: how far it got} from playoff games in date order [(winner, loser)], counting rounds back from the last game.
    names: labels from the title game back, each with how many games its round has."""
    out, i = {games[-1][0]: "Champions"} if games else {}, len(games)
    for label, k in names:
        for w, l in games[max(0, i - k):i]:
            out.setdefault(l, label)
        i = max(0, i - k)
    return out


def name_teams(out, rows):
    """Adds (id, name, abbreviation) rows to {id: [name, abbreviation]}. Newer names win; a missing abbreviation doesn't."""
    for i, n, a in rows:
        out[str(i)] = [n, a or out.get(str(i), (0, None))[1] or n[:4].upper()]


def update(sport, now, build, folder, everything=False, name=str, teams=None):
    """Adds the finished seasons that are missing and writes this one. build(year) -> (table, teams that set the average) or None."""
    past, cur = folder / "team_seasons.json", folder / "team_season.json"
    old = json.loads(past.read_text(encoding="utf-8")) if past.exists() and not everything else {}
    if old.get("cols") != COLS[sport]:
        old = {"cols": COLS[sport], "seasons": {}}
    new = [y for y in range(FIRST[sport], now) if name(y) not in old["seasons"]]
    for y in new:
        try:
            old["seasons"][name(y)] = pack(sport, *build(y))
        except Exception as e:  # noqa: BLE001  (a file that didn't download: try again tomorrow)
            print(f"  team history {name(y)}: skipped ({type(e).__name__}: {e})")
    if new:
        old["seasons"] = dict(sorted(old["seasons"].items()))
        if teams:
            rated = {str(r[0]) for x in old["seasons"].values() for r in x["rows"]}
            old["teams"] = {k: v for k, v in sorted(teams().items()) if k in rated}
        write(past, old)
    try:
        got = build(now)
    except Exception as e:  # noqa: BLE001
        got = None
        print(f"  team history {name(now)}: not updated ({type(e).__name__}: {e})")
    if got:
        write(cur, {"cols": COLS[sport], "season": name(now), **pack(sport, *got), **({"teams": {str(t): v for t, v in sorted(teams([now]).items()) if int(t) in got[0]}} if teams else {})})
    print(f"team history: {len(old['seasons'])} finished {sport.upper()} seasons" + (f" ({len(new)} new)" if new else ""))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")


def parquet(url, path=None):
    """A Parquet file as a polars table: the update's own copy if it has one, else a download."""
    import urllib.request

    import polars as pl
    if path is not None and path.exists():
        return pl.read_parquet(path)
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "team-history/1.0"}), timeout=120) as r:
                return pl.read_parquet(io.BytesIO(r.read()))
        except OSError as e:
            if getattr(e, "code", None) == 404 or i == 3:
                raise
            time.sleep(3 * (i + 1))


# ---------------------------------------------------------------- NBA

NBA_DAYS = {1994: ("1993-11-05", "1994-06-22"), 1995: ("1994-11-04", "1995-06-14"), 1996: ("1995-11-03", "1996-06-16")}
NBA_IDS = {"Seattle SuperSonics": (1610612760, "SEA"), "New Jersey Nets": (1610612751, "NJN"), "Washington Bullets": (1610612764, "WAS"),
           "Vancouver Grizzlies": (1610612763, "VAN")}


def espn_nba(y):
    """Every game of an NBA season from ESPN's scoreboard, a day at a time: [date, playoffs, home, points, away, points]."""
    import requests
    s = requests.Session()

    def day(d):
        for i in range(4):
            r = s.get("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard", params={"dates": d.strftime("%Y%m%d")}, timeout=30)
            if r.ok:
                break
            time.sleep(1 + i)
        r.raise_for_status()
        out = []
        for e in r.json()["events"]:
            t = {x["homeAway"]: x for x in e["competitions"][0]["competitors"]}
            out.append([d.isoformat(), e["season"]["type"] == 3, *(v for k in ("home", "away") for v in (t[k]["team"]["displayName"], int(t[k]["score"])))])
        return out
    a, b = (date.fromisoformat(x) for x in NBA_DAYS[y])
    with ThreadPoolExecutor(6) as ex:
        games = [g for d in ex.map(day, [a + timedelta(i) for i in range((b - a).days + 1)]) for g in d]
    count = {}
    for g in games:
        for t in (g[2], g[4]):
            count[t] = count.get(t, 0) + 1
    late = {}
    for g in games:
        if g[1]:
            late[frozenset((g[2], g[4]))] = late.get(frozenset((g[2], g[4])), 0) + 1
    # not the All-Star games, nor a playoff "series" of one game (1995 has a Heat game in the middle of the Finals)
    return [g for g in games if min(count[g[2]], count[g[4]]) > 20 and (not g[1] or late[frozenset((g[2], g[4]))] > 1)]


def nba(everything=False):
    import pandas as pd

    import sdv_pull
    from config import CURRENT_SEASON, RAW, season_start, season_str
    now = season_start(CURRENT_SEASON) + 1
    old_teams = pd.read_csv(ROOT / "site_data" / "history_seasons.csv")

    def games(y):
        season = season_str(y - 1)
        if y in NBA_DAYS:
            ids = {n: (int(i), a) for n, i, a in old_teams[["name", "team_id", "abbr"]].drop_duplicates("name", keep="last").itertuples(index=False)} | NBA_IDS
            d = pd.DataFrame(espn_nba(y), columns=["date", "post", "home", "hp", "away", "ap"])
            who = {ids[n][0]: (n, ids[n][1]) for n in set(d.home) | set(d.away)}
            return d.assign(home=d.home.map(lambda n: ids[n][0]), away=d.away.map(lambda n: ids[n][0]), poss=np.nan, field=1.0), who
        if y == now:
            p = pd.read_csv(RAW / "player_logs" / f"{season}_base.csv", dtype={"GAME_ID": str}).rename(columns=str.lower)
        else:
            p = sdv_pull.read("player_logs", season)
        p = p[p.game_id.str[2].isin(["2", "4", "5"])].drop_duplicates(["game_id", "player_id"]).assign(date=lambda x: x.game_date.astype(str).str[:10])
        t = p.groupby(["game_id", "team_id"]).agg(date=("date", "first"), matchup=("matchup", "first"), name=("team_name", "first") if "team_name" in p else ("team_abbreviation", "first"),
                                                 abbr=("team_abbreviation", "first"), **{k: (k, "sum") for k in ("pts", "fga", "fta", "oreb", "tov")}).reset_index()
        t["poss"] = t.fga + .44 * t.fta - t.oreb + t.tov
        n = t.groupby("game_id").cumcount()
        t["home"] = ~t.matchup.str.contains("@")
        both = t.groupby("game_id").home.transform("sum") == 1         # a neutral-court game can list both teams as visitors
        t["home"] = t.home.where(both, n == 0)
        x = t[t.home].merge(t[~t.home], on="game_id", suffixes=("", "_a"))
        bubble = x.date.between("2020-07-22", "2020-10-12")
        d = pd.DataFrame({"date": x.date, "post": x.game_id.str[2] == "4", "home": x.team_id, "hp": x.pts, "away": x.team_id_a, "ap": x.pts_a, "poss": (x.poss + x.poss_a) / 2,
                          "field": (~bubble & both[t.home].groupby(t.game_id).first().reindex(x.game_id).to_numpy()).astype(float), "count": x.game_id.str[2] == "2"})
        return d, {int(r.team_id): (r.name_, r.abbr) for r in t.rename(columns={"name": "name_"}).drop_duplicates("team_id", keep="last").itertuples()}

    def build(y):
        d, who = games(y)
        d = d.sort_values("date", kind="stable")
        table = season_table("nba", {k: d[k].to_numpy() for k in ("home", "away", "field", "hp", "ap")}, poss=d.poss.to_numpy(float))
        reg = d[d["count"]] if "count" in d else d[~d.post]
        won = np.where(reg.hp > reg.ap, reg.home, reg.away)
        po = d[d.post]
        finish = {}
        for t in set(po.home) | set(po.away):                  # a team's n-th playoff opponent is its n-th round
            mine = po[(po.home == t) | (po.away == t)]
            finish[t] = ["1st round", "2nd round", "Conf. finals", "Finals"][len(set(mine.home) | set(mine.away)) - 2]
        if len(po):
            last = po.iloc[-1]
            champ, other = (last.home, last.away) if last.hp > last.ap else (last.away, last.home)
            final = po[po.home.isin([champ, other]) & po.away.isin([champ, other])]
            if finish[champ] == "Finals" and (np.where(final.hp > final.ap, final.home, final.away) == champ).sum() == 4:
                finish[champ] = "Champions"
        for t, v in table.items():
            n = int(((reg.home == t) | (reg.away == t)).sum())
            w = int((won == t).sum())
            v.update({"name": who[t][0], "abbr": who[t][1], "w": w, "l": n - w, "finish": finish.get(t) if "Champions" in finish.values() else None})
        return table, None
    update("nba", now, build, APP, everything, name=lambda y: season_str(y - 1))


# ---------------------------------------------------------------- NFL

def nfl(everything=False):
    import polars as pl

    from nfl import history as H
    from nfl.config import RAW
    from nfl.features import TEAM_FIX
    c = pl.col

    @lru_cache(None)
    def sched(mine):
        d = parquet("https://github.com/nflverse/nflverse-data/releases/download/schedules/games.parquet", RAW / "schedules" / "all.parquet" if mine else None)
        return d.filter(c("home_score").is_not_null()).with_columns(c("home_team", "away_team").replace(TEAM_FIX)).sort("gameday", "gametime", "game_id")
    first, now = sched(True)["season"].min(), sched(True)["season"].max()        # the update's own copy may start later than 1999
    info = {x["team_abbr"]: x["team_name"] for x in pl.read_parquet(RAW / "teams" / "all.parquet").iter_rows(named=True)}
    label = {"WC": "Wild card", "DIV": "Divisional", "CON": "Conf. title game", "SB": "Super Bowl"}

    def build(y):
        d = sched(y >= first).filter(c("season") == y)
        g = {"home": d["home_team"].to_numpy(), "away": d["away_team"].to_numpy(), "field": (d["location"] != "Neutral").to_numpy().astype(float),
             "hp": d["home_score"].to_numpy(), "ap": d["away_score"].to_numpy()}
        table = season_table("nfl", g)
        names = sorted(table)
        ix = {t: i for i, t in enumerate(names)}
        w = parquet(f"https://github.com/nflverse/nflverse-data/releases/download/stats_team/stats_team_week_{y}.parquet", RAW / "team_week" / f"{y}.parquet")
        w = w.with_columns(c("team", "opponent_team").replace(TEAM_FIX), db=c("attempts") + c("sacks_suffered"))
        home = {(x["week"], x["home_team"]): x["location"] != "Neutral" for x in d.iter_rows(named=True)}
        away = {(x["week"], x["away_team"]): x["location"] != "Neutral" for x in d.iter_rows(named=True)}
        for k, epa, n in (("pass", "passing_epa", "db"), ("run", "rushing_epa", "carries")):
            q = w.filter(c(n) > 0, c(epa).is_not_null(), c("team").is_in(names), c("opponent_team").is_in(names))
            f = np.array([home.get(z, 0.) - away.get(z, 0.) for z in zip(q["week"].to_list(), q["team"].to_list())], float)
            cnt = q[n].to_numpy().astype(float)
            o, e = per_play(np.array([ix[t] for t in q["team"]]), np.array([ix[t] for t in q["opponent_team"]]), f, q[epa].to_numpy() / cnt, cnt, len(names))
            for t, i in ix.items():
                table[t].update({f"o_{k}": o[i], f"d_{k}": e[i]})
        reg = d.filter(c("game_type") == "REG")
        starts = {}
        for x in d.iter_rows(named=True):
            for s in ("home", "away"):
                if x[f"{s}_qb_name"]:
                    q = starts.setdefault(x[f"{s}_team"], {})
                    q[x[f"{s}_qb_name"]] = q.get(x[f"{s}_qb_name"], 0) + 1
        for t, v in table.items():
            r = [x["result"] if x["home_team"] == t else -x["result"] for x in reg.iter_rows(named=True) if t in (x["home_team"], x["away_team"])]
            qb = max(starts[t].items(), key=lambda z: z[1]) if t in starts else (None, None)
            v.update({"name": next((name for team, last, _, name in H.OLD_NAMES if team == t and y <= last), info[t]), "w": sum(a > 0 for a in r), "l": sum(a < 0 for a in r), "t": sum(a == 0 for a in r), "qb": qb[0], "starts": qb[1], "finish": None})
        if y != now or "SB" in d["game_type"]:
            for x in d.filter(c("game_type") != "REG").iter_rows(named=True):
                for t in (x["home_team"], x["away_team"]):
                    table[t]["finish"] = label[x["game_type"]]
                if x["game_type"] == "SB":
                    table[x["home_team"] if x["result"] > 0 else x["away_team"]]["finish"] = "Champions"
        return table, None
    update("nfl", now, build, APP / "nfl", everything)


# ---------------------------------------------------------------- college basketball

def cbb(everything=False):
    import polars as pl

    from cbb import prep
    from cbb.config import RAW, current_season
    c = pl.col
    now = current_season()

    @lru_cache(None)
    def sched(y):       # a finished season's own copy can be from before its last games
        return parquet(f"{SDV}/espn_mens_college_basketball_schedules/mbb_schedule_{y}.parquet", RAW / f"sched_{y}.parquet" if y == now else None)

    names = {6: "Big South", 20: "OVC", 25: "Southland"}         # conference names: some seasons leave a few out
    same = {"A 10": "A10", "A-10": "A10", "C-USA": "CUSA", "ASUN": "Atlantic Sun", "Southern": "SoCon", "Metro": "MAAC"}

    def conferences(d):
        """Each team's conference that season."""
        k = d.filter(c("conference_competition"), c("groups_is_conference"), c("groups_short_name").is_not_null())
        for i, n in k.select("home_conference_id", "groups_short_name").drop_nulls().unique(maintain_order=True).iter_rows():
            names[int(i)] = same.get(n, n)
        out = {}
        for s in ("home", "away"):
            for t, i in d.select(f"{s}_id", f"{s}_conference_id").drop_nulls().iter_rows():
                out[t] = names.get(int(i))
        return out

    def build(y):
        d = sched(y).with_columns(c("home_id", "away_id", "home_score", "away_score", "game_id").cast(pl.Int64, strict=False))
        d = d.filter(c("status_type_completed"), c("home_score") + c("away_score") > 40).unique("game_id", keep="last", maintain_order=True).sort("game_date", "game_id")
        if d.is_empty():
            return None
        d1 = prep.division_one(d)
        if len(d1) < 250:                        # the season's first weeks
            return None
        k = d.filter(c("home_id").is_in(d1), c("away_id").is_in(d1))
        try:
            b = parquet(f"{SDV}/espn_mens_college_basketball_team_boxscores/team_box_{y}.parquet")
            b = (b.with_columns(p=c("field_goals_attempted") + .475 * c("free_throws_attempted") - c("offensive_rebounds") + c("total_turnovers"))
                 .group_by(c("game_id").cast(pl.Int64)).agg(c("p").mean(), n=pl.len()).filter(c("n") == 2, c("p").is_between(45, 120)))
            k = k.join(b, on="game_id", how="left", maintain_order="left")
        except OSError:                          # no box scores: ratings only
            k = k.with_columns(p=pl.lit(None, pl.Float64))
        g = {"home": k["home_id"].to_numpy(), "away": k["away_id"].to_numpy(), "field": (~k["neutral_site"]).to_numpy().astype(float),
             "hp": k["home_score"].to_numpy(), "ap": k["away_score"].to_numpy()}
        table = season_table("cbb", g, poss=k["p"].to_numpy().astype(float))
        conf = conferences(d)
        ncaa = d.filter(c("tournament_id") == 22)
        if len(ncaa) < 63:                       # not finished (2020: canceled)
            ncaa = ncaa.clear()
        res = [(x["home_id"], x["away_id"]) if x["home_score"] > x["away_score"] else (x["away_id"], x["home_id"]) for x in ncaa.iter_rows(named=True)]
        finish = rounds(res, [("Title game", 1), ("Final Four", 2), ("Elite Eight", 4), ("Sweet 16", 8), ("Round of 32", 16), ("Round of 64", 32), ("First Four", 9)])
        for t, v in table.items():
            m = d.filter((c("home_id") == t) | (c("away_id") == t))
            w = int(((m["home_score"] > m["away_score"]) == (m["home_id"] == t)).sum())
            v.update({"conf": conf.get(t) or "Independent", "w": w, "l": len(m) - w, "finish": finish.get(t)})
        return table, None

    def teams(years=range(FIRST["cbb"], now + 1)):
        out = {}
        for y in years:
            d = sched(y)
            for s in ("home", "away"):
                name_teams(out, d.select(f"{s}_id", f"{s}_location", f"{s}_abbreviation").drop_nulls(f"{s}_location").unique(f"{s}_id", keep="last", maintain_order=True).iter_rows())
        return out
    update("cbb", now, build, APP / "cbb", everything, name=lambda y: f"{y - 1}-{y % 100:02d}", teams=teams)


# ---------------------------------------------------------------- college football

def cfb(everything=False):
    import polars as pl

    from cfb import features as F
    from cfb.config import FIRST_PBP, RAW, current_season
    c = pl.col
    now = current_season()

    @lru_cache(None)
    def sched(y):       # a finished season's own copy can be from before its last games
        d = parquet(f"{SDV}/cfb_schedules/cfb_schedules_{y}.parquet", RAW / "schedules" / f"{y}.parquet" if y == now else None)
        d = d.with_columns(c("game_id", "home_id", "away_id").cast(pl.Int64), c("neutral_site").fill_null(False), c("home_division", "away_division").fill_null("other"))
        return d.filter(c("home_points").is_not_null(), c("away_points").is_not_null(), c("home_points") != c("away_points")).unique("game_id", keep="last", maintain_order=True).sort("start_date", "game_id")

    def build(y):
        d = sched(y)
        if d.is_empty():
            return None
        k = d.filter(c("home_division").is_in(F.D1), c("away_division").is_in(F.D1))
        level = {t: v for s in ("home", "away") for t, v in k.select(f"{s}_id", f"{s}_division").iter_rows()}
        conf = {t: v for s in ("home", "away") for t, v in k.select(f"{s}_id", f"{s}_conference").iter_rows()}
        same = {"CAA": "Coastal Athletic", "OVC-Big South": "Big South-OVC"}
        fcs = {t for t, v in level.items() if v == "fcs"}
        g = {"home": k["home_id"].to_numpy(), "away": k["away_id"].to_numpy(), "field": (~k["neutral_site"]).to_numpy().astype(float),
             "hp": k["home_points"].to_numpy(), "ap": k["away_points"].to_numpy()}
        table = season_table("cfb", g, low=fcs)
        names = sorted(table)
        ix = {t: i for i, t in enumerate(names)}
        for v in table.values():
            v.update(dict.fromkeys(("o_pass", "o_run", "d_pass", "d_run")))
        f = RAW / "pbp" / f"{y}.parquet"
        if y >= FIRST_PBP and f.exists():
            side = {x["game_id"]: (x["home_id"], x["away_id"], not x["neutral_site"]) for x in k.iter_rows(named=True)}
            s = F.team_game_stats([f]).filter(c("game_id").is_in(list(side)))
            rows = [(o, side[i][1] if o == side[i][0] else side[i][0], side[i][2] * (1. if o == side[i][0] else -1.), n * (1 - q), n * q, p, r)
                    for i, o, n, m, p, r in s.select("game_id", "off", "plays", "n_pass", "pass", "run").iter_rows() if o in side[i][:2] for q in [m / n]]
            low = np.array([t in fcs for t in names])
            seen = np.bincount([ix[x[0]] for x in rows], minlength=len(names))
            for key, j, n in (("pass", 5, 4), ("run", 6, 3)):
                q = [x for x in rows if x[j] is not None and x[j] == x[j] and x[n] > 0]
                o, e = per_play(np.array([ix[x[0]] for x in q]), np.array([ix[x[1]] for x in q]), np.array([x[2] for x in q]), np.array([x[j] for x in q]),
                                np.array([x[n] for x in q]), len(names), lam=3.0, low=low)
                for t, i in ix.items():
                    if seen[i] >= 4:
                        table[t].update({f"o_{key}": o[i], f"d_{key}": e[i]})
        finish = {}
        for lev in F.D1:                        # the files have no FCS playoffs before 2013
            games = [x for x in d.sort("start_date").iter_rows(named=True) if x["home_division"] == x["away_division"] == lev and x["season_type"] == "postseason"]
            if lev == "fbs":
                for x in games:
                    w, l = ("home_id", "away_id") if x["home_points"] > x["away_points"] else ("away_id", "home_id")
                    finish[x[w]], finish[x[l]] = ("Playoff", "Playoff") if x["playoff_round_name"] else ("Won bowl", "Lost bowl")
            if games and y != now:              # the last game is the title game
                x = games[-1]
                h = x["home_points"] > x["away_points"]
                finish[x["home_id"]], finish[x["away_id"]] = ("Champions", "Title game") if h else ("Title game", "Champions")
        for t, v in table.items():
            m = d.filter((c("home_id") == t) | (c("away_id") == t))
            w = int(((m["home_points"] > m["away_points"]) == (m["home_id"] == t)).sum())
            v.update({"level": level[t].upper(), "conf": same.get(conf[t], conf[t]), "w": w, "l": len(m) - w, "finish": finish.get(t)})
        return table, set(table) - fcs

    def teams(years=range(FIRST["cfb"], now + 1)):
        out = {}
        for y in years:
            d = sched(y)
            for s in ("home", "away"):
                name_teams(out, d.filter(c(f"{s}_division").is_in(F.D1)).select(f"{s}_id", f"{s}_team", f"{s}_abbreviation").unique(f"{s}_id", keep="last", maintain_order=True).iter_rows())
        return out
    update("cfb", now, build, APP / "cfb", everything, teams=teams)


if __name__ == "__main__":
    run = {"nba": nba, "nfl": nfl, "cbb": cbb, "cfb": cfb}[sys.argv[1]]
    try:
        run("all" in sys.argv)
    except Exception as e:  # noqa: BLE001  (the day's predictions still have to be published; the files stay as they were)
        print(f"::warning::team history not updated: {type(e).__name__}: {e}")
