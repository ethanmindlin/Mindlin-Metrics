"""Contracts for the NBA's Balance Sheet: every team's salaries this season and after, and what a dollar of salary buys.

    python nba_contracts.py pull     # basketball-reference.com's 30 team contract pages -> site_data/contracts.json (once a week)
    python nba_contracts.py build    # with this season's Impact -> app/data/contracts.json (daily)

Salaries: the season's own salary for every player under contract, and the money still owed to players a team waived. Two-way
players have none and don't count. Cap holds and unlikely bonuses aren't included, so a team's official number can differ a little.
Between pulls, build moves traded players to their new team (traded()), from the rosters the daily update downloads.
"""
import argparse
import html
import json
import re
import time
from datetime import date

import numpy as np

from awards import BBREF_SLEEP, norm_name
from config import CURRENT_SEASON, LAST_SEASON_START, ROOT, season_str

SITE = ROOT / "site_data"
OUT = ROOT / "app" / "data"
CACHE = ROOT / "data" / "raw" / "contracts"
BBREF = {"BRK": "BKN", "CHO": "CHA", "PHO": "PHX"}      # its team codes, where they differ
ALIASES = {"ronholland": "ronaldholland"}                # its name -> the NBA's, where awards.norm_name can't tell
# Cap, tax line, first and second apron, $ millions. 2026-27 is set (pr.nba.com). 2027-28 is the league's September 2026 projection: it gave
# the cap and tax, and the aprons rise as much as the cap. After that every line grows GROWTH a year, the rise of both those seasons.
LINES = {"2026-27": (164.961, 200.428, 209.015, 221.686), "2027-28": (176.0, 213.0, 223.0, 236.5)}
SET = {"2026-27"}
GROWTH = 1.067
MIN_MPG = 5                # as on Player Rankings: this many minutes for every game of the season
LEAST = 1.3                # $ millions: less than any full-season contract, so the deal covers only part of the season
CODES = "ATL BOS BRK CHI CHO CLE DAL DEN DET GSW HOU IND LAC LAL MEM MIA MIL MIN NOP NYK OKC ORL PHI PHO POR SAC SAS TOR UTA WAS".split()


def text(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def parse(page):
    """One team's players: [{name, bref, age, pay: [per season, None after the deal], opt: [None, "player" or "team"], waived, notes}]."""
    years = re.findall(r'<th aria-label="(\d{4}-\d\d)" data-stat="y\d"', page)
    years = list(dict.fromkeys(years))
    notes = dict(re.findall(r'(?s)<t[hd][^>]*data-stat="player"[^>]*>.*?/players/\w/(\w+)\.html.*?data-stat="notes"[^>]*>(.*?)</td>', page))
    out = []
    for row in re.findall(r"(?s)<tr.*?</tr>", page):
        who = re.search(r"/players/\w/(\w+)\.html'?\"?>([^<]+)<", row)
        cells = re.findall(r'(?s)<td class="([^"]*)" data-stat="y(\d)"(?: csk="(\d*)")?[^>]*>', row)
        if not who or not cells:
            continue
        age = re.search(r'data-stat="age_today"\s*>(\d+)', row)
        gtd = re.search(r'data-stat="remain_gtd" csk="(\d+)"', row)
        out.append({"name": html.unescape(who[2]), "bref": who[1], "age": int(age[1]) if age else None,
                    "pay": [int(c[2]) if c[2] else None for c in cells],
                    "opt": ["player" if "salary-pl" in c[0] else "team" if "salary-tm" in c[0] else None for c in cells],
                    "gtd": int(gtd[1]) if gtd else 0, "waived": "partial_table" in row[:60], "notes": text(notes.get(who[1], ""))})
    return years, out


def pull(cached=False):
    import requests
    CACHE.mkdir(parents=True, exist_ok=True)
    teams, years = {}, None
    for code in CODES:
        f = CACHE / f"{code}.html"
        if not (cached and f.exists()):
            r = requests.get(f"https://www.basketball-reference.com/contracts/{code}.html", headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
            r.raise_for_status()
            r.encoding = "utf-8"
            f.write_text(r.text, encoding="utf-8")
            time.sleep(BBREF_SLEEP)
        y, players = parse(f.read_text(encoding="utf-8"))
        if len(players) < 10 or (years and y != years):
            raise SystemExit(f"{code}: the contract page doesn't look right ({len(players)} players, seasons {y})")
        years, teams[BBREF.get(code, code)] = y, players
    (SITE / "contracts.json").write_text(json.dumps({"pulled": date.today().isoformat(), "years": years, "teams": teams}, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{sum(map(len, teams.values()))} contracts, {years[0]} to {years[-1]}")



def rookie_scale(notes, options):
    """Is this season's pay from a first-round pick's rookie deal? Four years, the last two at the team's option, at a price set by the pick."""
    signed = re.search(r"Signed (?:4-yr\S* )?rookie scale contract (?!ext)(?:on )?\w+ \d+, (\d{4})", notes)
    if not signed and re.search(r"\d{4}-\d\d and \d{4}-\d\d are team options", notes):
        signed = re.search(r"Signed 4-yr\S* contract (?:on )?\w+ \d+, (\d{4})", notes)
    return bool(signed) and int(signed[1]) > LAST_SEASON_START - 4


def leave_out(X, y, folds=10, rounds=10):
    """Typical error (RMSE) of a least-squares fit on players it wasn't fitted to."""
    rng, errors = np.random.default_rng(1), []
    for _ in range(rounds):
        fold, guess = rng.permutation(len(y)) % folds, np.zeros(len(y))
        for k in range(folds):
            b = np.linalg.lstsq(X[fold != k], y[fold != k], rcond=None)[0]
            guess[fold == k] = X[fold == k] @ b
        errors.append(np.sqrt(np.mean((y - guess) ** 2)))
    return round(float(np.mean(errors)), 3)


def cap_lines(years):
    out, last = [], None
    for y in years:
        last = LINES.get(y) or tuple(x * GROWTH for x in last)
        out.append([round(x, 3) for x in last])
    return out


def traded(teams):
    """{(old team, name): new team} for players traded since the last pull. The rosters alone can't tell a trade from a player who was
    waived and signed elsewhere, whose old team still pays him. So a player only moves if his old team got someone back and his new
    team gave someone up. A trade for picks alone waits for the next pull."""
    abbr = {k: t["abbr"] for k, t in json.loads((OUT / "teams.json").read_text(encoding="utf-8")).items()}
    now = {norm_name(n): abbr[t] for t, names in json.loads((SITE / "rosters.json").read_text(encoding="utf-8")).items() for n in names}
    moves = {}
    for team, players in teams.items():
        for p in players:
            key = norm_name(p["name"])
            to = now.get(ALIASES.get(key, key), team)
            if to != team and any(p["pay"]) and not p["waived"]:
                moves[team, p["name"]] = to
    while True:                                    # dropping one player can leave another without a trade partner
        gave, got = {t for t, _ in moves}, set(moves.values())
        keep = {k: to for k, to in moves.items() if k[0] in got and to in gave}
        if len(keep) == len(moves):
            return moves
        moves = keep


def build():
    d = json.loads((SITE / "contracts.json").read_text(encoding="utf-8"))
    moves = traded(d["teams"])
    for (team, name), to in moves.items():
        p = next(p for p in d["teams"][team] if p["name"] == name)
        d["teams"][team].remove(p)
        d["teams"][to].append(p)
        print(f"traded since the last pull: {name}, {team} to {to}")
    rapm = json.loads((OUT / "rapm.json").read_text(encoding="utf-8"))
    if CURRENT_SEASON not in d["years"]:
        raise SystemExit(f"the contracts start in {d['years'][0]}: run pull")
    at = d["years"].index(CURRENT_SEASON)          # after a season change, until the next pull
    now = {norm_name(p["name"]): p for p in rapm["players"]}
    ids = {norm_name(r[1]): r[0] for f in sorted((OUT / "players").glob("*.json"))[-4:] for r in json.loads(f.read_text(encoding="utf-8"))["rapm"]}
    ids |= {k: p["id"] for k, p in now.items()}
    games = max(p["games"] for p in rapm["players"])
    teams, rows = {}, []
    for team, players in d["teams"].items():
        teams[team] = []
        for p in players:
            key = norm_name(p["name"])
            key = ALIASES.get(key, key)
            pay, opt = p["pay"][at:], p["opt"][at:]
            rookie = rookie_scale(p["notes"], opt)
            two_way = not any(pay)
            if two_way and p["waived"]:
                continue
            teams[team].append({"id": ids.get(key), "name": p["name"], "age": p["age"], "pay": pay, "opt": opt,
                                **({"waived": 1} if p["waived"] else {}), **({"rookie": 1} if rookie else {}), **({"two_way": 1} if two_way else {})})
            me = now.get(key)
            if pay[0] and pay[0] / 1e6 >= LEAST and not p["waived"] and me and me["min"] >= MIN_MPG * games:
                rows.append({"id": me["id"], "name": p["name"], "team": team, "pay": round(pay[0] / 1e6, 3), "impact": me["impact"], "mpg": me["mpg"],
                             "rookie": int(rookie), "left": sum(bool(x) for x in pay)})
        teams[team].sort(key=lambda p: [-(x or 0) for x in p["pay"]])
    vets = [r for r in rows if not r["rookie"]]
    x, y = np.array([r["pay"] for r in vets]), np.array([r["impact"] for r in vets])
    one = np.ones_like(x)
    fits = {"ratio": leave_out(np.c_[x], y), "line": leave_out(np.c_[one, x], y), "curve": leave_out(np.c_[one, x, x ** 2], y),
            "log": leave_out(np.c_[one, np.log(x)], y), "none": leave_out(np.c_[one], y)}
    slope, start = np.polyfit(x, y, 1)
    rate = float(x.sum() / y.sum())                # $ millions veterans are paid for each point of Impact
    for r in rows:
        r["per"] = round(r["impact"] / r["pay"] * 10, 3)
        r["worth"] = round(r["impact"] * rate, 2)
        r["over"] = round(r["worth"] - r["pay"], 2)
    out = {"season": CURRENT_SEASON, "pulled": d["pulled"], "through": rapm["through"], "years": d["years"][at:], "lines": cap_lines(d["years"])[at:],
           "set": [y in SET for y in d["years"][at:]], "teams": teams,
           "value": {"rate": round(rate, 2), "n": len(vets), "slope": round(float(slope), 4), "start": round(float(start), 3), "fits": fits, "least": MIN_MPG * games, "players": rows}}
    (OUT / "contracts.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{len(rows)} players ranked, {len(vets)} veterans: ${rate:.1f}M a point; errors {fits}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("do", choices=["pull", "build"])
    ap.add_argument("--cached", action="store_true", help="use the pages already downloaded")
    args = ap.parse_args()
    if args.do == "pull":
        pull(args.cached)
    else:
        build()
