"""Every 30 minutes: ESPN's lines and scores, Covers' injury list, then new college basketball predictions.

Reads site_data/cbb/state.json and app/data/cbb/teams.json (cbb/site.py, daily) and updates app/data/cbb/: games/<date>.json from
two days ago on, teams.json (injuries and ratings) and meta.json. A game's prediction stops changing once it tips off (kept for a few
days in site_data/cbb/preds.json, with who was listed out, until cbb/site.py finds it in the game's own file).

cbb/injury_notes.csv holds news the list misses, typed in by hand: team, player, status (Out or Playing), until (the last day it counts), note.

    python -m cbb.live
"""
import csv
import gzip
import html
import json
import re
import sys
import unicodedata
import urllib.request
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from cbb.config import ROOT, current_season

sys.path.insert(0, str(ROOT / "app"))
import cbb_model as K  # noqa: E402

STATE = ROOT / "site_data" / "cbb"
OUT = ROOT / "app" / "data" / "cbb"
SCORES = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/scoreboard?groups=50&limit=500&dates={}"
COVERS = "https://www.covers.com/sport/basketball/ncaab/injuries"
ET = ZoneInfo("America/New_York")
BACK = 3                 # days of finished games kept in state.json
AHEAD = 3                # days of lines to look for
REGULAR = .3             # share of a game that makes a regular (cbb/players.py, out_min)
NOTES = ROOT / "cbb" / "injury_notes.csv"
ALIAS = {"miami-fl-hurricanes": "Miami Hurricanes", "north-carolina-state-wolfpack": "NC State Wolfpack",
         "louisiana-monroe-warhawks": "UL Monroe Warhawks", "utah-runnin-utes": "Utah Utes"}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "cbb-live/1.0", "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=60) as r:
        b = r.read()
    return gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b


def key(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", s.replace(".", "").replace("'", "").replace("-", " "))
    return re.sub(r"[^a-z]", "", s)


def scoreboard(day):
    """{ESPN game id: what the scoreboard says now} for one day."""
    out = {}
    for e in json.loads(get(SCORES.format(day.strftime("%Y%m%d")))).get("events", []):
        c = e["competitions"][0]
        side = {x["homeAway"]: x for x in c["competitors"]}
        o = (c.get("odds") or [None])[0] or {}
        st = c["status"]["type"]
        rank = {k: (v.get("curatedRank") or {}).get("current") for k, v in side.items()}
        out[int(e["id"])] = {
            "time": e["date"], "state": st["state"], "done": bool(st.get("completed")), "name": st["name"], "detail": st.get("shortDetail"),
            "home": int(side["home"]["team"]["id"]), "away": int(side["away"]["team"]["id"]), "neutral": bool(c.get("neutralSite")),
            "score": [int(side["home"].get("score") or 0), int(side["away"].get("score") or 0)] if st["state"] != "pre" else None,
            "rank": {k: r if r and r <= 25 else None for k, r in rank.items()},
            "vegas": -float(o["spread"]) if o.get("spread") is not None else None,
            "tv": ", ".join(n for b in c.get("broadcasts") or [] for n in b.get("names", [])[:1]), "note": (c.get("notes") or [{}])[0].get("headline")}
    return out


def injuries(teams):
    """{team id: [(player name, "Out" or "Questionable", body part, date)]} from Covers' list."""
    t = get(COVERS).decode("utf-8", "ignore")
    by = {key(v["name"] + v["mascot"]): int(i) for i, v in teams.items()}
    out, missed = {}, []
    blocks = re.split(r'<div class="covers-CoversMatchups-teamName">', t)[1:]
    for b in blocks:
        m = re.search(r'/teams/main/([^"]+)"[^>]*>\s*(.*?)<br>\s*<span>(.*?)</span>', b, re.S)
        rows = re.findall(r"/players/\d+/([^'\"]+)['\"][^>]*>\s*(.*?)\s*</a>.*?<b>\s*(.*?)\s*</b>\s*<br>\s*\(?\s*([^)<]*)", b, re.S)
        if not m or not rows:
            continue
        tid = by.get(key(ALIAS.get(m[1], m[1].replace("-", " ")))) or by.get(key(html.unescape(m[2] + m[3])))
        if tid is None:
            missed.append(m[1])
            continue
        for slug, _, status, when in rows:
            st, _, part = html.unescape(status).partition(" - ")
            kind = "Questionable" if re.search(r"(?i)question|day.to.day|game.time|doubt.*pend", st) else "Probable" if re.search("(?i)probable", st) else "Out"
            out.setdefault(tid, []).append((slug.replace("-", " "), kind, part.strip(), when.strip()))
    if len(blocks) < 200:
        raise RuntimeError(f"only {len(blocks)} teams on the injury page")
    return out, missed


def listed_on(text, today):
    """Covers dates have no year: 'Sat, Dec 20'."""
    try:
        d = datetime.strptime(text.split(",")[-1].strip() + f" {today.year}", "%b %d %Y").date()
        return d if d <= today + timedelta(days=2) else d.replace(year=today.year - 1)
    except ValueError:
        return None


def notes(teams, today):
    """{team id: [(player name, "Out" or "Playing", note, "")]} from cbb/injury_notes.csv, without the ones that have run out."""
    by, out = {key(v["name"]): int(i) for i, v in teams.items()}, {}
    with NOTES.open(encoding="utf-8") as f:
        for x in csv.DictReader(f):
            try:
                if date.fromisoformat(x["until"].strip()) >= today:
                    out.setdefault(by[key(x["team"])], []).append((x["player"].strip(), "Out" if key(x["status"]) == "out" else "Playing", x["note"].strip(), ""))
            except (KeyError, ValueError, AttributeError) as e:
                print("injury_notes.csv: can't read", dict(x), type(e).__name__)
    return out


def mark_injuries(teams, inj, today, returns=(), typed=None):
    """Puts each player's status and chance of missing the next game on his team's roster. Returns names that matched nobody.

    Out counts in full. A questionable player's chance comes from the games he has already missed in a row (`returns`: how often a regular
    plays after 1, 2, 3... of them), and so does a regular's who has stopped playing without being on the list. A note counts for nothing
    once he has played since."""
    lost = []

    def chance(p):
        k = p.get("missed") or 0
        return round(1 - returns[min(k, len(returns)) - 1], 3) if k and returns else K.QUESTIONABLE
    for i, t in teams.items():
        t["report"] = []
        for p in t["players"]:
            p.pop("status", None)
            p.pop("miss", None)
            if not p["gp"]:
                p.pop("full", None)
        names, plays, dates = {key(p["name"]): p for p in t["players"]}, set(), {}
        for name, kind, part, when in inj.get(int(i), []) + (typed or {}).get(int(i), []):
            p = names.get(key(name))
            if p is None:         # Covers uses nicknames: same last name and first initial, if only one
                w = name.split()
                near = [q for q in t["players"] if key(q["name"].split()[-1]) == key(w[-1]) and key(q["name"])[:1] == key(name)[:1]]
                p = near[0] if len(near) == 1 else None
            if p is None:
                lost.append(f"{t['name']}: {name}")
                continue
            if kind in ("Probable", "Playing"):
                plays.add(p["name"])
                p.pop("status", None)
                continue
            d, k = listed_on(when, today), p.get("missed")
            if p.get("last") and d and date.fromisoformat(p["last"]) > d:       # he has played since the note
                if k == 0 or (k is None and kind == "Out"):
                    continue
                kind = "Questionable"         # and has missed games again
            p["status"], p["miss"], dates[p["name"]] = kind, 1.0 if kind == "Out" else chance(p), (part, when)
        for p in t["players"]:
            if returns and not p.get("status") and p.get("missed") and p["gp"] >= 3 and K.usual(p) >= REGULAR and p["name"] not in plays:
                p["status"], p["miss"], dates[p["name"]] = "Unlisted", chance(p), ("not on the injury list", "")
            if not p.get("status"):
                p.pop("miss", None)
                continue
            if not p["gp"] and p.get("proj"):
                p["full"] = p["proj"]         # out since before the season: the minutes projected for him
            if K.usual(p) >= .02 or p["val"] > 2:
                part, when = dates[p["name"]]
                t["report"].append({"name": p["name"], "status": p["status"], "part": part, "date": when, "share": K.usual(p), "miss": p["miss"], "missed": p.get("missed") or 0})
        t["report"].sort(key=lambda r: -r["share"])
    return lost


def outs(t):
    return {i: K.missing(p) for i, p in enumerate(t["players"]) if K.missing(p)}


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    s = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    if not path.exists() or path.read_text(encoding="utf-8") != s:
        path.write_text(s, encoding="utf-8")


def main(games=None):
    """`games`: every game of the season (cbb/site.py); without it, only the recent and coming ones in state.json."""
    state = json.loads((STATE / "state.json").read_text(encoding="utf-8"))
    if state["season"] != current_season():
        print("the new season hasn't started")
        return
    pf = STATE / "preds.json"
    preds = json.loads(pf.read_text(encoding="utf-8")) if pf.exists() else {}
    teams, m = json.loads((OUT / "teams.json").read_text(encoding="utf-8")), state["model"]
    jf = STATE / "injuries.json"
    saved = json.loads(jf.read_text(encoding="utf-8")) if jf.exists() else {}
    listed = games or state["games"]
    now = datetime.now(ET)
    today = (now - timedelta(hours=4)).date()        # late games belong to the night before
    board, failed = {}, []
    for k in range(-1, AHEAD + 1):
        try:
            board.update(scoreboard(today + timedelta(days=k)))
        except Exception as e:  # noqa: BLE001
            failed.append(f"scoreboard {k:+d}: {type(e).__name__}: {e}")
    try:
        inj, missed = injuries(teams)
        if saved.get("teams") != json.loads(json.dumps({str(k): v for k, v in inj.items()})):
            saved = {"teams": {str(k): v for k, v in inj.items()}}
        saved["at"] = now.isoformat(timespec="minutes")
        write(jf, saved)
        if missed:
            print("injury page teams not matched:", missed)
    except Exception as e:  # noqa: BLE001  (keep the last list; a day-old one is dropped)
        failed.append(f"injuries: {type(e).__name__}: {e}")
        old = saved.get("at")
        inj = {int(k): v for k, v in saved.get("teams", {}).items()} if old and now - datetime.fromisoformat(old) < timedelta(days=2) else {}
    lost = mark_injuries(teams, inj, today, m.get("returns", []), notes(teams, today))
    if lost:
        print("injured players not on a roster here:", len(lost), lost[:12])
    losses = {}
    for i, t in teams.items():
        losses[i] = K.loss(t, outs(t))
        t["healthy"] = round(K.rating(t, m, K.loss(t)), 2)
        t["rating"] = round(K.rating(t, m, losses[i]), 2)
        back = {t["players"][j]["name"]: v for j, v in K.addbacks(t, m, outs(t)).items()}
        for x in t["report"]:
            x["back"] = round(back[x["name"]], 2)
    days = {}
    known = {g["id"] for g in listed}
    for gid, b in board.items():          # games added since the morning, such as tournament rounds
        if gid not in known and str(b["home"]) in teams and str(b["away"]) in teams:
            d = datetime.fromisoformat(b["time"].replace("Z", "+00:00")).astimezone(ET)
            listed.append({"id": gid, "date": d.date().isoformat(), "time": None, "home": b["home"], "away": b["away"], "neutral": b["neutral"],
                                   "score": None, "vegas": None, "note": b["note"], "rank": [None, None], "pre": None})
    for g in listed:
        b = board.get(g["id"])
        h, a = teams[str(g["home"])], teams[str(g["away"])]
        row = {k: g[k] for k in ("id", "home", "away", "neutral", "note")}
        started = bool(g["score"])
        row.update(score=g["score"], final=started, status=None, time=g["time"], tv=None, vegas=g["vegas"], rank=g["rank"])
        day = g["date"]
        if b:
            when = datetime.fromisoformat(b["time"].replace("Z", "+00:00")).astimezone(ET)
            day = when.date().isoformat()
            tbd = "TBD" in (b["detail"] or "") or when.hour < 9
            row.update(time=None if tbd else when.strftime("%H:%M"), tv=b["tv"] or None, final=b["done"], neutral=b["neutral"], note=b["note"] or g["note"],
                       rank=[b["rank"]["home"], b["rank"]["away"]], status=b["detail"] if b["state"] == "in" else b["detail"] if b["name"] in
                       ("STATUS_POSTPONED", "STATUS_CANCELED") else None)
            started = b["state"] != "pre"
            if started and b["name"] not in ("STATUS_POSTPONED", "STATUS_CANCELED"):
                row["score"] = b["score"]
            if b["vegas"] is not None and not started:
                row["vegas"] = b["vegas"]
        old = preds.get(str(g["id"]))
        if started and old:
            row.update(old)
            row["vegas"] = old["vegas"] if old["vegas"] is not None else g["vegas"]
        elif g["pre"] and started:
            row.update(g["pre"])
        else:
            spread, sd, p, parts = K.predict(h, a, row["neutral"], m, losses[str(g["home"])], losses[str(g["away"])])
            row.update(spread=round(spread, 2), sd=round(sd, 2), p=round(p, 4), parts=[round(v, 2) for _, v in parts])
            if b and not started:
                preds[str(g["id"])] = {k: row[k] for k in ("spread", "sd", "p", "parts", "vegas")} | {
                    "out": [[[r["name"], r["status"][0]] for r in t["report"] if r["share"] >= .1] for t in (h, a)]}
                row["out"] = preds[str(g["id"])]["out"]
        days.setdefault(day, []).append(row)
    keep, first = set(), min(days, default="9")
    for d, gs in days.items():
        gs.sort(key=lambda x: (x["time"] or "99", x["id"]))
        write(OUT / "games" / f"{d}.json", gs)
        keep.add(f"{d}.json")
    for f in (OUT / "games").glob("*.json"):
        if f.name not in keep and (games or f.stem >= first):
            f.unlink()
    recent = {str(g["id"]) for g in listed if g["date"] >= (today - timedelta(days=BACK)).isoformat()}
    write(pf, {k: v for k, v in preds.items() if k in recent})
    write(OUT / "teams.json", teams)
    ranked = {int(k): v for k, v in (state.get("ap") or {}).items()}
    for g in sorted(listed, key=lambda g: g["date"]):
        if g["date"] <= today.isoformat():
            ranked[g["home"]], ranked[g["away"]] = g["rank"]
    if games:          # the half-hourly runs see only the last few days
        write(STATE / "state.json", {**state, "ap": {str(k): v for k, v in ranked.items() if v},
                                     "games": [g for g in games if g["date"] >= (today - timedelta(days=BACK)).isoformat()]})
    for gid, b in board.items():
        ranked[b["home"]], ranked[b["away"]] = b["rank"]["home"], b["rank"]["away"]
    write(OUT / "meta.json", {"updated_at": now.isoformat(timespec="seconds"), "today": today.isoformat(), "season": state["season"], "through": state["through"],
                              "dates": sorted(f.stem for f in (OUT / "games").glob("*.json")), "model": m, "ap": {str(k): v for k, v in ranked.items() if v},
                              "injuries_at": saved.get("at") if inj else None})
    up = [r for r in days.get(today.isoformat(), [])]
    print(f"{len(board)} games on the scoreboard, {sum(b['vegas'] is not None for b in board.values())} with lines, "
          f"{sum(len(t['report']) for t in teams.values())} injured players on {sum(bool(t['report']) for t in teams.values())} teams; {len(up)} games today")
    for f in failed:
        print("FAILED", f)
    if len(failed) >= AHEAD + 2:
        raise SystemExit("no live source answered")


if __name__ == "__main__":
    main()
