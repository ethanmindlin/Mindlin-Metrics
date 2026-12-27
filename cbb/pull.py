"""Downloads the men's college basketball data into data/cbb/raw. Finished seasons are fetched once; the current one again every run.

    stats.ncaa.org possessions with lineups, box scores and rosters, and ESPN schedules, from SportsDataverse (CC BY 4.0)
    closing spreads, from ESPN's play-by-play files (2012-13 on; none stored for 2023-24 and 2024-25)
    recruiting stars and grades, from Wikipedia's team-season pages (CC BY-SA 4.0), one bulk export a season,
    kept in cbb/recruits.csv

    python -m cbb.pull              # everything missing, and the current season
    python -m cbb.pull recruits     # also this season's recruiting classes again
"""
import html
import io
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import polars as pl

from cbb.config import FIRST, RAW, RECRUITS, current_season

BASE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
FILES = {"possessions": "ncaa_mbb_possessions/ncaa_mbb_possessions_{}.parquet",
         "player_box": "ncaa_mbb_player_box/ncaa_mbb_player_box_{}.parquet",
         "team_rosters": "ncaa_mbb_team_rosters/ncaa_mbb_team_rosters_{}.parquet",
         "schedule": "ncaa_mbb_schedule/ncaa_mbb_schedule_{}.parquet",
         "espn_box": "espn_mens_college_basketball_player_boxscores/player_box_{}.parquet",        # for the headshots (cbb/comp.py fetches it)
         "sched": "espn_mens_college_basketball_schedules/mbb_schedule_{}.parquet"}
PBP = "espn_mens_college_basketball_pbp/play_by_play_{}.parquet"
WIKI = "https://en.wikipedia.org/w/index.php"
FIRST_CLASS = 2008       # recruiting classes that could still be playing in 2010-11
STAR_GRADE = {5: 95, 4: 84, 3: 77, 2: 70, 1: 65}     # ESPN's 100-point grade for a player with stars only


def get(url, data=None, tries=6):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers={"User-Agent": "cbb-pull/1.0"}), timeout=300) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404 or i == tries - 1:
                raise
            time.sleep(int(e.headers.get("Retry-After") or 0) + 5 * (i + 1))
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


def fetch(job):
    name, y, refresh = job
    out = RAW / f"{name}_{y}.parquet"
    if out.exists() and not refresh:
        return
    try:
        if name == "lines":
            d = pl.read_parquet(io.BytesIO(get(f"{BASE}/{PBP.format(y)}")), columns=["game_id", "home_team_spread"])
            d = d.group_by("game_id").agg(pl.col("home_team_spread").first()).select(pl.col("game_id").cast(pl.Int64), pl.col("home_team_spread").cast(pl.Float64))
            d.write_parquet(out)
        else:
            b = get(f"{BASE}/{FILES[name].format(y)}")
            pl.read_parquet(io.BytesIO(b), n_rows=1)          # a truncated download fails here and leaves the old file
            out.write_bytes(b)
    except Exception as e:  # noqa: BLE001
        before = RAW / f"{name}_{y - 1}.parquet"
        if not out.exists() and refresh and before.exists() and getattr(e, "code", None) == 404:      # not published before the first games
            pl.read_parquet(before).head(0).write_parquet(out)
        if not out.exists():
            raise
        print(f"{name} {y}: kept the saved copy ({type(e).__name__}: {e})")


# ---------------------------------------------------------------------------------------------- recruiting

def export(titles):
    d = {"title": "Special:Export", "pages": "\n".join(titles), "curonly": "1", "action": "submit"}
    x = get(WIKI, urllib.parse.urlencode(d).encode(), tries=8).decode()
    return {html.unescape(m[1]): html.unescape(m[2]) for m in re.finditer(r"<page>\s*<title>(.*?)</title>.*?<text[^>]*?>(.*?)</text>", x, re.S)}


def plain(s):
    return re.sub(r"'{2,}|<[^>]*>", "", re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", s)).strip()


def number(s):
    m = re.search(r"\d+(\.\d+)?", s or "")
    return float(m[0]) if m else None


def parse_class(text):
    """[(name, grade)] of a team page's recruiting table. Grade is ESPN's when given, else the average of the services' stars."""
    out = []
    for m in re.finditer(r"(?i)\{\{\s*College Athlete Recruit Entry(.*?)\}\}\s*(?=\{\{|\n|$)", text, re.S):
        body = re.sub(r"\[\[([^\]|]*)\|([^\]]*)\]\]", r"\2", m[1])
        f = {k.strip().lower(): v for k, v in (x.split("=", 1) for x in body.split("|") if "=" in x)}
        stars = [n for k, v in f.items() if "stars" in k and (n := number(v)) and 1 <= n <= 5]
        g = number(f.get("espn grade"))
        if not (g and 50 <= g <= 100):
            s = sum(stars) / len(stars) if stars else None
            g = STAR_GRADE[int(s)] + (s - int(s)) * (STAR_GRADE.get(int(s) + 1, 95) - STAR_GRADE[int(s)]) if s else None
        name = plain(f.get("recruit", ""))
        if name and g:
            out.append((name, float(g)))
    return out


def recruits(y):
    s = pl.read_parquet(RAW / f"sched_{max(y, FIRST)}.parquet", columns=["home_id", "home_display_name"]).with_columns(pl.col("home_id").cast(pl.Int64))
    s = s.group_by("home_id").agg(pl.col("home_display_name").last(), pl.len()).filter(pl.col("len") >= 5)
    want = {f"{y - 1}–{y % 100:02d} {n} men's basketball team": t for t, n, _ in s.iter_rows()}
    pages, moved, rows = export(want), {}, []
    for title, text in pages.items():
        m = re.match(r"(?i)\s*#REDIRECT\s*\[\[([^\]|#]+)", text)
        if m:
            moved[m[1].strip()] = title
        elif title in want:
            rows += [(y, want[title], n, g) for n, g in parse_class(text)]
    if moved:
        time.sleep(5)
        for title, text in export(moved).items():
            if title in moved:
                rows += [(y, want[moved[title]], n, g) for n, g in parse_class(text)]
    d = pl.DataFrame(rows, schema={"season": pl.Int64, "team_id": pl.Int64, "name": pl.String, "grade": pl.Float64}, orient="row")
    if len(d) < 100:
        raise RuntimeError(f"only {len(d)} recruits for {y}")
    if RECRUITS.exists():
        d = pl.concat([pl.read_csv(RECRUITS, schema=d.schema).filter(pl.col("season") != y), d])
    d.sort("season", maintain_order=True).with_columns(pl.col("grade").round(1)).write_csv(RECRUITS)
    print(f"recruits {y}: {len(pages)} pages, {len(rows)} players")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    now = current_season()
    jobs = [(n, y, y == now) for y in range(FIRST, now + 1) for n in FILES if n != "espn_box"] + [("lines", y, y == now) for y in range(2013, now + 1)]
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(fetch, [j for j in jobs if j[1] < now]))
        list(ex.map(fetch, [j for j in jobs if j[1] == now]))
    have = set(pl.read_csv(RECRUITS)["season"]) if RECRUITS.exists() else set()
    for y in range(FIRST_CLASS, now + 1):
        if y not in have or (y == now and "recruits" in sys.argv):
            try:
                recruits(y)
                time.sleep(8)
            except Exception as e:  # noqa: BLE001  (the ratings work without a class; next run tries again)
                print(f"recruits {y} failed: {type(e).__name__}: {e}")
    print("raw files:", len(list(RAW.glob("*.parquet"))))


if __name__ == "__main__":
    main()
