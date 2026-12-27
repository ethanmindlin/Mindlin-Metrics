"""Player-seasons and team stats since 2010-11 for the CBB Historical Comps page (app/player_comp.py and app/cbb_history.py do the comparing).

    python -m cbb.comp        # this season, and any finished season without a final file
    python -m cbb.comp all    # rebuild every one

Writes app/data/cbb/comp/<season>.json and app/data/cbb/extra/<season>.json (what teams allowed, and ESPN's ids for players it has a
headshot of: nearly every regular since 2018-19, some from 2014-15 on), after cbb.rapm: RAPM comes from its files and covers the season and up to two before it. 3-point
talent is a player's 3-point percentage above the league's over this season and earlier ones (each one back counting less), pulled
toward average by 120 attempts, the rate the ratings use to take luck out.
"""
import json
import re
import sys
import unicodedata

import numpy as np
import polars as pl

from cbb import players as P
from cbb import pull
from cbb.config import FIRST, PROCESSED, RAW, ROOT, current_season

RAPM = ROOT / "app" / "data" / "cbb" / "rapm"
OUT = ROOT / "app" / "data" / "cbb" / "comp"
EXTRA = ROOT / "app" / "data" / "cbb" / "extra"
LEAST = 200              # minutes to be in the file
TALENT_K = 120.0
SUMS = ["mins", "pts", "ast", "tov", "stl", "blk", "fga", "fgm", "tpa", "tpm", "fta", "ftm", "orb", "drb", "rima", "rimm", "mida", "midm"]
COLS = ["id", "name", "team", "abbr", "cls", "listed", "height", "g", "min", "pts", "reb", "ast", "tov", "stl", "blk", "fga", "fgm", "tpa", "tpm", "fta", "ftm",
        "ast_pct", "orb_pct", "drb_pct", "rim", "rim_m", "mid", "mid_m", "talent", "off", "def", "rapm"]


TEAM_COLS = ["rim", "mid", "three", "ast_pct", "height", "efg", "tov_pct", "oreb_pct", "ft_rate"]
OPP_COLS = ["opp_efg", "opp_tov", "opp_oreb", "opp_ft"]
ROSTER = 10


def team_stats(b, s):
    """{team id: [TEAM_COLS, then its players by minutes: name, games, minutes, points, rebounds, assists]}. b: player-games, s: player totals."""
    t = b.group_by("contest_id", "team").agg(pl.col(SUMS).sum())
    t = t.with_columns(opp=pl.col("drb").sum().over("contest_id") - pl.col("drb")).group_by("team").agg(pl.col(*SUMS, "opp").sum())
    ids = dict(s.select("team", "team_id").unique().iter_rows())
    out = {}
    for r in t.iter_rows(named=True):
        if ids.get(r["team"]) is None:
            continue
        mine = sorted(s.filter(pl.col("team") == r["team"]).iter_rows(named=True), key=lambda p: -p["mins"])
        tall = [(p["ht_inches"], p["mins"]) for p in mine if p["ht_inches"] and p["mins"]]
        shots, poss = r["rima"] + r["mida"] + r["tpa"], r["fga"] - r["orb"] + r["tov"] + .475 * r["fta"]
        if not shots or not tall:
            continue
        v = [r["rima"] / shots, r["mida"] / shots, r["tpa"] / shots, r["ast"] / r["fgm"], sum(h * m for h, m in tall) / sum(m for _, m in tall),
             (r["fgm"] + .5 * r["tpm"]) / r["fga"], r["tov"] / poss, r["orb"] / max(r["orb"] + r["opp"], 1), r["fta"] / r["fga"]]
        out[str(ids[r["team"]])] = [[round(x, 4) for x in v], [[p["clean_name"], p["g"], *(round(p[k] / p["g"], 1) for k in ("mins", "pts")),
                                                              round((p["orb"] + p["drb"]) / p["g"], 1), round(p["ast"] / p["g"], 1)] for p in mine[:ROSTER]]]
    return out


def allowed(b, s):
    """{team id: OPP_COLS}: the four factors of each team's opponents."""
    k = ["fga", "fgm", "tpm", "fta", "orb", "drb", "tov"]
    t = b.group_by("contest_id", "team").agg(pl.col(k).sum())
    t = t.with_columns(pl.col(k).sum().over("contest_id") - pl.col(k), own=pl.col("drb")).group_by("team").agg(pl.col(*k, "own").sum())
    ids = dict(s.select("team", "team_id").unique().iter_rows())
    return {str(ids[r["team"]]): [round(v, 4) for v in ((r["fgm"] + .5 * r["tpm"]) / r["fga"], r["tov"] / (r["fga"] - r["orb"] + r["tov"] + .475 * r["fta"]),
                                                        r["orb"] / max(r["orb"] + r["own"], 1), r["fta"] / r["fga"])]
            for r in t.iter_rows(named=True) if ids.get(r["team"]) is not None and r["fga"]}


def plain(name):
    """A name without accents, punctuation or a suffix, to match two sources."""
    s = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower().replace("-", " ")
    return " ".join(w for w in re.sub(r"[^a-z ]", "", s).split() if w not in ("jr", "sr", "ii", "iii", "iv", "v"))


def photos(y, now, people):
    """{"team id|name": ESPN id} for the (team id, name) pairs in `people` that ESPN has a headshot of."""
    pull.fetch(("espn_box", y, y == now))
    cols = ["athlete_id", "athlete_display_name", "team_id", "athlete_headshot_href"]
    d = pl.read_parquet(RAW / f"espn_box_{y}.parquet", columns=cols).with_columns(pl.col("athlete_id", "team_id").cast(pl.Int64, strict=False)).drop_nulls(cols[:3])
    pictured = set()
    for f in RAW.glob("espn_box_*.parquet"):           # a photo from another season will do
        pictured |= set(pl.read_parquet(f, columns=[cols[0], cols[3]]).drop_nulls()["athlete_id"].cast(pl.Int64))
    at = {(t, plain(n)): i for i, n, t in d.select(cols[:3]).unique().iter_rows() if i in pictured}
    return {f"{t}|{n}": at[t, plain(n)] for t, n in people if (t, plain(n)) in at}


def build(y, now):
    d = json.loads((RAPM / f"{y}.json").read_text(encoding="utf-8"))
    at = {k: i for i, k in enumerate(d["span"])}
    ro = pl.read_parquet(PROCESSED / "players.parquet").filter(pl.col("season") == y).select("team", "player", "team_id", "clean_name", "pid", "ht_inches")
    b = pl.read_parquet(RAW / f"player_box_{y}.parquet", columns=["contest_id", "team", "player", *SUMS]).unique(["contest_id", "team", "player"])
    b = b.with_columns(pl.col(SUMS).cast(pl.Float64).fill_nan(0).fill_null(0)).filter(pl.sum_horizontal(SUMS) > 0)
    t = b.group_by("contest_id", "team").agg(tm=pl.col("mins").sum(), tf=pl.col("fgm").sum(), to=pl.col("orb").sum(), td=pl.col("drb").sum())
    t = t.with_columns(oo=pl.col("to").sum().over("contest_id") - pl.col("to"), od=pl.col("td").sum().over("contest_id") - pl.col("td"))
    on = (pl.col("mins") / (pl.col("tm") / 5).clip(1)).clip(upper_bound=1)
    b = b.join(t, on=["contest_id", "team"]).with_columns(fg_on=on * pl.col("tf") - pl.col("fgm"), orb_on=on * (pl.col("to") + pl.col("od")),
                                                          drb_on=on * (pl.col("td") + pl.col("oo")))
    s = b.group_by("team", "player").agg(pl.len().alias("g"), pl.col(*SUMS, "fg_on", "orb_on", "drb_on").sum()).join(ro, on=["team", "player"])
    team = team_stats(b, s)
    lg = s["tpm"].sum() / s["tpa"].sum()
    old = P.career(y)["three"]
    stats = {}
    for r in s.iter_rows(named=True):
        stats[r["team_id"], r["clean_name"]] = r
    rows = []
    for _, name, tid, cls, pos, one, multi, *_ in d["players"]:
        r, v = stats.get((tid, name)), multi or one
        if r is None or not one or r["mins"] < LEAST or not pos or not r["ht_inches"]:
            continue
        n = lambda k: int(round(r[k]))
        a, m = old.get(r["pid"], (0.0, 0.0))
        rows.append([0, name, tid, d["teams"][str(tid)][1] if str(tid) in d["teams"] else "", cls, pos, int(r["ht_inches"]), r["g"], n("mins"), n("pts"), int(round(r["orb"] + r["drb"])),
                     *(n(k) for k in ("ast", "tov", "stl", "blk", "fga", "fgm", "tpa", "tpm", "fta", "ftm")),
                     round(r["ast"] / max(r["fg_on"], 1), 4), round(r["orb"] / max(r["orb_on"], 1), 4), round(r["drb"] / max(r["drb_on"], 1), 4),
                     *(n(k) for k in ("rima", "rimm", "mida", "midm")),
                     round((r["tpm"] + m + TALENT_K * lg) / (r["tpa"] + a + TALENT_K) - lg, 4) if r["tpa"] + a else None,
                     *(v[at[k]] for k in ("off", "def", "rapm"))])
    games = int(np.percentile([r["g"] for r in stats.values()], 95))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{y}.json").write_text(json.dumps({"season": f"{y - 1}-{y % 100:02d}", "final": y < now, "games": games, "cols": COLS, "teams": d["teams"], "players": rows,
                                               "team_cols": TEAM_COLS, "team_stats": team},
                                              separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    EXTRA.mkdir(parents=True, exist_ok=True)
    f = EXTRA / f"{y}.json"
    faces = json.loads(f.read_text(encoding="utf-8"))["photos"] if f.exists() else {}
    try:
        faces |= photos(y, now, [(r["team_id"], r["clean_name"]) for r in stats.values() if r["mins"] >= LEAST or r["g"] >= 5])
    except Exception as e:  # noqa: BLE001  (keep the ones it had)
        print("headshots not updated:", type(e).__name__, e)
    f.write_text(json.dumps({"season": f"{y - 1}-{y % 100:02d}", "cols": OPP_COLS, "teams": allowed(b, s), "photos": faces}, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"player comparison {y}: {len(rows)} players, {len(faces)} headshots", flush=True)


def main(now=None, everything=False):
    now = now or current_season()
    for y in range(FIRST, now + 1):
        f = OUT / f"{y}.json"
        if y == now or everything or not f.exists() or not (EXTRA / f"{y}.json").exists() or not json.loads(f.read_text(encoding="utf-8"))["final"]:
            build(y, now)


if __name__ == "__main__":
    main(everything="all" in sys.argv)
