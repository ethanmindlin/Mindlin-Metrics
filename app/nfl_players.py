"""The NFL Player Rankings page: one position at a time, from app/data/nfl/players/<season>.json (nfl/player_rankings.py)."""
import json
from functools import lru_cache

from shiny import reactive, render, ui

from team_seasons import ALL, ENOUGH

ROWS = 200           # most players shown in All Time
POSITIONS = [("QB", "QB"), ("RB", "RB"), ("WR", "WR"), ("TE", "TE"), ("EDGE", "Edge"), ("DT", "Interior DL"), ("LB", "LB"),
             ("CB", "CB"), ("S", "Safety"), ("K", "Kicker")]
SHARES = [(0.2, "20%"), (0.35, "35%"), (0.5, "50%"), (0.7, "70%")]
# key: (label, format, meaning). Formats: a number of decimals, + for a sign, % for a share
STATS = {
    "games": ("G", "0", "Games played"),
    "snap_share": ("Snap %", "0%", "Share of his team's defensive snaps this season"),
    "dropbacks": ("DB", "0", "Dropbacks: pass attempts and sacks"),
    "passing_yards": ("YDS", "0", "Passing yards"), "passing_tds": ("TD", "0", "Passing touchdowns"),
    "passing_interceptions": ("INT", "0", "Interceptions thrown"),
    "epa_db": ("EPA/DB", "+2", "Points added per dropback"),
    "cpoe": ("CPOE", "+1", "Completion % over expected, given each throw's difficulty"),
    "ttt": ("Time", "2", "Average seconds from snap to throw. Style, not in the score"),
    "adot_qb": ("Depth", "1", "Average yards in the air per throw. Style, not in the score"),
    "aggr": ("Tight %", "1", "Share of throws into tight coverage (a defender within a yard). Style, not in the score"),
    "bad_pct": ("Bad throw %", "1%", "Share of throws charted as off target"),
    "pressure_faced": ("Pressured %", "1%", "Share of dropbacks under pressure. Mostly his line, so not in the score"),
    "sack_pct": ("Sack %", "1%", "Share of dropbacks ending in a sack"),
    "rush_epa_g": ("Rush EPA/G", "+1", "Points added per game on his designed runs and scrambles"),
    "carries": ("CAR", "0", "Carries"), "rushing_yards": ("YDS", "0", "Rushing yards"), "rushing_tds": ("TD", "0", "Rushing touchdowns"),
    "ryoe_att": ("RYOE/att", "+2", "Rushing yards over expected per carry: against what an average back gains with the same blocking and defenders"),
    "ryoe": ("RYOE", "+0", "Total rushing yards over expected"),
    "epa_car": ("EPA/car", "+2", "Points added per carry"),
    "ybc": ("Before contact", "1", "Yards before contact per carry. Mostly blocking, so not in the score"),
    "yac_con": ("After contact", "1", "Yards after contact per carry"),
    "broken": ("Broken tkl %", "1%", "Broken tackles per carry or catch"),
    "box8": ("8+ box %", "1", "Share of carries against eight or more defenders in the box. Not in the score"),
    "receiving_yards": ("REC YDS", "0", "Receiving yards"),
    "yds_snap": ("Yds/pass snap", "2", "Receiving yards per pass play he was on the field for (estimated)"),
    "epa_tgt": ("EPA/tgt", "+2", "Points added per target"),
    "targets": ("TGT", "0", "Targets"), "receptions": ("REC", "0", "Catches"), "receiving_tds": ("TD", "0", "Receiving touchdowns"),
    "sep": ("Separation", "1", "Average yards to the nearest defender when the ball arrives"),
    "cushion": ("Cushion", "1", "Average yards the defender lines up off him. Not in the score"),
    "yac_oe": ("YAC over exp.", "+1", "Yards after the catch per catch, above what's expected given the defenders"),
    "adot": ("Depth", "1", "Average yards in the air per target. Style, not in the score"),
    "tgt_share": ("Target %", "1%", "Share of his team's targets in the games he played"),
    "air_share": ("Air yards %", "1%", "Share of his team's air yards in the games he played"),
    "drop_pct": ("Drop %", "1%", "Drops per target"),
    "press_pct": ("Pressure %", "1%", "Pressures per pass play he was on the field for (estimated)"),
    "pressures": ("PRESS", "0", "Pressures: hurries, hits and sacks"), "hurries": ("HUR", "0", "Hurries"),
    "hits": ("QB hits", "0", "Quarterback knockdowns"), "def_sacks": ("SACK", "1", "Sacks"),
    "def_tackles_for_loss": ("TFL", "0", "Tackles for loss"), "tfl_pct": ("TFL %", "1%", "Tackles for loss per snap"),
    "tackles": ("TKL", "0", "Tackles, solo and assisted"), "tkl_pct": ("Tackle %", "1%", "Tackles per snap"),
    "miss_pct": ("Missed tkl %", "1%", "Missed tackles per attempt"),
    "cov_tgt": ("TGT", "0", "Throws at him in coverage"),
    "yds_cov": ("Yds/pass snap", "2", "Yards allowed per pass play he was on the field for (estimated): lower is better"),
    "yds_tgt": ("Yds/tgt", "1", "Yards allowed per throw at him"), "cmp_allowed": ("Cmp %", "1%", "Completion % allowed"),
    "rating_allowed": ("Rating", "0", "Passer rating allowed on throws at him"),
    "def_interceptions": ("INT", "0", "Interceptions"), "def_pass_defended": ("PD", "0", "Passes defended"),
    "ball_pct": ("INT+PD %", "1%", "Interceptions and passes defended per pass play on the field (estimated)"),
    "fg_made": ("FG", "0", "Field goals made"), "fg_n": ("FGA", "0", "Field goals tried"),
    "fg_over": ("Over exp.", "+1", "Field goals made above what an average kicker makes from the same distances"),
    "fg_oe": ("Per kick", "+1%", "Field goal % over expected"),
    "fg50": ("50+ made", "0", "Field goals made from 50 yards or more"), "fg50_n": ("50+ tried", "0", "Field goals tried from 50 yards or more"),
}
PHONE = {"QB": "EPA/DB|CPOE", "RB": "YDS|RYOE/att", "WR": "REC YDS|Separation", "TE": "REC YDS|Separation", "EDGE": "Pressure %|SACK",
         "DT": "Pressure %|SACK", "LB": "TKL|Yds/pass snap", "CB": "Yds/pass snap|PD", "S": "Yds/pass snap|PD", "K": "FG|Over exp."}
LOW_FIRST = {"bad_pct", "sack_pct", "drop_pct", "miss_pct", "yds_cov", "yds_tgt", "cmp_allowed", "rating_allowed", "passing_interceptions",
             "pressure_faced"}
IN_SCORE = {
    "QB": "EPA per dropback (35%), completion % over expected (20%), rushing EPA (15%), and sack, bad-throw and interception rates (10% each)",
    "RB": "yards over expected per carry (35%), yards after contact (20%), broken tackles and receiving yards per pass snap (15% each), "
          "EPA per carry (10%) and per target (5%)",
    "WR": "yards per pass snap (35%), target share and EPA per target (20% each), separation and yards after catch over expected "
          "(10% each), drops (5%)",
    "EDGE": "pressure rate (45%), sack and tackle-for-loss rates (20% each), QB hits (10%), missed tackles (5%)",
    "DT": "pressure rate (40%), tackle-for-loss rate (30%), sack rate (15%), QB hits (10%), missed tackles (5%)",
    "LB": "tackle rate, tackle-for-loss rate and yards allowed per pass snap (20% each), missed tackles and interceptions + passes defended "
          "(15% each), pressure rate (10%)",
    "CB": "yards allowed per pass snap (40%), interceptions + passes defended (30%), completion % allowed (20%), missed tackles (10%)",
    "S": "yards allowed per pass snap and interceptions + passes defended (30% each), tackle rate and missed tackles (15% each), "
         "tackle-for-loss rate (10%)",
    "K": "field goal % over expected, from each kick's distance",
}
IN_SCORE["TE"] = IN_SCORE["WR"]


def text(v, fmt):
    if v is None:
        return "-"
    share, fmt = fmt.endswith("%"), fmt.rstrip("%")
    v = v * 100 if share else v
    return f"{v:+,.{fmt[1]}f}" if fmt[0] == "+" else f"{v:,.{fmt}f}"


def shade(p):
    """Blue above the position's middle, orange below, stronger toward the ends."""
    if p is None or 40 <= p <= 60:
        return None
    a = (abs(p - 50) - 10) / 40 * 0.32
    return f"background:rgba({'37,125,224' if p > 50 else '244,114,48'},{a:.2f})"


def nth(p):
    p = min(99, max(1, round(p)))
    return f"{p}{'th' if 10 < p < 14 else {1: 'st', 2: 'nd', 3: 'rd'}.get(p % 10, 'th')}"


@lru_cache(12)
def _load(path, mtime):
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(1)
def everyone(files):
    """All Time: every season's players in one list per position. The last season joins once it's most of the way through."""
    out = {"season": ALL, "charted": 1.0, "now": None, "positions": {p: [] for p, _ in POSITIONS}}
    for i, (path, mtime) in enumerate(files):
        d = _load.__wrapped__(path, mtime)
        if i == len(files) - 1 and d["week"] < ENOUGH["nfl"] + 1:
            continue
        if i == len(files) - 1 and d["week"] < 18:
            out["now"] = d["season"]
        for p, rows in d["positions"].items():
            out["positions"][p] += [{**r, "season": d["season"]} for r in rows]
    return out


def register(input, output, folder, tm, badge, headshot):
    position, least, order = reactive.value("QB"), reactive.value(0.35), reactive.value(("score", True))

    def load(season):
        if season == ALL:
            return everyone(tuple((p, p.stat().st_mtime) for p in sorted(folder.glob("*.json"))))
        path = folder / f"{season}.json"
        return _load(path, path.stat().st_mtime)

    def seasons():
        return sorted((p.stem for p in folder.glob("*.json")), reverse=True)

    @reactive.effect
    @reactive.event(input.nfl_pl_pos)
    def _pos():
        if input.nfl_pl_pos() in dict(POSITIONS):
            position.set(input.nfl_pl_pos())
            order.set(("score", True))

    @reactive.effect
    @reactive.event(input.nfl_pl_min)
    def _min():
        least.set(float(input.nfl_pl_min()))

    @reactive.effect
    @reactive.event(input.nfl_pl_sort)
    def _sort():
        k = input.nfl_pl_sort()
        cur, desc = order()
        order.set((k, not desc) if k == cur else (k, k != "name" and k not in LOW_FIRST))

    def segs(name, items, on, label):
        return ui.div(ui.span(label, class_="muted"), *[
            ui.tags.a(text_, class_="seg" + (" active" if k == on else ""),
                      onclick=f"Shiny.setInputValue('{name}', '{k}', {{priority: 'event'}})") for k, text_ in items], class_="segs")

    def page():
        have = seasons()
        with reactive.isolate():
            chosen = input.nfl_pl_season() if "nfl_pl_season" in input else None
        return ui.TagList(
            ui.div(ui.div(ui.h1("Player Rankings"),
                          ui.div(ui.input_text("nfl_pl_find", "Find a player or team", placeholder="Name"),
                                 ui.input_select("nfl_pl_season", "Season", {have[0]: have[0], ALL: "All time", **{s: s for s in have[1:]}},
                                                 selected=chosen if chosen in have or chosen == ALL else have[0]), class_="rapm-pick"),
                          class_="card-head aw-head"),
                   ui.output_ui("nfl_pl_picks"), class_="card aw-intro"),
            ui.output_ui("nfl_pl_body"))

    @output(id="nfl_pl_picks")
    @render.ui
    def _picks():
        pos = position()
        return ui.TagList(segs("nfl_pl_pos", POSITIONS, pos, "Position:"),
                          segs("nfl_pl_min", SHARES, least(), "Played at least:") if pos != "K" else None)

    @output(id="nfl_pl_body")
    @render.ui
    def _body():
        d = load(input.nfl_pl_season())
        pos, (col, desc) = position(), order()
        players, ever = d["positions"][pos], d["season"] == ALL
        kicker = pos == "K"
        rows = [r for r in players if (r["reg"] if kicker else r["share"] >= least())]
        if not rows:
            return ui.div(ui.p("Nobody has played that much yet.", class_="muted"), class_="card")
        cols = list(rows[0]["s"])
        value = (lambda r: r["name"]) if col == "name" else (lambda r: r["season"]) if col == "season" and ever else (lambda r: r["score"]) if col == "score" or col not in cols else (
            lambda r: r["s"][col][0])
        known = sorted((r for r in rows if value(r) is not None), key=value, reverse=desc)
        rows = known + [r for r in rows if value(r) is None]
        n, words = len(rows), (input.nfl_pl_find() or "").lower().split()
        rows = [r for r in rows if all(w in f"{r['name']} {r['team']} {tm(r['team'])['full']} {r.get('season', '')}".lower() for w in words)]
        best = sorted((value(r) for r in known), reverse=col not in LOW_FIRST and col != "name")
        place = {}
        for i, v in enumerate(best, 1):
            place.setdefault(v, i)

        def th(k, label, tip, cls="num"):
            arrow = (" \u25BC" if desc else " \u25B2") if k == col else ""
            return ui.tags.th(label + arrow, class_=f"sortable {cls}" + (" sorted" if k == col else ""), title=tip,
                              onclick=f"Shiny.setInputValue('nfl_pl_sort', '{k}', {{priority: 'event'}})")

        def cell(k, pair):
            v, p = pair
            return ui.tags.td(text(v, STATS[k][1]), ui.div(nth(p), class_="zsub") if p is not None and v is not None else None,
                              class_="num", style=shade(p) if v is not None else None)
        body = []
        for r in rows[:ROWS] if ever else rows:
            pic = ui.tags.img(src=headshot + r["pic"], class_="headshot", alt="", loading="lazy",
                              onerror="this.style.visibility='hidden'") if r["pic"] else ui.div(class_="headshot")
            who = ui.div(pic, ui.div(ui.div(r["name"], class_="pname"),
                                     ui.div(badge(tm(r["team"]), "xs"), r["team"], ui.span(f"\u00B7 {r['season']}", class_="m-only") if ever else None, class_="aw-team muted")), class_="aw-player")
            body.append(ui.tags.tr(ui.tags.td(str(place.get(value(r), "-")), class_="rank"), ui.tags.td(who),
                                   ui.tags.td(f"{r['season']}" + ("*" if r["season"] == d["now"] else ""), class_="num") if ever else None,
                                   ui.tags.td(f"{r['score']:.0f}", class_="num strong", style=shade(r["score"])),
                                   *[cell(k, r["s"][k]) for k in cols]))
        head = ui.tags.tr(ui.tags.th("#", class_="rank"), th("name", "Player", "Sort by name", ""), th("season", "Season", "Sort by season") if ever else None,
                          th("score", "Score", "Overall score, 0 to 100"), *[th(k, *STATS[k][::2]) for k in cols])
        label = dict(POSITIONS)[pos]
        pool = "kickers with a try every other game or so" if kicker else f"{label} regulars (35% of snaps)"
        late = ("" if d["charted"] > 0.995 or pos == "K" else
                f" Pro-Football-Reference has charted {d['charted']:.0%} of this season's games so far; its stats (pressures, contact, "
                "drops, coverage) skip the rest.")
        notes = [
            ("Score. ", f"For this position: {IN_SCORE[pos]}. Each stat is measured against the average regular and counts "
             "less when the sample is small or the stat is mostly luck. 50 is an average regular."),
            ("Small numbers. ", f"Percentile among {pool} that season; higher is always better, and columns without one "
             "describe style or volume."),
        ]
        if not kicker:
            notes += [("Pass snaps. ", "Nobody publishes routes, pass rushes or coverage snaps during a season, so these are "
                       "estimated: his snaps in each game times the share of plays that were passes." + late),
                      ("What it misses. ", {"QB": "The line, receivers and play-calling around him.",
                                            "RB": "Pass blocking, and how good his line is beyond the expected-yards model.",
                                            "WR": "Blocking, and the quarterback throwing to him.", "TE": "Blocking, a big part of the job for some, "
                                            "and the quarterback throwing to him."}.get(
                          pos, "Assignments: coverage help, double teams and who he lines up against. Coverage stats swing a lot from "
                               "year to year." if pos in ("LB", "CB", "S") else "Double teams, and run defense beyond tackles for loss."))]
        if pos in ("QB", "RB", "WR", "TE"):
            notes.append(("Dashes. ", "Next Gen Stats only lists players with enough volume; a missing stat counts as average in the score."))
        count = None
        if ever:
            count = ui.div(
                ui.p("The score is already measured against the average regular at the position that season, so it compares across years as it is. The percentiles under the stats are that season's too.",
                     class_="muted"),
                ui.p(f"{n:,} player-seasons since {min(r['season'] for r in players)}" + (f"; {len(rows):,} match the search" if words else "")
                     + (f"; showing the first {ROWS}." if len(rows) > ROWS else ".") + (f" * {d['now']} is still going." if d["now"] else ""), class_="muted small"), class_="card-head col")
        return ui.TagList(
            ui.div(count, ui.div(ui.tags.table(ui.tags.thead(head), ui.tags.tbody(*body), class_="aw-table pl-table",
                                        data_m="Score|" + PHONE[pos]), class_="aw-scroll"), class_="card"),
            ui.div(ui.div(ui.h2("How it works"), class_="card-head col"),
                   *[ui.p(ui.span(a, class_="strong"), b) for a, b in notes],
                   ui.tags.details(ui.tags.summary("What each stat means"),
                                   *[ui.p(ui.span(f"{STATS[k][0]}. ", class_="strong"), STATS[k][2] + ".") for k in cols]),
                   class_="card about"))
    return page
