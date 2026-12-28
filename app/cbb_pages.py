"""The CBB tab: Game Slate, Team Rankings, Player Rankings, Comparisons (with the game simulator), Historical Comps and About, in the other tabs' style.

Reads app/data/cbb/*.json, written by cbb/site.py (with cbb/rapm.py and cbb/comp.py) every morning and cbb/live.py every 30 minutes. The Game Simulator predicts here
with the same code as the updaters (cbb_model.py).
"""
import json
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist

import numpy as np
from shiny import reactive, render, ui

import box_stats
import cbb_history
import cbb_model as K
import compare_view
import history_view
import player_comp as PC
import player_history_view
import skill_view
import team_seasons
from cfb_pages import shared_opponents
from nfl_pages import badge, colors, cover_chart, donut_svg, injured_cell, ordinal, spread_text, vegas_text

DATA = Path(__file__).parent / "data" / "cbb"
MODEL = "SHAQ"
PAGES = [("games", "Game Slate"), ("rankings", "Team Rankings"), ("players", "Player Rankings"), ("compare", "Comparisons"), ("history", "Historical Comps"), ("about", "About")]
SLATE = [("top25", "Top 25"), ("power", "Power conferences"), ("all", "All")]
POWER = {"ACC", "Big 12", "Big East", "Big Ten", "SEC"}
PARTS = ["Home court", "Net rating", "Roster strength", "Strength of schedule", "Momentum", "Injuries", "Vegas bias", "Over/under expected"]
STARS = {1: "Reached the Final Four", 2: "Lost the national championship game", 3: "Won the national championship"}
NBA_HEADSHOT = "https://cdn.nba.com/headshots/nba/latest/260x190/{}.png"
HEADSHOT = "https://a.espncdn.com/combiner/i?img=/i/headshots/mens-college-basketball/players/full/{}.png&w=260&h=190"
RAPM_SPANS = [("one", "This season"), ("model", "Model value")]
RAPM_ROWS = 200          # most players shown at once
RAPM_ENOUGH = 22         # games before this season joins All Time
SAME_CONF = {"A 10": "A10", "A-10": "A10", "C-USA": "CUSA", "ASUN": "Atlantic Sun", "Southern": "SoCon", "Metro": "MAAC"}       # conferences ESPN has renamed
RAPM_VIEWS = [("detail", "RAPM breakdown"), ("stats", "Box score")]
RAPM_COLS = [   # key, label, format, tooltip, cell class, views
    ("g", "G", "d", "Games played", "", "stats"),
    ("skills", "Primary skills", "", "First his best skill against others at his position, then his best against all players, as on Historical Comps. Players with few minutes have none", "", "stats detail"),
    *[(*c, "stats") for c in box_stats.COLS],
    ("poss", "Poss", ",d", "His team's possessions on offense with him on the floor, in games between Division I teams", "", "detail"),
    ("off", "Off.", "+.1f", "Points per 100 possessions he adds on offense", " stat first", "stats detail"),
    ("def", "Def.", "+.1f", "Points per 100 possessions he takes away on defense: higher is better", " stat", "stats detail"),
    ("rapm", "RAPM", "+.1f", "Points per 100 possessions better than an average Division I player: offense plus defense", " stat first strong", "stats detail"),
    ("box", "Box value", "+.1f", "His value from the box score and his team's schedule, where his RAPM starts", " stat", "detail"),
    ("adj", "Lineup effect", "+.1f", "RAPM minus box value: what his team's results with him on the floor add or take away", " stat", "detail"),
    ("rapm3", "3-yr RAPM", "+.1f", "RAPM over that season and up to two before it, transfers included, each season back counting 80% as much", " stat", "stats detail"),
    ("impact", "Impact", "+.1f", "Points a game he adds over an average Division I player in his minutes", " stat first strong", "stats detail")]
RAPM_ONLY = {"model": {"impact"}, "one": {"box", "adj", "rapm3"}}      # columns only one of the spans has
DOUBT = {"O": "out", "Q": "questionable", "U": "missed the last game, not on the injury list"}
ROTATION = .1            # share of a game that puts a player in the who's-out lists
VARIABLES = {
    "net": ("Net rating", "Points scored minus points allowed per 100 possessions, adjusted for every opponent and for home court, with half the 3-point "
            "and free-throw luck taken out. It starts the season at a preseason rating and moves off it as games come in."),
    "roster": ("Roster strength", "Each player's value (RAPM), weighted by the minutes he's expected to play."),
    "home": ("Home court", "1 when a team is at home, 0 at a neutral site."),
    "bias": ("Vegas bias", f"How far the closing lines of a team's earlier games this season sat from {MODEL}'s. The line on the game itself is never used."),
    "past": ("Over/under expected", f"A team's average margin above or below {MODEL}'s own line in its earlier games this season. The weight is negative: "
             "teams that have beaten their lines have usually been a little lucky, so they're marked down slightly."),
    "out": ("Injuries", "Roster points lost to the players who are out, with their minutes going mostly to the bench. A player in doubt counts by his chance of missing the game."),
    "sos": ("Strength of schedule", "The average net rating of the opponents played. Net rating already adjusts for them, so this is only a small correction."),
    "momentum": ("Momentum", "How a team did against expectations over its last five games."),
}
# change in the backtest's error (points) from each idea, one at a time (cbb/MODEL_PLAN.md)
TESTS = [("Removing half of the 3-point luck", -.026, "Used"), ("Vegas bias", -.025, "Used"), ("Knowing who is out", -.02, "Used"), ("Expecting absences from games already missed", -.008, "Used"),
         ("Recruiting grades for new players", -.006, "Used"), ("Over/under expected", -.005, "Used"), ("Removing half of the free-throw luck", -.004, "Used"),
         ("A 1-point bonus for winning", -.001, "Too small to use"), ("A 3-point bonus for winning", 0.0, "Left out"),
         ("Counting garbage time in full, not 30%", 0.0, "Left out"), ("Rest days", 0.0, "Left out"), ("Counting mismatches a little less", .001, "Left out"),
         ("Counting mismatches much less", .007, "Left out"), ("Counting margins past 25 half", .008, "Left out"),
         ("Recent games counting more", .012, "Left out"), ("Counting margins past 15 half", .024, "Left out")]


def pct(p):
    return ">99%" if p > .995 else "<1%" if p < .005 else f"{p:.0%}"


@lru_cache(maxsize=64)
def curve(spread, sd):
    """The normal curve around a spread as equally likely margins, for the cover chart."""
    d = NormalDist(spread, sd)
    return {d.inv_cdf((i + .5) / 2000): 1 / 2000 for i in range(2000)}


@lru_cache(maxsize=40)
def extra_file(path, stamp):
    return json.loads(path.read_text(encoding="utf-8"))


def extra(season):
    """What teams allowed and players' headshots in a season like 2026-27 (cbb/comp.py)."""
    f = DATA / "extra" / f"{int(season[:4]) + 1}.json"
    return extra_file(f, f.stat().st_mtime_ns) if f.exists() else {}


@lru_cache(maxsize=16)
def day_file(name, stamp):
    return json.loads((DATA / "games" / name).read_text(encoding="utf-8"))


@lru_cache(maxsize=6)
def rapm_file(name, stamp):
    """One season's RAPM: (years the multiyear version covers, {team id: team}, {"one" or "multi": players}, whether it has box scores)."""
    d = json.loads((DATA / "rapm" / name).read_text(encoding="utf-8"))
    ts = {int(i): dict(zip(("name", "abbr", "color", "color2", "logo", "conf"), t), id=int(i)) for i, t in d["teams"].items()}
    has = "stats" in d
    out = {k: [{"name": r[1], "team": ts[r[2]], "cls": r[3], "pos": r[4], **dict(zip(d["span"], r[c])), "adj": r[c][4] - r[c][5],
                **(box_stats.line(dict(zip(d["stats"], r[c + 2]))) if has and r[c + 2] else {"g": r[c][0], "few": set(box_stats.SHOTS)})}
               for r in d["players"] if r[c] and r[2] in ts] for k, c in (("one", 5), ("multi", 6))}
    return d["years"], ts, out, has


def power_conf(conf, season):
    """Whether it was a power conference that season (by the year it ended)."""
    return conf in POWER or conf == "Pac-12" and season <= 2024


def rapm_cols(view, span, longer=True):
    """The columns of a view. longer: whether there are seasons before this one for the 3-yr RAPM."""
    skip = set().union(*(v for k, v in RAPM_ONLY.items() if k != span)) | (set() if longer else {"rapm3"})
    return [c[:5] for c in RAPM_COLS if view in c[5] and c[0] not in skip]


def model_values(rows, longer, teams):
    """This season's players with the value SHAQ predicts with (teams.json) as their RAPM. It's one number, so its offense and defense come
    from the multiyear RAPM, which rates the sides apart, with the difference between the two totals (0.95 correlation) shared evenly."""
    vals = {(int(i), p["name"]): (p, t["tempo"]) for i, t in teams.items() for p in t["players"]}
    sides = {(r["team"]["id"], r["name"]): r for r in longer}
    out = []
    for r in rows:
        k = r["team"]["id"], r["name"]
        if k in vals:
            p, tempo = vals[k]
            x = sides.get(k, r)
            off = x["off"] + (p["val"] - x["rapm"]) / 2
            out.append({**r, "mpg": p["mpg"], "rapm": p["val"], "off": off, "def": p["val"] - off, "impact": p["val"] * p["mpg"] / 40 * tempo / 100})
    return out


def minutes_needed(games):
    """The least minutes a listed player has, from every player's games that season: MIN_MPG for each one the busiest player played."""
    return box_stats.MIN_MPG * max(games, default=0)


@lru_cache(maxsize=2)
def rapm_all(files, now):
    """All Time: every season's players with enough minutes, with off, def and rapm standardized to their season (raw: RAPM before that)."""
    out, c = [], 5
    for name, stamp in files:
        d, season = json.loads((DATA / "rapm" / name).read_text(encoding="utf-8")), int(name[:4])
        rows, at = [r for r in d["players"] if r[c]], {k: i for i, k in enumerate(d["span"])}
        if not rows or (season == now and max(r[c][at["games"]] for r in rows) < RAPM_ENOUGH):
            continue
        ts = {int(i): dict(zip(("name", "abbr", "color", "color2", "logo", "conf"), t), id=int(i)) for i, t in d["teams"].items()}
        for t in ts.values():
            t["conf"] = SAME_CONF.get(t["conf"], t["conf"])
        w, norm = [r[c][at["poss"]] for r in rows], {}
        for k in ("off", "def", "rapm"):         # possession-weighted mean and standard deviation of everyone who played
            m = sum(r[c][at[k]] * x for r, x in zip(rows, w)) / sum(w)
            norm[k] = m, (sum((r[c][at[k]] - m) ** 2 * x for r, x in zip(rows, w)) / sum(w)) ** .5
        g, m = (d["stats"].index(k) for k in ("g", "mins"))
        least = minutes_needed(r[c + 2][g] for r in rows if r[c + 2])
        for r, poss in zip(rows, w):
            v = r[c + 2]
            if v and v[m] >= least and r[2] in ts:
                out.append({"name": r[1], "team": ts[r[2]], "cls": r[3], "pos": r[4], "season": season, "year": f"{season - 1}-{season % 100:02d}", "poss": poss, "raw": r[c][at["rapm"]],
                            **{k: (r[c][at[k]] - m) / sd for k, (m, sd) in norm.items()},
                            **(box_stats.line(dict(zip(d["stats"], v))) if v else {"g": r[c][at["games"]], "few": set(box_stats.SHOTS)})})
    return out


def register(input, output, session):
    """Defines the CBB outputs; returns tabs(), page() and updated() for app.py to place."""

    def reader(name, secs=60):
        @reactive.file_reader(DATA / name, interval_secs=secs)
        def f():
            return json.loads((DATA / name).read_text(encoding="utf-8"))
        return f
    meta, teams, about = reader("meta.json"), reader("teams.json"), reader("about.json")
    current_page = reactive.value("games")

    @reactive.effect
    @reactive.event(input.cbb_nav)
    def _nav():
        if input.cbb_nav() in {k for k, _ in PAGES}:
            current_page.set(input.cbb_nav())

    def tabs():
        return ui.div(*[ui.tags.a(label, class_="tab" + (" active" if current_page() == key else ""),
                                  onclick=f"Shiny.setInputValue('cbb_nav', '{key}', {{priority: 'event'}})") for key, label in PAGES], class_="tabs")

    def page():
        return {"games": games_page, "rankings": rankings_page, "players": players_page, "history": history_page, "compare": compare_page, "about": about_page}[current_page()]()

    def updated():
        t = datetime.fromisoformat(meta()["updated_at"])
        return f"Updated {t.strftime('%b %d, %I:%M %p').replace(' 0', ' ')} ET"

    def tm(i):
        return teams()[str(i)]

    def ap(i):
        return meta()["ap"].get(str(i))

    def seed(i, rank=None):
        r = rank if rank is not None else ap(i)
        return ui.span(f"{r} ", class_="cfb-seed", title="AP poll rank") if r else None

    def filters(level_id, levels, lev, conf_id, confs, chosen):
        return ui.div(*[ui.tags.a(label, class_="seg" + (" active" if lev == k else ""),
                                  onclick=f"Shiny.setInputValue('{level_id}', '{k}', {{priority: 'event'}})") for k, label in levels],
                      ui.tags.select(ui.tags.option("All conferences", value=""),
                                     *[ui.tags.option(c, value=c, selected="" if c == chosen else None) for c in confs],
                                     class_="form-select cfb-conf", aria_label="Conference",
                                     onchange=f"Shiny.setInputValue('{conf_id}', this.value, {{priority: 'event'}})"), class_="segs rank-views")

    # ---------------------------------------------------------------- game slate
    day, selected, slate_level, slate_conf = reactive.value(None), reactive.value(None), reactive.value("top25"), reactive.value("")

    def current_day():
        if day() is not None:
            return day()
        ds, today = meta()["dates"], meta()["today"]
        return next((d for d in ds if d >= today), ds[-1])

    def day_games(d):
        f = DATA / "games" / f"{d}.json"
        meta()        # new data: read the day again
        return day_file(f.name, f.stat().st_mtime_ns) if f.exists() else []

    @reactive.effect
    @reactive.event(input.cbb_day)
    def _day():
        day.set(input.cbb_day())
        selected.set(None)

    @reactive.effect
    @reactive.event(input.cbb_calendar)
    def _calendar():
        if input.cbb_calendar() and input.cbb_calendar().isoformat() != current_day():
            day.set(input.cbb_calendar().isoformat())
            selected.set(None)

    @reactive.effect
    @reactive.event(input.cbb_game_click)
    def _click():
        selected.set(None if selected() == input.cbb_game_click() else input.cbb_game_click())

    @reactive.effect
    @reactive.event(input.cbb_slate_level)
    def _slate_level():
        if input.cbb_slate_level() in {k for k, _ in SLATE}:
            slate_level.set(input.cbb_slate_level())
            slate_conf.set("")
            selected.set(None)

    @reactive.effect
    @reactive.event(input.cbb_slate_conf)
    def _slate_conf():
        slate_conf.set(input.cbb_slate_conf())
        selected.set(None)

    def game_row(g, sel):
        home, away = tm(g["home"]), tm(g["away"])
        p = g["p"]
        fav, dog, pf = (home, away, p) if p >= .5 else (away, home, 1 - p)
        sc = g["score"]

        def line(i, t):
            return ui.div(badge(t), ui.div(ui.div(seed(t["id"], g["rank"][i]), t["name"], class_="team-name"), ui.div(f"({t['record']})", class_="team-record"), class_="team-text"),
                          ui.div("" if not sc else str(sc[i]), class_="team-score" + (" winner" if g["final"] and sc and sc[i] > sc[1 - i] else "")), class_="team-line")
        when = "Final" if g["final"] else g["status"] or (datetime.strptime(g["time"], "%H:%M").strftime("%I:%M %p").lstrip("0") + " ET" if g["time"] else "Time TBD")
        where = "".join(f" · {v}" for v in (g["tv"], g["note"] or ("Neutral site" if g["neutral"] else None)) if v)
        vt = vegas_text(home, away, g["vegas"])
        n_out = sum(len(x) for x in g.get("out", []))
        return ui.div(
            ui.div(ui.div(ui.span(when, class_="tip"), ui.span(where, class_="tv"), class_="when"), line(1, away), line(0, home), class_="col-teams"),
            ui.div(ui.div("Predicted spread", class_="label"), ui.div(spread_text(home, away, g["spread"]), class_="big"),
                   ui.div(f"Vegas: {vt}" if vt else "Vegas: no line" if g["final"] else "Vegas: no line yet", class_="sub"), class_="col-spread"),
            ui.div(ui.div("Win probability", class_="label"), ui.div(f"{fav['abbr']} {pct(pf)}", class_="big"),
                   ui.div(ui.div(class_="bar-fill", style=f"width:{pf * 100:.1f}%;background:{fav['color']}"), class_="bar", style=f"background:{dog['color']}33"),
                   ui.div(f"{n_out} regular{'s' if n_out > 1 else ''} out or in doubt" if n_out else MODEL, class_="sub"), class_="col-prob"),
            ui.div(ui.tags.button("Hide" if sel else "Details", class_="pill",
                                  onclick=f"Shiny.setInputValue('cbb_game_click', {g['id']}, {{priority: 'event'}})"), class_="col-actions"),
            class_="game-row" + (" selected" if sel else ""))

    def games_page():
        cur, ds = current_day(), meta()["dates"]
        d0 = date.fromisoformat(cur)
        gs, lev = day_games(cur), slate_level()

        def keep(g):
            return lev == "all" or (any(g["rank"]) if lev == "top25" else bool({tm(g["home"])["conf"], tm(g["away"])["conf"]} & POWER))
        shown = [g for g in gs if keep(g)]
        confs = sorted({tm(g[s])["conf"] for g in gs for s in ("home", "away")})
        if slate_conf() in confs:
            shown = [g for g in (shown if lev != "top25" else gs) if slate_conf() in (tm(g["home"])["conf"], tm(g["away"])["conf"])]
        has = set(ds)

        def go(d):
            return f"Shiny.setInputValue('cbb_day', '{d}', {{priority: 'event'}})"
        strip = []
        for off in range(-3, 4):
            dd = d0 + timedelta(days=off)
            on = dd.isoformat() in has
            strip.append(ui.tags.a(ui.div(dd.strftime("%a").upper(), class_="dow"), ui.div(f"{dd.strftime('%b')} {dd.day}".upper(), class_="dom"),
                                   class_="day" + (" active" if off == 0 else "") + ("" if on else " empty") + ("" if abs(off) <= 1 else " far"),
                                   onclick=go(dd.isoformat()) if on else None))
        back = max((d for d in ds if d < cur), default=cur)
        ahead = min((d for d in ds if d > cur), default=cur)
        rows = []
        for g in shown:
            sel = selected() == g["id"]
            rows.append(game_row(g, sel))
            if sel:
                rows.append(ui.div(ui.output_ui("cbb_detail"), class_="detail"))
        if not shown:
            rows = [ui.div(ui.p("No games under this filter." if gs else "No games on this day."),
                           ui.tags.button(f"Show all {len(gs)} games", class_="pill", onclick="Shiny.setInputValue('cbb_slate_level', 'all', {priority: 'event'})")
                           if gs else None, class_="empty-note")]
        done = [g for g in shown if g["final"] and g["score"]]
        right = sum((g["spread"] > 0) == (g["score"][0] > g["score"][1]) for g in done)
        return ui.TagList(
            ui.div(ui.h1("CBB Slate"),
                   ui.div(ui.tags.a("\u2039", class_="arrow", onclick=go(back)), *strip, ui.tags.a("\u203a", class_="arrow", onclick=go(ahead)),
                          ui.div(ui.input_date("cbb_calendar", None, value=cur, min=ds[0], max=ds[-1], format="M d, yyyy"), class_="cal"), class_="strip"),
                   class_="card"),
            ui.div(ui.div(ui.h2(d0.strftime("%A, %B %d, %Y").replace(" 0", " ")),
                          ui.span(f"Predictions: {MODEL}" + (f" · {right} of {len(done)} winners right" if done else ""), class_="muted"), class_="card-head"),
                   ui.div(filters("cbb_slate_level", SLATE, lev, "cbb_slate_conf", confs, slate_conf()), class_="cfb-filters"), *rows, class_="card"))

    def breakdown(home, parts, spread):
        return ui.tags.table(
            ui.tags.thead(ui.tags.tr(ui.tags.th("Factor"), ui.tags.th(f"Points to {home['abbr']}"))),
            ui.tags.tbody(*[ui.tags.tr(ui.tags.td(lbl), ui.tags.td("" if abs(v) < .05 else f"{v:+.1f}", class_="num")) for lbl, v in parts]),
            ui.tags.tfoot(ui.tags.tr(ui.tags.td(MODEL), ui.tags.td(f"{spread:+.1f}", class_="num"))), class_="breakdown narrow")

    @render.ui
    def cbb_detail():
        g = next((x for x in day_games(current_day()) if x["id"] == selected()), None)
        if g is None:
            return None
        home, away = tm(g["home"]), tm(g["away"])

        def stat(label, value, sub):
            return ui.div(ui.div(label, class_="label"), ui.div(value, class_="big"), ui.div(sub, class_="sub"))
        fav, pf = (home, g["p"]) if g["p"] >= .5 else (away, 1 - g["p"])
        avg = meta()["model"]["sd"]
        stats = [stat(MODEL, spread_text(home, away, g["spread"]), f"home margin {g['spread']:+.1f}"), stat("Win probability", f"{fav['abbr']} {pct(pf)}", ""),
                 stat("Volatility", f"{g['sd']:.1f}", f"points; average game {avg:.1f}")]
        if g["vegas"] is not None:
            stats.append(stat(f"{home['abbr']} covers {-g['vegas']:+g}", pct(K.ncdf((g["spread"] - g["vegas"]) / g["sd"])), f"Vegas {vegas_text(home, away, g['vegas'])}"))
        if g["final"] and g["score"]:
            m = g["score"][0] - g["score"][1]
            stats.append(stat("Result", f"{(home if m > 0 else away)['abbr']} by {abs(m)}", f"{abs(m - g['spread']):.1f} points off"))
        out = g.get("out")

        def side(t, x):
            names = ", ".join(f"{n} ({DOUBT[s]})" for n, s in x)
            return ui.p(ui.span(f"{t['name']}: ", class_="strong"), names or "no regulars listed")
        if out:
            inj = ui.TagList(ui.h3("Injuries"), side(away, out[1]), side(home, out[0]))
        else:
            inj = ui.p("This prediction uses only what was known before the game, without an injury report." if g["final"] else
                       "Uses today's injury list, so it will change if players return or get hurt.", class_="muted")
        return ui.TagList(
            ui.div(*stats, class_="stats"),
            ui.div(ui.div(ui.h3("Where the spread comes from"), breakdown(home, list(zip(PARTS, g["parts"])), g["spread"]), inj, class_="half"),
                   ui.div(ui.h3(f"Chance {home['abbr']} covers each spread"), cover_chart(home, curve(g["spread"], g["sd"]), g["spread"], g["vegas"], model=MODEL), class_="half"),
                   class_="two-col"))

    # ---------------------------------------------------------------- team rankings
    rank_sort, conf, rank_level = reactive.value(("rating", True)), reactive.value(""), reactive.value("all")

    @reactive.effect
    @reactive.event(input.cbb_rank_sort)
    def _sort():
        col = input.cbb_rank_sort()
        cur, desc = rank_sort()
        rank_sort.set((col, not desc) if col == cur else (col, col != "team"))

    @reactive.effect
    @reactive.event(input.cbb_conf)
    def _conf():
        conf.set(input.cbb_conf())

    @reactive.effect
    @reactive.event(input.cbb_level)
    def _level():
        if input.cbb_level() in {k for k, _ in SLATE}:
            rank_level.set(input.cbb_level())
            conf.set("")

    @reactive.calc
    def ranked():
        rows = []
        for t in teams().values():
            w, n = (int(v) for v in t["record"].split("-"))
            rows.append({**t, "wpct": w / max(1, w + n), "roster": K.roster(t["players"]), "missing": t["healthy"] - t["rating"], "ap": ap(t["id"])})
        return rows

    past_picker, past_open, past_page = team_seasons.register(
        input, output, "cbb", DATA, badge, meta,
        [("all", "All", lambda r: True), ("power", "Power conferences", lambda r: power_conf(r["conf"], int(r["season"][:4]) + 1))])

    def rankings_page():
        y = meta()["season"]
        now = f"{y - 1}-{y % 100:02d}"
        if past_open():
            return past_page(now)
        col, desc = rank_sort()
        lev = rank_level()
        rows = [r for r in ranked() if lev == "all" or (r["ap"] if lev == "top25" else r["conf"] in POWER)]
        confs = sorted({r["conf"] for r in rows})
        if conf() in confs:
            rows = [r for r in rows if r["conf"] == conf()]
        key = {"team": lambda r: r["name"], "record": lambda r: (r["wpct"], r["rating"])}.get(col, lambda r: r[col])
        rows.sort(key=key, reverse=desc)
        place = {}
        for i, v in enumerate(sorted((key(r) for r in rows), reverse=col != "team"), 1):
            place.setdefault(v, i)

        def th(k, label, tip="Sort", cls=""):
            arrow = (" \u25BC" if desc else " \u25B2") if k == col else ""
            return ui.tags.th(label + arrow, class_="sortable" + (" sorted" if k == col else "") + cls, title=tip,
                              onclick=f"Shiny.setInputValue('cbb_rank_sort', '{k}', {{priority: 'event'}})")

        def num(v, cls="num"):
            return ui.tags.td(f"{v:+.1f}", class_=cls)
        body = []
        for r in rows:
            hurt = [x for x in r["report"] if x["share"] >= ROTATION]
            body.append(ui.tags.tr(
                ui.tags.td(str(place[key(r)]), class_="rank"),
                ui.tags.td(ui.div(badge(r, "sm"), ui.span(seed(r["id"]), r["name"], ui.span(f"{r['record']} · {r['conf']}", class_="m-only"),
                                                          ui.div(r["conf"], class_="muted small city"), class_="side-name"), class_="side-head")),
                ui.tags.td(r["record"], class_="num"), num(r["rating"], "num strong"), num(r["healthy"]), num(r["net"]), num(r["off"]), num(r["def"]), num(r["roster"]),
                num(r["sos"]), num(r["mom"]), num(r["luck"]), ui.tags.td(f"{r['tempo']:.1f}", class_="num"),
                injured_cell(hurt)))
        head = ui.tags.thead(ui.tags.tr(
            ui.tags.th("#"), th("team", "Team"), th("record", "Record", "Sort by winning percentage"),
            th("rating", "Rating", f"Points {MODEL} expects the team to beat an average Division I team by on a neutral court, with today's injuries"),
            th("healthy", "Healthy", "The same with every injured player back"), th("net", "Net Rtg", "Points per 100 possessions above average, adjusted for opponents and 3-point luck"),
            th("off", "Off.", "Points scored per 100 possessions above average, opponent-adjusted"),
            th("def", "Def.", "Points prevented per 100 possessions compared with average, opponent-adjusted (higher is better)"),
            th("roster", "Roster", "Value of the players in the rotation, per 100 possessions"), th("sos", "SOS", "Strength of schedule: average net rating of the opponents played"),
            th("mom", "Momentum", "Results against expectations over the last five games, per 100 possessions"),
            th("luck", "3P luck", "Points a game gained from both teams' threes going in more or less than the shooters' own rates. Positive = lucky"),
            th("tempo", "Tempo", "Possessions a game"), th("missing", "Injured", "Regulars who are out, questionable (Q) or have stopped playing without being listed (missed 2), and the points each adds back to the "
               "rating when he alone returns. One in doubt already counts in part, by his chance of missing the next game. Below zero: the model likes the players taking his minutes more. Sort by points missing.")))
        return ui.div(
            ui.div(ui.div(ui.h1("Team Rankings"), past_picker(now), class_="rank-title"), filters("cbb_level", [("all", "All"), ("power", "Power conferences"), ("top25", "AP Top 25")], lev, "cbb_conf", confs, conf()),
                   ui.p(f"All {len(ranked())} Division I teams, ranked by how many points {MODEL} expects a team to beat an average Division I team by on a neutral court. "
                        "Rating is with today's injuries, Healthy with everyone back. The number by an injured player is his addback: the points his team's rating "
                        "gains when he returns (below zero if the model likes the players taking his minutes more). Offense and defense add up to the net rating. The gray number by a team's name is its AP poll rank. Click a column heading to sort.",
                        class_="muted"), class_="card-head col"),
            ui.div(ui.tags.table(head, ui.tags.tbody(*body), class_="rank-table", data_m="Rating|Healthy|Net Rtg"), class_="table-scroll"), class_="card")

    # ---------------------------------------------------------------- player rankings
    # as on the NBA page, it opens on Model value, by Impact, with the RAPM breakdown
    rapm_sort, rapm_span = reactive.value(("impact", True)), reactive.value("model")
    rapm_level, rapm_conf, rapm_view = reactive.value("all"), reactive.value(""), reactive.value("detail")

    @reactive.effect
    @reactive.event(input.cbb_rapm_view)
    def _rapm_view():
        v = input.cbb_rapm_view()
        if v in dict(RAPM_VIEWS):
            rapm_view.set(v)
            rapm_resort()

    def rapm_resort():
        """Back to sorting by RAPM if the new view doesn't have the sorted column."""
        if rapm_sort()[0] not in ("name", "team", *(c[0] for c in rapm_cols(rapm_view(), rapm_span()))):
            rapm_sort.set(("rapm", True))

    @reactive.effect
    @reactive.event(input.cbb_rapm_sort)
    def _rapm_sort():
        col = input.cbb_rapm_sort()
        cur, desc = rapm_sort()
        rapm_sort.set((col, not desc) if col == cur else (col, col not in ("name", "team")))

    @reactive.effect
    @reactive.event(input.cbb_rapm_span)
    def _rapm_span():
        if input.cbb_rapm_span() in dict(RAPM_SPANS):
            rapm_span.set(input.cbb_rapm_span())
            if input.cbb_rapm_span() == "model" and rapm_sort() == ("rapm", True):
                rapm_sort.set(("impact", True))
            rapm_resort()

    @reactive.effect
    @reactive.event(input.cbb_rapm_season)
    def _rapm_season():
        with reactive.isolate():
            if rapm_span() == "model" and input.cbb_rapm_season() != str(meta()["season"]):       # this season only
                rapm_span.set("one")
                rapm_resort()

    @reactive.effect
    @reactive.event(input.cbb_rapm_level)
    def _rapm_level():
        if input.cbb_rapm_level() in ("all", "power"):
            rapm_level.set(input.cbb_rapm_level())
            rapm_conf.set("")

    @reactive.effect
    @reactive.event(input.cbb_rapm_conf)
    def _rapm_conf():
        rapm_conf.set(input.cbb_rapm_conf())

    def players_page():      # the season menu and search box stay put while the table below them is redrawn
        with reactive.isolate():
            now = meta()["season"]
        years = sorted((int(f.stem) for f in (DATA / "rapm").glob("*.json")), reverse=True)
        if not years:
            return ui.div(ui.div("The player rankings appear after the next morning update.", class_="empty-note"), class_="card")
        seasons = {str(y): f"{y - 1}-{y % 100:02d}" + (" (so far)" if y == now else "") for y in years}
        first = next(iter(seasons))
        seasons = {first: seasons.pop(first), team_seasons.ALL: "All time", **seasons}
        return ui.TagList(
            ui.div(ui.div(ui.h1("Player Rankings"),
                          ui.div(ui.input_text("cbb_rapm_find", "Find a player or team", placeholder="Name"),
                                 ui.input_select("cbb_rapm_skill", "Primary skill", ["Any", *PC.SKILL_CHOICES]),
                                 ui.input_select("cbb_rapm_season", "Season", seasons, selected=str(years[0])), class_="rapm-pick"), class_="card-head aw-head rapm-head"), ui.output_ui("cbb_player_views"), class_="card"),
            ui.output_ui("cbb_rapm"))

    def segs(name, choices, now, label):
        return ui.div(ui.span(label, class_="muted"), *[ui.tags.a(text, class_="seg" + (" active" if v == now else ""),
                      onclick=f"Shiny.setInputValue('{name}', '{v}', {{priority: 'event'}})") for v, text in choices], class_="segs")

    player_view = reactive.value("rapm")

    @reactive.effect
    @reactive.event(input.cbb_player_view)
    def _player_view():
        player_view.set("skills" if input.cbb_player_view() == "skills" else "rapm")

    @render.ui
    def cbb_player_views():
        return segs("cbb_player_view", [("rapm", "RAPM"), ("skills", "Skills")], player_view(), "Rank by:")

    @reactive.calc
    def skill_league():
        return comp_league()

    skill_table = skill_view.register(input, "cbb_skill", lambda: skill_league(), {
        "player": lambda L, i, ever: ui.TagList(L.c["name"][i], ui.span(f" {L.c['cls'][i]}", class_="muted small m-hide"),
                                                ui.span(L.c["abbr"][i] + (f" · {L.c['season'][i]}" if ever else "") + f" · {PC.POSITIONS[L.pos[i]]}", class_="m-only")),
        "team": lambda L, i: ui.div(badge(comp_team(L, i), "sm"), ui.div(comp_team(L, i)["name"], ui.div(comp_team(L, i)["conf"], class_="muted small city"), class_="side-name"), class_="side-head"),
        "who": "12 minutes a game in at least 40% of the season's games", "enough": RAPM_ENOUGH})

    def skills_page():
        s, want, words, lev = input.cbb_rapm_season(), input.cbb_rapm_skill(), (input.cbb_rapm_find() or "").lower().split(), rapm_level()
        season = None if s == team_seasons.ALL else f"{int(s) - 1}-{int(s) % 100:02d}"
        L = skill_league()
        look = {(y, i): (SAME_CONF.get(t[5], t[5]) if season is None else t[5], t[5], int(y[:4]) + 1, t[0]) for y, ts in L.teams.items() if season in (None, y) for i, t in ts.items()} if L else {}
        inside = {k for k, (_, conf, y, _) in look.items() if lev == "all" or power_conf(conf, y)}
        confs = sorted({look[k][0] for k in inside if look[k][0]})
        if rapm_conf() in confs:
            inside = {k for k in inside if look[k][0] == rapm_conf()}

        def rank(L):
            return np.fromiter(((y, int(t)) in inside for y, t in zip(L.c["season"], L.c["team"])), bool, L.n)

        def keep(L, i):
            return (want == "Any" or want in L.skill_names(i)) and all(w in f"{L.c['name'][i]} {look[L.c['season'][i], int(L.c['team'][i])][3]} {L.c['season'][i]}".lower() for w in words)
        return skill_table(season, rank if lev != "all" or rapm_conf() in confs else None, keep if words or want != "Any" else None,
                           filters("cbb_rapm_level", [("all", "All"), ("power", "Power conferences")], lev, "cbb_rapm_conf", confs, rapm_conf()))

    @render.ui
    def cbb_rapm():
        if player_view() == "skills":
            return skills_page()
        ever, now = input.cbb_rapm_season() == team_seasons.ALL, meta()["season"]        # meta: new data, so the files are read again
        files = sorted((DATA / "rapm").glob("*.json"))
        f = files[-1] if ever else DATA / "rapm" / f"{int(input.cbb_rapm_season())}.json"
        years, ts, both, has = rapm_file(f.name, f.stat().st_mtime_ns)
        season, so_far = int(f.stem), int(f.stem) == now
        span, view = rapm_span() if so_far and not ever else "one", rapm_view() if has else "detail"
        lev, find = rapm_level(), (input.cbb_rapm_find() or "").lower().split()
        if ever:
            pool = rapm_all(tuple((x.name, x.stat().st_mtime_ns) for x in files), now)
            so_far = any(r["season"] == now for r in pool)
        else:
            least = minutes_needed(r["g"] for r in both["one"]) if has else 0
            pool = [{**r, "season": season} for r in both["one"] if not least or r["g"] * r.get("mpg", 0) >= least]
            if span == "model":
                pool = model_values(pool, both["multi"], teams())
            else:
                longer = {(r["team"]["id"], r["name"]): r["rapm"] for r in both["multi"]}
                pool = [{**r, "rapm3": longer.get((r["team"]["id"], r["name"]))} for r in pool]
        rows = [r for r in pool if lev == "all" or power_conf(r["team"]["conf"], r["season"])]
        confs = sorted({r["team"]["conf"] for r in rows} if ever else {t["conf"] for t in ts.values() if lev == "all" or power_conf(t["conf"], season)})
        if rapm_conf() in confs:
            rows = [r for r in rows if r["team"]["conf"] == rapm_conf()]
        col, desc = rapm_sort()
        cols = rapm_cols(view, span, years > 1 and not ever)
        if col not in ("name", "team", *(c[0] for c in cols if c[0] != "skills" and (not ever or c[0] not in ("box", "adj"))),
                       *(("season", *(["raw"] if view == "detail" else [])) if ever else ())):          # a column of another view
            col, desc = "rapm", True
        key = {"name": lambda r: r["name"], "team": lambda r: r["team"]["name"]}.get(col, lambda r: r[col])
        few = [r for r in rows if not box_stats.ranked(r, col)]          # too few shots to rank: last, whichever way it's sorted
        rows = sorted((r for r in rows if box_stats.ranked(r, col)), key=key, reverse=desc)
        place = {}
        for i, v in enumerate(sorted((key(r) for r in rows), reverse=col not in ("name", "team")), 1):
            place.setdefault(v, i)
        rows += sorted(few, key=lambda r: -r["rapm"])
        n = len(rows)
        L, skill = comp_league(), input.cbb_rapm_skill()

        def skills(r):
            i = L.at.get(f"{r['season'] - 1}-{r['season'] % 100:02d}|{r['team']['id']}|{r['name']}") if L else None
            return [] if i is None else L.skill_names(i)
        if skill != "Any":
            rows = [r for r in rows if skill in skills(r)]
        if find:
            rows = [r for r in rows if all(w in f"{r['name']} {r['team']['name']} {r.get('year', '')}".lower() for w in find)]

        def th(k, label, tip="Sort", cls=""):
            arrow = (" \u25BC" if desc else " \u25B2") if k == col else ""
            return ui.tags.th(label + arrow, class_="sortable" + (" sorted" if k == col else "") + cls, title=tip,
                              onclick=f"Shiny.setInputValue('cbb_rapm_sort', '{k}', {{priority: 'event'}})")
        if ever:         # off, def and rapm are standardized; the raw RAPM is beside them, and its two parts make no sense there
            tips = {"off": "Offense, standardized: standard deviations better than that season's average player", "def": "Defense, the same way: higher is better",
                    "rapm": "RAPM, standardized: standard deviations better than that season's average Division I player"}
            cols = [(k, label, "+.2f", tips[k], cls) if k in tips else (k, label, fm, tip, cls) for k, label, fm, tip, cls in cols if k not in ("box", "adj")]
            if view == "detail":
                cols.append(("raw", "Per 100", "+.1f", "RAPM before standardizing: points per 100 possessions better than that season's average player", " stat"))
        body = [ui.tags.tr(
            ui.tags.td(str(place[key(r)]) if box_stats.ranked(r, col) else "", class_="rank"),
            ui.tags.td(r["name"], ui.span(f" {r['pos']} {r['cls']}", class_="muted small m-hide"), ui.span(r["team"]["abbr"] + (f" · {r['year']}" if ever else "") + "".join(f" · {n}" for n in skills(r)), class_="m-only"), class_="strong"),
            ui.tags.td(ui.div(badge(r["team"], "sm"), ui.div(r["team"]["name"], ui.div(r["team"]["conf"], class_="muted small city"), class_="side-name"), class_="side-head")),
            ui.tags.td(r["year"] + ("*" if r["season"] == now else ""), class_="num season") if ever else None,
            *[ui.tags.td(ui.div(*[ui.span(n, class_="skill") for n in skills(r)], class_="skills")) if k == "skills" else box_stats.cell(r, k, fm, cls) for k, _, fm, _, cls in cols]) for r in rows[:RAPM_ROWS]]
        head = ui.tags.thead(ui.tags.tr(ui.tags.th("#"), th("name", "Player"), th("team", "Team"), th("season", "Season") if ever else None,
                                        *[ui.tags.th(label, title=tip) if k == "skills" else th(k, label, tip, cls.replace(" strong", "")) for k, label, _, tip, cls in cols]))
        if ever:
            note = "Every season since 2010-11, one at a time."
        elif span == "model":
            note = (f"This is the value {MODEL} predicts with: it starts from his past seasons, or a freshman's recruiting grade, and moves with this season's box scores and lineups. "
                    "Not on the same scale as This season.")
        else:
            note = ("This season only, so expect big swings from week to week." if so_far else "This season only.") + " It uses no recruiting grades and nothing from earlier years."
            if years > 1:
                note += f" 3-yr RAPM adds the {'season' if years == 2 else 'two seasons'} before, which predicted held-out games better in tests."
        shown = f"{n:,} {'player-seasons' if ever else 'players'} qualify, with {box_stats.MIN_MPG} minutes for every game of the season" + ("" if ever else f" ({least:,} {'so far' if so_far else 'that season'})") + (f"; {len(rows):,} match" if find or skill != "Any" else "") + (f"; showing {RAPM_ROWS}." if len(rows) > RAPM_ROWS else ".")
        return ui.div(
            ui.div(filters("cbb_rapm_level", [("all", "All"), ("power", "Power conferences")], lev, "cbb_rapm_conf", confs, rapm_conf()),
                   segs("cbb_rapm_view", RAPM_VIEWS, view, "Show:") if has else None,
                   segs("cbb_rapm_span", RAPM_SPANS, span, "Years:") if so_far and not ever else None,
                   ui.p("Off., Def. and RAPM are standardized to their season: how many standard deviations better he was than that season's average player. The spread between players "
                        "changes a little from year to year (one standard deviation has been anywhere from 3.9 to 4.3 points). Per 100, in the RAPM breakdown, is his RAPM before that.", class_="muted") if ever else None,
                   ui.p("Regularized adjusted plus-minus: how many points per 100 possessions better than the average Division I player he is, given the nine others on the floor. Each player "
                        "starts at his box-score value, adjusted for schedule, and moves as far as his team's results with him on the floor support. RAPM = offense + defense, and defense "
                        "is the less certain half. " + note, class_="muted"),
                   ui.p("Box scores are per-game averages over " + ("that season" if ever else "this season") + ", every opponent included; RAPM counts only games between "
                        "Division I teams. " + box_stats.FEW_NOTE
                        + (" Minutes run a little low in 2010-11." if season == 2011 or ever else ""), class_="muted") if view == "stats" else None,
                   ui.p(shown + (" Lineup data starts in 2010-11, so there are no earlier seasons to add." if season == int(files[0].stem) and not ever else "")
                        + ("" if not ever else f" * {now - 1}-{now % 100:02d} is still going." if so_far else f" This season joins once teams have played {RAPM_ENOUGH} games."),
                        class_="muted small"), class_="card-head col"),
            ui.div(ui.tags.table(head, ui.tags.tbody(*body), class_="rank-table", data_m="PTS|REB|RAPM" if view == "stats" else "Poss|RAPM|Impact" if span == "model" else "Off.|Def.|RAPM"), class_="table-scroll")
            if body else ui.div("No players match.", class_="empty-note"), class_="card")

    # ---------------------------------------------------------------- game simulator
    def player_label(p):
        g = f" · {p['grade']:.0f} recruit" if p["grade"] else ""
        s = {"Unlisted": f" · missed {p.get('missed')} in a row"}.get(p.get("status"), f" · {p.get('status')}") if p.get("status") else ""
        return ui.span(p["name"], ui.span(f" {p['pos'] or ''} {(p['cls'] or '').replace('---', '')} · {p['mpg']:.0f} min · {p['val']:+.1f}{g}{s}", class_="muted small"))

    def regulars(t):
        return [(i, p) for i, p in enumerate(t["players"]) if K.usual(p) >= ROTATION]

    # part of Comparisons: the first team picked is a, the second b
    def sim_page(a, b):
        with reactive.isolate():
            a, b = teams()[a], teams()[b]
        return ui.TagList(
            ui.div(ui.div(ui.h2("Game simulator"), class_="card-head"),
                   ui.input_radio_buttons("cbb_court", None, {"neutral": "Neutral site", "a": f"{a['name']} at home", "b": f"{b['name']} at home"}, inline=True),
                   ui.output_ui("cbb_sim_result"), class_="card"),
            ui.div(ui.div(ui.h2("Who's out"), class_="card-head"), ui.output_ui("cbb_sim_players"), class_="card"))

    def sim_more(a, b):
        return ui.TagList(ui.div(ui.div(ui.h2("Mutual opponents"), class_="card-head"), ui.output_ui("cbb_mutual"), class_="card"),
                          ui.div(ui.div(ui.h2("This season"), class_="card-head"), ui.output_ui("cbb_compare"), class_="card"))

    def picked():
        """(home, away), or None. On a neutral court the second team is "home"."""
        two = compare_page.pair()
        if not two:
            return None
        two = [teams()[i] for i in two]
        return tuple(two if input.cbb_court() == "a" else two[::-1])

    @render.ui
    def cbb_sim_players():
        two = compare_page.pair()
        if not two:
            return None

        def group(side, t):
            ps = regulars(t)
            return ui.div(ui.div(badge(t, "sm"), ui.span(t["name"], class_="side-name"), class_="side-head"),
                          ui.input_checkbox_group(f"cbb_out_{side}", "Checked = out", {f"{t['id']}:{i}": player_label(p) for i, p in ps},
                                                  selected=[f"{t['id']}:{i}" for i, p in ps if K.missing(p) > .5], width="100%"), class_="side")
        return ui.TagList(ui.div(group("a", teams()[two[0]]), group("b", teams()[two[1]]), class_="sides"),
                          ui.p("Players averaging a real role, with class, minutes a game and value: points per 100 possessions he adds, against an average Division I player. "
                               "Players who are out or will probably miss the next game start checked. The slate counts a player in doubt by his chance of missing it.", class_="muted small"))

    def checked(side, t):
        """Indexes of the checked players; the injury list's until the checkboxes have caught up with a new team."""
        listed = [i for i, p in regulars(t) if K.missing(p) > .5]
        try:
            now = input[f"cbb_out_{side}"]()
        except Exception:  # noqa: BLE001  (not drawn yet)
            return listed
        mine = [int(x.split(":")[1]) for x in now or () if x.startswith(f"{t['id']}:")]
        return listed if now and not mine else mine

    @render.ui
    def cbb_sim_result():
        two = picked()
        if not two:
            return None
        home, away = two
        sides = "ab" if input.cbb_court() == "a" else "ba"
        # bench players on the injury list stay out
        deep = [[i for i, p in enumerate(t["players"]) if K.missing(p) > .5 and K.usual(p) < ROTATION] for t in two]
        lh, la = (K.loss(t, dict.fromkeys(checked(s, t) + d, 1.0)) for t, s, d in zip(two, sides, deep))
        spread, sd, p, parts = K.predict(home, away, input.cbb_court() == "neutral", meta()["model"], lh, la)
        hc, ac = colors(home, away)
        return ui.div(
            ui.div(ui.div(ui.div(MODEL, class_="label"), ui.div(spread_text(home, away, spread), class_="big xl"),
                          ui.div(f"{home['abbr']} margin {spread:+.1f}, volatility {sd:.1f} points", class_="sub"), class_="sim-spread"),
                   ui.div(donut_svg(home, away, p),
                          ui.div(ui.span(ui.span(class_="sw", style=f"background:{ac}"), badge(away, "sm"), f"{away['abbr']} {pct(1 - p)}", class_="key"),
                                 ui.span(ui.span(class_="sw", style=f"background:{hc}"), badge(home, "sm"), f"{home['abbr']} {pct(p)}", class_="key"), class_="legend"),
                          class_="sim-donut"), class_="sim-top"),
            ui.div(ui.div(ui.h3("Where the spread comes from"), breakdown(home, parts, spread), class_="half"),
                   ui.div(ui.h3(f"Chance {home['abbr']} covers each spread"), cover_chart(home, curve(round(spread, 2), round(sd, 2)), spread, model=MODEL), class_="half"),
                   class_="two-col"), class_="sim-result")

    @render.ui
    def cbb_mutual():
        two = picked()
        if not two:
            return None
        home, away = two
        named = [{**t, "games": [{**g, "name": tm(g["opp"])["name"]} for g in t["games"] if str(g["opp"]) in teams()]} for t in two]
        for t in named:
            for g in t["games"]:
                g["margin"] = g["for"] - g["against"]
        rows, edge = shared_opponents(*named)

        def when(g):
            d = date.fromisoformat(g["date"])
            return f"{d.strftime('%b')} {d.day}"

        def result(g):
            return ui.div(ui.span(f"{'W' if g['margin'] > 0 else 'L'} {g['for']}-{g['against']}", class_="strong" if g["margin"] > 0 else None),
                          ui.span(f" {({'h': 'home', 'a': 'away', 'n': 'neutral'})[g['site']]}, {when(g)}", class_="muted small"))
        met = [g for g in named[0]["games"] if g["opp"] == away["id"]]
        first = [ui.p(ui.span("Head to head: ", class_="strong"), "; ".join(
            f"{(home if g['margin'] > 0 else away)['name']} won {max(g['for'], g['against'])}-{min(g['for'], g['against'])} on {when(g)}" for g in met) + ".")] if met else []
        if not rows:
            return ui.TagList(*first, ui.p(f"{home['name']} and {away['name']} have no opponents in common this season.", class_="muted"))
        lead = home if edge > 0 else away
        return ui.TagList(
            *first,
            ui.p(f"Against {len(rows)} shared opponent{'s' if len(rows) > 1 else ''}, ", ui.span(f"{lead['name']} did {abs(edge):.1f} points better", class_="strong"),
                 " after taking out home court."),
            ui.tags.table(
                ui.tags.thead(ui.tags.tr(ui.tags.th(ui.div(badge(away, "sm"), away["abbr"], class_="th-team")), ui.tags.th("Opponent"),
                                         ui.tags.th(ui.div(badge(home, "sm"), home["abbr"], class_="th-team")))),
                ui.tags.tbody(*[ui.tags.tr(ui.tags.td(*[result(g) for g in ga]),
                                           ui.tags.td(name, ui.div(f"{(home if e > 0 else away)['abbr']} by {abs(e):.0f}", class_="small muted"), class_="stat-name"),
                                           ui.tags.td(*[result(g) for g in gh])) for name, gh, ga, e in rows]), class_="compare"),
            ui.p("Shown for context. The ratings already weigh every result by the opponent.", class_="muted small"))

    @render.ui
    def cbb_compare():
        two = picked()
        if not two:
            return None
        pool = ranked()
        data = {r["id"]: r for r in pool}
        home, away = data[two[0]["id"]], data[two[1]["id"]]

        def f(k):
            return lambda r: f"{r[k]:+.1f}"
        stats = [("Record", "wpct", lambda r: r["record"], True), (f"{MODEL} rating", "rating", f("rating"), True), ("Net rating", "net", f("net"), True),
                 ("Roster strength", "roster", f("roster"), True),
                 ("Strength of schedule", "sos", f("sos"), None), ("Momentum", "mom", f("mom"), True), ("3P luck", "luck", f("luck"), None),
                 ("Tempo", "tempo", lambda r: f"{r['tempo']:.1f}", None), ("Preseason rating", "pre", f("pre"), True)]
        rows = []
        for label, k, fmt, high in stats:
            vals = sorted((r[k] for r in pool), reverse=True)

            def cell(x, other):
                return ui.tags.td(ui.span(fmt(x), class_="strong" if high and x[k] > other[k] else None),
                                  ui.span(ordinal(vals.index(x[k]) + 1), class_="muted rank-of"), class_="num")
            rows.append(ui.tags.tr(cell(away, home), ui.tags.td(label, class_="stat-name"), cell(home, away)))
        return ui.TagList(
            ui.tags.table(
                ui.tags.thead(ui.tags.tr(ui.tags.th(ui.div(badge(away, "sm"), away["abbr"], class_="th-team")), ui.tags.th(""),
                                         ui.tags.th(ui.div(badge(home, "sm"), home["abbr"], class_="th-team")))),
                ui.tags.tbody(*rows), class_="compare"),
            ui.p(f"Rank among the {len(pool)} Division I teams is in grey, and the better side of each row is bold.", class_="muted"))

    # ---------------------------------------------------------------- historical comparison
    def comp_league():
        meta()       # re-read when the data refreshes
        return PC.league(DATA / "comp", PC.CBB)

    def comp_team(L, i):
        return dict(zip(("name", "abbr", "color", "color2", "logo", "conf"), L.teams[L.c["season"][i]][int(L.c["team"][i])]))

    def photo_id(season, team, name):
        return extra(season).get("photos", {}).get(f"{team}|{name}")

    def face(season, team, name, look):
        """His headshot, or his team's logo if ESPN has none."""
        i = photo_id(season, team, name)
        return ui.tags.img(src=HEADSHOT.format(i), class_="headshot", alt="", loading="lazy", onerror="this.style.visibility='hidden'") if i else ui.span(badge(look, "sm"), class_="headshot face-logo")

    def comp_face(L, i):
        return face(L.c["season"][i], int(L.c["team"][i]), L.c["name"][i], comp_team(L, i))

    def comp_photo(L, i):
        return photo_id(L.c["season"][i], int(L.c["team"][i]), L.c["name"][i])

    def team_look(season, team):
        return dict(zip(("name", "abbr", "color", "color2", "logo", "conf"), comp_league().teams[season][team]))

    def hist():
        meta()
        return cbb_history.history(DATA)

    def top_team():
        h = hist()
        return max((t for t in h["teams"] if t["season"] == h["current_season"]), key=lambda t: t["raw"]["net"])["team_id"]

    def look(t):
        return dict(zip(("name", "abbr", "color", "color2", "logo", "conf"), t["look"]))

    @reactive.calc
    def power_teams():
        """(season, team id) of every power-conference team: the Pac-12 counts until its breakup in 2024."""
        L = comp_league()
        return {(season, i) for season, ts in L.teams.items() for i, t in ts.items() if power_conf(t[5], int(season[:4]) + 1)} if L else set()

    def power6(season, team):
        return (season, team) in power_teams()

    team_view = history_view.register(input, output, "cbb_hist", hist, top_team, lambda t: (("Player", "GP", "MIN", "PTS", "REB", "AST"), [
        (n, str(g), *(f"{v:.1f}" for v in rest)) for n, g, *rest in t["roster"]]), {
        "since": "2010-11", "x": "three", "success_cols": ["net", "win_pct", "off", "def"], "net": "net rating", "dots": 1500, "the": "",
        "logo": lambda t: t["look"][4] or "", "badge": lambda t: badge(look(t), "sm"), "short": lambda t: f'{t["abbr"]} {t["season"][2:]}',
        "note": " The map shows the 1,500 closest teams.", "stars": STARS, "level": ("Power 6 only", power6)})

    def history_teams():
        return team_view() if hist() else ui.div(ui.div("The team comparison appears after the next morning update.", class_="empty-note"), class_="card")

    history_players = player_history_view.register(input, output, "cbb_comp", comp_league, {
        "since": "2010-11", "level": ("Power 6 only", power6),
        "other": {"name": "NBA", "mine": "College", "since": "1996-97", "league": lambda: PC.league(DATA.parent / "comp", PC.NBA),
                  "photo": lambda L, i: ui.tags.img(src=NBA_HEADSHOT.format(int(L.c["id"][i])), class_="headshot", alt="", loading="lazy", onerror="this.style.visibility='hidden'")},
        "teams": lambda L, season: {i: t[0] for i, t in L.teams[season].items()}, "photo": comp_face,
        "face": lambda L, i: HEADSHOT.format(comp_photo(L, i)) if comp_photo(L, i) else comp_team(L, i)["logo"] or "", "headshots": lambda L, i: bool(comp_photo(L, i)),
        "impact": "Impact is the points a game a player adds over an average Division I player: RAPM x minutes / 40, at 70 possessions a game. RAPM here covers that "
                  "season and up to two before it, so it differs a little from Model value on Player Rankings."})

    history_page = player_history_view.switch(input, "cbb_hist_kind", history_teams, history_players)

    def factors():
        return {f"{d['season']}|{i}": v for d in map(extra, hist()["seasons"]) if d for i, v in d["teams"].items()}

    compare_page = compare_view.register(input, output, "cbb_cmp", hist, comp_league, {
        "folder": DATA / "comp", "file": lambda season: f"{int(season[:4]) + 1}.json", "since": "2010-11", "factors": factors, "roster": lambda t: t["roster"],
        "ratings": [("off", "Rating", "Points scored per 100 possessions above average, adjusted for opponents", "+1", 1),
                    ("def", "Rating", "Points prevented per 100 possessions above average, adjusted for opponents (higher is better)", "+1", 1)],
        "net": "Points better than an average Division I team per 100 possessions, adjusted for opponents", "stars": STARS,
        "badge": lambda t, size: badge(look(t), size), "colors": lambda t: (t["look"][2], t["look"][3]), "top_team": top_team, "short": lambda t: f'{t["abbr"]} {t["season"][2:]}',
        "teams": lambda L, season: {i: t[0] for i, t in L.teams[season].items()}, "face": lambda season, team, name, _, t: face(season, team, name, look(t) if t else team_look(season, team)),
        "player_colors": lambda L, i: (comp_team(L, i)["color"], comp_team(L, i)["color2"]), "sim_teams": teams, "sim": sim_page, "sim_more": sim_more, "slope": 1.47, "pull": 4, "game": PC.CBB["game"], "replacement": PC.CBB["replacement"]})

    # ---------------------------------------------------------------- about
    def about_page():
        a, m = about(), meta()["model"]
        tot = a["total"]
        cur = next((s for s in a["seasons"] if s["season"] == a["season"]), None)

        def yr(y):
            return f"{y - 1}-{y % 100:02d}"

        def table(head, rows):
            return ui.div(ui.tags.table(ui.tags.thead(ui.tags.tr(*[ui.tags.th(h) for h in head])),
                                        ui.tags.tbody(*[ui.tags.tr(ui.tags.td(r[0]), *[ui.tags.td(v, class_="num") for v in r[1:]]) for r in rows]), class_="vars"),
                          class_="table-scroll")

        def v(x, s=""):
            return "-" if x is None else f"{x}{s}"
        acc = [[label, f"{s['n']:,}", v(s["rmse"]), v(s["rmse_line"]), v(s["rmse_vegas"]), v(s["picked_line"], "%"), v(s["picked_vegas"], "%")]
               for label, s in [(f"{yr(a['season'])} so far", cur)] * bool(cur) + [("All before it", tot)]
               + [(yr(s["season"]), s) for s in reversed(a["seasons"]) if s["season"] != a["season"]]]
        coef = {**m["stage1"], **{k: c for k, c in m["stage2"].items() if k != "my"}}
        imp = sorted(((k, coef[k], m["x_sd"][k]) for k in coef), key=lambda t: -abs(t[1] * t[2]))
        return ui.TagList(
            ui.div(
                ui.div(ui.h1(f"About {MODEL} for college basketball"), class_="card-head col"),
                ui.p(f"{MODEL} predicts games between any two of the {a['teams']} Division I men's teams. It is the NBA tab's method (Spread from Home court, Availability "
                     "and Quality), rebuilt and fit on college games. Every input is known before tip-off."),
                ui.p(ui.span("The spread. ", class_="strong"), f"A linear regression on {m['n']:,} games from {yr(m['seasons'][0])} to {yr(m['seasons'][1])}, on the variables below."),
                ui.p(ui.span("Player values. ", class_="strong"), "Regularized adjusted plus-minus (RAPM): how a team does with a player on the floor, given the other nine, from every "
                     "possession since 2010-11. It carries over from season to season and through transfers. A player starts each season from last year's value, moved along "
                     "a class-year curve; a freshman starts from his recruiting grade and the program he joins. His box score and lineups then move him."),
                ui.p(ui.span("Preseason ratings. ", class_="strong"), "Last year's team rating, the program's last three years and the projected roster. They fade as games are played."),
                ui.p(ui.span("Injuries. ", class_="strong"), "From Covers' list, checked through the day. Colleges don't have to report injuries for most games, so the list can "
                     "miss players or be late. So a player who is questionable, or has stopped playing without being listed, counts by how often regulars have played after missing "
                     "as many games in a row: " + ", ".join(f"{v:.0%} after {k}" for k, v in enumerate(m.get("returns", [])[:4], 1)) + ". A regular's expected minutes also shrink with each game he misses, because the team's ratings already come from games "
                     "without him; the day he returns he gets his old minutes back."),
                ui.p(ui.span("Win and cover probabilities. ", class_="strong"), f"A normal curve around the spread. Its width, the game's volatility, averages {m['sd']:.2f} points: wider for "
                     "fast teams, lopsided games and early in the season. Unlike in the NBA, teams that shoot more threes aren't less predictable."), class_="card about"),
            ui.div(
                ui.div(ui.h2("Accuracy"), class_="card-head col"),
                ui.p("Error is the standard error of the predicted margin, in points. Every season is predicted by a regression fit only on earlier ones. The last four columns "
                     "use games with a closing line; ESPN's archive has none for 2023-24 and 2024-25.", class_="muted"),
                table(["Season", "Games", "Error, all", f"{MODEL} error", "Vegas error", f"{MODEL} winners", "Vegas winners"], acc),
                ui.p(f"Past seasons have no injury reports, so these predictions only expect a regular who missed the last games to miss more. Knowing who sat out would lower the error from {tot['rmse']} to {a['know_outs']['rmse']}. "
                     "A few settings, such as how much shooting luck to remove, were picked on these same seasons, which flatters the numbers a little.", class_="muted"),
                ui.h3("When it says 70%, does the favorite win 70%?"),
                table(["Win probability", "Games", "Average said", "Actually won"],
                      [[f"{b['lo']:.0%} to {b['lo'] + .1:.0%}", f"{b['n']:,}", f"{b['said']:.1%}", f"{b['won']:.1%}"] for b in a["calibration"]]), class_="card about"),
            ui.div(
                ui.div(ui.h2("The variables"), class_="card-head col"),
                ui.p("Home minus away, sorted by how many points a typical gap between two teams (one standard deviation, SD) is worth.", class_="muted"),
                ui.tags.table(ui.tags.thead(ui.tags.tr(ui.tags.th("Variable"), ui.tags.th("Points per 1 SD"), ui.tags.th("Coefficient"))),
                              ui.tags.tbody(*[ui.tags.tr(ui.tags.td(ui.div(VARIABLES[k][0], class_="strong"), ui.div(VARIABLES[k][1], class_="muted")),
                                                         ui.tags.td(f"{c * s:+.2f}", class_="eff"), ui.tags.td(f"{c:+.3f}", class_="num")) for k, c, s in imp]), class_="vars"),
                class_="card about"),
            ui.div(
                ui.div(ui.h2(f"What was tested (error around {tot['rmse']} points)"), class_="card-head col"),
                ui.p(f"Change in the error from 2014-15 to 2025-26 from each idea on its own. Negative is better.", class_="muted"),
                table(["Idea", "Change in error", "Result"], [[n, "none" if not c else f"{c:+.3f}", r] for n, c, r in TESTS]),
                ui.p("Data: lineups, box scores and schedules from stats.ncaa.org and ESPN through SportsDataverse (CC BY 4.0); recruiting grades from Wikipedia's team pages "
                     "(CC BY-SA 4.0); injuries from Covers.", class_="muted"), class_="card about"))

    return tabs, page, updated
