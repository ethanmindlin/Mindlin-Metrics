"""The Comparisons page: two teams or two players from any season side by side. Shared by the NBA (app.py) and CBB (cbb_pages.py) tabs.

Two different teams of the season in progress get the game simulator (each tab's own) in place of the neutral-court win probability.

Raw compares the numbers themselves. Standardized compares them the way Historical Comps does: standard deviations from the average of three
seasons (the one before, its own and the one after; a season in progress doesn't count for the others). The charts and the similarity
colors need one scale for every stat, so Raw measures those against every season together.

Win probability: both net ratings in standard deviations, each pulled toward average by n / (n + pull) after n games, through a logistic
curve. Fitted on every regular-season NBA game from 1996-97 to 2025-26 (35,536) and every game between Division I teams from 2010-11 to
2025-26 (86,963), each predicted from ratings that leave it out, and on ratings from parts of a season. Adding the standardized four
factors, pace, assists and 3-point share changed the NBA's log loss by -0.0002 (+- 0.0002), so net rating is all it uses. In college they
helped by 0.0018 only with weights of their own for full seasons, which counted good shooting against a team and did worse early in a season.
"""
import json
import math
from functools import lru_cache
from html import escape

import numpy as np
from shiny import reactive, render, ui

import player_comp as C
from history_view import fmt_stat

OFFENSE = [("efg", "eFG%", 1), ("tov_pct", "Turnovers", -1), ("oreb_pct", "Off. rebounds", 1), ("ft_rate", "Free throws", 1)]       # key, name, which way is better
DEFENSE = [("opp_efg", "Opp. eFG%", -1), ("opp_tov", "Opp. turnovers", 1), ("opp_oreb", "Opp. off. rebounds", -1), ("opp_ft", "Opp. free throws", -1)]
FACTOR_TIPS = {"efg": "Field goal % with threes counted 1.5 times", "tov_pct": "Turnovers per possession", "oreb_pct": "Share of its misses it rebounded",
               "ft_rate": "Free throw attempts per shot", "opp_efg": "Opponents' field goal % with threes counted 1.5 times",
               "opp_tov": "Opponents' turnovers per possession", "opp_oreb": "Share of opponents' misses they rebounded", "opp_ft": "Opponents' free throw attempts per shot"}
BOX = [("mpg", "Minutes", "1", 0), ("ppg", "Points", "1", 1), ("rpg", "Rebounds", "1", 1), ("apg", "Assists", "1", 1), ("spg", "Steals", "1", 1), ("bpg", "Blocks", "1", 1),
       ("topg", "Turnovers", "1", -1), ("fg", "FG%", "pct", 1), ("tp", "3P%", "pct", 1), ("ft", "FT%", "pct", 1)]
ADVANCED = [("impact", "Impact", "+1", 1), ("rapm", "RAPM", "+1", 1), ("off", "Offensive RAPM", "+1", 1), ("def", "Defensive RAPM", "+1", 1), ("ts", "True shooting", "pct", 1),
            ("efg", "eFG%", "pct", 1), ("talent", "3P talent", "+pct", 1), ("ast_pct", "AST%", "pct", 1), ("ato", "Assists per turnover", "1", 1),
            ("orb_pct", "Off. rebound %", "pct", 1), ("drb_pct", "Def. rebound %", "pct", 1), ("ftr", "Free throws per shot", "pct", 1)]
PLAYER_STYLE = [("lean", "Off. lean", "+1"), ("ast_pct", "AST%", "pct"), ("reb_pct", "REB%", "pct"), ("rim_sh", "% of shots at the rim", "pct"), ("mid_sh", "% of shots mid-range", "pct"),
                ("three_sh", "% of shots from 3", "pct"), ("talent", "3P talent", "+pct"), ("height", "Height", "height")]
ROWS = 10                # players shown for each team
UNITS = [("z", "Standardized"), ("raw", "Raw")]


# ---------------------------------------------------------------- math

def win_prob(za, na, zb, nb, slope, pull):
    """Chance the first team wins on a neutral court. z: net rating in standard deviations; n: games it's from."""
    return 1 / (1 + math.exp(-slope * (za * na / (na + pull) - zb * nb / (nb + pull))))


class Scales:
    """Mean and standard deviation of each team stat around a season and over every season."""

    def __init__(self, h, factors):
        self.start = np.array([int(t["season"][:4]) for t in h["teams"]])
        self.now = int(h["current_season"][:4])
        keys = list(h["teams"][0]["raw"])
        opp = [k for k, *_ in DEFENSE]
        none = [None] * len(opp)
        self.v = dict(zip([*keys, *opp], np.array([[t["raw"][k] for k in keys] + list(factors.get(t["key"]) or none) for t in h["teams"]], float).T))
        self.at = {t["key"]: i for i, t in enumerate(h["teams"])}

    def raw(self, t, k):
        return float(self.v[k][self.at[t["key"]]])

    def z(self, t, k, era=True):
        """Standard deviations from the average of its era, or of every season."""
        y = int(t["season"][:4])
        near = (np.abs(self.start - y) <= 1) & ((self.start != self.now) | (y == self.now)) if era else np.ones(len(self.start), bool)
        v = self.v[k][near]
        v = v[~np.isnan(v)]
        return (self.raw(t, k) - float(v.mean())) / float(v.std()) if len(v) and v.std() else math.nan


@lru_cache(maxsize=6)
def everyone(path, stamp):
    """{plain name: [his row in a season's player file]}, players below Historical Comps' minimums included."""
    d = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for r in d["players"]:
        r = dict(zip(d["cols"], r))
        out.setdefault(C.plain(r["name"]), []).append(r)
    return out


def rgb(c):
    c = c.lstrip("#")
    return [int(c[i:i + 2], 16) for i in (0, 2, 4)]


def blend(c, to, part):
    return "#" + "".join(f"{round(a + (b - a) * part):02x}" for a, b in zip(rgb(c), rgb(to)))


def colors(a, b):
    """A color for each side from its (main, second) colors: visible on white and easy to tell apart."""
    def seen(c):
        return math.dist(rgb(c), (255, 255, 255)) > 130
    a = [c for c in a if c and len(c) == 7]
    b = [c for c in b if c and len(c) == 7]
    first = next((c for c in a if seen(c)), blend(a[0], "#000000", .35) if a else "#257de0")
    far = [c for c in b if seen(c) and math.dist(rgb(c), rgb(first)) >= 110]
    if far:
        return first, far[0]
    light = blend((b or [first])[0], "#ffffff", .5)
    return first, light if seen(light) and math.dist(rgb(light), rgb(first)) >= 90 else next(c for c in ("#f47230", "#257de0") if math.dist(rgb(c), rgb(first)) >= 110)


# ---------------------------------------------------------------- drawing

def pie_svg(p, ca, cb, na, nb):
    r = 45
    x, y = 50 + r * math.sin(2 * math.pi * p), 50 - r * math.cos(2 * math.pi * p)
    big = int(p > .5)
    return ui.HTML(f'<svg viewBox="0 0 100 100" class="cmp-pie" role="img" aria-label="{escape(na)} {p:.0%}, {escape(nb)} {1 - p:.0%}">'
                   f'<path d="M50 50 L50 5 A{r} {r} 0 {big} 1 {x:.2f} {y:.2f} Z" fill="{ca}" stroke="#fff"><title>{escape(na)} {p:.1%}</title></path>'
                   f'<path d="M50 50 L{x:.2f} {y:.2f} A{r} {r} 0 {1 - big} 1 50 5 Z" fill="{cb}" stroke="#fff"><title>{escape(nb)} {1 - p:.1%}</title></path></svg>')


def pentagon_svg(title, axes, sides):
    """axes: names. sides: [(color, name, [standard deviations better than average], [tooltip text])]; the edge is 3 better, the center 3 worse."""
    W, H, cx, cy, R = 440, 268, 220, 136, 108

    def at(i, z):
        a, r = 2 * math.pi * i / 5, R * max(.04, min(1, (z + 3) / 6))
        return cx + r * math.sin(a), cy - r * math.cos(a)

    def ring(z):
        return " ".join("%.1f,%.1f" % at(i, z) for i in range(5))
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart cmp-pent" role="img" aria-label="{escape(title)}">']
    out += [f'<polygon points="{ring(z)}" class="pent-ring{" avg" if z == 0 else ""}"/>' for z in (3, 1.5, 0, -1.5)]
    for i, name in enumerate(axes):
        x, y = at(i, 3)
        out.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" class="pent-ring"/>')
        lx, ly = cx + (R + 12) * math.sin(2 * math.pi * i / 5), cy - (R + 12) * math.cos(2 * math.pi * i / 5)
        out.append(f'<text x="{lx:.1f}" y="{ly + (0 if i == 0 else 4 if i in (1, 4) else 12):.1f}" class="pent-lbl" text-anchor="{("middle", "start", "middle", "middle", "end")[i]}">{escape(name)}</text>')
    for color, _, zs, _ in sides:
        out.append(f'<polygon points="{" ".join("%.1f,%.1f" % at(i, 0 if z != z else z) for i, z in enumerate(zs))}" fill="{color}" fill-opacity=".28" stroke="{color}" stroke-width="2.5" stroke-linejoin="round"/>')
    for color, name, zs, tips in sides:
        for i, z in enumerate(zs):
            if z == z:
                x, y = at(i, z)
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke="#fff"><title>{escape(f"{name}: {tips[i]}")}</title></circle>')
    return ui.HTML("".join(out) + "</svg>")


def show(v, fmt):
    if v is None or v != v:
        return "-"
    return f"{100 * v:+.1f}%" if fmt == "+pct" else fmt_stat(float(v), fmt)


def sign(a, b, ta, tb):
    """> or < between two numbers as they are shown (ta, tb: their text)."""
    return "" if a != a or b != b else "=" if ta == tb else ">" if a > b else "<"


def sides_table(heads, body):
    """One column of stats down the middle with a side for each player or team."""
    return ui.tags.table(ui.tags.thead(ui.tags.tr(ui.tags.th(heads[0]), ui.tags.th(""), ui.tags.th(heads[1]))), ui.tags.tbody(*body), class_="cmp-table cmp-sides")


def versus(rows, heads, unit, note=None):
    """One side, the stat over > or <, the other side. rows: (label, tooltip, raw a, raw b, z a, z b, format, 1/-1/0: which way is better)."""
    body = []
    for label, tip, a, b, za, zb, fmt, good in rows:
        ta, tb = (f"{v:+.2f} SD" if v == v else "-" for v in (za, zb)) if unit == "z" else (show(a, fmt), show(b, fmt))
        s = sign(za, zb, ta, tb) if unit == "z" else sign(a, b, ta, tb)
        if good < 0:                            # lower is better: the sign still opens toward the better side
            s = {">": "<", "<": ">"}.get(s, s)
        best = {">": 1, "<": -1}.get(s, 0) if good else 0
        body.append(ui.tags.tr(ui.tags.td(ta, class_="side" + (" best" if best > 0 else ""), title=show(a, fmt) if unit == "z" else None),
                               ui.tags.td(ui.div(label), ui.div("lower is better", class_="muted small") if good < 0 else None, ui.div(s, class_="vs"), class_="mid", title=tip),
                               ui.tags.td(tb, class_="side" + (" best" if best < 0 else ""), title=show(b, fmt) if unit == "z" else None)))
    return ui.TagList(sides_table(heads, body), ui.p(note, class_="muted small") if note else None)


def shade(gap):
    """Green for the same, through pale yellow at 1 standard deviation, to red from 2."""
    return blend("#a9dfbf", "#fdf3cf", min(gap, 1)) if gap <= 1 else blend("#fdf3cf", "#f3aaa2", min(gap - 1, 1))


def style_table(rows, heads, unit, extra=()):
    """rows: (label, tooltip, raw a, raw b, z a, z b, format). The z are against the era, or against every season for Raw."""
    body = []
    for label, tip, a, b, za, zb, fmt in rows:
        g = abs(za - zb)
        ta, tb = (f"{v:+.2f} SD" if v == v else "-" for v in (za, zb)) if unit == "z" else (show(a, fmt), show(b, fmt))
        word = "" if g != g else "Similar" if g <= .5 else "Close" if g <= 1 else "Different" if g <= 2 else "Very different"
        body.append(ui.tags.tr(ui.tags.td(ta, class_="side", title=show(a, fmt)),
                               ui.tags.td(ui.div(label), ui.div(ui.tags.b(word), f", {g:.1f} SD apart", class_="small") if g == g else None, class_="mid", title=tip, style=f"background:{shade(g)}" if g == g else None),
                               ui.tags.td(tb, class_="side", title=show(b, fmt))))
    return sides_table(heads, [*body, *extra])


# ---------------------------------------------------------------- page

def register(input, output, p, hist, league, cfg):
    """The page's server logic; returns the page function, whose pair() is the ids of two different teams playing now, or None. p: prefix of its input and output ids.

    hist()     team-seasons, as in history_view.register, or None     league()  player_comp.League, or None
    cfg        folder (player files), since, factors() -> {team key: what it allowed, in DEFENSE's order}, roster(t) -> [(name, games, minutes, points,
               rebounds, assists)], ratings ((key, name, tooltip, format, which way is better) for offense and for defense), net (tooltip),
               badge(t, size), colors(t) -> (main, second), top_team() -> team_id, short(t), teams(league, season) -> {team id: name},
               face(season, team id, name, NBA id) -> tag, player_colors(league, i), slope and pull (win_prob), sim_teams() -> the ids the simulator knows,
               sim(a, b) -> its cards, sim_more(a, b) -> the ones for the bottom of the page, game and replacement (Impact),
               level (optional: (name, function(season, team id) -> whether it's in it), a switch that leaves only those teams and their players)
    """
    kind, unit, only = reactive.value("teams"), reactive.value("z"), reactive.value(False)
    tpick, ppick = reactive.value({}), reactive.value({})

    def value(name, default=None):
        return (input[f"{p}_{name}"]() if f"{p}_{name}" in input else None) or default

    def segs(name, choices, now, label):
        return ui.div(ui.span(label, class_="muted"), *[ui.tags.a(text, class_="seg" + (" active" if k == now else ""),
                      onclick=f"Shiny.setInputValue('{p}_{name}', '{k}', {{priority: 'event'}})") for k, text in choices], class_="segs")

    @reactive.effect
    @reactive.event(input[f"{p}_kind"])
    def _kind():
        if value("kind") in ("teams", "players"):
            kind.set(value("kind"))

    @reactive.effect
    @reactive.event(input[f"{p}_unit"])
    def _unit():
        if value("unit") in dict(UNITS):
            unit.set(value("unit"))

    def allowed(season, team_id):
        return not only() or cfg["level"][1](season, int(team_id))

    @reactive.effect
    @reactive.event(input[f"{p}_level"])
    def _level():
        """Switching it on replaces a pick outside the level with the best one inside it that season."""
        if "level" not in cfg or value("level") not in ("all", "only"):
            return
        only.set(value("level") == "only")
        if value("level") == "all":
            return
        inside = cfg["level"][1]
        if hist():
            keep = {side: team(side) for side in ("a", "b")}
            for side, other in (("a", "b"), ("b", "a")):
                t = keep[side]
                if not inside(t["season"], t["team_id"]):
                    keep[side] = max((x for x in hist()["teams"] if x["season"] == t["season"] and x is not keep[other] and inside(x["season"], x["team_id"])),
                                     key=lambda x: x["raw"]["net"], default=t)
            tpick.set({side: t["key"] for side, t in keep.items()})
        if league():
            L = league()
            keep = {side: player(L, side) for side in ("a", "b")}
            for side, other in (("a", "b"), ("b", "a")):
                season = L.c["season"][keep[side]]
                if not inside(season, int(L.c["team"][keep[side]])):
                    keep[side] = max((i for i in range(L.n) if L.c["season"][i] == season and i != keep[other] and inside(season, int(L.c["team"][i]))),
                                     key=lambda i: L.c["impact"][i], default=keep[side])
            ppick.set({side: L.key[i] for side, i in keep.items()})

    # ---- choosing teams
    @reactive.calc
    def first_teams():
        """This season's best team and the best of the rest."""
        h = hist()
        a = h["by_key"].get(f'{h["current_season"]}|{cfg["top_team"]()}') or h["teams"][-1]
        return {"a": a["key"], "b": max((t for t in h["teams"] if t["season"] == a["season"] and t is not a), key=lambda t: t["raw"]["net"])["key"]}

    def team(side):
        h = hist()
        k = tpick().get(side)
        return h["by_key"][k if k in h["by_key"] else first_teams()[side]]

    def season_teams(season):
        return {str(t["team_id"]): t["name"] for t in sorted(hist()["teams"], key=lambda t: t["name"]) if t["season"] == season and allowed(season, t["team_id"])}

    def seasons(all_, now):
        return {s: s + (" (so far)" if s == now else "") for s in all_}

    # ---- choosing players
    def best(L, season, team_id=None):
        c = L.c
        return max((i for i in range(L.n) if c["season"][i] == season and team_id in (None, int(c["team"][i])) and allowed(season, c["team"][i])), key=lambda i: c["impact"][i])

    @reactive.calc
    def first_players():
        L = league()
        i = best(L, L.seasons[0])
        return {"a": L.key[i], "b": L.key[(L.similar(i, "overall", 1) or [(i, 0)])[0][0]]}

    def player(L, side):
        k = ppick().get(side)
        return L.at[k if k in L.at else first_players()[side]]

    def player_teams(L, season):
        names, have = cfg["teams"](L, season), {int(t) for t, s in zip(L.c["team"], L.c["season"]) if s == season}
        return {str(t): names[t] for t in sorted(have & set(names), key=names.get) if allowed(season, t)}

    def players(L, season, team_id):
        return dict(sorted(((L.key[i], L.c["name"][i]) for i in range(L.n) if L.c["season"][i] == season and str(int(L.c["team"][i])) == team_id), key=lambda x: x[1]))

    def choose(side):
        @reactive.effect
        @reactive.event(input[f"{p}_{side}_tseason"])
        def _tseason():
            season = value(f"{side}_tseason")
            teams, tid = season_teams(season), str(team(side)["team_id"])
            tid = tid if tid in teams else next(iter(teams))
            tpick.set({**tpick(), side: f"{season}|{tid}"})
            ui.update_select(f"{p}_{side}_tteam", choices=teams, selected=tid)

        @reactive.effect
        @reactive.event(input[f"{p}_{side}_tteam"])
        def _tteam():
            k = f"{value(f'{side}_tseason')}|{value(f'{side}_tteam')}"
            if k in hist()["by_key"]:
                tpick.set({**tpick(), side: k})

        @reactive.effect
        @reactive.event(input[f"{p}_{side}_pseason"], input[f"{p}_{side}_pteam"])
        def _pteam():
            L, season, tid = league(), value(f"{side}_pseason"), value(f"{side}_pteam")
            i = player(L, side)
            if (season, tid) == (L.c["season"][i], str(int(L.c["team"][i]))):
                return
            have = player_teams(L, season)
            if L.c["season"][i] != season:              # the same player if he played that season, else the same team
                j = next((j for j in range(L.n) if L.person[j] == L.person[i] and L.c["season"][j] == season and allowed(season, L.c["team"][j])), None)
                i = j if j is not None else best(L, season, int(tid) if tid in have else None)
            elif tid in have:
                i = best(L, season, int(tid))
            else:
                return
            tid = str(int(L.c["team"][i]))
            ppick.set({**ppick(), side: L.key[i]})
            ui.update_select(f"{p}_{side}_pteam", choices=have, selected=tid)
            ui.update_select(f"{p}_{side}_player", choices=players(L, season, tid), selected=L.key[i])

        @reactive.effect
        @reactive.event(input[f"{p}_{side}_player"])
        def _player():
            if value(f"{side}_player") in league().at:
                ppick.set({**ppick(), side: value(f"{side}_player")})

    for side in ("a", "b"):
        choose(side)

    def pickers():
        out = []
        for side, title in (("a", "First"), ("b", "Second")):
            title += " team" if kind() == "teams" else " player"
            if kind() == "teams":
                h, t = hist(), team(side)
                menus = [ui.input_select(f"{p}_{side}_tseason", "Season", seasons(h["seasons"], h["current_season"]), selected=t["season"]),
                         ui.input_select(f"{p}_{side}_tteam", "Team", season_teams(t["season"]), selected=str(t["team_id"]))]
            else:
                L = league()
                i = player(L, side)
                season, tid = L.c["season"][i], str(int(L.c["team"][i]))
                menus = [ui.input_select(f"{p}_{side}_pseason", "Season", seasons(L.seasons, L.current), selected=season),
                         ui.input_select(f"{p}_{side}_pteam", "Team", player_teams(L, season), selected=tid),
                         ui.input_select(f"{p}_{side}_player", "Player", players(L, season, tid), selected=L.key[i])]
            out.append(ui.div(ui.div(title, class_="strong"), ui.div(*menus, class_="cmp-side")))
        return ui.div(*out, class_="cmp-pick")

    def page():
        now = kind()
        level = [segs("level", [("all", "All"), ("only", cfg["level"][0])], "only" if only() else "all", "Teams:")] if "level" in cfg else []
        if (hist() if now == "teams" else league()) is None:
            body = [ui.div(ui.div("The comparison appears after the next morning update.", class_="empty-note"), class_="card")]
        else:
            with reactive.isolate():           # picking updates the menus, not the whole page
                menus = pickers()
            body = [ui.div(menus, ui.output_ui(f"{p}_units"), class_="card"),
                    *([ui.output_ui(f"{p}_sim")] if now == "teams" else []), ui.output_ui(f"{p}_body"), *([ui.output_ui(f"{p}_more")] if now == "teams" else [])]
        return ui.TagList(ui.div(ui.h1("Comparisons"), segs("kind", [("teams", "Teams"), ("players", "Players")], now, "Compare:"), *level, class_="card cmp-top"), *body)

    @reactive.calc
    def pair():
        h, a, b = hist(), team("a"), team("b")
        ids = str(a["team_id"]), str(b["team_id"])
        return ids if a["season"] == b["season"] == h["current_season"] and ids[0] != ids[1] and set(ids) <= set(cfg["sim_teams"]()) else None

    @output(id=f"{p}_sim")
    @render.ui
    def _sim():
        return cfg["sim"](*pair()) if pair() else None

    @output(id=f"{p}_more")
    @render.ui
    def _more():
        return cfg["sim_more"](*pair()) if pair() else None

    @output(id=f"{p}_units")
    @render.ui
    def _units():
        how = ("Standard deviations from the average of that season and the ones beside it, as on Historical Comps, so eras can be compared." if unit() == "z"
               else "The numbers as they were. Scoring, pace and threes have changed a lot over the years.")
        return ui.div(segs("unit", UNITS, unit(), "Numbers:"), ui.p(how, class_="muted small"))

    @output(id=f"{p}_body")
    @render.ui
    def _body():
        return team_body() if kind() == "teams" else player_body()

    # ---- teams
    @reactive.calc
    def scales():
        return Scales(hist(), cfg["factors"]())

    def lineup(t):
        """The team's players: the five with the most minutes from smallest to biggest, then the bench by minutes."""
        f = cfg["folder"] / cfg["file"](t["season"])
        rows = everyone(f, f.stat().st_mtime_ns) if f.exists() else {}
        L, out = league(), []
        for name, g, *line in cfg["roster"](t)[:ROWS]:
            found = rows.get(C.plain(name), [])
            r = next((r for r in found if r["team"] == t["team_id"]), found[0] if len(found) == 1 else None)
            i = L.at.get(f"{t['season']}|{r['team']}|{r['name']}") if L and r else None
            size = float(L.order[i]) if i is not None else .85 * (C.LISTED.get(r["listed"], 3.3) - 3) + .32 * ((r["height"] or 79) - 79) if r else 0.0
            v = dict(zip(("mpg", "ppg", "rpg", "apg"), line), impact=(r["rapm"] - cfg["replacement"]) * line[0] / cfg["game"] if r else math.nan)
            out.append({"name": name, "size": size, "v": v, "z": {k: L.z_of(k, x, t["season"]) if L else math.nan for k, x in v.items()},
                        "face": cfg["face"](t["season"], t["team_id"], name, r["id"] if r else None, t)})
        return sorted(out[:5], key=lambda x: x["size"]) + out[5:]

    def roster_table(a, b):
        A, B, u = lineup(a), lineup(b), unit()
        cols = [("mpg", "MIN"), ("ppg", "PTS"), ("rpg", "REB"), ("apg", "AST"), ("impact", "Impact")]

        def text(x, k):
            if not x or x["v"][k] != x["v"][k]:
                return "-"
            v = round(x["z" if u == "z" else "v"][k], 1) + 0.0         # + 0.0: no "-0.0"
            return f"{v:+.1f}" if u == "z" or k == "impact" else f"{v:.1f}"

        def who(x, side):
            if not x:
                return ui.tags.td(class_=side)
            small = f"{x['v']['ppg']:.0f} pts, {x['v']['rpg']:.0f} reb, {x['v']['apg']:.0f} ast"
            return ui.tags.td(ui.div(x["face"], ui.div(ui.div(x["name"], class_="strong"), ui.div(small, class_="muted cmp-small")), class_="cmp-who"), class_=side)
        rows = []
        for n in range(max(len(A), len(B))):
            x, y = (s[n] if n < len(s) else None for s in (A, B))
            tx, ty = text(x, "impact"), text(y, "impact")
            s = sign(x[("z", "v")[u == "raw"]]["impact"], y[("z", "v")[u == "raw"]]["impact"], tx, ty) if x and y else ""
            rows.append(ui.tags.tr(who(x, "a"), *[ui.tags.td(text(x, k), class_="num" + (" cmp-hide" if k != "impact" else " imp" + (" best" if s == ">" else ""))) for k, _ in cols],
                                   ui.tags.td(ui.div(s, class_="vs"), ui.div(C.POSITIONS[n] if n < 5 else "Bench", class_="muted small"), class_="mid"),
                                   *[ui.tags.td(text(y, k), class_="num b" + (" cmp-hide" if k != "impact" else " imp" + (" best" if s == "<" else ""))) for k, _ in cols[::-1]], who(y, "b")))
        head = ui.tags.tr(ui.tags.th(cfg["short"](a)), *[ui.tags.th(h, class_="num" + (" cmp-hide" if k != "impact" else "")) for k, h in cols], ui.tags.th(""),
                          *[ui.tags.th(h, class_="num b" + (" cmp-hide" if k != "impact" else "")) for k, h in cols[::-1]], ui.tags.th(cfg["short"](b), class_="b"))
        return ui.tags.table(ui.tags.thead(head), ui.tags.tbody(*rows), class_="cmp-table cmp-roster")

    def team_body():
        h, a, b, S, u = hist(), team("a"), team("b"), scales(), unit()
        ca, cb = colors(cfg["colors"](a), cfg["colors"](b))
        heads = [cfg["short"](a), cfg["short"](b)]
        za, zb = S.z(a, "net"), S.z(b, "net")
        prob = win_prob(za, a["w"] + a["l"], zb, b["w"] + b["l"], cfg["slope"], cfg["pull"])

        def tile(t, z, q, color, side):
            n = t.get("stars", 0)
            return ui.div(cfg["badge"](t, "lg"), ui.div(t["name"], class_="strong cmp-name"),
                          ui.div(t["season"] + (" (so far)" if t["season"] == h["current_season"] else "") + f", {t['w']}-{t['l']}", class_="muted"),
                          ui.div(cfg["stars"][n], class_="po-star small") if n else None,
                          ui.div(f"{q:.0%}" if .005 < q < .995 else ">99%" if q > .5 else "<1%", class_="cmp-prob", style=f"border-color:{color}"),
                          ui.div(ui.tags.b(f"{t['raw']['net']:+.1f}"), f" net rating ({z:+.1f} SD)", title=cfg["net"]), class_=f"cmp-tile {side}")

        def factor(stats, rating):
            key, name, tip, fmt, good = rating
            full = [(key, name, good, tip, fmt), *((k, n, g, FACTOR_TIPS[k], "pct") for k, n, g in stats)]
            sides = []
            for t, color, short in ((a, ca, heads[0]), (b, cb, heads[1])):
                zs = [S.z(t, k, u == "z") for k, *_ in full]
                sides.append((color, short, [g * z for z, (_, _, g, *_) in zip(zs, full)], [f"{n} {show(S.raw(t, k), f)}, {z:+.1f} SD" for z, (k, n, _, _, f) in zip(zs, full)]))
            rows = [(n, tip_, S.raw(a, k), S.raw(b, k), S.z(a, k), S.z(b, k), f, g) for k, n, g, tip_, f in full]
            return pentagon_svg(name, [n for _, n, *_ in full], sides), versus(rows, heads, u)
        key = ui.div(*[ui.span(ui.span(class_="sw", style=f"background:{c}"), t, class_="key") for c, t in zip((ca, cb), heads)], class_="legend")
        off, de = factor(OFFENSE, cfg["ratings"][0]), factor(DEFENSE, cfg["ratings"][1])
        style = [(s["label"], s["desc"], S.raw(a, s["key"]), S.raw(b, s["key"]), S.z(a, s["key"], u == "z"), S.z(b, s["key"], u == "z"), s["fmt"]) for s in h["stats"] if s["group"] == "style"]
        return ui.TagList(
            ui.div(ui.div(ui.h2("Neutral-court win probability"), class_="card-head"),
                   ui.div(tile(a, za, prob, ca, "a"), pie_svg(prob, ca, cb, *heads), tile(b, zb, 1 - prob, cb, "b"), class_="cmp-odds"),
                   ui.p("One game, each team as it played over its season. It compares how far above average each net rating was for its era, "
                        "so it asks who'd win if both were that dominant in the same season.", class_="muted small"), class_="card") if not pair() else None,
            ui.div(ui.div(ui.h2("Players"), class_="card-head"), roster_table(a, b),
                   ui.p("The five with the most minutes, matched from smallest to biggest, then the bench by minutes. > and < compare Impact"
                        + (". Every number is in standard deviations from the average rotation player of his era." if u == "z" else ": points a game he adds, from RAPM and minutes."), class_="muted small"), class_="card"),
            ui.div(ui.div(ui.h2("Four factors"), class_="card-head"), key,
                   ui.h3("Offense", class_="cmp-h3"), *off, ui.h3("Defense", class_="cmp-h3"), *de,
                   ui.p("Farther out is always better. The dashed ring is average and the edge is 3 standard deviations better, " + ("against its era." if u == "z" else f"against every team since {cfg['since']}.")
                        + " The better side of each row is bold.", class_="muted small"), class_="card"),
            ui.div(ui.div(ui.h2("Style"), class_="card-head"), style_table(style, heads, u),
                   ui.p("Green means they played alike and red means they didn't. Gaps are in standard deviations " + ("within each team's era." if u == "z" else "over every season."), class_="muted small"), class_="card"))

    # ---- players
    def player_body():
        L, u = league(), unit()
        i, j = player(L, "a"), player(L, "b")
        c = L.c
        ca, cb = colors(cfg["player_colors"](L, i), cfg["player_colors"](L, j))
        same_name = c["name"][i] == c["name"][j]

        def head(k):
            words = [w for w in c["name"][k].split() if w not in ("Jr.", "Sr.", "II", "III", "IV", "V")]
            return f"{words[-1]} {c['season'][k][2:]}" if same_name or words[-1] in c["name"][j if k == i else i] else words[-1]
        heads = [head(i), head(j)]
        mine = [{n for n, _ in L.skills(k)} for k in (i, j)]

        def tile(k, color, side, other):
            ft, inch = divmod(int(c["height"][k]), 12)
            cls = f", {c['cls'][k]}" if c["cls"][k] else ""
            return ui.div(cfg["face"](c["season"][k], int(c["team"][k]), c["name"][k], int(c["id"][k]), None), ui.div(c["name"][k], class_="strong cmp-name", style=f"border-color:{color}"),
                          ui.div(f"{c['season'][k]} {c['abbr'][k]}, {C.POSITIONS[L.pos[k]]}{cls}, {ft}'{inch}\"", class_="muted"),
                          ui.div(ui.tags.b(f"{c['impact'][k]:+.1f}"), f" Impact ({L.z['impact'][k]:+.1f} SD)"),
                          ui.div(*[ui.span(n, class_="skill" + (" same" if n in other else ""), title=f"{z:+.1f} standard deviations from the average {C.POSITIONS[L.pos[k]]}") for n, z in L.skills(k)], class_="skills"),
                          class_=f"cmp-tile {side}")

        def rows(stats):
            return [(name, None, c[k][i], c[k][j], L.z_of(k, c[k][i], c["season"][i]), L.z_of(k, c[k][j], c["season"][j]), fmt, good) for k, name, fmt, good in stats]
        era = u == "z"
        style = [(name, None, c[k][i], c[k][j], L.z_of(k, c[k][i], c["season"][i] if era else None), L.z_of(k, c[k][j], c["season"][j] if era else None), fmt) for k, name, fmt in PLAYER_STYLE]
        both = len(mine[0] & mine[1])
        skills = ui.tags.tr(ui.tags.td(*[ui.div(n) for n, _ in L.skills(i)], class_="side words"),
                            ui.tags.td(ui.div("Primary skills"), ui.div(("None shared", "One shared", "Both shared")[both], class_="small"), class_="mid", style=f"background:{shade(2 - both)}"),
                            ui.tags.td(*[ui.div(n) for n, _ in L.skills(j)], class_="side words"))
        return ui.TagList(
            ui.div(ui.div(tile(i, ca, "a", mine[1]), ui.div("vs.", class_="muted cmp-vs"), tile(j, cb, "b", mine[0]), class_="cmp-odds"), class_="card"),
            ui.div(ui.div(ui.h2("Box score"), class_="card-head"), versus(rows(BOX), heads, u, "Per game. The better side of each row is bold."), class_="card"),
            ui.div(ui.div(ui.h2("Advanced"), class_="card-head"), versus(rows(ADVANCED), heads, u, "Impact is points a game he adds, from RAPM and minutes. The better side of each row is bold."), class_="card"),
            ui.div(ui.div(ui.h2("Style"), class_="card-head"), style_table(style, heads, u, [skills]),
                   ui.p("Green means they play alike and red means they don't. Gaps are in standard deviations " + ("within each player's era." if era else "over every season.")
                        + " Primary skills are the two he's furthest above others at his position in.", class_="muted small"), class_="card"))

    page.pair = pair
    return page
