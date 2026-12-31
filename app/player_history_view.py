"""The Players view of the Historical Comps page, shared by the NBA (app.py) and CBB (cbb_pages.py) tabs. player_comp.py has the math."""
import math

import numpy as np
from shiny import reactive, render, ui

import look
import player_comp as C
from history_view import CLOSE, MODES, VERY_CLOSE, fmt_stat, level_choice, map_svg

DOTS = 1500              # most players on the map
FOUND = 8                # most players listed under the search box


def stat(v, fmt):
    if v != v:
        return "-"
    return f"{100 * v:+.1f}%" if fmt == "+pct" else fmt_stat(float(v), fmt)


def switch(input, name, teams, players):
    """A page that switches between the team and player views. name: the input its buttons set."""
    kind = reactive.value("teams")

    @reactive.effect
    @reactive.event(input[name])
    def _kind():
        if input[name]() in ("teams", "players"):
            kind.set(input[name]())

    def page():
        now = kind()
        return ui.TagList(
            look.page_top("Historical Comps", f"{'Teams' if now == 'teams' else 'Players'} from other seasons {'that' if now == 'teams' else 'who'} played and {'won' if now == 'teams' else 'produced'} the same way.",
                          look.segs(name, [("teams", "Teams"), ("players", "Players")], now)),
            teams(False) if now == "teams" else players())
    return page


def register(input, output, p, league, cfg):
    """The view's server logic; returns the page function. p: prefix of its input and output ids.

    league()   player_comp.League, or None before the first files
    cfg        since, teams(league, season) -> {team id: name}, photo(league, i) -> tag,
               face(league, i) -> image url for the map, headshots(league, i) -> whether that is a photo, not a logo, impact (how Impact is worked out),
               level (optional, as in history_view.register), other (optional: another league to find comps in. name, mine (this league's name), league(), since,
               photo(league, i), as above)
    """
    picked, sorted_ = reactive.value(None), reactive.value("distance")
    who = reactive.value(None)          # the player clicked in the search results, until one of his seasons is

    def value(name, default=None):
        return (input[f"{p}_{name}"]() if f"{p}_{name}" in input else None) or default

    def send(name, v):
        return f"Shiny.setInputValue('{p}_{name}', this.dataset.v, {{priority: 'event'}})", {"data-v": v}

    def best(L, season, team=None):
        """The player with the most impact that season (on that team)."""
        c = L.c
        return max((i for i in range(L.n) if c["season"][i] == season and team in (None, int(c["team"][i]))), key=lambda i: c["impact"][i])

    def selected(L):
        return L.at[picked()] if picked() in L.at else best(L, L.seasons[0])

    def teams(L, season):
        names, have = cfg["teams"](L, season), {int(t) for t, s in zip(L.c["team"], L.c["season"]) if s == season}
        return {str(t): names[t] for t in sorted(have & set(names), key=names.get)}

    def players(L, season, team):
        return dict(sorted(((L.key[i], L.c["name"][i]) for i in range(L.n) if L.c["season"][i] == season and str(int(L.c["team"][i])) == team), key=lambda x: x[1]))

    def elsewhere():
        """The other league, if its comps are chosen."""
        return cfg["other"]["league"]() if "other" in cfg and value("from") == "other" else None

    @output(id=f"{p}_from_ui")
    @render.ui
    def _from():
        now = "other" if elsewhere() else "own"
        return look.segs(f"{p}_from", [("own", f"{cfg['other']['mine']} comps"), ("other", f"{cfg['other']['name']} comps")], now, "Find:")

    @output(id=f"{p}_since")
    @render.text
    def _since():
        return f"{cfg['other']['name']} players since {cfg['other']['since']}" if elsewhere() else f"players since {cfg['since']}"

    def page():
        L = league()
        if L is None:
            return ui.div(ui.div("The player comparison appears after the next morning update.", class_="empty-note"), class_="card")
        with reactive.isolate():         # picking a player updates the inputs, not the whole page
            i = selected(L)
        season, team = L.c["season"][i], str(int(L.c["team"][i]))
        return ui.TagList(
            ui.div(ui.div(ui.output_ui(f"{p}_from_ui"), style="margin-bottom:14px") if "other" in cfg else None,
                   ui.div(ui.input_text(f"{p}_find", "Find a player", placeholder="Type a name"), ui.output_ui(f"{p}_found"), class_="comp-find"),
                   ui.div(ui.input_select(f"{p}_season", "Season", {s: s + (" (so far)" if s == L.current else "") for s in L.seasons}, selected=season),
                          ui.input_select(f"{p}_team", "Team", teams(L, season), selected=team),
                          ui.input_select(f"{p}_player", "Player", players(L, season, team), selected=L.key[i]),
                          ui.input_radio_buttons(f"{p}_mode", "Compare by", MODES, selected="overall", inline=True), 
                          ui.panel_conditional(f"input.{p}_from !== 'other'", level_choice(p, cfg)) if "level" in cfg else None, class_="sim-pick hist-pick"),
                   ui.panel_conditional(f"input.{p}_mode === 'custom'", ui.input_checkbox_group(
                       f"{p}_stats", "Stats to compare", {k: label for k, label, *_ in C.STATS}, selected=C.STYLE, inline=True)),
                   ui.output_ui(f"{p}_who"), class_="card"),
            ui.output_ui(f"{p}_top"),
            ui.div(ui.div(ui.h2("Comparable ", ui.output_text(f"{p}_since", inline=True)),
                          ui.input_select(f"{p}_x", "X-axis", {k: label for k, label, *_ in C.STATS if k != "impact"}, selected="lean"), class_="card-head hist-map-head"),
                   ui.output_ui(f"{p}_map"), class_="card"),
            ui.div(ui.output_ui(f"{p}_table"), class_="card"),
            ui.div(ui.h2("How it works"), look.notes(
                ("Players compared here", "share a primary skill and play the same or a neighboring position. Only regular rotation players count, and each shows up once, with his closest season."),
                ("Every stat", f"is measured against the players of three seasons (the one before, his own and the one after), since {cfg['since']}."),
                ("Play style", "is offensive lean, AST%, REB%, shot mix, 3-point talent and primary skills, each counting the same. Success is Impact. Overall is half each."),
                ("Impact", cfg["impact"]),
                ("Position", "is an estimate from the listed position, height, assists, rebounds and blocks, because rosters only list guards, forwards and centers."),
                (f"{cfg['other']['name']} comps", f"use the same steps. Each player is measured against his own league, so a match stood out there the way he does here. It isn't a prediction of how he'd do in the {cfg['other']['name']}.") if "other" in cfg else None,
                title="Read the method"), look.notes(
                "The first skill is the one a player ranks highest in against others at his position. The second is his highest against all players, or his next best if that's the same one.",
                ui.div(*[ui.div(look.skill(name), ui.span(f" {what}"), style="margin-bottom:7px") for _, name, what in C.SKILLS]),
                title="What goes into each primary skill"), class_="card"))

    @reactive.effect
    @reactive.event(input[f"{p}_season"], input[f"{p}_team"])
    def _team():
        L = league()
        season, team = value("season"), value("team")
        i = selected(L)
        if (season, team) == (L.c["season"][i], str(int(L.c["team"][i]))):
            return
        have = teams(L, season)
        if L.c["season"][i] != season:             # the same player if he played that season, else the same team
            j = next((j for j in range(L.n) if L.person[j] == L.person[i] and L.c["season"][j] == season), None)
            show(L, j if j is not None else best(L, season, int(team) if team in have else None))
        elif team in have:
            show(L, best(L, season, int(team)))

    def show(L, i):
        season, team = L.c["season"][i], str(int(L.c["team"][i]))
        picked.set(L.key[i])
        ui.update_select(f"{p}_season", selected=season)
        ui.update_select(f"{p}_team", choices=teams(L, season), selected=team)
        ui.update_select(f"{p}_player", choices=players(L, season, team), selected=L.key[i])

    @reactive.effect
    @reactive.event(input[f"{p}_player"])
    def _player():
        if value("player") in league().at:
            picked.set(value("player"))

    @reactive.effect
    @reactive.event(input[f"{p}_pick"])
    def _pick():
        L = league()
        if value("pick") in L.at:
            show(L, L.at[value("pick")])
            ui.update_text(f"{p}_find", value="")

    @reactive.calc
    def everyone():
        """Every player for the search box: [(his name to match, his most impact in a season, his seasons, newest first)]."""
        L, by = league(), {}
        for i, n in enumerate(L.person.tolist()):
            by.setdefault(n, []).append(i)
        return [(C.plain(L.c["name"][ix[0]]), max(L.c["impact"][i] for i in ix), sorted(ix, key=lambda i: L.c["season"][i], reverse=True)) for ix in by.values()]

    @output(id=f"{p}_found")
    @render.ui
    def _found():
        """The players whose names match, then the seasons of the one clicked."""
        words = C.plain(value("find", "")).split()
        if not words:
            return None
        L = league()
        c = L.c
        if who() is not None:
            ix = next((ix for _, _, ix in everyone() if L.key[ix[0]] == who()), None)
            if ix:
                def season(i):
                    js, attr = send("pick", L.key[i])
                    return ui.tags.button(f"{c['season'][i]} {c['abbr'][i]}", attr, type="button", class_="seg", onclick=js)
                return ui.div(ui.span(f"Pick a season for {c['name'][ix[0]]}:", class_="muted"), *[season(i) for i in ix], class_="segs")
        hits = [x for x in everyone() if all(w in x[0] for w in words)]
        # names with a word that starts with each one typed come first, then the better players
        hits.sort(key=lambda x: (not all(any(n.startswith(w) for n in x[0].split()) for w in words), -x[1]))
        if not hits:
            return ui.p(f"No player since {cfg['since']} matches.", class_="muted")

        def player(ix):
            js, attr = send("name", L.key[ix[0]])
            a, b = c["season"][ix[-1]], c["season"][ix[0]]
            return ui.tags.button(c["name"][ix[0]], ui.span(f" {c['abbr'][ix[0]]}, {a if a == b else f'{a} to {b}'}", class_="when"), attr, type="button", class_="seg", onclick=js)
        more = len(hits) - FOUND
        return ui.div(*[player(ix) for *_, ix in hits[:FOUND]], ui.span(f"and {more:,} more. Keep typing", class_="muted small") if more > 0 else None, class_="segs")

    @reactive.effect
    @reactive.event(input[f"{p}_name"])
    def _who_clicked():
        who.set(value("name"))

    @reactive.effect
    @reactive.event(input[f"{p}_find"])
    def _find():
        who.set(None)             # typing again starts over

    @reactive.effect
    @reactive.event(input[f"{p}_sort"])
    def _sort():
        sorted_.set(value("sort"))

    def line(L, i):
        g = L.c["g"][i]
        return ", ".join(f"{L.c[k][i] / g:.1f} {t}" for k, t in (("pts", "pts"), ("reb", "reb"), ("ast", "ast")))

    def chips(L, i, mine=None):
        return [look.skill(name, tip, bool(mine) and name in mine) for name, tip in L.skills(i)]

    @output(id=f"{p}_who")
    @render.ui
    def _who():
        L = league()
        i = selected(L)
        c = L.c
        ft, inch = divmod(int(c["height"][i]), 12)
        cls = f", {c['cls'][i]}" if c["cls"][i] else ""
        return ui.div(cfg["photo"](L, i), ui.div(
            ui.div(ui.span(c["name"][i], class_="strong"), ui.span(f" {c['season'][i]}, {C.POSITIONS[L.pos[i]]}{cls}, {ft}'{inch}\"", class_="muted")),
            ui.div(f"{line(L, i)}, {c['impact'][i]:+.1f} impact", class_="muted"),
            ui.div(*chips(L, i), class_="skills")), class_="comp-who", style=look.paint(cfg["color"](L, i)))

    @output(id=f"{p}_top")
    @render.ui
    def _top():
        L, i, N, found = near_all()
        photo, color = (cfg["photo"], cfg["color"]) if N is L else (cfg["other"]["photo"], cfg["other"]["color"])
        return look.leaders([{"face": photo(N, j), "name": N.c["name"][j], "team": f"{N.c['season'][j]} {N.c['abbr'][j]}", "value": f"{d:.2f}", "color": color(N, j)} for j, d in found[:5]],
                            f"{L.c['season'][i]} {L.c['name'][i]}", "Closest to ")

    @reactive.calc
    def inside():
        """Which player-seasons were on a team in cfg's level."""
        c = league().c
        teams_ = list(zip(c["season"], (int(t) for t in c["team"])))
        yes = {t: cfg["level"][1](*t) for t in set(teams_)}
        return np.array([yes[t] for t in teams_])

    @reactive.calc
    def near_all():
        """(the league, the selected player, the league his comps are from, everyone there he can be compared with, closest first)"""
        L, other = league(), elsewhere()
        i = selected(L)
        return L, i, other or L, L.similar(i, value("mode", "overall"), DOTS, list(value("stats", C.STYLE)),
                                           inside() if "level" in cfg and value("level") != "all" and not other else None, other)

    @output(id=f"{p}_map")
    @render.ui
    def _map():
        L, i, N, found = near_all()
        x = value("x", "lean")

        def point(L, j):
            z = float(L.z[x][j])
            return {"key": L.key[j], "i": j, "L": L, "season": L.c["season"][j], "z": {x: None if z != z else z}, "y": float(L.z["impact"][j])}
        near = [(point(N, j), d) for j, d in found]
        stats = [{"key": k, "label": label, "fmt": fmt} for k, label, fmt, _ in C.STATS]

        def tip(t, meta):
            j, L = t["i"], t["L"]
            return (f"{t['season']} {L.c['name'][j]}, {C.POSITIONS[L.pos[j]]}, {line(L, j)}, {L.c['impact'][j]:+.1f} impact"
                    + ("" if x not in t["z"] else f", {meta['label']} {stat(L.c[x][j], meta['fmt'])}"))

        def short(t):
            words = [w for w in t["L"].c["name"][t["i"]].split() if w not in ("Jr.", "Sr.", "II", "III", "IV", "V")]
            return f"{words[-1]} {t['season'][2:]}"
        sel, ys = point(L, i), [t["y"] for t, _ in near[:DOTS]] + [float(L.z["impact"][i])]
        svg = map_svg({"teams": [sel] + [t for t, _ in near], "stats": stats}, sel, near[:10], x, p, {
            "net": "Impact", "tip": tip, "short": short, "logo": lambda t: cfg["face"](L, t["i"]), "photo": cfg["headshots"](L, i), "what": "comparable players",
            "none": "He took too few threes to rate his 3-point talent. Pick another x-axis.",
            "ylim": (min(-2.5, math.floor(min(ys) * 2) / 2), max(2.5, math.ceil(max(ys) * 2) / 2 + .5))})
        return ui.TagList(
            ui.div(ui.span(ui.span(class_="sw hd-key-near"), f"10 most similar ({MODES[value('mode', 'overall')].lower()})", class_="key"),
                   ui.span(ui.span(class_="sw hd-key"), "Other players (click to select)" if N is L else f"Other {cfg['other']['name']} players", class_="key"), class_="legend"),
            svg, ui.p(f"The {len(near):,} {'closest ' if len(near) == DOTS else ''}{'' if N is L else cfg['other']['name'] + ' '}players at his position or the next one who share a primary skill with him, each with his closest season. "
                      f"Both axes are standardized to their era{'' if N is L else ' and league'}.", class_="muted"))

    @output(id=f"{p}_table")
    @render.ui
    def _table():
        L, i, N, found = near_all()
        home = L
        near, mode, custom = found[:15], value("mode", "overall"), list(value("stats", C.STYLE))
        style = C.STYLE
        cols = {"overall": [*style, "impact"], "style": style, "success": ["impact"]}.get(mode, custom)
        sort = sorted_() if sorted_() in cols else "distance"
        if sort != "distance":
            gap = lambda j: abs(N.z[sort][j] - L.z[sort][i])
            near = sorted(near, key=lambda x: (gap(x[0]) if gap(x[0]) == gap(x[0]) else 99, x[1]))
        meta = {k: (label, fmt, tip) for k, label, fmt, tip in C.STATS}
        mine, name = {n for n, _ in L.skills(i)}, L.c["name"][i]

        def row(j, rank, d):
            me = d is None
            L, photo = (home, cfg["photo"]) if me or N is home else (N, cfg["other"]["photo"])
            cells = [ui.tags.td(rank, class_="num rank"),
                     ui.tags.td(ui.div(photo(L, j), ui.div(ui.div(L.c["name"][j], class_="strong"),
                                       ui.div(f"{L.c['season'][j]} {L.c['abbr'][j]}, {C.POSITIONS[L.pos[j]]}", class_="muted")), class_="th-team"), title=line(L, j)),
                     ui.tags.td(ui.div(*chips(L, j, None if me else mine), class_="skills")),
                     ui.tags.td("-" if d is None else f"{d:.2f}", class_="num strong")]
            for k in cols:
                z, ref = L.z[k][j], home.z[k][i]
                if z != z:
                    cells.append(ui.tags.td("-", class_="num muted", title="Too few threes to tell"))
                    continue
                g = None if me or ref != ref else round(abs(z - ref), 2)
                shade = "" if g is None or g > CLOSE else " near1" if g <= VERY_CLOSE else " near2"
                cells.append(ui.tags.td(stat(L.c[k][j], meta[k][1]), ui.div(f"{z:+.1f} SD", class_="zsub"), class_="num" + shade,
                                        title=(f"{g:.2f} SD from {name}. " if g is not None else "") + f"{z:+.2f} standard deviations from the average of {L.c['season'][j]} and the seasons beside it"))
            js, attr = send("pick", L.key[j])
            if N is home and not me:       # so a keyboard can pick him too
                cells[0] = ui.tags.td(ui.tags.button(rank, type="button", class_="row-open", aria_label=f"Compare {L.c['name'][j]}"), class_="num rank")
            return ui.tags.tr(*cells, attr, class_="sel-row" if me else "clickable" if N is home else None, onclick=js if N is home and not me else None, title="Compare this player" if N is home and not me else None)

        def th(k, label, tip):
            return look.sort_th(f"{p}_sort", k, label, (sort, False), tip)
        head = ui.tags.tr(ui.tags.th("#"), ui.tags.th("Player"), ui.tags.th("Primary skills", class_="txt"), th("distance", "Distance", "Average gap per stat, in standard deviations"),
                          *[th(k, meta[k][0], f"{meta[k][2]} Sort by the closest in this stat.") for k in cols])
        return ui.TagList(
            ui.div(ui.h2(f"{'Most similar' if N is L else cfg['other']['name'] + ' players most similar'} to ", ui.span(L.c["season"][i], class_="nb"), f" {name}"),
                   ui.div(ui.span(ui.span(class_="sw near1"), f"Within {VERY_CLOSE} SD of {name}", class_="key"),
                          ui.span(ui.span(class_="sw near2"), f"Within {CLOSE} SD", class_="key"), class_="legend"), class_="card-head"),
            ui.div(ui.tags.table(ui.tags.thead(head), ui.tags.tbody(row(i, "", None), *[row(j, r, d) for r, (j, d) in enumerate(near, 1)]), class_="hist-table"), class_="table-scroll")
            if near else ui.div("Nobody shares a position and a primary skill with him.", class_="empty-note"))

    return page
