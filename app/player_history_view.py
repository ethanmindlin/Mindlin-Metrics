"""The Players view of the Historical Comparison page, shared by the NBA (app.py) and CBB (cbb_pages.py) tabs. player_comp.py has the math."""
from shiny import reactive, render, ui

import player_comp as C
from history_view import CLOSE, MODES, VERY_CLOSE, fmt_stat


def stat(v, fmt):
    if v != v:
        return "-"
    return f"{100 * v:+.1f}%" if fmt == "+pct" else fmt_stat(float(v), fmt)


def register(input, output, p, league, cfg):
    """The view's server logic; returns the page function. p: prefix of its input and output ids.

    league()   player_comp.League, or None before the first files
    cfg        since, teams(league, season) -> {team id: name}, badge(league, i) -> tag, photo(league, i) -> tag or None, impact (how Impact is worked out)
    """
    picked, sorted_ = reactive.value(None), reactive.value("distance")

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

    def page():
        L = league()
        if L is None:
            return ui.div(ui.div("The player comparison appears after the next morning update.", class_="empty-note"), class_="card")
        with reactive.isolate():         # picking a player updates the inputs, not the whole page
            i = selected(L)
        season, team = L.c["season"][i], str(int(L.c["team"][i]))
        return ui.TagList(
            ui.div(ui.div(ui.h1("Historical Comparison"), class_="card-head col"),
                   ui.div(ui.input_select(f"{p}_season", "Season", {s: s + (" (so far)" if s == L.current else "") for s in L.seasons}, selected=season),
                          ui.input_select(f"{p}_team", "Team", teams(L, season), selected=team),
                          ui.input_select(f"{p}_player", "Player", players(L, season, team), selected=L.key[i]),
                          ui.input_radio_buttons(f"{p}_mode", "Compare by", MODES, selected="overall", inline=True), class_="sim-pick hist-pick"),
                   ui.panel_conditional(f"input.{p}_mode === 'custom'", ui.input_checkbox_group(
                       f"{p}_stats", "Stats to compare", {k: label for k, label, *_ in C.STATS}, selected=C.STYLE, inline=True)),
                   ui.output_ui(f"{p}_who"), class_="card"),
            ui.div(ui.output_ui(f"{p}_table"), class_="card"),
            ui.div(ui.div(ui.h2("How it works"), class_="card-head col"),
                   ui.tags.ul(
                       ui.tags.li(f"Every stat is standardized against the players of three seasons (the one before, his own and the one after) since {cfg['since']}. "
                                  "Only players in the regular rotation are included, and each similar player shows up once, with his closest season."),
                       ui.tags.li("Two players are only compared if they share a primary skill and play the same or a neighboring position. Rosters only list guards, "
                                  "forwards and centers, so position is an estimate from that, height, assists, rebounds and blocks."),
                       ui.tags.li("Play style: offensive lean, AST%, REB%, shot mix, 3-point talent and primary skills, each counting the same. Success: Impact. Overall: half each."),
                       ui.tags.li(cfg["impact"]), class_="muted"),
                   ui.p("Primary skills are the two a player is furthest above others at his position in:", class_="muted"),
                   ui.tags.ul(*[ui.tags.li(ui.tags.b(name), f": {what}") for _, name, what in C.SKILLS], class_="muted"), class_="card"))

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

    @reactive.effect
    @reactive.event(input[f"{p}_sort"])
    def _sort():
        sorted_.set(value("sort"))

    def line(L, i):
        g = L.c["g"][i]
        return ", ".join(f"{L.c[k][i] / g:.1f} {t}" for k, t in (("pts", "pts"), ("reb", "reb"), ("ast", "ast")))

    def chips(L, i, mine=None):
        return [ui.span(name, class_="skill" + (" same" if mine and name in mine else ""), title=f"{z:+.1f} standard deviations from the average {C.POSITIONS[L.pos[i]]}")
                for name, z in L.skills(i)]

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
            ui.div(f"{line(L, i)}, {c['impact'][i]:+.1f} impact", class_="muted small"),
            ui.div(*chips(L, i), class_="skills")), class_="comp-who")

    @output(id=f"{p}_table")
    @render.ui
    def _table():
        L = league()
        i, mode, custom = selected(L), value("mode", "overall"), list(value("stats", C.STYLE))
        near = L.similar(i, mode, 15, custom)
        style = C.STYLE
        cols = {"overall": [*style, "impact"], "style": style, "success": ["impact"]}.get(mode, custom)
        sort = sorted_() if sorted_() in cols else "distance"
        if sort != "distance":
            gap = lambda j: abs(L.z[sort][j] - L.z[sort][i])
            near = sorted(near, key=lambda x: (gap(x[0]) if gap(x[0]) == gap(x[0]) else 99, x[1]))
        meta = {k: (label, fmt, tip) for k, label, fmt, tip in C.STATS}
        mine, name = {n for n, _ in L.skills(i)}, L.c["name"][i]

        def row(j, rank, d):
            cells = [ui.tags.td(rank, class_="num rank"),
                     ui.tags.td(ui.div(cfg["badge"](L, j), ui.div(ui.div(L.c["name"][j], class_="strong"),
                                       ui.div(f"{L.c['season'][j]} {L.c['abbr'][j]}, {C.POSITIONS[L.pos[j]]}", class_="muted")), class_="th-team"), title=line(L, j)),
                     ui.tags.td(ui.div(*chips(L, j, None if j == i else mine), class_="skills")),
                     ui.tags.td("-" if d is None else f"{d:.2f}", class_="num strong")]
            for k in cols:
                z, ref = L.z[k][j], L.z[k][i]
                if z != z:
                    cells.append(ui.tags.td("-", class_="num muted", title="Too few threes to tell"))
                    continue
                g = None if j == i or ref != ref else round(abs(z - ref), 2)
                shade = "" if g is None or g > CLOSE else " near1" if g <= VERY_CLOSE else " near2"
                cells.append(ui.tags.td(stat(L.c[k][j], meta[k][1]), ui.div(f"{z:+.1f} SD", class_="zsub"), class_="num" + shade,
                                        title=(f"{g:.2f} SD from {name}. " if g is not None else "") + f"{z:+.2f} standard deviations from the average of {L.c['season'][j]} and the seasons beside it"))
            js, attr = send("pick", L.key[j])
            return ui.tags.tr(*cells, attr, class_="sel-row" if j == i else "clickable", onclick=None if j == i else js, title=None if j == i else "Compare this player")

        def th(k, label, tip):
            js, attr = send("sort", k)
            return ui.tags.th(label, ui.span(" \u25b2" if sort == k else "", class_="sort-arrow"), attr, class_="sortable" + (" sorted" if sort == k else ""), title=tip, onclick=js)
        head = ui.tags.tr(ui.tags.th("#"), ui.tags.th("Player"), ui.tags.th("Primary skills"), th("distance", "Distance", "Sort by overall distance, in standard deviations"),
                          *[th(k, meta[k][0], f"{meta[k][2]} Click to sort by the closest to {name}.") for k in cols])
        return ui.TagList(
            ui.div(ui.h2(f"Most similar to {L.c['season'][i]} {name}"),
                   ui.div(ui.span(ui.span(class_="sw near1"), f"Within {VERY_CLOSE} SD of {name}", class_="key"),
                          ui.span(ui.span(class_="sw near2"), f"Within {CLOSE} SD", class_="key"), class_="legend"), class_="card-head col"),
            ui.div(ui.tags.table(ui.tags.thead(head), ui.tags.tbody(row(i, "", None), *[row(j, r, d) for r, (j, d) in enumerate(near, 1)]), class_="hist-table"), class_="table-scroll")
            if near else ui.div("Nobody shares a position and a primary skill with him.", class_="empty-note"))

    return page
