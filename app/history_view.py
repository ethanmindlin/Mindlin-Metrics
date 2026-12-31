"""The Historical Comps page, shared by the NBA (app.py) and NFL (nfl_pages.py) tabs.

Every stat is standardized against the teams of three seasons (the one before, its own and the one after), so teams are matched by
where they stood in their era.
"""
import math
from html import escape

from shiny import reactive, render, ui

import look

MODES = {"overall": "Overall", "style": "Play style", "success": "Success", "custom": "Custom stats"}
VERY_CLOSE, CLOSE = 0.25, 0.5      # gaps to the selected team, in standard deviations, shaded in the table


def fmt_stat(v, fmt):
    if v is None:
        return "-"
    if fmt == "pct":
        return f"{v * 100:.1f}%" if v < 1.5 else f"{v:.1f}%"
    if fmt == "height":
        ft, inch = divmod(v, 12)
        return f"{int(ft)}' {inch:.1f}\""
    if fmt == "+3":
        return f"{v:+.3f}"
    if fmt == "+1":
        return f"{v:+.1f}"
    return f"{v:.1f}"


def distance(a, b, mode, style, custom):
    """Gap between two team-seasons in standard deviations: the root-mean-square difference
    of their standardized stats. Overall gives play style and success equal weight."""
    def rms(keys):
        keys = [k for k in keys if a["z"][k] is not None and b["z"][k] is not None]   # stats both seasons have
        return math.sqrt(sum((a["z"][k] - b["z"][k]) ** 2 for k in keys) / len(keys)) if keys else 0.0
    if mode == "style":
        return rms(style)
    if mode == "success":
        return rms(["net"])
    if mode == "custom":
        return rms(custom)
    return math.sqrt((rms(style) ** 2 + rms(["net"]) ** 2) / 2)


def map_svg(h, sel, near, xkey, prefix, cfg):
    """Every team-season by one chosen stat (x) and net rating (y), both standardized (three
    seasons); the selected team as its logo, its closest matches in blue. Clicking a dot selects it.
    The Players view uses it too, with its own cfg: tip(t), photo (the logo is a headshot), ylim and what (what the dots are)."""
    W, H, L, R, T, B = 900, 460, 46, 16, 16, 52
    teams = h["teams"]
    meta_ = {st["key"]: st for st in h["stats"]}[xkey]
    teams = [t for t in teams if t["z"][xkey] is not None]
    near = [(t, d) for t, d in near if t["z"][xkey] is not None]
    sdist = {t["key"]: t["z"][xkey] for t in teams}
    if sel["key"] not in sdist:
        return ui.p(cfg.get("none") or f"{meta_['label']} isn't available for {sel['season']}. Pick another x-axis.", class_="muted")
    xlo = max(-4, math.floor(min(sdist.values())))
    xhi = min(4, math.ceil(max(sdist.values())))
    ylo, yhi = cfg.get("ylim", (-3.5, 3.5))
    pw, ph = W - L - R, H - T - B
    def px(v):
        return L + (max(xlo, min(xhi, v)) - xlo) / (xhi - xlo) * pw
    def py(v):
        return T + ph * (1 - (max(ylo, min(yhi, v)) - ylo) / (yhi - ylo))

    def tip(t):
        if "tip" in cfg:
            return escape(cfg["tip"](t, meta_))
        net_fmt = next(st["fmt"] for st in h["stats"] if st["key"] == "net")
        return (f'{t["season"]} {t["name"]}, {t["w"]}-{t["l"]}, {cfg["net"]} {fmt_stat(t["raw"]["net"], net_fmt)}, '
                f'{meta_["label"].lower()} {fmt_stat(t["raw"][xkey], meta_["fmt"])}')
    parts = [f'<svg viewBox="0 0 {W} {H}" class="chart hmap" role="img" aria-label="Map of ' + cfg.get("what", "every team-season") + ' '
             'by play style and success" onclick="const k=event.target.dataset.k;'
             'if(k)Shiny.setInputValue(\'' + prefix + '_pick\',k,{priority:\'event\'})">']
    for v in range(math.ceil(ylo), math.floor(yhi) + 1):
        parts.append(f'<line x1="{L}" x2="{W - R}" y1="{py(v):.1f}" y2="{py(v):.1f}" class="grid{" zero" if v == 0 else ""}"/>'
                     f'<text x="{L - 6}" y="{py(v) + 4:.1f}" class="axis" text-anchor="end">{v:+d}</text>'
                     .replace(">+0<", ">0<"))
    for v in range(xlo, xhi + 1):
        parts.append(f'<line x1="{px(v):.1f}" x2="{px(v):.1f}" y1="{T}" y2="{H - B}" class="grid{" zero" if v == 0 else ""}"/>'
                     f'<text x="{px(v):.1f}" y="{H - B + 16}" class="axis" text-anchor="middle">{v:+d}</text>'
                     .replace(">+0<", ">0<"))
    near_keys = {t["key"] for t, _ in near}
    for t in teams:
        if t["key"] in near_keys or t["key"] == sel["key"]:
            continue
        parts.append(f'<circle cx="{px(sdist[t["key"]]):.1f}" cy="{py(t["y"]):.1f}" r="3" class="hd" '
                     f'data-k="{escape(t["key"])}"><title>{tip(t)}</title></circle>')
    sx, sy = px(sdist[sel["key"]]), py(sel["y"])
    r = 24 if cfg.get("photo") else 17
    taken = [(sx - r, sy - r, sx + r, sy + r)]   # the logo, the blue dots, then each placed label
    taken += [(px(sdist[t["key"]]) - 6, py(t["y"]) - 6, px(sdist[t["key"]]) + 6, py(t["y"]) + 6) for t, _ in near]
    labels = []
    for i, (t, d) in enumerate(near):
        x, y = px(sdist[t["key"]]), py(t["y"])
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" class="hd near" data-k="{escape(t["key"])}">'
                     f'<title>#{i + 1}: {tip(t)}, distance {d:.2f}</title></circle>')
        if i >= 6:
            continue
        txt = cfg["short"](t)
        w, hgt = 7.4 * len(txt) + 4, 13
        for bx, by, anchor in ((x + 8, y - 6, "start"), (x - 8 - w, y - 6, "end"), (x - w / 2, y - 22, "middle"),
                               (x - w / 2, y + 9, "middle")):
            box = (bx, by, bx + w, by + hgt)
            if L <= bx and bx + w <= W - R and all(box[2] < o[0] or box[0] > o[2] or box[3] < o[1] or box[1] > o[3]
                                                     for o in taken):
                taken.append(box)
                tx = {"start": bx, "end": bx + w, "middle": bx + w / 2}[anchor]
                labels.append(f'<text x="{tx:.1f}" y="{by + 10:.1f}" class="hd-lbl" text-anchor="{anchor}">{escape(txt)}</text>')
                break
    parts += labels
    x, y = sx, sy
    if cfg.get("photo"):        # a headshot in a ring; the ring alone if he has no photo
        parts.append(f'<clipPath id="{prefix}-face"><circle cx="{x:.1f}" cy="{y:.1f}" r="21"/></clipPath>'
                     f'<circle cx="{x:.1f}" cy="{y:.1f}" r="22" class="hd-ring"/>'
                     f'<image href="{escape(cfg["logo"](sel))}" x="{x - 29:.1f}" y="{y - 21:.1f}" width="58" height="42" '
                     f'preserveAspectRatio="xMidYMid slice" clip-path="url(#{prefix}-face)"><title>{tip(sel)}</title></image>')
    else:
        parts.append(f'<image href="{escape(cfg["logo"](sel))}" x="{x - 15:.1f}" y="{y - 15:.1f}" '
                     f'width="30" height="30"><title>{tip(sel)}</title></image>')
    parts.append(f'<text x="{L}" y="{H - 8}" class="axis-title">Lower</text>'
                 f'<text x="{W - R}" y="{H - 8}" class="axis-title" text-anchor="end">Higher</text>'
                 f'<text x="{L + pw / 2:.1f}" y="{H - 8}" class="axis-title" text-anchor="middle">'
                 f'{meta_["label"]} vs. its era (SD)</text>'
                 f'<text x="14" y="{T + ph / 2:.1f}" class="axis-title" text-anchor="middle" '
                 f'transform="rotate(-90 14 {T + ph / 2:.1f})">Success: {cfg["net"]} vs. its era (SD)</text></svg>')
    return ui.HTML("".join(parts))


def level_choice(p, cfg):
    """Whom to match: everyone, or only the teams in cfg's level."""
    return ui.input_radio_buttons(f"{p}_level", "Compare with", {"only": cfg["level"][0], "all": "All teams"}, selected="only", inline=True) if "level" in cfg else None


def register(input, output, p, hist, top_team, players, cfg):
    """The page's server logic; returns the page function. p: prefix of its input and output ids.

    hist()        {current_season, seasons, stats, teams, by_key}. A team: key "season|team_id", season, team_id, abbr,
                  name, w, l, raw {stat}, z {stat}, y (z of net), stars, and rec if there are ties. A z may be None.
    top_team()    team_id selected at first, in the current season
    players(t)    (headings, rows) for the row that opens under a team, or None
    cfg           since, x (first x-axis), net (its name in text), success_cols, stars {1, 2, 3: meaning},
                  logo(t) -> image url, badge(t) -> tag, short(t) -> label on the map, note (optional, under the map), the (optional: '' if names take no "the"), dots (optional: draw only
                  this many teams, the closest), color(t) -> his team's color, level (optional: (name, function(season, team id) -> whether it's in it), a choice, on at first, to match only those teams)
    """
    picked, opened_, sorted_ = reactive.value(None), reactive.value(None), reactive.value("distance")

    def value(name, default=None):
        return (input[f"{p}_{name}"]() if f"{p}_{name}" in input else None) or default

    def send(name, v):
        return look.send(f"{p}_{name}", v)

    @reactive.effect
    @reactive.event(input[f"{p}_sort"])
    def _sort():
        sorted_.set(value("sort"))      # "distance" or a stat key: closest in that stat first

    @reactive.effect
    @reactive.event(input[f"{p}_expand"])
    def _expand():
        k = value("expand")
        opened_.set(None if opened_() == k else k)

    def selected():
        h = hist()
        k = picked()
        if k not in h["by_key"]:
            k = f'{h["current_season"]}|{top_team()}'
            if k not in h["by_key"]:
                k = h["teams"][-1]["key"]
        return h["by_key"][k]

    def season_teams(season):
        return {str(t["team_id"]): t["name"] for t in sorted(hist()["teams"], key=lambda t: t["name"])
                if t["season"] == season}

    def page(top=True):
        """top: with the page's title."""
        h = hist()
        with reactive.isolate():   # picking a team updates the inputs, not the whole page (keeps the x-axis)
            sel = selected()
        cur = h["current_season"]
        seasons = {s: (f"{s} (so far)" if s == cur else s) for s in h["seasons"]}
        stats = {st["key"]: st["label"] for st in h["stats"]}
        style = [st["key"] for st in h["stats"] if st["group"] == "style"]
        return ui.TagList(
            look.page_top("Historical Comps", "Teams from other seasons that played and won the same way.") if top else None,
            ui.div(
                ui.div(
                    ui.input_select(f"{p}_season", "Season", seasons, selected=sel["season"]),
                    ui.input_select(f"{p}_team", "Team", season_teams(sel["season"]), selected=str(sel["team_id"])),
                    ui.input_radio_buttons(f"{p}_mode", "Compare by", MODES, selected="overall", inline=True),
                    level_choice(p, cfg),
                    class_="sim-pick hist-pick"),
                ui.panel_conditional(
                    f"input.{p}_mode === 'custom'",
                    ui.input_checkbox_group(f"{p}_stats", "Stats to compare", stats, selected=style, inline=True)),
                class_="card"),
            ui.output_ui(f"{p}_top"),
            ui.div(
                ui.div(ui.h2(f"{'Closest teams' if 'dots' in cfg else 'Every team'} since {cfg['since']}"),
                       ui.input_select(f"{p}_x", "X-axis", {k: label for k, label in stats.items() if k != "net"},
                                       selected=cfg["x"]),
                       class_="card-head hist-map-head"),
                ui.output_ui(f"{p}_map"),
                class_="card"),
            ui.div(ui.output_ui(f"{p}_table"), class_="card"),
        )

    @reactive.effect
    @reactive.event(input[f"{p}_season"])
    def _season():
        season = value("season")
        teams = season_teams(season)
        tid = (picked() or f"|{selected()['team_id']}").split("|")[1]
        if tid not in teams:
            tid = next(iter(teams))
        picked.set(f"{season}|{tid}")
        ui.update_select(f"{p}_team", choices=teams, selected=tid)

    @reactive.effect
    @reactive.event(input[f"{p}_team"])
    def _team():
        k = f"{value('season')}|{value('team')}"
        if k in hist()["by_key"]:
            picked.set(k)

    @reactive.effect
    @reactive.event(input[f"{p}_pick"])
    def _pick():
        k = value("pick")
        if k not in hist()["by_key"]:
            return
        picked.set(k)
        season, tid = k.split("|")
        ui.update_select(f"{p}_season", selected=season)
        ui.update_select(f"{p}_team", choices=season_teams(season), selected=tid)

    def neighbors(n):
        h = hist()
        sel = selected()
        style = [st["key"] for st in h["stats"] if st["group"] == "style"]
        mode = value("mode", "overall")
        custom = list(value("stats", style))
        only = "level" in cfg and value("level") != "all"
        ranked = sorted(((t, distance(sel, t, mode, style, custom)) for t in h["teams"]
                         if t["key"] != sel["key"] and (not only or cfg["level"][1](t["season"], t["team_id"]))),
                        key=lambda td: td[1])
        cols = {"overall": style + ["net"], "style": style, "success": cfg["success_cols"]}.get(mode, custom)
        return sel, ranked[:n], mode, cols

    @output(id=f"{p}_top")
    @render.ui
    def _top():
        sel, near, mode, _ = neighbors(5)
        return look.leaders([{"face": cfg["badge"](t), "name": t["name"], "team": f"{t['season']}, {t.get('rec') or f'{t["w"]}-{t["l"]}'}", "value": f"{d:.2f}", "color": cfg["color"](t), "whole": True} for t, d in near],
                            f"{cfg.get('the', 'the ')}{sel['season']} {sel['name']}", "Closest to ")

    @output(id=f"{p}_map")
    @render.ui
    def _map():
        most = cfg.get("dots", 10)          # college has too many teams to draw them all
        sel, near, mode, _ = neighbors(max(most, 10))
        h = {**hist(), "teams": [sel, *(t for t, _ in near)]} if "dots" in cfg else hist()
        note = cfg.get("note", "") if len(near) == most else ""       # fewer: they're all on the map
        near = near[:10]
        return ui.TagList(
            ui.div(ui.span(ui.span(class_="sw hd-key-near"), f"10 most similar ({MODES[mode].lower()})",
                           class_="key"),
                   ui.span(ui.span(class_="sw hd-key"), "Other teams (click to select)", class_="key"),
                   class_="legend"),
            map_svg(h, sel, near, value("x", cfg["x"]), p, cfg),
            ui.p("Teams are placed by where they stood in their era: standard deviations (SD) from the average of their season and the ones beside it." + note, class_="muted"))

    @output(id=f"{p}_table")
    @render.ui
    def _table():
        h = hist()
        sel, near, mode, cols = neighbors(15)
        sort = sorted_() if sorted_() in cols else "distance"
        if sort != "distance":
            def gap(t):
                a, b = t["z"][sort], sel["z"][sort]
                return math.inf if a is None or b is None else abs(a - b)
            near = sorted(near, key=lambda td: (gap(td[0]), td[1]))
        meta_ = {st["key"]: st for st in h["stats"]}
        opened = opened_()

        def players_row(t):
            found = players(t)
            mini = ui.p("No roster data.", class_="muted") if not found else ui.tags.table(
                ui.tags.thead(ui.tags.tr(*[ui.tags.th(x) for x in found[0]])),
                ui.tags.tbody(*[ui.tags.tr(ui.tags.td(r[0], class_="pname"), *[ui.tags.td(v) for v in r[1:]])
                                for r in found[1]]), class_="roster-mini")
            return ui.tags.tr(ui.tags.td(mini, colspan=str(4 + len(cols))), class_="roster-row")

        def row(t, rank, d, cls=None):
            n = t.get("stars", 0)
            star = ui.span(*[look.icon("star")] * n, class_="po-star", title=cfg["stars"][n], role="img", aria_label=cfg["stars"][n]) if n else None
            is_open = opened == t["key"]
            cells = [ui.tags.td(rank, class_="num rank"),
                     ui.tags.td(ui.div(ui.tags.button(look.icon("right"), type="button", class_="row-open", aria_expanded="true" if is_open else "false",
                                                      aria_label=f"Players of the {t['season']} {t['name']}"), cfg["badge"](t),
                                       ui.div(ui.div(t["name"], star, class_="strong"),
                                              ui.div(t["season"] + (" (so far)" if t["season"] == h["current_season"] else ""),
                                                     class_="muted")),
                                       class_="th-team")),
                     ui.tags.td(t.get("rec") or f'{t["w"]}-{t["l"]}', class_="num"),
                     ui.tags.td("-" if d is None else f"{d:.2f}", class_="num strong")]
            for k in cols:
                z = t["z"][k]
                if z is None:
                    cells.append(ui.tags.td("-", class_="num muted", title=f"Not recorded in {t['season']}"))
                    continue
                ref = sel["z"][k]
                gap = None if t is sel or ref is None else round(abs(z - ref), 2)
                shade = "" if gap is None or gap > CLOSE else " near1" if gap <= VERY_CLOSE else " near2"
                away = "" if gap is None else f"{gap:.2f} SD from {cfg.get('the', 'the ')}{sel['season']} {sel['name']}. "
                cells.append(ui.tags.td(fmt_stat(t["raw"][k], meta_[k]["fmt"]),
                                        ui.div(f"{z:+.1f} SD", class_="zsub"), class_="num" + shade,
                                        title=f"{away}{z:+.2f} standard deviations from the average of {t['season']} and the seasons beside it"))
            tr = ui.tags.tr(*cells, class_=" ".join(c for c in (cls, "clickable") if c),
                            onclick=send("expand", t["key"]), title="Show roster")
            return [tr, players_row(t)] if opened == t["key"] else [tr]

        def th(key, label, tip):      # closest first, so the arrow points up
            return look.sort_th(f"{p}_sort", key, label, (sort, False), tip)
        head = ui.tags.tr(ui.tags.th("#"), ui.tags.th("Team"), ui.tags.th("Record"),
                          th("distance", "Distance", "Average gap per stat, in standard deviations"),
                          *[th(k, meta_[k]["label"], f"{meta_[k]['desc']}. Sort by the closest in this stat.".replace("..", ".")) for k in cols])
        return ui.TagList(
            ui.div(ui.h2(f"Most similar to {cfg.get('the', 'the ')}", ui.span(sel["season"], class_="nb"), f" {sel['name']}"),
                   ui.div(ui.span(ui.span(class_="sw near1"), f"Within {VERY_CLOSE} SD of {cfg.get('the', 'the ')}{sel['name']}", class_="key"),
                          ui.span(ui.span(class_="sw near2"), f"Within {CLOSE} SD", class_="key"), class_="legend"),
                   class_="card-head"),
            ui.div(ui.tags.table(ui.tags.thead(head),
                                 ui.tags.tbody(*row(sel, "", None, "sel-row"),
                                               *[r for i, (t, d) in enumerate(near) for r in row(t, i + 1, d)]),
                                 class_="hist-table"),
                   class_="table-scroll"),
            look.notes("Pick a row to see that team's players.", ("Stars", "mark how far a team went: " + "; ".join(f"{n}, {words[0].lower()}{words[1:]}" for n, words in cfg["stars"].items()) + "."),
                       ("Distance", "is the average gap per stat, in standard deviations. Overall counts play style and success equally.")))

    return page
