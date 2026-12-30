"""The NBA's Balance Sheet: each team's salaries against the cap, its future draft picks, and what every contract buys.
Data: contracts.json (nba_contracts.py) and picks.json (nba_picks.py)."""
import json
import math
from datetime import date

from shiny import reactive, ui

VIEWS = [("cap", "Salary Cap"), ("picks", "Draft Picks"), ("value", "Contract Value")]
LINES = [("Salary cap", "cap"), ("Luxury tax", "tax"), ("First apron", "ap1"), ("Second apron", "ap2")]
DEALS = [("sure", "Under contract"), ("player", "Player option"), ("team", "Team option"), ("waived", "Waived, still paid")]
KINDS = [("best", "\u25B2", "More favorable side of a swap, or best of a pool"), ("mid", "\u25C6", "In between, in a pool of three or more"),
         ("worst", "\u25BC", "Less favorable side of a swap, or worst of a pool"), ("own", "", "Its own pick"), ("in", "+", "Another team's pick, outright"),
         ("out", "\u2192", "Its own pick, owed to another team")]
MARKS = {k: m for k, m, _ in KINDS}
WHO = [("all", "Everyone"), ("vets", "Veterans"), ("rookies", "Rookie scale")]
ASC = {"name", "team", "pay"}


def money(x, places=1):
    """$ millions, from dollars."""
    return f"${x / 1e6:,.{places}f}M" if x else "-"


def room(gap):
    """How far under or over a line a team is, $ millions."""
    return ui.tags.td(f"{'' if gap >= 0 else '-'}${abs(gap):.1f}M", class_="stat num " + ("good" if gap >= 0 else "bad"))


def short(name):
    """His last name, for a bar: 'Ron Holland II' -> 'Holland'."""
    parts = [x for x in name.split() if x.lower().strip(".") not in ("jr", "sr", "ii", "iii", "iv")]
    return " ".join(parts[1:]) or name


def steps(lo, hi, by):
    """Round numbers between two values, for an axis."""
    return [i * by for i in range(math.ceil(lo / by - 1e-9), math.floor(hi / by + 1e-9) + 1)]


def scatter(points, xs, ys, labels, xlines=(), trend=None):
    """A scatter chart whose text and marks keep their size on a phone. points: (x, y, tag, tooltip, class), later ones on top;
    xs, ys: (low, high, tick step, tick format); labels: (x, y, words, class); xlines: (x, words, class); trend: (start, slope)."""
    def px(x):
        return 100 * (x - xs[0]) / (xs[1] - xs[0])

    def py(y):
        return 100 * (y - ys[0]) / (ys[1] - ys[0])
    marks = [ui.div(class_="sc-grid" + (" zero" if y == 0 else ""), style=f"bottom:{py(y):.2f}%") for y in steps(*ys[:3])]
    marks += [ui.span(ys[3](y), class_="sc-y", style=f"bottom:{py(y):.2f}%") for y in steps(*ys[:3])]
    marks += [ui.span(xs[3](x), class_="sc-x", style=f"left:{px(x):.2f}%") for x in steps(*xs[:3])]
    marks += [ui.div(ui.span(words), class_=f"sc-line {cls}", style=f"left:{px(x):.2f}%") for x, words, cls in xlines]
    if trend:
        a, b = (100 - py(trend[0] + trend[1] * x) for x in xs[:2])
        marks.append(ui.HTML(f'<svg class="sc-trend" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><line x1="0" y1="{a:.2f}" x2="100" y2="{b:.2f}"/></svg>'))
    for x, y, tag, tip, cls in points:
        side = " left" if px(x) < 18 else " right" if px(x) > 82 else ""
        marks.append(ui.div(tag, class_=f"sc-point {cls}{side}", style=f"left:{px(x):.2f}%;bottom:{py(y):.2f}%", data_tip=tip))
    marks += [ui.span(words, class_=f"sc-label {cls}", style=f"left:{px(x):.2f}%;bottom:{py(y):.2f}%") for x, y, words, cls in labels]
    return ui.div(*marks, class_="sc-plot")


def register(input, output, session, folder, cfg):
    """Returns the page. cfg: badge(team, size), teams() -> {abbr: team}, headshot(id), ratings() -> {abbr: healthy rating}."""
    def reader(name):
        path = folder / name

        @reactive.file_reader(path, interval_secs=600)
        def read():
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        return read
    contracts, picks = reader("contracts.json"), reader("picks.json")
    view, team, year, rnd = reactive.value("cap"), reactive.value(""), reactive.value(0), reactive.value(0)
    who, order, cap_order = reactive.value("all"), reactive.value(("per", True)), reactive.value(("total", True))

    def on(name, fn):
        @reactive.effect
        @reactive.event(input[name])
        def _():
            fn(input[name]())
    on("bs_view", lambda v: v in dict(VIEWS) and view.set(v))
    on("bs_team", lambda v: (v == "" or v in cfg["teams"]()) and team.set(v))
    on("bs_year", lambda v: contracts() and 0 <= int(v) < len(contracts()["years"]) and year.set(int(v)))
    on("bs_round", lambda v: rnd.set(int(v) == 1 and 1 or 0))
    on("bs_who", lambda v: v in dict(WHO) and who.set(v))

    def sorter(value):
        def go(k):
            now, desc = value()
            value.set((k, not desc) if k == now else (k, k not in ASC))
        return go
    on("bs_sort", sorter(order))
    on("bs_cap_sort", sorter(cap_order))

    def segs(name, choices, now, label):
        return ui.div(ui.span(label, class_="muted"), *[ui.tags.a(text, class_="seg" + (" active" if v == now else ""),
                      onclick=f"Shiny.setInputValue('{name}', '{v}', {{priority: 'event'}})") for v, text in choices], class_="segs")

    def th(event, now, k, label, tip="Sort", cls=""):
        col, desc = now
        return ui.tags.th(label + ((" \u25BC" if desc else " \u25B2") if k == col else ""), class_="sortable" + (" sorted" if k == col else "") + cls, title=tip,
                          onclick=f"Shiny.setInputValue('{event}', '{k}', {{priority: 'event'}})")

    def team_cell(abbr):
        t = cfg["teams"]()[abbr]
        return ui.div(cfg["badge"](t, "sm"), ui.span(abbr), class_="side-head")

    def open_team(abbr):
        return {"class_": "bs-row", "tabindex": "0", "onclick": f"Shiny.setInputValue('bs_team', '{abbr}', {{priority: 'event'}})",
                "onkeydown": "if (event.key === 'Enter') this.click()"}

    def total(d, abbr, i):
        return sum(p["pay"][i] or 0 for p in d["teams"][abbr]) / 1e6

    # ---------------------------------------------------------------- salary cap
    def cap_all(d):
        i = min(year(), len(d["years"]) - 1)
        lines = d["lines"][i]
        rows = [{"team": a, "n": sum(bool(p["pay"][i]) and not p.get("waived") for p in ps), "total": total(d, a, i)} for a, ps in d["teams"].items()]
        col, desc = cap_order()
        rows.sort(key=lambda r: r["team"] if col == "team" else r["n"] if col == "n" else r["total"], reverse=desc)

        def head(*a):
            return th("bs_cap_sort", cap_order(), *a)
        return ui.TagList(
            year_segs(d), line_note(d, i),
            ui.div(ui.tags.table(
                ui.tags.thead(ui.tags.tr(ui.tags.th("#"), head("team", "Team"), head("n", "Players", "Players under contract, options included", " stat first"), head("total", "Salaries", "Sort", " stat"),
                                         *[ui.tags.th(f"{label} room", class_="stat", title=f"How far the team is under the {label.lower()}; red is over") for label, _ in LINES])),
                ui.tags.tbody(*[ui.tags.tr(ui.tags.td(str(k), class_="rank"), ui.tags.td(team_cell(r["team"]), class_="strong"), ui.tags.td(str(r["n"]), class_="stat num first"),
                                           ui.tags.td(f"${r['total']:.1f}M", class_="stat num strong"), *[room(x - r["total"]) for x in lines], **open_team(r["team"]))
                                for k, r in enumerate(rows, 1)]),
                class_="rank-table", data_m="Salaries|Salary cap room|First apron room"), class_="table-scroll"),
            ui.p("Pick a team to see its players and how its books change.", class_="muted"))

    def year_segs(d):
        return segs("bs_year", list(enumerate(d["years"])), min(year(), len(d["years"]) - 1), "Season:")

    def line_note(d, i):
        lines = ", ".join(f"{label.lower()} ${x:.1f}M" for (label, _), x in zip(LINES, d["lines"][i]))
        return ui.p(f"{d['years'][i]}: {lines}." + ("" if d["set"][i] else " These are projections." if i == 1 else " These are estimates: 6.7% growth a year."), class_="muted small")

    def bars(d, abbr, now):
        """A bar per season, split by player, with the league's lines across it."""
        players = d["teams"][abbr]
        top = 1.05 * max([x[3] for x in d["lines"]] + [total(d, abbr, i) for i in range(len(d["years"]))])
        height = 540                                           # as in styles.css (.bs-plot); only used to decide which names fit
        cols = []
        for i, y in enumerate(d["years"]):
            stack, at = [], 0.0
            for p in players:
                pay = (p["pay"][i] or 0) / 1e6
                if not pay:
                    continue
                kind = "waived" if p.get("waived") else p["opt"][i] or "sure"
                tall = pay / top * height
                tip = f"{p['name']}: ${pay:.1f}M, {100 * pay / d['lines'][i][0]:.0f}% of the cap" + ("" if kind == "sure" else f" ({dict(DEALS)[kind].lower()})")
                stack.append(ui.div(ui.span(ui.span(short(p["name"]), class_="bs-who"), ui.span(f"${pay:.1f}M", class_="bs-pay"), class_="bs-in") if tall >= 15 else None,
                                    class_=f"bs-part {kind}", style=f"bottom:{100 * at / top:.3f}%;height:{100 * pay / top:.3f}%", data_tip=tip, tabindex="0" if i == now else None))
                at += pay
            cols.append(ui.div(
                ui.div(*stack, ui.div(f"${at:.0f}M" if at else "none", class_="bs-sum", style=f"bottom:{100 * at / top:.3f}%") if at else None,
                       *[ui.div(class_=f"bs-line {key}", style=f"bottom:{100 * x / top:.3f}%", title=f"{label} {y}: ${x:.1f}M") for (label, key), x in zip(LINES, d["lines"][i])],
                       class_="bs-plot"),
                ui.tags.a(ui.span(y[:5], class_="bs-long"), y[5:], class_="bs-year", onclick=f"Shiny.setInputValue('bs_year', {i}, {{priority: 'event'}})"),
                class_="bs-col" + (" now" if i == now else "")))
        ends = ui.div(ui.div(*[ui.span(label, class_=f"bs-end {key}", style=f"bottom:{100 * x / top:.3f}%") for (label, key), x in zip(LINES, d["lines"][-1])], class_="bs-plot"), class_="bs-ends")
        used = {"waived" if p.get("waived") else o or "sure" for p in players for x, o in zip(p["pay"], p["opt"]) if x}
        return ui.TagList(ui.div(*[ui.span(ui.span(class_=f"bs-key {k}"), label) for k, label in DEALS if k in used], class_="bs-legend"),
                          ui.div(*cols, ends, class_="bs-chart"))

    def cap_team(d, abbr):
        now = min(year(), len(d["years"]) - 1)
        spent, lines = total(d, abbr, now), d["lines"][now]
        players = sorted(d["teams"][abbr], key=lambda p: (not p["pay"][now], bool(p.get("waived")), -(p["pay"][now] or 0), -(p["pay"][0] or 0)))

        def cell(p, i):
            pay, cls = p["pay"][i], "stat num" + (" first" if not i else "") + (" bs-now" if i == now else "")
            if pay:
                kind = "waived" if p.get("waived") else p["opt"][i]
                return ui.tags.td(ui.span(money(pay), class_=f"bs-opt {kind}", title=dict(DEALS)[kind]) if kind else money(pay), class_=cls)
            ended = i and p["pay"][i - 1] and not p.get("waived")
            return ui.tags.td(ui.span("Free agent", class_="bs-fa") if ended else "Two-way" if p.get("two_way") and not i else "", class_=cls)

        def ends(p):
            last = max((i for i, x in enumerate(p["pay"]) if x), default=None)
            return "-" if last is None else str(int(d["years"][last][:4]) + 1)
        facts = [ui.div(ui.div(f"{d['years'][now]} salaries", class_="label"), ui.div(f"${spent:.1f}M", class_="big"), class_="bs-fact")]
        facts += [ui.div(ui.div(label, class_="label"), ui.div(f"${abs(x - spent):.1f}M {'under' if x >= spent else 'over'}", class_="big " + ("good" if x >= spent else "bad")), class_="bs-fact")
                  for (label, _), x in zip(LINES, lines)]
        return ui.TagList(
            year_segs(d), ui.div(*facts, class_="bs-facts"), line_note(d, now), bars(d, abbr, now),
            ui.div(ui.tags.table(
                ui.tags.thead(ui.tags.tr(ui.tags.th("Player"), ui.tags.th("Age", class_="stat"), *[ui.tags.th(y, class_="stat" + (" first" if not i else "") + (" bs-now" if i == now else "")) for i, y in enumerate(d["years"])],
                                         ui.tags.th("Ends", class_="stat", title="The summer the contract ends, if every option is picked up"))),
                ui.tags.tbody(*[ui.tags.tr(
                    ui.tags.td(ui.div(cfg["headshot"](p["id"]) if p["id"] else None, ui.div(p["name"], ui.span("Rookie scale", class_="bs-tag") if p.get("rookie") else None,
                                      ui.span("Waived", class_="bs-tag") if p.get("waived") else None), class_="aw-player"), class_="strong"),
                    ui.tags.td(str(p["age"] or "-"), class_="stat num"), *[cell(p, i) for i in range(len(d["years"]))], ui.tags.td(ends(p), class_="stat num"),
                    class_="" if p["pay"][now] else "bs-off") for p in players],
                    ui.tags.tr(ui.tags.td("Total", class_="strong"), ui.tags.td(), *[ui.tags.td(f"${total(d, abbr, i):.1f}M", class_="stat num strong" + (" first" if not i else "") + (" bs-now" if i == now else ""))
                                                                                     for i in range(len(d["years"]))], ui.tags.td())),
                class_="rank-table bs-table"), class_="table-scroll"))

    def rating_chart(d):
        """This season's salaries against how good each team is healthy."""
        rating, teams, now = cfg["ratings"](), cfg["teams"](), team()
        spent = {a: total(d, a, 0) for a in d["teams"] if a in rating}
        if not spent:
            return None
        lines = d["lines"][0]
        xs = (5 * math.floor(min([*spent.values(), lines[0]]) / 5 - .4), 5 * math.ceil(max([*spent.values(), lines[3]]) / 5 + .4), 10, lambda x: f"${x:.0f}M")
        ys = (math.floor(min(rating[a] for a in spent) - .8), math.ceil(max(rating[a] for a in spent) + .8), 2, lambda y: f"{y:+.0f}" if y else "0")
        points = [(x, rating[a], cfg["badge"](teams[a], "sm"), f"{teams[a]['name']}: ${x:.1f}M, {rating[a]:+.1f}", "team" + (" dim" if now and a != now else " me" if now else ""))
                  for a, x in sorted(spent.items(), key=lambda i: i[0] == now)]
        return ui.div(ui.h2(f"What the money buys: {d['season']}"),
                      ui.p("Each team's salaries this season against its healthy rating from Team Rankings: points better or worse than an average team on a neutral court, with nobody hurt. "
                           "Higher is better, further left is cheaper.", class_="muted"),
                      ui.div("Healthy team rating", class_="sc-title"),
                      scatter(points, xs, ys, [], [(x, label, key) for (label, key), x in zip(LINES, lines)]),
                      ui.div("Total salary", class_="sc-title x"), class_="sc")

    def value_chart(d, keep):
        """Salary against Impact, with the veterans' trendline."""
        v, now = d["value"], team()
        if not keep:
            return None

        def gap(r):
            return r["impact"] - v["start"] - v["slope"] * r["pay"]
        xs = (0, 5 * math.ceil(max(r["pay"] for r in v["players"]) / 5 + .2), 10, lambda x: f"${x:.0f}M")
        ys = (math.floor(min(r["impact"] for r in v["players"]) - .3), math.ceil(max(r["impact"] for r in v["players"]) + .3), 2, lambda y: f"{y:+.0f}" if y else "0")
        mine = [r for r in keep if r["team"] == now] if now else keep
        points = [(r["pay"], r["impact"], None, f"{r['name']}, {r['team']}: ${r['pay']:.1f}M, {r['impact']:+.1f}", ("rookie" if r["rookie"] else "vet") + (" dim" if now and r["team"] != now else ""))
                  for r in sorted(keep, key=lambda r: r["team"] == now)]
        # names for the players furthest from the line, where there is room for them (sized for a 1000 x 460 plot)
        labels, taken = [], []
        for r in sorted(mine, key=lambda r: -abs(gap(r))):
            x, y, name = r["pay"] / xs[1] * 1000, (r["impact"] - ys[0]) / (ys[1] - ys[0]) * 460, short(r["name"])
            wide = 7.2 * len(name) + 14
            left = x + wide > 1000
            box = (x - wide if left else x, y - 9, x if left else x + wide, y + 9)
            if len(labels) == (15 if now else 16):
                break
            if all(box[2] < o[0] or box[0] > o[2] or box[3] < o[1] or box[1] > o[3] for o in taken):
                taken.append(box)
                labels.append((r["pay"], r["impact"], name, ("flip" if left else "") + ("" if len(labels) < 5 else " more")))
        return ui.div(ui.div(*[ui.span(ui.span(class_=f"sc-key {k}"), words) for k, words in (("vet", "Veteran"), ("rookie", "Rookie scale"), ("trend", "Trendline, veterans only"))
                               if k == "trend" or any(bool(r["rookie"]) == (k == "rookie") for r in keep)], class_="bs-legend"),
                      ui.div("Impact", class_="sc-title"), scatter(points, xs, ys, labels, trend=(v["start"], v["slope"])), ui.div(f"{d['season']} salary", class_="sc-title x"),
                      ui.p(f"Each $10M of salary goes with {10 * v['slope']:.2f} more points of Impact. Above the line, a player gives more than his pay usually buys.", class_="muted"), class_="sc")

    def cap_page(d):
        return ui.TagList(cap_team(d, team()) if team() in d["teams"] else cap_all(d), rating_chart(d),
                          source(f"Contracts from Basketball-Reference, checked weekly (last {day(d['pulled'])}), so a trade can take a while to show. Cap holds and unlikely bonuses "
                                 "aren't counted, so a team's official number can differ by a few million."))

    # ---------------------------------------------------------------- draft picks
    def chip(c, full=False):
        """One pick, as a colored tag: whose it can be, and which of them the team gets."""
        k, ts = c["k"], c["t"]
        own = "Own" if full or k != "own" else "Own"
        if k == "own":
            text = own
        elif k == "out":
            text = ("Own" if full else "") + ("" if not full else " ") + "\u2192 " + "/".join(c["to"][:3]) + ("+" if len(c["to"]) > 3 else "")
        elif k in ("forfeited", "frozen"):
            text = k.capitalize() if k == "forfeited" else "Own, frozen"
        else:
            text = "/".join(ts if full or len(ts) <= 3 else ts[:2]) + ("" if full or len(ts) <= 3 else f" +{len(ts) - 2}")
        text += f" {c['r']}" if c.get("r") else ""
        mark = MARKS.get(k, "") if k != "out" else ""
        tip = words(c)
        return ui.span(ui.span(mark, class_="mk") if mark else None, text, class_=f"pick {k}" + (" maybe" if c.get("m") else ""), title=tip)

    def words(c):
        k = c["k"]
        base = {"own": "Its own pick" + (f", if it lands {c['r']}." if c.get("r") else ", unless it goes to another team." if c.get("m") else "."),
                "in": f"{c['t'][0]}'s pick" + (f", if it lands {c['r']}." if c.get("r") else "."),
                "out": "Its own pick" + (f", if it lands {c['r']}," if c.get("r") else "") + f" goes to {', '.join(c.get('to', [])[:-1])}{' or ' if len(c.get('to', [])) > 1 else ''}{c.get('to', [''])[-1]}" + (f" as part of a pool with {', '.join(c['p'])}" if c.get("p") else "") + ".",
                "forfeited": "Taken away by the league.", "frozen": "Its own pick."}.get(k, "")
        return " ".join(x for x in (base, c.get("n", "")) if x)

    def legend():
        return ui.div(*[ui.span(ui.span(ui.span(m, class_="mk") if m else "Own", class_=f"pick {k}"), text) for k, m, text in KINDS],
                      ui.span(ui.span("If", class_="pick in maybe"), "Dashed: only if something else happens"), class_="bs-legend picks")

    def picks_page(d):
        if team() in d["teams"]:
            rows = d["teams"][team()]

            def cell(chips):
                return ui.tags.td(*[ui.div(chip(c, True), ui.div(words(c), class_="muted small"), class_="pick-line") for c in chips])
            body = ui.tags.table(ui.tags.thead(ui.tags.tr(ui.tags.th("Draft"), ui.tags.th("First round"), ui.tags.th("Second round"))),
                                 ui.tags.tbody(*[ui.tags.tr(ui.tags.td(y, class_="strong bs-draft"), cell(r[0]), cell(r[1])) for y, r in zip(d["years"], rows)]), class_="rank-table picks-team")
            more = ui.p(f"Also: {d['notes'][team()][0].lower()}{d['notes'][team()][1:]}", class_="muted") if team() in d["notes"] else None
        else:
            i = rnd()
            body = ui.tags.table(ui.tags.thead(ui.tags.tr(ui.tags.th("Team"), *[ui.tags.th(y) for y in d["years"]])),
                                 ui.tags.tbody(*[ui.tags.tr(ui.tags.td(team_cell(a), class_="strong"), *[ui.tags.td(ui.div(*[chip(c) for c in y[i]], class_="pick-cell")) for y in rows], **open_team(a))
                                                 for a, rows in d["teams"].items()]), class_="rank-table picks-all")
            more = ui.p("Pick a team for the full terms of each pick.", class_="muted")
        return ui.TagList(None if team() in d["teams"] else segs("bs_round", [(0, "First round"), (1, "Second round")], rnd(), "Round:"), legend(), ui.div(body, class_="table-scroll"), more,
                          source(f"Pick details from RealGM, as of {day(d['as_of'])}. Numbers after a team are where the pick has to land."))

    # ---------------------------------------------------------------- contract value
    def value_page(d):
        v = d["value"]
        rate, fits = v["rate"], v["fits"]
        keep = [r for r in v["players"] if who() == "all" or bool(r["rookie"]) == (who() == "rookies")]
        col, desc = order()
        place, last = {}, None
        for i, r in enumerate(sorted(keep, key=lambda r: r[col], reverse=desc if col in ("name", "team") else col != "pay"), 1):
            if last is None or r[col] != last[0]:
                last = (r[col], i)
            place[r["id"]] = last[1]
        rows = sorted((r for r in keep if not team() or r["team"] == team()), key=lambda r: r[col], reverse=desc)
        cols = [("per", "Impact per $10M", "Impact divided by salary", lambda r: f"{r['per']:+.2f}", " stat num strong first"),
                ("over", "Surplus", f"What his Impact would cost at ${rate:.1f}M a point, minus his salary", lambda r: ui.span(f"{'+' if r['over'] >= 0 else '-'}${abs(r['over']):.1f}M", class_="good" if r["over"] >= 0 else "bad"), " stat num"),
                ("impact", "Impact", "Points a game above a replacement-level player in his minutes", lambda r: f"{r['impact']:+.1f}", " stat num"),
                ("pay", "Salary", f"{d['season']} salary", lambda r: f"${r['pay']:.1f}M", " stat num"),
                ("left", "Years", "Seasons left, this one and options included", lambda r: str(r["left"]), " stat num")]

        def head(k, label, tip="Sort", cls=""):
            return th("bs_sort", order(), k, label, tip, cls)
        better = 100 * (1 - fits["curve"] / fits["ratio"])
        return ui.TagList(
            ui.p(f"What each salary buys this season. Impact per $10M is Impact (Player Rankings, Model value) divided by salary; it favors cheap deals. Surplus is what that Impact would cost at the "
                 f"veterans' going rate, ${rate:.1f}M a point, minus what he's paid; it favors stars.", class_="muted"),
            ui.p(f"Why divide: among {v['n']} veterans, Impact rises with salary in close to a straight line through zero. On players left out of the fit, a plain ratio misses by {fits['ratio']:.2f} points, a line with a "
                 f"starting value by {fits['line']:.2f}, a curve by {fits['curve']:.2f} ({better:.0f}% better) and a log fit by {fits['log']:.2f}.", class_="muted"),
            ui.p("Rookie-scale pay is set by draft slot, so those deals are ranked but left out of the rate. Second-round picks and minimum deals are also cheap by rule and do count.", class_="muted"),
            segs("bs_who", WHO, who(), "Contracts:"),
            value_chart(d, keep),
            ui.p(f"{len(keep)} players with at least {v['least']} minutes and a full-season contract. This season only: injuries and later years aren't counted.", class_="muted small"),
            ui.div(ui.tags.table(
                ui.tags.thead(ui.tags.tr(ui.tags.th("#"), head("name", "Player"), head("team", "Team"), *[head(k, label, tip, cls.replace(" strong", "").replace(" num", "")) for k, label, tip, _, cls in cols])),
                ui.tags.tbody(*[ui.tags.tr(ui.tags.td(str(place[r["id"]]), class_="rank"),
                                           ui.tags.td(ui.div(cfg["headshot"](r["id"]), ui.div(r["name"], ui.span("Rookie scale", class_="bs-tag") if r["rookie"] else None, ui.span(r["team"], class_="m-only")), class_="aw-player"), class_="strong"),
                                           ui.tags.td(team_cell(r["team"])), *[ui.tags.td(show(r), class_=cls.strip()) for _, _, _, show, cls in cols]) for r in rows]),
                class_="rank-table", data_m="Impact per $10M|Surplus|Salary"), class_="table-scroll") if rows else ui.div("No players match.", class_="empty-note"),
            source(f"Impact through {day(d['through'])}; salaries from Basketball-Reference."))

    # ---------------------------------------------------------------- page
    def day(iso):
        x = date.fromisoformat(iso)
        return f"{x:%b} {x.day}, {x.year}"

    def source(text):
        return ui.p(text, class_="muted small")

    def page():
        d = picks() if view() == "picks" else contracts()
        teams = cfg["teams"]()
        pick = ui.tags.select(ui.tags.option("All teams", value="", selected=None if team() else "selected"),
                              *[ui.tags.option(f"{t['city']} {t['name']}", value=a, selected="selected" if a == team() else None) for a, t in sorted(teams.items(), key=lambda x: (x[1]["city"], x[1]["name"]))],
                              class_="form-select bs-team", aria_label="Team", onchange="Shiny.setInputValue('bs_team', this.value, {priority: 'event'})")
        name = f"{teams[team()]['city']} {teams[team()]['name']}" if team() in teams else "Balance Sheet"
        body = {"cap": cap_page, "picks": picks_page, "value": value_page}[view()](d) if d else ui.div("This page fills in after the next update.", class_="empty-note")
        return ui.div(ui.h1(ui.span(cfg["badge"](teams[team()], "md"), " ", name, class_="side-head") if team() in teams else name),
                      ui.div(segs("bs_view", VIEWS, view(), "Show:"), pick, class_="bs-top"), body, class_="card bs")
    return page
