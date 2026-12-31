"""The site's shared pieces: buttons, tabs, sortable headings, colored table cells, bars, game cards, matchup panels and charts.

Color has four jobs. The sport's color (styles.css, --s) marks what's selected and what can be pressed. Team colors fill bars and panels.
Blue is better and orange is worse in a table cell. Purple is more of something that isn't better or worse, such as pace.
"""
import math
from bisect import bisect_left, bisect_right
from html import escape

from shiny import ui

INK = "#151a28"


# ---------------------------------------------------------------- color

def rgb(c):
    c = c.lstrip("#")
    return [int(c[i:i + 2], 16) for i in (0, 2, 4)]


def blend(c, to, part):
    return "#" + "".join(f"{round(a + (b - a) * part):02x}" for a, b in zip(rgb(c), rgb(to)))


def light(c):
    """Relative luminance, 0 to 1."""
    v = [x / 255 for x in rgb(c)]
    v = [x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in v]
    return .2126 * v[0] + .7152 * v[1] + .0722 * v[2]


def on(c):
    """Text color that reads best on a background."""
    x = light(c)
    return "#ffffff" if 1.05 / (x + .05) >= (x + .05) / (light(INK) + .05) else INK


def solid(c, fallback="#4b5468"):
    """A team color that shows up on white: golds are darkened a little."""
    if not c or len(c) != 7:
        return fallback
    return blend(c, "#000000", .16) if 1.05 / (light(c) + .05) < 1.9 else c


def paint(c):
    """Style for a panel filled with a team color, with text that reads on it."""
    c = solid(c)
    return f"--c:{c};--on:{on(c)}"


# ---------------------------------------------------------------- icons

ICONS = {
    "left": '<path d="M14.5 5.5 8 12l6.5 6.5"/>', "right": '<path d="M9.5 5.5 16 12l-6.5 6.5"/>', "down": '<path d="M5.5 9.5 12 16l6.5-6.5"/>',
    "check": '<path d="m5 12.5 4.5 4.5L19 7.5"/>', "x": '<path d="M6.5 6.5l11 11M17.5 6.5l-11 11"/>', "swap": '<path d="M7 4 3.5 7.5 7 11M3.5 7.5h13M17 13l3.5 3.5L17 20M20.5 16.5h-13"/>',
    "star": '<path d="m12 3.8 2.5 5.2 5.7.8-4.1 4 1 5.7L12 16.8l-5.1 2.7 1-5.7-4.1-4 5.7-.8z" fill="currentColor"/>'}


def icon(name, cls=""):
    return ui.HTML(f'<svg class="icon {cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.25" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{ICONS[name]}</svg>')


# ---------------------------------------------------------------- controls

def send(event, value):
    """What a button runs to set an input. A number stays a number."""
    shown = value if isinstance(value, int) else f"'{value}'"
    return f"Shiny.setInputValue('{event}', {shown}, {{priority: 'event'}})"


def seg(event, value, text, active, **attrs):
    return ui.tags.button(text, type="button", class_="seg" + (" active" if active else ""), aria_pressed="true" if active else "false", onclick=send(event, value), **attrs)


def segs(event, choices, now, label=None, *extra):
    """A row of buttons that set input `event`; the chosen one is filled in."""
    name = (label or "Show").rstrip(":")
    return ui.div(ui.span(name, class_="segs-label") if label else None, *[seg(event, v, text, v == now) for v, text in choices], *extra,
                  class_="segs", role="group", aria_label=name)


def conferences(event, confs, chosen):
    """The conference menu beside a row of buttons."""
    return ui.tags.select(ui.tags.option("All conferences", value=""), *[ui.tags.option(c, value=c, selected="" if c == chosen else None) for c in confs],
                          class_="form-select conf-pick", aria_label="Conference", onchange=f"Shiny.setInputValue('{event}', this.value, {{priority: 'event'}})")


def tabs(sport, pages, now):
    """The sport's pages, as links: www/nav.js turns the address into the page."""
    return ui.tags.nav(ui.div(*[ui.tags.a(label, href=f"#{sport.lower()}/{k}", class_="tab" + (" active" if k == now else ""), aria_current="page" if k == now else None)
                                for k, label in pages], class_="tabs"), aria_label=f"{sport} pages", class_="tabs-nav")


def sort_th(event, key, label, now, tip="Sort", cls=""):
    """A heading that sorts its table. now: (sorted column, whether it's high to low). The click is on the heading, so a screen reader and the
    phone layout's menu (www/leaderboards.js) can both use it."""
    col, desc = now
    on_ = key == col
    return ui.tags.th(ui.tags.button(label, type="button"), class_=f"sortable{' sorted' if on_ else ''} {cls.strip()}".strip(), title=tip, scope="col",
                      aria_sort=("descending" if desc else "ascending") if on_ else None, onclick=send(event, key))


def strip(back, days, ahead, *extra):
    """Days or weeks to choose from, with arrows. back and ahead: what the arrows run."""
    return ui.div(ui.tags.button(icon("left"), type="button", class_="arrow", aria_label="Earlier", onclick=back), ui.div(*days, class_="days"),
                  ui.tags.button(icon("right"), type="button", class_="arrow", aria_label="Later", onclick=ahead), *extra, class_="strip")


def day(top, under, active, click, cls=""):
    return ui.tags.button(ui.span(top, class_="dow"), ui.span(under, class_="dom"), type="button", class_="day" + (" active" if active else "") + cls,
                          aria_pressed="true" if active else "false", onclick=click, disabled=None if click else "")


def notes(*parts, title="How to read this"):
    """Explanations, closed until asked for. parts: text, or (bold start, text)."""
    parts = [x for x in parts if x]
    return ui.tags.details(ui.tags.summary(title, icon("down")), ui.div(*[ui.p(ui.tags.b(x[0]), " ", x[1]) if isinstance(x, tuple) else ui.p(x) if isinstance(x, str) else x for x in parts], class_="notes-in"),
                           class_="notes") if parts else None


def lead_in(*text):
    """The one line under a page's title."""
    return ui.p(*text, class_="lead-in")


# which way is better, for the columns where high isn't (-1: low is better, 0: neither)
GOOD = {"drtg": -1, "tov_pct": -1, "topg": -1, "drtg_clutch": -1, "drtg_other": -1, "drtg_change": -1, "turnovers": -1, "def_epa": -1, "team_drtg_rel": -1,
        **dict.fromkeys(("pace", "rim", "mid", "three", "ast_pct", "vol", "luck", "sos", "tempo", "poss", "g", "gp", "mpg", "minutes", "rim_sh", "mid_sh", "three_sh"), 0)}


def heats(rows, keys, get=dict.get):
    """A Heat for each column. rows: dicts, or anything get(row, key) reads."""
    return {k: Heat([get(r, k) for r in rows], GOOD.get(k, 1)) for k in keys}


def page_top(title, lead=None, *side):
    """A page's title, its one line and what sits across from them."""
    return ui.div(ui.div(ui.h1(title), lead_in(lead) if lead else None), *side, class_="page-top")


SCALE = ui.div(ui.span("Worse"), ui.HTML('<span class="ramp" aria-hidden="true">' + "".join(f'<i class="{c}"></i>' for c in ("lo4", "lo2", "", "hi2", "hi4")) + "</span>"), ui.span("Better"), class_="scale")


# ---------------------------------------------------------------- numbers in tables

def tint(p, good=1):
    """The class that colors a cell. p: the share of others it beats, 0 to 1."""
    if p is None:
        return ""
    gap = abs(p - .5)
    step = 4 if gap >= .43 else 3 if gap >= .33 else 2 if gap >= .21 else 1 if gap >= .1 else 0
    if not step or (good == 0 and p < .5):
        return ""
    return f" {'more' if good == 0 else 'hi' if p > .5 else 'lo'}{step}"


class Heat:
    """Colors a column by where each value stands among the others. good: 1 if higher is better, -1 if lower is, 0 if neither."""

    def __init__(self, values, good=1):
        self.v, self.good = sorted(v for v in values if v is not None and v == v and abs(v) != math.inf), good

    def __call__(self, v):
        if v is None or v != v or len(self.v) < 6 or self.v[0] == self.v[-1]:
            return ""
        p = (bisect_left(self.v, v) + bisect_right(self.v, v)) / 2 / len(self.v)
        return tint(1 - p if self.good < 0 else p, self.good)


def meter(v, lo, hi, color):
    """A thin bar from zero, in a cell lo to hi wide."""
    if v is None or v != v or hi <= lo:
        return None
    lo, hi = min(lo, 0), max(hi, 0)
    zero, at = -lo / (hi - lo) * 100, (min(max(v, lo), hi) - lo) / (hi - lo) * 100
    a, b = min(zero, at), max(zero, at)
    return ui.HTML(f'<span class="meter" aria-hidden="true"><i style="left:{a:.1f}%;width:{max(b - a, 1.5):.1f}%;background:{color}"></i>' + (f'<u style="left:{zero:.1f}%"></u>' if 0 < zero < 100 else "") + "</span>")


def bar_td(text, v, lo, hi, color, cls="num strong"):
    """A number with its bar."""
    return ui.tags.td(ui.span(text, class_="v"), meter(v, lo, hi, color), class_=f"{cls} bar-cell", _add_ws=False)


def reach(values):
    """The low and high end for a column's bars: zero always inside."""
    v = [x for x in values if x is not None and x == x]
    return (min([0, *v]), max([0, *v])) if v else (0, 1)


# skills, by what they are about
SKILL_KIND = {"Playmaking": "pass", "3-Point Talent": "shoot", "Stretch Big": "shoot", "Mid-Range Specialist": "shoot", "Perimeter Defense": "stop", "Interior Defense": "stop",
              "Volume Scoring": "score", "Scoring Efficiency": "score", "Rim Finishing": "score", "Foul Drawing": "score", "Rebounding": "board"}


def skill(name, title=None, same=False):
    return ui.span(icon("check") if same else None, name, class_=f"skill {SKILL_KIND.get(name, '')}" + (" same" if same else ""), title=title)


def skills(names):
    return ui.div(*[skill(n) for n in names], class_="skills")


# ---------------------------------------------------------------- tiles and panels

def fact(label, value, sub=None, cls=""):
    return ui.div(ui.div(label, class_="label"), ui.div(value, class_="big"), ui.div(sub, class_="sub") if sub else None, class_=f"fact {cls}".strip())


def facts(*items):
    return ui.div(*[x for x in items if x], class_="facts")


def leaders(items, label, heading="Top five by "):
    """The top of a ranking, each on his team's color. items: dicts of face (a tag), name, team, value and color, best first; whole: keep a team's name on one line.
    label: what it's by."""
    if len(items) < 3:
        return None

    def tile(n, x):
        first, _, last = x["name"].partition(" ") if " " in x["name"] and not x.get("whole") else ("", "", x["name"])
        longest = max(map(len, last.replace("-", " ").split()))        # so a long name still fits a phone's narrower tile
        return ui.tags.li(ui.div(ui.span(str(n), class_="lead-n"), ui.span(ui.span(first, class_="lead-first"), " ", ui.span(last, class_="lead-last"), class_="lead-name"),
                                 ui.span(x["team"], class_="lead-team"), ui.span(x["value"], class_="lead-v"), class_="lead-text"), ui.div(x["face"], class_="lead-face"), class_="lead", style=f"{paint(x['color'])};--n:{longest}")
    return ui.tags.section(ui.h2(heading, label, class_="leaders-h"), ui.tags.ol(*[tile(n, x) for n, x in enumerate(items[:5], 1)], class_="leaders"), class_="leaders-wrap")


def pct(p):
    return ">99%" if p > .995 else "<1%" if p < .005 else f"{p:.0%}"


def split(p_home, away, home, colors, big=False):
    """Both teams' chances as one bar, in their colors. colors: (home, away)."""
    a, h = away["abbr"], home["abbr"]
    hc, ac = (solid(c) for c in colors)
    return ui.div(ui.HTML(f'<div class="split-bar" role="img" aria-label="Win probability: {escape(a)} {pct(1 - p_home)}, {escape(h)} {pct(p_home)}">'
                          f'<i style="width:{100 * (1 - p_home):.1f}%;background:{ac}"></i><i style="flex:1;background:{hc}"></i></div>'),
                  ui.div(ui.span(ui.tags.b(pct(1 - p_home)), f" {a}", class_="won" if p_home < .5 else None), ui.span("Win probability", class_="split-word"),
                         ui.span(f"{h} ", ui.tags.b(pct(p_home)), class_="won" if p_home >= .5 else None), class_="split-key") if not big else None, class_="split" + (" big" if big else ""))


def game_card(event, gid, chosen, when, where, away, home, colors, p_home, line, vegas, button, model, right=None):
    """One game. away, home: dicts of badge (a tag), name, abbr, sub, score, won and rank. colors: (home, away). right: whether the favorite won, once it's over."""
    hc, ac = colors

    def team(t, color):
        return ui.div(ui.span(t["badge"], class_="plate", style=f"--c:{solid(color)}"),
                      ui.div(ui.div(ui.span(str(t["rank"]), class_="seed", title="AP poll rank") if t.get("rank") else None, t["name"], class_="team-name"), ui.div(t["sub"], class_="team-record"), class_="team-text"),
                      ui.div("" if t.get("score") is None else str(t["score"]), class_="team-score" + (" winner" if t.get("won") else "")), class_="team-line")
    verdict = None if right is None else ui.span(icon("check" if right else "x"), "Right pick" if right else "Wrong pick", class_="verdict " + ("yes" if right else "no"))
    return ui.tags.article(
        ui.div(ui.span(when, class_="tip"), ui.span(where, class_="tv") if where else None, verdict, class_="when"),
        team(away, ac), team(home, hc),
        split(p_home, away, home, colors),
        ui.div(ui.div(ui.span(model, class_="label"), ui.span(line, class_="line")), ui.div(ui.span("Vegas", class_="label"), ui.span(vegas or "No line", class_="line" + ("" if vegas else " none"))),
               ui.tags.button("Hide" if chosen else button, type="button", class_="pill", aria_expanded="true" if chosen else "false", onclick=send(event, gid)), class_="g-foot"),
        class_="game" + (" selected" if chosen else ""), aria_label=f"{away['name']} at {home['name']}")


def versus(away, home, colors, p_home, middle=()):
    """The two teams side by side on their colors, with the chance each wins. away, home: dicts of badge, abbr, name. middle: the line and what's under it."""
    hc, ac = colors

    def side(t, color, p, cls):
        return ui.div(ui.span(t["badge"], class_="plate"), ui.div(ui.div(t["name"], class_="vs-name"), ui.div(pct(p), class_="vs-prob"), ui.div("to win", class_="vs-sub")), class_=f"vs-side {cls}", style=paint(color))
    return ui.div(ui.div(side(away, ac, 1 - p_home, "a"), side(home, hc, p_home, "b"), class_="vs-panel"), split(p_home, away, home, colors, big=True), ui.div(*middle, class_="vs-mid") if middle else None, class_="versus")


def factor_bars(home, away, colors, rows, model, total):
    """Where a spread comes from: a bar for each factor, toward the team it helps. rows: (name, points to the home team[, what's behind it])."""
    hc, ac = (solid(c) for c in colors)
    top = max([abs(r[1] or 0) for r in rows] + [abs(total), .5])

    def row(name, v, under=None):
        v = v or 0
        none = abs(v) < .05
        side, color, team = ("left", hc, home) if v > 0 else ("right", ac, away)
        small = f"<small>{escape(under)}</small>" if under else ""
        fill = "" if none else f'<i style="{side}:50%;width:{abs(v) / top * 50:.1f}%;background:{color}"></i>'
        points = "-" if none else f"{escape(team['abbr'])} {abs(v):.1f}"
        return f'<tr><th scope="row">{escape(name)}{small}</th><td class="f-track"><span class="f-bar">{fill}</span></td><td class="num">{points}</td></tr>'
    body = "".join(row(*r) for r in rows if len(r) > 2 or abs(r[1] or 0) >= .05)
    return ui.HTML(f'<table class="factors"><thead><tr><th scope="col">Factor</th><th scope="col" class="f-heads"><span>Helps {escape(away["abbr"])}</span><span>Helps {escape(home["abbr"])}</span></th>'
                   f'<th scope="col" class="num">Points</th></tr></thead><tbody>{body}</tbody><tfoot>{row(model, total)}</tfoot></table>')


def compare_table(away, home, colors, rows, note=None):
    """This season's numbers for two teams, with each one's rank. rows: (name, away text, home text, away rank, home rank, which side is better: "a", "h" or None, how many teams)."""
    hc, ac = (solid(c) for c in colors)

    def cell(text, rank, n, best, color, side):
        bar = f'<span class="r-bar {side}" aria-hidden="true"><i style="width:{100 * (n - rank + 1) / n:.0f}%;background:{color}"></i></span>' if rank else ""
        return ui.tags.td(ui.span(text, class_="strong" if best else None), ui.span(_nth(rank), class_="rank-of") if rank else None, ui.HTML(bar) if bar else None, class_=f"num {side}")
    return ui.TagList(ui.tags.table(
        ui.tags.thead(ui.tags.tr(ui.tags.th(ui.div(away["badge"], away["abbr"], class_="th-team")), ui.tags.th(ui.span("Stat", class_="sr")), ui.tags.th(ui.div(home["badge"], home["abbr"], class_="th-team")))),
        ui.tags.tbody(*[ui.tags.tr(cell(ta, ra, n, best == "a", ac, "a"), ui.tags.td(name, class_="stat-name"), cell(th_, rh, n, best == "h", hc, "h")) for name, ta, th_, ra, rh, best, n in rows]),
        class_="compare"), ui.p(note, class_="muted") if note else None)


def _nth(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


# ---------------------------------------------------------------- charts

def steps(lo, hi, by):
    """Round numbers between two values, for an axis."""
    return [i * by for i in range(math.ceil(lo / by - 1e-9), math.floor(hi / by + 1e-9) + 1)]


def scatter(points, xs, ys, labels, xlines=(), trend=None, corners=(), cls=""):
    """A scatter chart whose text and marks keep their size on a phone. points: (x, y, tag, tooltip, class), later ones on top;
    xs, ys: (low, high, tick step, tick format); labels: (x, y, words, class); xlines: (x, words, class); trend: (start, slope); corners: words for the four corners,
    from the top left clockwise."""
    def px(x):
        return 100 * (x - xs[0]) / (xs[1] - xs[0])

    def py(y):
        return 100 * (y - ys[0]) / (ys[1] - ys[0])
    marks = [ui.div(class_="sc-grid" + (" zero" if y == 0 else ""), style=f"bottom:{py(y):.2f}%") for y in steps(*ys[:3])]
    if corners:
        marks += [ui.div(class_="sc-vgrid" + (" zero" if x == 0 else ""), style=f"left:{px(x):.2f}%") for x in steps(*xs[:3])]
        marks += [ui.span(words, class_=f"sc-corner c{i}") for i, words in enumerate(corners) if words]
    marks += [ui.span(ys[3](y), class_="sc-y", style=f"bottom:{py(y):.2f}%") for y in steps(*ys[:3])]
    marks += [ui.span(xs[3](x), class_="sc-x", style=f"left:{px(x):.2f}%") for x in steps(*xs[:3])]
    marks += [ui.div(ui.span(words), class_=f"sc-line {c}", style=f"left:{px(x):.2f}%") for x, words, c in xlines]
    if trend:
        a, b = (100 - py(trend[0] + trend[1] * x) for x in xs[:2])
        marks.append(ui.HTML(f'<svg class="sc-trend" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><line x1="0" y1="{a:.2f}" x2="100" y2="{b:.2f}"/></svg>'))
    for x, y, tag, tip, c in points:
        side = " left" if px(x) < 18 else " right" if px(x) > 82 else ""
        marks.append(ui.div(tag, class_=f"sc-point {c}{side}", style=f"left:{px(x):.2f}%;bottom:{py(y):.2f}%", data_tip=tip))
    marks += [ui.span(words, class_=f"sc-label {c}", style=f"left:{px(x):.2f}%;bottom:{py(y):.2f}%") for x, y, words, c in labels]
    return ui.div(*marks, class_=f"sc-plot {cls}".strip())


def team_map(teams, title, note):
    """Every team's logo by offense (across) and defense (up), so the best are at the top right. teams: (badge, name, offense, defense), defense higher when better."""
    teams = [t for t in teams if t[2] is not None and t[3] is not None]
    if len(teams) < 4:
        return None

    def axis(v, part):
        lo, hi = min(v), max(v)
        room = part * (hi - lo)
        by = next(s for s in (.5, 1, 2, 2.5, 5, 10, 20) if (hi - lo) / s <= 8)
        return lo - room, hi + room, by, lambda x: "0" if not x else f"{x:+g}"
    points = [(o, d, tag, f"{name}: offense {o:+.1f}, defense {d:+.1f}", "team") for tag, name, o, d in teams]
    middle = all(min(t[k] for t in teams) < 0 < max(t[k] for t in teams) for k in (2, 3))         # the best teams alone are all above average, so "weak" would be wrong
    return ui.div(ui.div(ui.h2(title), ui.p(note, class_="muted"), class_="card-head col"), ui.div("Better defense", class_="sc-title"),
                  scatter(points, axis([t[2] for t in teams], .06), axis([t[3] for t in teams], .13), [],         # room above and below for the words in the corners
                          corners=("Good defense, weak offense", "Good at both", "Good offense, weak defense", "Weak at both") if middle else ("", "Best at both", "", ""), cls="map"),
                  ui.div("Better offense", class_="sc-title x"), class_="card map-card")


def error_hist(pairs, sd):
    """Histogram of errors (actual minus predicted home margin), 3-point bins from -45 to +45, with the bell curve the model assumes (standard deviation sd) scaled
    to the counts. pairs: (predicted, actual)."""
    W, H, L, R, T, B = 760, 262, 38, 10, 18, 44
    lo, width, nb = -45, 3, 30
    c = [0] * nb
    for pred, act in pairs:
        c[min(nb - 1, max(0, int((act - pred - lo) // width)))] += 1
    n = len(pairs)

    def curve(x):
        return n * width * math.exp(-0.5 * (x / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
    top = max(c + [curve(0), 1])
    step = next(s for s in (2, 5, 10, 20, 25, 50, 100, 200) if top / s <= 5)
    ymax = step * math.ceil(top / step)
    pw, ph = W - L - R, H - T - B
    bw = pw / nb

    def px(v):
        return L + (v - lo) / (nb * width) * pw

    def py(v):
        return T + ph * (1 - v / ymax)
    parts = [f'<svg viewBox="0 0 {W} {H}" class="chart hist" role="img" aria-label="Histogram of actual minus predicted home margins">']
    for v in range(0, ymax + 1, step):
        parts.append(f'<line x1="{L}" x2="{W - R}" y1="{py(v):.1f}" y2="{py(v):.1f}" class="grid"/><text x="{L - 6}" y="{py(v) + 4:.1f}" class="axis" text-anchor="end">{v}</text>')
    for i, v in enumerate(c):
        if v:
            a = lo + i * width
            span = f"{a:+d} to {a + width:+d}" if 0 < i < nb - 1 else f"{lo + width:+d} or less" if i == 0 else f"{a:+d} or more"
            span = span.replace("+0", "0")
            parts.append(f'<rect x="{L + i * bw + 1:.1f}" y="{py(v):.1f}" width="{bw - 2:.1f}" height="{py(0) - py(v):.1f}" rx="3" class="h-pred">'
                         f'<title>{v} {"game" if v == 1 else "games"} where the home team finished {span} points from the prediction</title></rect>')
    points = " ".join(f"{px(x / 2):.1f},{py(curve(x / 2)):.1f}" for x in range(2 * lo, 2 * (lo + nb * width) + 1))
    parts.append(f'<polyline points="{points}" class="h-curve" fill="none"/>')
    x = sd * 1.25
    parts.append(f'<text x="{px(x) + 8:.1f}" y="{py(curve(x)) - 6:.1f}" class="mark">Expected spread of misses (SD {sd:.1f})</text>')
    for v in range(-45, 46, 15):
        parts.append(f'<text x="{px(v):.1f}" y="{H - B + 16}" class="axis" text-anchor="middle">{"0" if v == 0 else f"{v:+d}"}</text>')
    parts.append(f'<text x="{L + pw / 2:.1f}" y="{H - 6}" class="axis-title" text-anchor="middle">Actual minus predicted home margin (points)</text></svg>')
    return ui.HTML("".join(parts))


def about_top(model, sport, parts):
    """The first card of an About page. parts: (heading, text)."""
    return ui.TagList(page_top(f"About {model}", sport), ui.div(ui.div(*[ui.div(ui.h3(a), ui.p(b)) for a, b in parts], class_="about-grid"), class_="card about"))


def effect(value, biggest, note=None, fmt="+.2f"):
    """A variable's effect as a bar, for the About pages' tables: blue raises the home margin, orange lowers it."""
    return ui.tags.td(ui.div(ui.span(f"{value:{fmt}}", class_="strong"), ui.div(ui.span(class_="eff-bar" + (" minus" if value < 0 else ""), style=f"width:{abs(value) / biggest * 100:.0f}%"), class_="eff-track"), class_="eff-line"),
                      ui.div(note, class_="muted") if note else None, class_="eff")


def award_card(title, who, table, foot=()):
    """One award: whoever leads it on his team's color, beside the ladder. who: dict of face (a tag), name, team, value, what (the value's words) and color, or None."""
    lead = ui.div(ui.div(ui.div(who["name"], class_="lead-last"), ui.div(who["team"], class_="lead-team"), ui.div(who["value"], class_="lead-v"), ui.div(who["what"], class_="lead-what")),
                  who["face"], class_="award-lead", style=paint(who["color"])) if who else None
    return ui.tags.section(lead, ui.div(ui.h2(title), table, ui.div(*foot, class_="aw-foot") if foot else None, class_="award-in", style=None if lead else "grid-column:1/-1;padding-left:24px"), class_="card award")


def share_td(share, most, color, cls="num share"):
    """A share of the vote with its bar; a full bar is the most one player can get."""
    return ui.tags.td(ui.HTML(f'<span class="aw-track" aria-hidden="true"><span class="aw-bar" style="width:{min(share / most, 1) * 100:.0f}%;background:{solid(color)}"></span></span>'),
                      ui.span(f"{share * 100:.0f}%"), class_=cls)
