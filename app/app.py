"""Mindlin's Metrics: NBA games and power rankings (Shiny for Python).

Reads data/meta.json, rankings.json and games/<date>.json, written by site_live.py. Each game carries the model's
baseline spread plus the player values it was built from, so toggling a player in or
out re-computes the roster term here:
    spread = baseline + k * roster_coef * (roster edge now - roster edge at baseline)
    roster = sum((value + 2) * minutes / 48), minutes filled down the depth chart to 240
"""
import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path

from shiny import App, reactive, render, ui

HERE = Path(__file__).parent
DATA = HERE / "data"

SPORTS = ["NBA", "CBB", "WNBA", "NFL", "CFB"]
MODEL = "Grayson Alpha"   # the NBA model's name
PAGES = [("games", "Games Today"), ("rankings", "Power Rankings"), ("sim", "Game Simulator"),
         ("awards", "Award Leaders"), ("about", "About")]
TEAM_COLORS = {
    "ATL": "#C8102E", "BOS": "#007A33", "BKN": "#000000", "CHA": "#1D1160", "CHI": "#CE1141",
    "CLE": "#860038", "DAL": "#00538C", "DEN": "#0E2240", "DET": "#C8102E", "GSW": "#1D428A",
    "HOU": "#CE1141", "IND": "#002D62", "LAC": "#C8102E", "LAL": "#552583", "MEM": "#5D76A9",
    "MIA": "#98002E", "MIL": "#00471B", "MIN": "#0C2340", "NOP": "#0C2340", "NYK": "#F58426",
    "OKC": "#007AC1", "ORL": "#0077C0", "PHI": "#006BB6", "PHX": "#1D1160", "POR": "#E03A3E",
    "SAC": "#5A2D81", "SAS": "#8A8D8F", "TOR": "#CE1141", "UTA": "#002B5C", "WAS": "#002B5C",
}
STATUS_CLASS = {"Out": "out", "Doubtful": "doubtful", "Questionable": "questionable",
                "Probable": "probable", "Available": "available"}


# ---------------------------------------------------------------- math

def ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


REPLACEMENT = -2.0


def roster(players, out_ids):
    """Value over replacement on a depth chart (features.py, rvor): the 240 minutes go to the
    available players in order of minutes per game, each up to his own mpg; minutes nobody
    covers go to a replacement-level player (worth 0 here)."""
    avail = sorted((p for p in players if str(p["id"]) not in out_ids), key=lambda p: -p["mpg"])
    left, total = 240.0, 0.0
    for p in avail:
        mins = min(p["mpg"], left)
        total += (p["value"] - REPLACEMENT) * mins / 48
        left -= mins
    return total


def project(game, coef_roster, out_home=None, out_away=None):
    """Spread (home margin) and home win probability for the chosen players out."""
    if out_home is None:
        return game["spread"], game["win_prob"]
    edge = roster(game["players"]["home"], set(out_home)) - roster(game["players"]["away"], set(out_away))
    spread = game["spread"] + game["k"] * coef_roster * (edge - game["edge0"])
    return spread, ncdf(spread / game["sd"])


def model_only(game, coef_roster, model, out_home, out_away):
    """The model without the Vegas blend: my line plus the team-bias (past error) adjustment.
    Same as the spread shown for games with no line. Returns (spread, sd)."""
    m = model["no_line"]
    c, d = m["coef"]["my_line"], m["coef"]["bias_diff"]
    edge = roster(game["players"]["home"], set(out_home)) - roster(game["players"]["away"], set(out_away))
    my_line = game["my_line"] + coef_roster * (edge - game["edge0"])
    return c * my_line + d * game["bias_diff"], m["sd"]


def spread_text(game, spread):
    """Betting-style line: the favourite laying points, e.g. 'CLE -5.5'."""
    fav = game["home"] if spread > 0 else game["away"]
    return f"{fav['abbr']} -{abs(spread):.1f}"


def vegas_text(game):
    v = game.get("vegas")
    if v is None:
        return None
    return spread_text(game, v)


# ---------------------------------------------------------------- pieces of UI

LOGO_URL = "https://cdn.nba.com/logos/nba/{id}/primary/L/logo.svg"


def badge(team, size="md"):
    """Official team logo from the NBA's image server; the coloured badge shows if it fails to load."""
    fallback = ui.span(team["abbr"], class_=f"badge badge-{size}",
                       style=f"background:{TEAM_COLORS.get(team['abbr'], '#334')}")
    if not team.get("id"):
        return fallback
    img = ui.tags.img(src=LOGO_URL.format(id=team["id"]), alt=team["abbr"], class_=f"logo logo-{size}",
                      loading="lazy", onerror="this.nextElementSibling.hidden=false;this.remove()")
    fallback.attrs["hidden"] = ""
    return ui.span(img, fallback, class_="logo-wrap")


def tip_text(game):
    if game["category"] == "final" or game["status"] == 3:
        return "Final"
    if game["status"] == 2:
        return game.get("status_text") or "Live"
    t = datetime.strptime(game["tip_et"], "%Y-%m-%d %H:%M")
    return t.strftime("%I:%M %p").lstrip("0") + " ET"


def team_line(game, side):
    t = game[side]
    score = t.get("score")
    show_score = game["category"] == "final" or game["status"] >= 2
    winner = (show_score and score is not None and
              score > game["home" if side == "away" else "away"].get("score", 0))
    return ui.div(
        badge(t),
        ui.div(ui.div(t["name"], class_="team-name"),
               ui.div(f"({t['record']}, {t['split']})", class_="team-record"), class_="team-text"),
        ui.div(str(score) if show_score and score is not None else "",
               class_="team-score" + (" winner" if winner else "")),
        class_="team-line")


def game_row(game, coef_roster, selected):
    spread, wp = project(game, coef_roster)
    home_fav = spread >= 0
    fav, dog = ("home", "away") if home_fav else ("away", "home")
    fav_wp = wp if home_fav else 1 - wp
    vt = vegas_text(game)
    note = {"with_line": f"{MODEL} blended with Vegas Line", "no_line": MODEL}[game["mode"]]
    if game["category"] == "future":
        note += ", latest injury report"
    elif game["category"] == "final":
        note += ", players who played"
    else:
        note += ", injury report"
    tv = f" - {game['tv']}" if game.get("tv") else ""
    return ui.div(
        ui.div(
            ui.div(ui.span(tip_text(game), class_="tip"), ui.span(tv, class_="tv"), class_="when"),
            team_line(game, "away"), team_line(game, "home"),
            class_="col-teams"),
        ui.div(
            ui.div("Predicted spread", class_="label"),
            ui.div(spread_text(game, spread), class_="big"),
            ui.div(f"Vegas: {vt}" if vt else "Vegas: no line", class_="sub"),
            class_="col-spread"),
        ui.div(
            ui.div("Win probability", class_="label"),
            ui.div(f"{game[fav]['abbr']} {fav_wp:.0%}", class_="big"),
            ui.div(ui.div(class_="bar-fill", style=f"width:{fav_wp * 100:.1f}%;"
                          f"background:{TEAM_COLORS.get(game[fav]['abbr'], '#123')}"),
                   class_="bar", style=f"background:{TEAM_COLORS.get(game[dog]['abbr'], '#ccd')}33"),
            ui.div(note, class_="sub"),
            class_="col-prob"),
        ui.div(
            ui.tags.button("Hide" if selected else "Injuries & odds", class_="pill",
                           onclick=f"Shiny.setInputValue('game_click', '{game['id']}', {{priority: 'event'}})"),
            class_="col-actions"),
        class_="game-row" + (" selected" if selected else ""),
    )


def player_label(p):
    status = p.get("status") or ""
    chip = ui.span(status, class_=f"chip {STATUS_CLASS.get(status, '')}") if status else ""
    played = ""
    if "played" in p:
        played = ui.span("played" if p["played"] else "did not play", class_="muted")
    if p.get("recent", True):
        usage = f"{p['mpg']:.0f} mpg"
    else:
        last = datetime.strptime(p["last"], "%Y-%m-%d").strftime("%b %d").replace(" 0", " ")
        usage = f"{p['gp']} GP, {p['mpg']:.0f} mpg, last played {last}"
    worth = p.get("worth")
    worth_txt = f", worth {worth:+.1f} pts" if worth is not None else ""
    return ui.span(ui.span(p["name"], class_="pname"), chip,
                   ui.span(usage + worth_txt, class_="muted",
                           title=f"Box-score value {p['value']:+.1f} per 100 possessions (0 = average player, "
                                 "-2 = replacement level). Worth = how much the projected margin moves "
                                 "if he plays instead of sitting."),
                   played, class_="plabel")


def cover_chart(game, spread, sd):
    """Probability the home team covers each line from +30 to -30 (inline SVG)."""
    W, H, L, R, T, B = 640, 260, 48, 16, 14, 36
    xs = [x / 2 for x in range(60, -61, -1)]       # +30 ... -30
    def px(line):
        return L + (30 - line) / 60 * (W - L - R)
    def py(p):
        return T + (1 - p) * (H - T - B)
    probs = [ncdf((spread + x) / sd) for x in xs]
    path = " ".join(f"{'M' if i == 0 else 'L'}{px(x):.1f},{py(p):.1f}" for i, (x, p) in enumerate(zip(xs, probs)))
    abbr = game["home"]["abbr"]
    data = json.dumps({"W": W, "H": H, "L": L, "R": R, "T": T, "B": B, "abbr": abbr,
                       "probs": [round(p, 4) for p in probs]})
    parts = [f'<svg viewBox="0 0 {W} {H}" class="chart cover-chart" role="img" '
             f'aria-label="Probability {abbr} covers each spread" data-chart=\'{data}\'>']
    for p in (0, .25, .5, .75, 1):
        parts.append(f'<line x1="{L}" x2="{W - R}" y1="{py(p):.1f}" y2="{py(p):.1f}" class="grid"/>'
                     f'<text x="{L - 8}" y="{py(p) + 4:.1f}" class="axis" text-anchor="end">{p:.0%}</text>')
    for x in range(30, -31, -10):
        parts.append(f'<text x="{px(x):.1f}" y="{H - B + 18}" class="axis axis-x" text-anchor="middle">'
                     f'{"+" if x > 0 else ""}{x}</text>')
    parts.append(f'<text x="{(L + W - R) / 2}" y="{H - 4}" class="axis-title" text-anchor="middle">'
                 f'{abbr} spread</text>')
    fair = -spread
    if -30 <= fair <= 30:
        parts.append(f'<line x1="{px(fair):.1f}" x2="{px(fair):.1f}" y1="{T}" y2="{H - B}" class="fair"/>'
                     f'<text x="{px(fair) + 4:.1f}" y="{T + 12}" class="mark">{MODEL} {fair:+.1f}</text>')
    v = game.get("vegas")
    if v is not None and -30 <= -v <= 30:
        pv = ncdf((spread - v) / sd)
        parts.append(f'<line x1="{px(-v):.1f}" x2="{px(-v):.1f}" y1="{T}" y2="{H - B}" class="vegas"/>'
                     f'<text x="{px(-v) - 4:.1f}" y="{T + 12}" text-anchor="end" class="mark vegas-t">Vegas {-v:+.1f}: '
                     f'{pv:.0%}</text>')
    hs, as_ = game["home"].get("score"), game["away"].get("score")
    if game["category"] == "final" and hs is not None and as_ is not None and hs != as_:
        # the realized result: the spread at which this game would have been a push
        res = as_ - hs
        if -30 <= res <= 30:
            won = game["home"] if hs > as_ else game["away"]
            x = px(res)
            anchor, tx = ("end", x - 5) if x > W - 150 else ("start", x + 5)
            parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{H - B}" class="result"/>'
                         f'<text x="{tx:.1f}" y="{H - B - 8}" text-anchor="{anchor}" class="mark result-t">'
                         f'Result: {won["abbr"]} by {abs(hs - as_)}</text>')
    parts.append(f'<path d="{path}" class="curve"/>')
    # cursor readout, moved by www/chart.js: a horizontal line at the cover probability,
    # a vertical line at the spread, a dot on the curve and a label
    parts.append('<g class="cursor" style="display:none">'
                 f'<line class="cur-h" x1="{L}" x2="{L}" y1="0" y2="0"/>'
                 f'<line class="cur-v" x1="0" x2="0" y1="{T}" y2="{H - B}"/>'
                 '<circle class="cur-dot" r="4.5" cx="0" cy="0"/>'
                 '<rect class="cur-box" rx="4" x="0" y="0" width="0" height="22"/>'
                 '<text class="cur-text" x="0" y="0"></text></g>'
                 f'<rect class="cur-hit" x="{L}" y="{T}" width="{W - L - R}" height="{H - T - B}"/>')
    parts.append("</svg>")
    return ui.HTML("".join(parts))


# ---------------------------------------------------------------- About page and simulator helpers

# stage-1 inputs, in plain words (every one is home minus away unless noted)
FEATURES = [
    ("net_edge_dc", "Net rating",
     "Points scored minus points allowed per 100 possessions, with recent games counting more "
     "(each game back counts 3% less)."),
    ("rvor_edge", "Roster strength",
     "Each available player's box-score value above a replacement-level player, weighted by the minutes "
     "he's expected to play. Injuries lower it."),
    ("home_court", "Home court", "1 when the home team is at home, 0 at a neutral site."),
    ("no_fans", "No fans", "1 for games without crowds (the 2020 bubble and most of 2020-21)."),
    ("b2b_diff", "Back-to-back", "1 if the team also played the night before."),
    ("sos_diff", "Strength of schedule", "Average net rating of the opponents a team has faced so far."),
    ("momentum_diff", "Momentum", "Net rating over the last 10 games minus the season net rating."),
    ("eliminated_diff", "Eliminated", "Final 20 games: 1 if the team is out of, or more than 4 games from, the play-in."),
    ("tank_diff", "Tanking", "Final 20 games: 1 for a bottom-five record (draft lottery incentive)."),
    ("race_diff", "Seeding race", "Final 20 games: 1 if within 3 games of a playoff or play-in line."),
    ("secure_diff", "Clinched", "Final 20 games: 1 once a playoff spot is locked up (rest risk)."),
]
STAGE2 = [
    ("my_line", "Base line", "The prediction from the variables above."),
    ("bias_diff", "Vegas gap",
     "How far the base line has been from the Vegas line in each team's games this season, recent games "
     "counting more. If the base line keeps rating a team above Vegas, the team gets marked down."),
]
HOME_COLOR, AWAY_COLOR = "#257de0", "#f47230"   # reference palette slots 1 and 2


def coef_txt(x):
    return f"{x:+.1f}"


def fmt_coef(x):
    return f"{x:+.3f}" if abs(x) < 1 else f"{x:+.2f}"


def histogram_svg(pairs):
    """Grouped histogram of predicted and actual home margins, 4-point bins from -40 to +40."""
    W, H, L, R, T, B = 720, 256, 38, 10, 12, 44
    lo, width, nb = -40, 4, 20
    def counts(vals):
        c = [0] * nb
        for v in vals:
            c[min(nb - 1, max(0, int((v - lo) // width)))] += 1
        return c
    pred, act = counts(p for p, _ in pairs), counts(a for _, a in pairs)
    top = max(pred + act + [1])
    step = next(s for s in (5, 10, 20, 25, 50, 100, 200) if top / s <= 5)
    ymax = step * math.ceil(top / step)
    pw, ph = W - L - R, H - T - B
    bw = pw / nb
    def py(v):
        return T + ph * (1 - v / ymax)
    parts = [f'<svg viewBox="0 0 {W} {H}" class="chart hist" role="img" '
             'aria-label="Histogram of predicted and actual home margins">']
    for v in range(0, ymax + 1, step):
        parts.append(f'<line x1="{L}" x2="{W - R}" y1="{py(v):.1f}" y2="{py(v):.1f}" class="grid"/>'
                     f'<text x="{L - 6}" y="{py(v) + 4:.1f}" class="axis" text-anchor="end">{v}</text>')
    for i in range(nb):
        x0 = L + i * bw
        lo_i = lo + i * width
        rng = (f"{lo_i:+d} to {lo_i + width:+d}" if 0 < i < nb - 1
               else (f"{lo + width:+d} or less" if i == 0 else f"{lo_i:+d} or more"))
        barw = (bw - 6) / 2
        for j, (vals, cls, who) in enumerate(((pred, "h-pred", MODEL), (act, "h-act", "Actual"))):
            v = vals[i]
            if v == 0:
                continue
            x = x0 + 2 + j * (barw + 2)
            parts.append(f'<rect x="{x:.1f}" y="{py(v):.1f}" width="{barw:.1f}" height="{py(0) - py(v):.1f}" '
                         f'rx="2" class="{cls}"><title>{who}: {v} games with a home margin of {rng}</title></rect>')
    for v in range(-40, 41, 10):
        x = L + (v - lo) / (nb * width) * pw
        parts.append(f'<text x="{x:.1f}" y="{H - B + 16}" class="axis" text-anchor="middle">{v:+d}</text>'.replace(">+0<", ">0<"))
    parts.append(f'<text x="{L + pw / 2:.1f}" y="{H - 6}" class="axis-title" text-anchor="middle">'
                 'Home team margin (points)</text></svg>')
    return ui.HTML("".join(parts))


def donut_svg(home, away, p_home):
    """Win probability as a two-slice donut: home in slot-1 blue, away in slot-2 orange."""
    size, r, w = 200, 78, 26
    circ = 2 * math.pi * r
    gap = 2.0
    fav, pf = (home, p_home) if p_home >= 0.5 else (away, 1 - p_home)
    def arc(frac, start, color, label):
        length = max(frac * circ - gap, 0.0)
        return (f'<circle cx="{size / 2}" cy="{size / 2}" r="{r}" fill="none" stroke="{color}" '
                f'stroke-width="{w}" stroke-dasharray="{length:.2f} {circ:.2f}" '
                f'stroke-dashoffset="{-start * circ - gap / 2:.2f}" '
                f'transform="rotate(-90 {size / 2} {size / 2})"><title>{label}</title></circle>')
    return ui.HTML(
        f'<svg viewBox="0 0 {size} {size}" class="donut" role="img" '
        f'aria-label="{home["abbr"]} {p_home:.0%}, {away["abbr"]} {1 - p_home:.0%}">'
        + arc(p_home, 0, HOME_COLOR, f'{home["abbr"]} wins: {p_home:.1%}')
        + arc(1 - p_home, p_home, AWAY_COLOR, f'{away["abbr"]} wins: {1 - p_home:.1%}')
        + f'<text x="{size / 2}" y="{size / 2 - 4}" text-anchor="middle" class="donut-big">{pf:.0%}</text>'
        f'<text x="{size / 2}" y="{size / 2 + 20}" text-anchor="middle" class="donut-sub">{fav["abbr"]} win</text>'
        '</svg>')


def simulate(home, away, neutral, b2b_h, b2b_a, out_h, out_a, coef, nl):
    """Grayson Alpha for any matchup: (home margin, breakdown rows of (label, home, away, points))."""
    fh, fa = home["feat"], away["feat"]
    rv_h, rv_a = roster(home["players"], out_h), roster(away["players"], out_a)
    standings = sum(coef[f"{f}_diff"] * (fh[f] - fa[f]) for f in ("eliminated", "tank", "race", "secure"))
    rows = [
        ("Net rating", f"{fh['net']:+.1f}", f"{fa['net']:+.1f}", coef["net_edge_dc"] * (fh["net"] - fa["net"])),
        ("Roster strength", f"{rv_h:.1f}", f"{rv_a:.1f}", coef["rvor_edge"] * (rv_h - rv_a)),
        ("Home court", "neutral" if neutral else "home", "neutral" if neutral else "away",
         0.0 if neutral else coef["home_court"]),
        ("Back-to-back", "yes" if b2b_h else "no", "yes" if b2b_a else "no", coef["b2b_diff"] * (b2b_h - b2b_a)),
        ("Strength of schedule", f"{fh['sos']:+.1f}", f"{fa['sos']:+.1f}", coef["sos_diff"] * (fh["sos"] - fa["sos"])),
        ("Momentum", f"{fh['momentum']:+.1f}", f"{fa['momentum']:+.1f}",
         coef["momentum_diff"] * (fh["momentum"] - fa["momentum"])),
        ("Late-season standings", "", "", standings),
    ]
    base = sum(r[3] for r in rows)
    c, d = nl["coef"]["my_line"], nl["coef"]["bias_diff"]
    gap = d * (home["bias"] - away["bias"])
    spread = c * base + gap
    rows += [("Base line", "", "", base),
             (f"Scaled by {c:.2f}", "", "", (c - 1) * base),
             ("Vegas gap", f"{home['bias']:+.2f}", f"{away['bias']:+.2f}", gap)]
    return spread, rows


# ---------------------------------------------------------------- layout

app_ui = ui.page_fluid(
    ui.head_content(
        ui.tags.title("Mindlin's Metrics"),
        ui.tags.meta(name="viewport", content="width=device-width, initial-scale=1"),
        # the page is English; without this Chrome guesses (often Hungarian) and offers to translate
        ui.tags.meta(name="google", content="notranslate"),
        ui.include_css(HERE / "www" / "styles.css"),
        ui.include_js(HERE / "www" / "chart.js"),
    ),
    ui.div(ui.div(ui.span("Mindlin's", class_="b1"), ui.span(" Metrics", class_="b2"), class_="brand"),
           class_="topbar"),
    ui.div(*[ui.span(s, class_="sport" + (" active" if s == "NBA" else " soon"),
                     title=None if s == "NBA" else "Coming soon") for s in SPORTS], class_="sportbar"),
    ui.div(ui.output_ui("page_tabs"), class_="wrap"),
    ui.div(ui.output_ui("page"), class_="wrap"),
    ui.div(ui.div(ui.span("Mindlin's", class_="b1"), ui.span(" Metrics", class_="b2"), class_="brand small"),
           ui.output_text("updated", inline=True), class_="footer"),
    class_="app",
    lang="en",
)


def server(input, output, session):
    @reactive.file_reader(DATA / "meta.json", interval_secs=60)
    def meta():
        return json.loads((DATA / "meta.json").read_text(encoding="utf-8"))

    @reactive.file_reader(DATA / "rankings.json", interval_secs=60)
    def rankings():
        return json.loads((DATA / "rankings.json").read_text(encoding="utf-8"))

    @reactive.file_reader(DATA / "teams.json", interval_secs=60)
    def sim_teams():
        return json.loads((DATA / "teams.json").read_text(encoding="utf-8"))

    @reactive.file_reader(DATA / "about.json", interval_secs=60)
    def about():
        return json.loads((DATA / "about.json").read_text(encoding="utf-8"))

    def day_games(d):
        meta()  # re-read when the data refreshes
        path = DATA / "games" / f"{d}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    current_page = reactive.value("games")
    selected = reactive.value(None)
    day = reactive.value(None)

    @reactive.effect
    @reactive.event(input.nav)
    def _nav():
        if input.nav() in ("games", "rankings", "sim", "about"):
            current_page.set(input.nav())

    @reactive.effect
    @reactive.event(input.game_click)
    def _click():
        selected.set(None if selected() == input.game_click() else input.game_click())

    def dates():
        return meta()["dates"]

    def current_day():
        if day() is not None:
            return day()
        today = meta()["today"]
        ds = dates()
        return next((d for d in ds if d >= today), ds[-1])

    @reactive.effect
    @reactive.event(input.shift)
    def _shift():
        d = date.fromisoformat(current_day()) + timedelta(days=int(input.shift()["by"]))
        day.set(d.isoformat())
        selected.set(None)

    @reactive.effect
    @reactive.event(input.pick_day)
    def _pick():
        day.set(input.pick_day())
        selected.set(None)

    @reactive.effect
    @reactive.event(input.calendar)
    def _calendar():
        if input.calendar():
            day.set(input.calendar().isoformat())
            selected.set(None)

    @render.text
    def updated():
        t = datetime.fromisoformat(meta()["updated_at"])
        return f"Updated {t.strftime('%b %d, %I:%M %p').replace(' 0', ' ')} ET"

    @render.ui
    def page_tabs():
        items = []
        for key, label in PAGES:
            if key == "awards":
                items.append(ui.span(label, class_="tab soon", title="Coming soon"))
            else:
                items.append(ui.tags.a(label, class_="tab" + (" active" if current_page() == key else ""),
                                       onclick=f"Shiny.setInputValue('nav', '{key}', {{priority: 'event'}})"))
        return ui.div(*items, class_="tabs")

    @render.ui
    def page():
        return {"games": games_page, "rankings": rankings_page, "sim": sim_page,
                "about": about_page}[current_page()]()

    # ---------------------------------------------------------------- games page
    def games_page():
        d = meta()
        cur = date.fromisoformat(current_day())
        strip = []
        for off in range(-3, 4):
            dd = cur + timedelta(days=off)
            has = dd.isoformat() in set(dates())
            strip.append(ui.tags.a(
                ui.div(dd.strftime("%a").upper(), class_="dow"), ui.div(dd.strftime("%b %d").upper(), class_="dom"),
                class_="day" + (" active" if off == 0 else "") + ("" if has else " empty"),
                onclick=f"Shiny.setInputValue('pick_day', '{dd.isoformat()}', {{priority: 'event'}})"))
        games = sorted(day_games(cur.isoformat()), key=lambda g: g["tip_et"])
        rows = []
        for g in games:
            sel = selected() == g["id"]
            rows.append(game_row(g, d["coef_roster"], sel))
            if sel:
                rows.append(ui.div(ui.output_ui("detail"), class_="detail"))
        body = rows or [ui.div("No games on this date.", class_="empty-note")]
        return ui.TagList(
            ui.div(ui.h1("NBA Scoreboard"),
                   ui.div(
                       ui.tags.a("‹", class_="arrow", onclick="Shiny.setInputValue('shift', {by: -1}, {priority: 'event'})"),
                       *strip,
                       ui.tags.a("›", class_="arrow", onclick="Shiny.setInputValue('shift', {by: 1}, {priority: 'event'})"),
                       ui.div(ui.input_date("calendar", None, value=cur, min=min(dates()), max=max(dates()),
                                            format="M d, yyyy"), class_="cal"),
                       class_="strip"),
                   class_="card"),
            ui.div(ui.div(ui.h2(cur.strftime("%A, %B %d, %Y").replace(" 0", " ")),
                          ui.span(f"Predictions: {MODEL}", class_="muted"), class_="card-head"),
                   *body, class_="card"),
        )

    def sel_game():
        gid = selected()
        return next((g for g in day_games(current_day()) if g["id"] == gid), None)

    @render.ui
    def detail():
        g = sel_game()
        if g is None:
            return None
        def group(side):
            ps = g["players"][side]
            return ui.div(
                ui.div(badge(g[side], "sm"), ui.span(f"{g[side]['city']} {g[side]['name']}", class_="side-name"),
                       class_="side-head"),
                ui.input_checkbox_group(f"out_{side}", "Checked = out",
                                        {str(p["id"]): player_label(p) for p in ps},
                                        selected=[str(p["id"]) for p in ps if p["out"]]),
                class_="side")
        explain = {
            "final": "Final: checked players are the ones who did not play. The line is the last one collected before tip-off.",
            "today": "Today: checked players are listed Out or Doubtful on the latest official injury report.",
            "future": "Upcoming: checked players are listed Out or Doubtful on each team's most recent "
                      "injury report, until this game's own report is out.",
        }[g["category"]]
        return ui.TagList(
            ui.div(group("away"), group("home"), class_="sides"),
            ui.div(ui.div(explain, class_="muted"),
                   ui.input_action_button("reset", "Reset to default", class_="pill small"), class_="detail-foot"),
            ui.output_ui("detail_result"),
        )

    @reactive.effect
    @reactive.event(input.reset)
    def _reset():
        g = sel_game()
        if g:
            for side in ("home", "away"):
                ui.update_checkbox_group(f"out_{side}",
                                         selected=[str(p["id"]) for p in g["players"][side] if p["out"]])

    @render.ui
    def detail_result():
        g = sel_game()
        if g is None:
            return None
        try:
            oh, oa = input.out_home() or (), input.out_away() or ()
        except Exception:  # noqa: BLE001  inputs not created yet
            oh = [str(p["id"]) for p in g["players"]["home"] if p["out"]]
            oa = [str(p["id"]) for p in g["players"]["away"] if p["out"]]
        spread, wp = project(g, meta()["coef_roster"], oh, oa)
        m_spread, m_sd = model_only(g, meta()["coef_roster"], meta()["model"], oh, oa)
        # the spread shown here is the Model alone (no Vegas blend), the same number the chart uses;
        # its change is measured against the Model with the default players out
        dh = [str(p["id"]) for p in g["players"]["home"] if p["out"]]
        da = [str(p["id"]) for p in g["players"]["away"] if p["out"]]
        delta = m_spread - model_only(g, meta()["coef_roster"], meta()["model"], dh, da)[0]
        fav = g["home"] if spread >= 0 else g["away"]
        fav_wp = wp if spread >= 0 else 1 - wp
        actual = None
        if g["category"] == "final" and g["home"].get("score") is not None:
            m = g["home"]["score"] - g["away"]["score"]
            actual = f"Actual: {g['home']['abbr']} {m:+d}"
        return ui.div(
            ui.div(
                ui.div(ui.div(MODEL, class_="label"), ui.div(spread_text(g, m_spread), class_="big")),
                ui.div(ui.div("Win probability", class_="label"), ui.div(f"{fav['abbr']} {fav_wp:.0%}", class_="big")),
                ui.div(ui.div("Change from default", class_="label"),
                       ui.div("none" if abs(delta) < 0.05 else f"{g['home']['abbr']} {delta:+.1f} pts",
                              class_="big")),
                ui.div(ui.div("Vegas", class_="label"), ui.div(vegas_text(g) or "no line", class_="big")),
                *([ui.div(ui.div("Result", class_="label"), ui.div(actual, class_="big"))] if actual else []),
                class_="stats"),
            ui.h3(f"Chance {g['home']['abbr']} covers each spread"),
            cover_chart(g, m_spread, m_sd),
            ui.div(f"Chart uses {MODEL} alone (no Vegas blend), with each team's past-error adjustment. "
                   f"Final margin modeled as normal around it with SD {m_sd:.1f} points "
                   "(the model's out-of-sample error).", class_="muted"),
            class_="result")

    # ---------------------------------------------------------------- rankings page
    rank_sort = reactive.value(("rating", True))   # (column, descending)

    @reactive.effect
    @reactive.event(input.rank_sort)
    def _rank_sort():
        col = input.rank_sort()
        cur, desc = rank_sort()
        # clicking the same column flips the order; a new column starts at its natural order
        rank_sort.set((col, not desc) if col == cur else (col, col not in ("team",)))

    def rankings_page():
        col, desc = rank_sort()

        def win_pct(r):
            w, l = (int(x) for x in r["record"].split("-"))
            return w / (w + l) if w + l else 0.0

        def n_out(r):
            return sum(p["mpg"] for p in r["out"])
        keys = {"rank": lambda r: -r["rank"], "team": lambda r: f"{r['city']} {r['name']}",
                "record": win_pct, "rating": lambda r: r["rating"],
                "healthy": lambda r: r["rating_healthy"], "out": n_out}
        data = sorted(rankings(), key=keys[col], reverse=desc)
        # "#" ranks teams by the sorted column, counted from that column's first-click direction
        # (best rating, most wins, most minutes out first; teams A-Z); ties share a number
        first_desc = col != "team"
        vals = sorted((keys[col](r) for r in data), reverse=first_desc)
        place = {}
        for i, v in enumerate(vals, 1):
            place.setdefault(v, i)

        def out_cell(r):
            if r["report"] is None:
                return ui.tags.td("no report yet", class_="muted")
            if not r["out"]:
                return ui.tags.td("none", class_="muted")
            items = []
            for p in r["out"]:
                items.append(ui.span(
                    ui.span(p["name"], class_="pname"),
                    ui.span(p["status"], class_=f"chip {STATUS_CLASS.get(p['status'], '')}"),
                    ui.span((f"{p['gp']} GP, {p['mpg']:.0f} mpg" if p.get("gp", 0) < 10 else f"{p['mpg']:.0f} mpg")
                            if p["mpg"] else "has not played", class_="muted"),
                    class_="out-item"))
            when = datetime.strptime(r["report"], "%Y-%m-%d %H:%M")
            return ui.tags.td(ui.div(*items, class_="out-list"),
                              ui.div(f"Report {when.strftime('%b %d, %I:%M %p').replace(' 0', ' ')} ET",
                                     class_="muted small"))

        rows = []
        for r in data:
            team = {"abbr": r["abbr"], "id": r["id"]}
            rows.append(ui.tags.tr(
                ui.tags.td(str(place[keys[col](r)]), class_="rank"),
                ui.tags.td(ui.div(badge(team, "sm"), ui.span(ui.span(f"{r['city']} ", class_="city"), r["name"], class_="side-name"),
                                  class_="side-head")),
                ui.tags.td(r["record"], class_="num"),
                ui.tags.td(f"{r['rating']:+.1f}", class_="num strong"),
                ui.tags.td(f"{r['rating_healthy']:+.1f}", class_="num"),
                out_cell(r),
            ))

        def th(key, label):
            arrow = (" \u25BC" if desc else " \u25B2") if key == col else ""
            return ui.tags.th(label + arrow, class_="sortable" + (" sorted" if key == col else ""),
                              title="Sort",
                              onclick=f"Shiny.setInputValue('rank_sort', '{key}', {{priority: 'event'}})")
        return ui.div(
            ui.div(ui.h1("Power Rankings"),
                   ui.p(f"Ranked by {MODEL}'s predicted margin against a league-average team on a neutral "
                        "court, with no rest edge. Rating leaves out everyone listed Out or Doubtful on the "
                        "team's latest injury report; Healthy assumes everyone plays. Click a column to sort.",
                        class_="muted"),
                   class_="card-head col"),
            ui.tags.table(
                ui.tags.thead(ui.tags.tr(th("rank", "#"), th("team", "Team"), th("record", "Record"),
                                         th("rating", "Rating"), th("healthy", "Healthy"),
                                         th("out", "Out / Doubtful"))),
                ui.tags.tbody(*rows), class_="rank-table"),
            class_="card")

    # ---------------------------------------------------------------- about page
    def about_page():
        a = about()
        nl, s1 = a["no_line"], a["stage1"]
        c, d = nl["coef"]["my_line"], nl["coef"]["bias_diff"]
        first, last = s1["seasons"]
        def coef_rows(items, coefs, ses):
            return [ui.tags.tr(ui.tags.td(ui.div(label, class_="strong"), ui.div(desc, class_="muted")),
                               ui.tags.td(fmt_coef(coefs[key]), class_="num"),
                               ui.tags.td(f"{ses[key]:.3f}", class_="num"))
                    for key, label, desc in items]
        head = ui.tags.thead(ui.tags.tr(ui.tags.th("Variable"), ui.tags.th("Coefficient"), ui.tags.th("Std. error")))
        def tile(label, value, sub):
            return ui.div(ui.div(label, class_="label"), ui.div(value, class_="big"), ui.div(sub, class_="sub"),
                          class_="tile")
        n = a["n"]
        return ui.TagList(
            ui.div(
                ui.div(ui.h1(f"About {MODEL}"), class_="card-head col"),
                ui.p(f"{MODEL} predicts each NBA game's final margin: home points minus away points. It is two "
                     "linear regressions stacked together, and every input is something known before tip-off."),
                ui.p(ui.span("1. Base line. ", class_="strong"),
                     f"An ordinary least-squares regression on {s1['n']:,} regular-season games from {first} to "
                     f"{last}, with the inputs below, each measured as home team minus away team. It is refit "
                     "once a season, so this season's games are never used to fit it."),
                ui.p(ui.span("2. Vegas gap. ", class_="strong"),
                     f"{MODEL} = {c:.2f} x base line {'-' if d < 0 else '+'} {abs(d):.2f} x Vegas gap. The gap "
                     "tracks how far the base line has drifted from the betting market on each team this "
                     "season, so a team the base line keeps overrating gets pulled back. Vegas lines are "
                     "inputs to this term only; the prediction itself never copies the line."),
                ui.p(ui.span("Win probability. ", class_="strong"),
                     f"Actual margins scatter around the prediction roughly like a bell curve with a standard "
                     f"deviation of {nl['sd']:.1f} points (the backtest's error), so the chance the home team "
                     f"wins is the share of that curve above zero."),
                class_="card about"),
            ui.div(
                ui.div(ui.h2(f"How it's doing: {a['season']}"), class_="card-head col"),
                ui.div(
                    tile("Standard error", f"{a['rmse']:.1f} pts" if n else "-",
                         f"root-mean-square miss, {n} games"),
                    tile("Average miss", f"{a['mae']:.1f} pts" if n else "-", "mean absolute error"),
                    tile("Winners picked", f"{a['picked_pct']:.1f}%" if n else "-", "favorite won"),
                    tile("Average bias", f"{a['mean_error']:+.1f} pts" if n else "-",
                         "predicted minus actual (home)"),
                    class_="tiles"),
                ui.p(f"Backtest for comparison, out of sample over 2019-20 to 2022-23 (the seasons with "
                     f"historical Vegas lines): standard error {nl['sd']:.1f} pts, average miss "
                     f"{nl['mae']:.1f} pts.", class_="muted"),
                ui.h3("Predicted vs actual margins"),
                ui.div(ui.span(ui.span(class_="sw h-pred"), MODEL + " prediction", class_="key"),
                       ui.span(ui.span(class_="sw h-act"), "Actual result", class_="key"), class_="legend"),
                histogram_svg(a["pairs"]),
                ui.p("Predictions bunch closer to zero than results do: the model predicts the average outcome, "
                     "and single games add a lot of noise on top. Past games use the players who actually "
                     "played. Vegas lines have been collected since Dec 15, 2026, so the Vegas gap is zero "
                     f"for earlier games this season ({a['n_with_line']} finished games have a line so far).",
                     class_="muted"),
                class_="card about"),
            ui.div(
                ui.div(ui.h2("The variables"), class_="card-head col"),
                ui.p(f"Base line inputs, home minus away. A coefficient is the points of margin per unit: "
                     f"for example {coef_txt(s1['coef']['home_court'])} points for playing at home.",
                     class_="muted"),
                ui.tags.table(head, ui.tags.tbody(*coef_rows(FEATURES, s1["coef"], s1["se"])), class_="vars"),
                ui.h3(f"{MODEL} = base line, adjusted"),
                ui.tags.table(head, ui.tags.tbody(*coef_rows(STAGE2, nl["coef"], nl["se"])), class_="vars"),
                class_="card about"),
        )

    # ---------------------------------------------------------------- game simulator
    sim_reset = reactive.value(0)

    def team_choices():
        t = sim_teams()
        return {tid: f"{x['city']} {x['name']}" for tid, x in sorted(t.items(), key=lambda kv: kv[1]["city"])}

    def sim_page():
        rk = rankings()
        top = sorted(rk, key=lambda r: r["rank"])
        choices = team_choices()
        return ui.TagList(
            ui.div(
                ui.div(ui.h1("Game Simulator"),
                       ui.p(f"Pick any two teams, choose who is home, and mark players out. {MODEL} uses each "
                            "team's current ratings; players listed Out or Doubtful on the latest injury report "
                            "start out checked.", class_="muted"),
                       class_="card-head col"),
                ui.div(
                    ui.input_select("sim_away", "Away team", choices, selected=str(top[1]["id"])),
                    ui.tags.button("Swap", class_="pill small swap",
                                   onclick="Shiny.setInputValue('sim_swap', Date.now(), {priority: 'event'})"),
                    ui.input_select("sim_home", "Home team", choices, selected=str(top[0]["id"])),
                    class_="sim-pick"),
                ui.div(ui.input_checkbox("sim_neutral", "Neutral court"),
                       ui.input_checkbox("sim_b2b_away", "Away team on a back-to-back"),
                       ui.input_checkbox("sim_b2b_home", "Home team on a back-to-back"),
                       class_="sim-opts"),
                ui.output_ui("sim_result"),
                class_="card"),
            ui.div(ui.div(ui.h2("Players"), ui.tags.button(
                       "Reset to injury report", class_="pill small",
                       onclick="Shiny.setInputValue('sim_reset', Date.now(), {priority: 'event'})"),
                       class_="card-head"),
                   ui.output_ui("sim_rosters"), class_="card"),
            ui.div(ui.div(ui.h2("Team comparison"), class_="card-head"),
                   ui.output_ui("sim_compare"), class_="card"),
        )

    @reactive.effect
    @reactive.event(input.sim_swap)
    def _swap():
        h, a = input.sim_home(), input.sim_away()
        ui.update_select("sim_home", selected=a)
        ui.update_select("sim_away", selected=h)

    @reactive.effect
    @reactive.event(input.sim_reset)
    def _sim_reset():
        sim_reset.set(sim_reset() + 1)

    @render.ui
    def sim_rosters():
        sim_reset()
        t = sim_teams()
        def group(side, tid):
            team = t[tid]
            ps = sorted(team["players"], key=lambda p: (not p.get("recent", True), -p["mpg"]))
            return ui.div(
                ui.div(badge(team, "sm"), ui.span(f"{team['city']} {team['name']}", class_="side-name"),
                       ui.span(f"({side})", class_="muted"), class_="side-head"),
                ui.input_checkbox_group(f"sim_out_{side}", "Checked = out",
                                        {str(p["id"]): player_label(p) for p in ps},
                                        selected=[str(p["id"]) for p in ps if p["out"]]),
                class_="side")
        return ui.div(group("away", input.sim_away()), group("home", input.sim_home()), class_="sides")

    def sim_inputs():
        t = sim_teams()
        home, away = t[input.sim_home()], t[input.sim_away()]
        try:
            oh, oa = input.sim_out_home(), input.sim_out_away()
        except Exception:  # noqa: BLE001  roster checkboxes not created yet
            oh = oa = None
        if oh is None or oa is None:
            oh = [str(p["id"]) for p in home["players"] if p["out"]]
            oa = [str(p["id"]) for p in away["players"] if p["out"]]
        return home, away, set(oh), set(oa)

    @render.ui
    def sim_result():
        home, away, oh, oa = sim_inputs()
        if home["id"] == away["id"]:
            return ui.div("Pick two different teams.", class_="empty-note")
        m = meta()["model"]
        spread, rows = simulate(home, away, input.sim_neutral(), int(input.sim_b2b_home()),
                                int(input.sim_b2b_away()), oh, oa, m["stage1"], m["no_line"])
        p_home = ncdf(spread / m["no_line"]["sd"])
        g = {"home": home, "away": away}
        def pts(v):
            return "" if abs(v) < 0.005 else f"{v:+.1f}"
        table = ui.tags.table(
            ui.tags.thead(ui.tags.tr(ui.tags.th("Factor"), ui.tags.th(home["abbr"]), ui.tags.th(away["abbr"]),
                                     ui.tags.th(f"Points to {home['abbr']}"))),
            ui.tags.tbody(*[ui.tags.tr(ui.tags.td(lbl), ui.tags.td(hv, class_="num"), ui.tags.td(av, class_="num"),
                                       ui.tags.td(pts(v), class_="num"),
                                       class_="subtotal" if lbl == "Base line" else None)
                            for lbl, hv, av, v in rows]),
            ui.tags.tfoot(ui.tags.tr(ui.tags.td(MODEL), ui.tags.td(""), ui.tags.td(""),
                                     ui.tags.td(f"{spread:+.1f}", class_="num"))),
            class_="breakdown")
        return ui.div(
            ui.div(
                ui.div(ui.div(MODEL, class_="label"), ui.div(spread_text(g, spread), class_="big xl"),
                       ui.div(f"Home margin {spread:+.1f}, standard error {m['no_line']['sd']:.1f} pts", class_="sub"),
                       class_="sim-spread"),
                ui.div(donut_svg(home, away, p_home),
                       ui.div(ui.span(ui.span(class_="sw", style=f"background:{AWAY_COLOR}"), badge(away, "sm"),
                                      f"{away['abbr']} {1 - p_home:.0%}", class_="key"),
                              ui.span(ui.span(class_="sw", style=f"background:{HOME_COLOR}"), badge(home, "sm"),
                                      f"{home['abbr']} {p_home:.0%}", class_="key"),
                              class_="legend"),
                       class_="sim-donut"),
                class_="sim-top"),
            ui.h3("Where the spread comes from"),
            table,
            class_="sim-result")

    @render.ui
    def sim_compare():
        t = sim_teams()
        home, away, oh, oa = sim_inputs()
        rk = {r["id"]: r for r in rankings()}
        all_t = list(t.values())
        def wpct(rec):
            return rec[0] / max(1, rec[0] + rec[1])
        STATS = [  # label, value function, format, higher is better (None = no better side)
            ("Record", lambda x: wpct(x["record"]), lambda x: f"{x['record'][0]}-{x['record'][1]}", True),
            ("Home record", lambda x: wpct(x["home"]), lambda x: f"{x['home'][0]}-{x['home'][1]}", True),
            ("Away record", lambda x: wpct(x["away"]), lambda x: f"{x['away'][0]}-{x['away'][1]}", True),
            (f"{MODEL} rating", lambda x: rk[x["id"]]["rating"], lambda x: f"{rk[x['id']]['rating']:+.1f}", True),
            ("Offensive rating", lambda x: x["stats"]["off"], lambda x: f"{x['stats']['off']:.1f}", True),
            ("Defensive rating", lambda x: x["stats"]["def"], lambda x: f"{x['stats']['def']:.1f}", False),
            ("Net rating", lambda x: x["feat"]["net"], lambda x: f"{x['feat']['net']:+.1f}", True),
            ("Effective FG%", lambda x: x["stats"]["efg"], lambda x: f"{x['stats']['efg']:.1f}", True),
            ("Opponent eFG%", lambda x: x["stats"]["d_efg"], lambda x: f"{x['stats']['d_efg']:.1f}", False),
            ("Turnover rate", lambda x: x["stats"]["tov"], lambda x: f"{x['stats']['tov']:.1f}", False),
            ("Forced turnover rate", lambda x: x["stats"]["d_tov"], lambda x: f"{x['stats']['d_tov']:.1f}", True),
            ("Offensive rebound %", lambda x: x["stats"]["orb"], lambda x: f"{x['stats']['orb']:.1f}", True),
            ("Opponent off. rebound %", lambda x: x["stats"]["d_orb"], lambda x: f"{x['stats']['d_orb']:.1f}", False),
            ("Free throws per FGA", lambda x: x["stats"]["ftr"], lambda x: f"{x['stats']['ftr']:.1f}", True),
            ("Opponent FT per FGA", lambda x: x["stats"]["d_ftr"], lambda x: f"{x['stats']['d_ftr']:.1f}", False),
            ("Strength of schedule", lambda x: x["feat"]["sos"], lambda x: f"{x['feat']['sos']:+.1f}", None),
            ("Momentum", lambda x: x["feat"]["momentum"], lambda x: f"{x['feat']['momentum']:+.1f}", True),
        ]
        def ordinal(n):
            return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"
        rows = []
        for label, val, fmt, high in STATS:
            vals = sorted((val(x) for x in all_t), reverse=high is not False)
            def cell(x, other):
                v = val(x)
                better = high is not None and v != val(other) and ((v > val(other)) == bool(high))
                return ui.tags.td(ui.span(fmt(x), class_="strong" if better else None),
                                  ui.span(ordinal(vals.index(v) + 1), class_="muted rank-of"), class_="num")
            rows.append(ui.tags.tr(cell(away, home), ui.tags.td(label, class_="stat-name"), cell(home, away)))
        rv_h, rv_a = roster(home["players"], oh), roster(away["players"], oa)
        rows.append(ui.tags.tr(ui.tags.td(f"{rv_a:.1f}", class_="num"),
                               ui.tags.td("Roster strength, players available", class_="stat-name"),
                               ui.tags.td(f"{rv_h:.1f}", class_="num")))
        return ui.TagList(
            ui.tags.table(
                ui.tags.thead(ui.tags.tr(ui.tags.th(ui.div(badge(away, "sm"), away["abbr"], class_="th-team")),
                                         ui.tags.th(""),
                                         ui.tags.th(ui.div(badge(home, "sm"), home["abbr"], class_="th-team")))),
                ui.tags.tbody(*rows), class_="compare"),
            ui.p("Ratings are per 100 possessions with recent games weighted more; rank among 30 teams is in grey, "
                 "and the better side of each row is bold.", class_="muted"))

app = App(app_ui, server)
