"""The NFL tab: Game Slate, Team Rankings, Player Rankings, Award Leaders, Game Simulator, Historical Comparison and About, in the NBA tab's style.

Reads app/data/nfl/*.json, written by nfl/site.py (awards: nfl/awards.py). LAMAR's margin is a regression; its win
probability blends a logistic regression with a drive-by-drive simulation whose margins are
recentred on the regression's margin (exponential tilting keeps every margin a whole number, so
the 3s and 7s football is built on stay in place). The Game Simulator does that recentring here,
on simulated margins stored for every home/away pairing.
"""
import json
import math
from datetime import datetime
from pathlib import Path

from shiny import reactive, render, ui

import history_view
import nfl_players
import team_seasons

DATA = Path(__file__).parent / "data" / "nfl"
MODEL = "LAMAR"
PAGES = [("games", "Game Slate"), ("rankings", "Team Rankings"), ("players", "Player Rankings"),
         ("awards", "Award Leaders"), ("sim", "Game Simulator"), ("history", "Historical Comparison"), ("about", "About")]
RANK_VIEWS = [("ratings", "Power ratings"), ("clutch", "Clutch")]
ROUND_NAMES = {"WC": "Wild Card", "DIV": "Divisional", "CON": "Conference", "SB": "Super Bowl"}
REST = {"7": "Normal week (7 days)", "4": "Short week (Thursday, 4 days)", "6": "Monday night last week (6 days)",
        "10": "Extra rest (10 days)", "14": "Off a bye (14 days)"}
QB_FEATS = {"qb_diff": "qb_talent", "qb_yoe_diff": "qb_yoe", "qb_change_diff": "qb_vs_team"}
FEATURES = {
    "off_diff": ("Offense", "Opponent-adjusted EPA per play on offense, an Elo-style rating that moves after every "
                 "game (passing counts 58%, rushing 42%; garbage time counts a quarter)."),
    "def_diff": ("Defense", "The same for EPA per play allowed. A lower rating is a better defense, so the "
                 "coefficient is negative."),
    "mkt_diff": ("Earlier Vegas lines", "How the closing spreads of games already played have rated each team, with "
                 "opponents accounted for and recent weeks counting most. The line on the game itself is never used."),
    "succ_diff": ("Success rate", "Share of plays that gain enough to stay on schedule, offense against defense, "
                  "opponent-adjusted. Steadier than EPA, which big plays and turnovers swing."),
    "st_diff": ("Special teams", "EPA per game on kicks, punts and returns, opponent-adjusted."),
    "qb_diff": ("QB talent", "The starter's EPA per dropback, this season blended with his past seasons and "
                "shrunk toward a replacement-level QB when the sample is small."),
    "qb_yoe_diff": ("QB experience", "Years in the league (capped at 10)."),
    "qb_change_diff": ("QB change", "The starter's talent minus the team's usual starter: positive when a "
                       "better QB returns, negative when a backup plays."),
    "rest_diff": ("Rest days", "Days since the last game (capped at 14)."),
    "short_diff": ("Short week", "1 on 5 or fewer days of rest (Thursday games)."),
    "bye_diff": ("Off a bye", "1 with 12 or more days of rest."),
    "home": ("Home field", "1 at home, 0 at a neutral site (London, Germany, the Super Bowl)."),
    "playoff": ("Playoff game", "1 in the playoffs, where the home team is the higher seed."),
}
HEADSHOT = "https://static.www.nfl.com/image/"
_OFF = [("epa_play", "EPA/play", "+3", "EPA per play: dropbacks, carries and targets"),
        ("epa", "EPA", "+1", "Total EPA: points added passing, rushing and receiving"),
        ("yards", "YDS", "0", "Quarterbacks: passing + rushing yards. Everyone else: rushing + receiving yards"),
        ("all_tds", "TD", "0", "Quarterbacks: passing + rushing + receiving touchdowns. Everyone else: rushing, receiving and return touchdowns"),
        ("turnovers", "TO", "0", "Interceptions thrown + fumbles lost")]
_DEF = [("def_sacks", "SACK", "1", "Sacks"), ("def_interceptions", "INT", "0", "Interceptions"),
        ("def_pass_defended", "PD", "0", "Passes defended"), ("def_fumbles_forced", "FF", "0", "Forced fumbles"),
        ("tackles", "TKL", "0", "Tackles, solo + assisted"), ("def_tds", "TD", "0", "Defensive touchdowns"),
        ("def_epa", "Team D", "+3", "Team EPA per play allowed (negative is better)")]
AWARDS = [("mvp", "Most Valuable Player", _OFF, "Regulars at QB, RB, WR and TE."),
          ("opoy", "Offensive Player of the Year", _OFF, "Same as MVP."),
          ("dpoy", "Defensive Player of the Year", [*_DEF, ("all_pro", "All-Pro", "1", "All-Pro teams in the three seasons before (second team counts half)")], "Defenders who have played 60% of their team's games, with regular production."),
          ("oroy", "Offensive Rookie of the Year", _OFF, "Rookies at QB, RB, WR and TE with 5+ plays per team game."),
          ("droy", "Defensive Rookie of the Year", _DEF, "Rookie defenders who have played half their team's games.")]
AWARD_ASC = {"rank", "turnovers", "def_epa"}     # columns whose first click sorts low to high
STAGE2_TXT = {
    "div_base": ("Divisional game", "The margin times 1 for teams in the same division."),
    "bias_diff": ("Vegas gap", "How far the regression has run above the Vegas line in each team's games this "
                  "season, recent games counting more. A team the model keeps rating above Vegas gets marked "
                  "down."),
}
POS = {"WR": "wide receiver", "TE": "tight end", "RB": "running back", "RUSH": "pass rusher",
       "OL": "offensive line", "LB": "linebacker", "DB": "defensive back"}


# ---------------------------------------------------------------- helpers

def ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def badge(team, size="md"):
    """The team's logo (ESPN's image server); a colored badge shows if it fails to load."""
    fallback = ui.span(team["abbr"], class_=f"badge badge-{size}", style=f"background:{team.get('color', '#334')}")
    if not team.get("logo"):
        return fallback
    img = ui.tags.img(src=team["logo"], alt=team["abbr"], class_=f"logo logo-{size}", loading="lazy",
                      onerror="this.nextElementSibling.hidden=false;this.remove()")
    fallback.attrs["hidden"] = ""
    return ui.span(img, fallback, class_="logo-wrap")


def spread_text(home, away, margin):
    if abs(margin) < 0.25:
        return "Pick'em"
    fav = home if margin > 0 else away
    return f"{fav['abbr']} -{abs(margin):.1f}"


def vegas_text(home, away, v):
    if v is None:
        return None
    if v == 0:
        return "Pick'em"
    return f"{(home if v > 0 else away)['abbr']} -{abs(v):g}"


def time_text(g):
    if g["final"]:
        return "Final" + (" (tie)" if g["home"]["score"] == g["away"]["score"] else "")
    t = datetime.strptime(g["time"], "%H:%M")
    return t.strftime("%I:%M %p").lstrip("0") + " ET"


def week_label(week, gtype):
    return ROUND_NAMES.get(gtype, f"Week {week}")


def _rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def colors(home, away):
    """Each team's color; when the two are hard to tell apart the away color is lightened."""
    hc, ac = home.get("color") or "#257de0", away.get("color") or "#f47230"
    if math.dist(_rgb(hc), _rgb(ac)) < 110:
        ac2 = away.get("color2") or ""
        if ac2.startswith("#") and math.dist(_rgb(hc), _rgb(ac2)) >= 110 and sum(_rgb(ac2)) < 640:   # white wouldn't show
            ac = ac2
        else:
            ac = "#" + "".join(f"{round(v + (255 - v) * 0.55):02x}" for v in _rgb(ac))
    return hc, ac


def tilt(lo, counts, target):
    """Reweight simulated margins by exp(lam * margin) so their mean is target; returns probabilities."""
    ms = [lo + i for i in range(len(counts))]
    tot = sum(counts)
    mu = sum(m * c for m, c in zip(ms, counts)) / tot
    lam = 0.0
    w = [c / tot for c in counts]
    for _ in range(60):
        e = [c * math.exp(lam * (m - mu)) for m, c in zip(ms, counts)]
        s = sum(e)
        w = [v / s for v in e]
        mean = sum(m * p for m, p in zip(ms, w))
        var = sum((m - mean) ** 2 * p for m, p in zip(ms, w))
        if abs(mean - target) < 1e-4 or var <= 0:
            break
        lam += max(-0.05, min(0.05, (target - mean) / var))
    return w


def dist_probs(dist):
    return {dist["lo"] + i: p for i, p in enumerate(dist["p"])}


def win_prob(pm):
    return sum(p for m, p in pm.items() if m > 0) + 0.5 * pm.get(0, 0.0)


def dist_svg(home, away, pm, spread, vegas=None, result=None, model=MODEL):
    """Probability of each final margin, from the drive simulation, in the teams' colors."""
    W, H, L, R, T, B = 760, 300, 44, 12, 54, 46
    lim = 35
    hc, ac = colors(home, away)
    top = max(max(pm.values()), 0.01)
    step = 0.02 if top <= 0.1 else 0.05
    ymax = step * math.ceil(top / step + 0.15)
    pw, ph = W - L - R, H - T - B
    bw = pw / (2 * lim + 1)

    def px(m):
        return L + (m + lim + 0.5) * bw

    def py(p):
        return T + ph * (1 - p / ymax)
    parts = [f'<svg viewBox="0 0 {W} {H}" class="chart nfl-dist" role="img" '
             f'aria-label="Probability of each final margin, {away["abbr"]} at {home["abbr"]}">']
    v = 0.0
    while v <= ymax + 1e-9:
        parts.append(f'<line x1="{L}" x2="{W - R}" y1="{py(v):.1f}" y2="{py(v):.1f}" class="grid"/>'
                     f'<text x="{L - 6}" y="{py(v) + 4:.1f}" class="axis" text-anchor="end">{v:.0%}</text>')
        v += step
    for m in range(-lim, lim + 1):
        p = pm.get(m, 0.0)
        if m == -lim:
            p = sum(q for k, q in pm.items() if k <= -lim)
        if m == lim:
            p = sum(q for k, q in pm.items() if k >= lim)
        if p <= 0:
            continue
        who = (f"{home['abbr']} by {m}" if m > 0 else f"{away['abbr']} by {-m}" if m < 0 else "Tie")
        if abs(m) == lim:
            who += " or more"
        col = hc if m > 0 else ac if m < 0 else "#9aa3b5"
        parts.append(f'<rect x="{px(m) - bw / 2 + 0.8:.1f}" y="{py(p):.1f}" width="{bw - 1.6:.1f}" '
                     f'height="{py(0) - py(p):.1f}" rx="1.5" fill="{col}" class="dbar">'
                     f'<title>{who}: {p:.1%}</title></rect>')
        if abs(m) in (3, 7) and p >= 0.03:
            parts.append(f'<text x="{px(m):.1f}" y="{py(p) - 4:.1f}" class="axis key-n" text-anchor="middle">'
                         f'{p:.0%}</text>')
    for m in range(-35, 36, 7):
        if abs(m) == 28:      # would run into the end labels
            continue
        lbl = "Tie" if m == 0 else f"{(home if m > 0 else away)['abbr']} by {abs(m)}"
        anchor = "start" if m == -35 else "end" if m == 35 else "middle"
        x = px(m) - bw / 2 if m == -35 else px(m) + bw / 2 if m == 35 else px(m)
        parts.append(f'<text x="{x:.1f}" y="{H - B + 16}" class="axis axis-x{" axis-alt" if abs(m) in (7, 21) else ""}" text-anchor="{anchor}">{lbl}</text>')
    parts.append(f'<text x="{L + pw / 2:.1f}" y="{H - 6}" class="axis-title" text-anchor="middle">'
                 'Final margin (points)</text>')

    lines = [(spread, "fair", f"{model}: {spread_text(home, away, spread)}")]
    if vegas is not None:
        lines.append((vegas, "vegas", f"Vegas: {vegas_text(home, away, vegas)}"))
    if result is not None:
        won = home if result > 0 else away
        lines.append((result, "result", "Result: tie" if result == 0 else f"Result: {won['abbr']} by {abs(result)}"))
    for row, (m, cls, label) in enumerate(lines):   # one label per row, so they never overlap
        m = max(-lim, min(lim, m))
        x = px(m)
        y = 13 + row * 14
        anchor, tx = ("end", x - 4) if x > L + pw * 0.6 else ("start", x + 4)
        parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T - 4}" y2="{H - B}" class="{cls}"/>'
                     f'<text x="{tx:.1f}" y="{y}" text-anchor="{anchor}" class="mark {cls}-t">{label}</text>')
    parts.append("</svg>")
    return ui.HTML("".join(parts))


def cover_chart(home, pm, spread, vegas=None, model=MODEL):
    """Probability the home team covers each line from +30 to -30 (the NBA tab's chart and cursor)."""
    W, H, L, R, T, B = 640, 282, 48, 16, 36, 36
    xs = [x / 2 for x in range(60, -61, -1)]

    def px(line):
        return L + (30 - line) / 60 * (W - L - R)

    def py(p):
        return T + (1 - p) * (H - T - B)
    probs = [sum(p for m, p in pm.items() if m + x > 0) for x in xs]
    path = " ".join(f"{'M' if i == 0 else 'L'}{px(x):.1f},{py(p):.1f}" for i, (x, p) in enumerate(zip(xs, probs)))
    abbr = home["abbr"]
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
    parts.append(f'<text x="{(L + W - R) / 2}" y="{H - 4}" class="axis-title" text-anchor="middle">{abbr} spread</text>')
    marks = []   # one label row each above the plot, so they never overlap
    fair = -spread
    if -30 <= fair <= 30:
        marks.append((fair, "fair", "mark", f"{model} {fair:+.1f}"))
    if vegas is not None and -30 <= -vegas <= 30:
        pv = sum(p for m, p in pm.items() if m - vegas > 0)
        marks.append((-vegas, "vegas", "mark vegas-t", f"Vegas {-vegas:+g}: {pv:.0%}"))
    for row, (line, cls, tcls, label) in enumerate(marks):
        x, y = px(line), 13 + row * 14
        anchor, tx = ("end", x - 4) if x > L + (W - L - R) * 0.6 else ("start", x + 4)
        parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T - 4}" y2="{H - B}" class="{cls}"/>'
                     f'<text x="{tx:.1f}" y="{y}" text-anchor="{anchor}" class="{tcls}">{label}</text>')
    parts.append(f'<path d="{path}" class="curve"/>')
    parts.append('<g class="cursor" style="display:none">'
                 f'<line class="cur-h" x1="{L}" x2="{L}" y1="0" y2="0"/>'
                 f'<line class="cur-v" x1="0" x2="0" y1="{T}" y2="{H - B}"/>'
                 '<circle class="cur-dot" r="4.5" cx="0" cy="0"/>'
                 '<rect class="cur-box" rx="4" x="0" y="0" width="0" height="22"/>'
                 '<text class="cur-text" x="0" y="0"></text></g>'
                 f'<rect class="cur-hit" x="{L}" y="{T}" width="{W - L - R}" height="{H - T - B}"/>')
    parts.append("</svg>")
    return ui.HTML("".join(parts))


def donut_svg(home, away, p_home):
    hc, ac = colors(home, away)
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
        + arc(p_home, 0, hc, f'{home["abbr"]} wins: {p_home:.1%}')
        + arc(1 - p_home, p_home, ac, f'{away["abbr"]} wins: {1 - p_home:.1%}')
        + f'<text x="{size / 2}" y="{size / 2 - 4}" text-anchor="middle" class="donut-big">{pf:.0%}</text>'
        f'<text x="{size / 2}" y="{size / 2 + 20}" text-anchor="middle" class="donut-sub">{fav["abbr"]} win</text>'
        '</svg>')


def error_hist_svg(pairs, sd):
    """Histogram of actual minus predicted home margins (3-point bins), with the bell curve of SD sd."""
    W, H, L, R, T, B = 720, 256, 38, 10, 14, 44
    lo, width, nb = -45, 3, 30
    errs = [act - pred for pred, act in pairs]
    c = [0] * nb
    for e in errs:
        c[min(nb - 1, max(0, int((e - lo) // width)))] += 1
    n = len(errs)

    def curve(x):
        return n * width * math.exp(-0.5 * (x / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
    top = max(c + [curve(0), 1])
    step = next(s for s in (2, 5, 10, 20, 25, 50, 100) if top / s <= 5)
    ymax = step * math.ceil(top / step)
    pw, ph = W - L - R, H - T - B
    bw = pw / nb

    def px(v):
        return L + (v - lo) / (nb * width) * pw

    def py(v):
        return T + ph * (1 - v / ymax)
    parts = [f'<svg viewBox="0 0 {W} {H}" class="chart hist" role="img" '
             'aria-label="Histogram of actual minus predicted home margins">']
    for v in range(0, ymax + 1, step):
        parts.append(f'<line x1="{L}" x2="{W - R}" y1="{py(v):.1f}" y2="{py(v):.1f}" class="grid"/>'
                     f'<text x="{L - 6}" y="{py(v) + 4:.1f}" class="axis" text-anchor="end">{v}</text>')
    for i, v in enumerate(c):
        if v:
            lo_i = lo + i * width
            parts.append(f'<rect x="{L + i * bw + 1:.1f}" y="{py(v):.1f}" width="{bw - 2:.1f}" '
                         f'height="{py(0) - py(v):.1f}" rx="2" class="h-pred"><title>{v} games where the home team '
                         f'did {lo_i:+d} to {lo_i + width:+d} points vs. the prediction</title></rect>')
    pts = " ".join(f"{px(x):.1f},{py(curve(x)):.1f}" for x in [lo + i * 0.5 for i in range(int(nb * width / 0.5) + 1)])
    parts.append(f'<polyline points="{pts}" class="h-curve" fill="none"/>')
    for v in range(-45, 46, 15):
        parts.append(f'<text x="{px(v):.1f}" y="{H - B + 16}" class="axis" text-anchor="middle">'
                     f'{"0" if v == 0 else f"{v:+d}"}</text>')
    parts.append(f'<text x="{L + pw / 2:.1f}" y="{H - 6}" class="axis-title" text-anchor="middle">'
                 'Actual minus predicted home margin (points)</text></svg>')
    return ui.HTML("".join(parts))


def injury_label(f):
    """out_WR1_diff -> ('Top wide receiver out', ...)"""
    if f == "back_all_diff":
        return "Starters returning", ("Starters back after missing games, each weighted by the share of the "
                                      "team's rating built in games he missed while on the team.")
    if f == "new_all_diff":
        return "New starters", ("Starters new to the team (rookies, signings, trades), each weighted by the "
                                "share of the team's rating built before his first game for it.")
    core = f.removesuffix("_diff")
    kind, _, rest = core.partition("_")
    pos = rest.rstrip("0123456789").rstrip("_")
    tier = rest[len(pos):].lstrip("_")
    name = POS.get(pos, pos)
    rank = {"1": "Top ", "2": "Second-tier ", "3": "Third-tier "}.get(tier, "")
    if kind == "out":
        return f"{rank}{name} out".capitalize(), (f"Number of expected starters at {name} ranked in the league's "
                                                  f"tier {tier} by snap-weighted value who miss the game, each weighted "
                                                  f"by the share of the team's rating built in games he played." if tier
                                                  else f"Expected {name} starters who miss the game, each weighted by "
                                                  f"the share of the team's rating built in games he played.")
    return f"{rank}{name} returning".capitalize(), (f"{name.capitalize()} starters who play, each weighted by the "
                                                    f"share of the team's rating built in games he missed.")


def injury_side(team, players):
    """One team's expected starters who are out, questionable, returning or new (upcoming games)."""
    rows = []
    for p in players:
        st = p.get("status") or ""
        if p["kind"] == "back":
            chip = ui.span("Returning", class_="chip available")
        elif p["kind"] == "new":
            chip = ui.span("New starter", class_="chip new", title="Joined the team or became a starter recently: "
                           "most of the team's rating was built before his first game for it")
        elif st == "Injured reserve":
            chip = ui.span("IR", class_="chip out")
        elif "last week" in st:
            chip = ui.span("Out (carried)", class_="chip doubtful", title="Missed the last game while listed Out; "
                           "this week's report isn't out yet")
        else:
            chip = ui.span(st, class_=f"chip {st.lower()}")
        worth = (("≈0 pts" if abs(p["worth"]) < 0.05 else f"{p['worth']:+.1f} pts") if p.get("worth") is not None else
                 "counts as playing" if p["kind"] == "questionable" else "")
        detail = ", ".join(x for x in (p["role"], p.get("injury")) if x)
        if p.get("weight") is not None and p["weight"] < 0.95:
            detail += f" · counts {p['weight']:.0%}"
        rows.append(ui.div(ui.span(p["name"], class_="pname"), ui.span(p.get("pos") or "", class_="muted"), chip,
                           ui.span(f"{detail}{' · ' + worth if worth else ''}", class_="muted"), class_="plabel inj-row"))
    return ui.div(ui.div(badge(team, "sm"), ui.span(f"{team['city']} {team['name']}", class_="side-name"),
                         class_="side-head"),
                  *(rows or [ui.div("No expected starters out.", class_="muted")]), class_="side")


def injured_cell(players):
    """Team Rankings, every sport: the injured, best first, with the points each adds back to his team's rating when he returns."""
    def points(v):
        return "0.0" if abs(v) < 0.05 else f"{v:+.1f}"
    if not players:
        return ui.tags.td("none", class_="muted")
    return ui.tags.td(ui.div(*[
        ui.span(ui.span(p["name"], ui.span(f" {p['pos']}", class_="muted") if p.get("pos") else None,
                        ui.span({"Questionable": " (Q)", "Unlisted": f" (missed {p.get('missed')})"}.get(p["status"]), class_="muted")),
                ui.span(points(p["back"]), class_="addback" + (" down" if p["back"] <= -0.05 else "")) if p.get("back") is not None else None,
                class_="out-item", title=" · ".join(x for x in (p["status"], p.get("injury") or p.get("part")) if x))
        for p in sorted(players, key=lambda p: -(p.get("back") or 0.0))], class_="out-list"))


def lamar(home, away, neutral, playoff, rest_h, rest_a, meta):
    """LAMAR's margin and logistic win probability for a hypothetical game (no injuries beyond the QB)."""
    c1, c2, cl = meta["coefs"]["stage1"], meta["coefs"]["stage2"], meta["coefs"]["logit"]
    w = meta["pass_weight"]

    def g(t, k):
        v = t.get(k)
        return 0.0 if v is None else v
    x = {"off_diff": w * (g(home, "off_pass") - g(away, "off_pass")) + (1 - w) * (g(home, "off_run") - g(away, "off_run")),
         "def_diff": w * (g(home, "def_pass") - g(away, "def_pass")) + (1 - w) * (g(home, "def_run") - g(away, "def_run")),
         **{f: g(home, col) - g(away, col) for f, col in QB_FEATS.items()},
         **{f"{k}_diff": g(home, k) - g(away, k) for k in ("mkt", "succ", "st")},
         "rest_diff": min(rest_h, 14) - min(rest_a, 14), "short_diff": int(rest_h <= 5) - int(rest_a <= 5),
         "bye_diff": int(rest_h >= 12) - int(rest_a >= 12), "home": 0 if neutral else 1, "playoff": int(playoff)}
    base = sum(c1.get(f, 0.0) * v for f, v in x.items())
    div = int(home["division"] == away["division"])
    x["div_base"] = div * base
    x["bias_diff"] = g(home, "bias") - g(away, "bias")
    final = c2["base"] * base + c2["div_base"] * x["div_base"] + c2["bias_diff"] * x["bias_diff"]
    z = sum(cl.get(f, 0.0) * v for f, v in x.items())
    rows = [("Offense", c2["base"] * c1["off_diff"] * x["off_diff"]),
            ("Defense", c2["base"] * c1["def_diff"] * x["def_diff"]),
            ("Success rate and special teams", c2["base"] * sum(c1.get(f, 0.0) * x[f] for f in ("succ_diff", "st_diff"))),
            ("Earlier Vegas lines", c2["base"] * c1.get("mkt_diff", 0.0) * x["mkt_diff"]),
            ("Quarterback", c2["base"] * sum(c1[f] * x[f] for f in QB_FEATS)),
            ("Rest", c2["base"] * sum(c1[f] * x[f] for f in ("rest_diff", "short_diff", "bye_diff"))),
            ("Home field", c2["base"] * c1["home"] * x["home"]),
            ("Playoff game", c2["base"] * c1["playoff"] * x["playoff"]),
            ("Divisional game", c2["div_base"] * x["div_base"]),
            ("Vegas gap", c2["bias_diff"] * x["bias_diff"])]
    return final, 1 / (1 + math.exp(-z)), rows, bool(div)


def ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def epa(v):
    return "-" if v is None else f"{v:+.3f}".replace("0.", ".", 1)


# ---------------------------------------------------------------- server

def register(input, output, session):
    """Defines the NFL outputs; returns tabs(), page() and updated() for app.py to place."""

    def reader(name, secs=60):
        @reactive.file_reader(DATA / name, interval_secs=secs)
        def f():
            return json.loads((DATA / name).read_text(encoding="utf-8"))
        return f

    meta, teams, games, about, matchups = (reader("meta.json"), reader("teams.json"), reader("games.json"),
                                           reader("about.json"), reader("matchups.json", 600))
    clutch = reader("clutch.json", 600)
    awards_now, awards_past = reader("awards.json", 600), reader("awards_past.json", 600)
    aw_open, aw_sort = reactive.value(frozenset()), reactive.value({})
    current_page = reactive.value("games")
    week = reactive.value(None)
    selected = reactive.value(None)
    rank_sort = reactive.value(("rating", True))
    rank_view = reactive.value("ratings")
    clutch_sort = {"team": reactive.value(("total", True)), "qb": reactive.value(("change", True))}

    @reactive.effect
    @reactive.event(input.nfl_nav)
    def _nav():
        if input.nfl_nav() in {k for k, _ in PAGES}:
            current_page.set(input.nfl_nav())

    @reactive.effect
    @reactive.event(input.nfl_game_click)
    def _click():
        selected.set(None if selected() == input.nfl_game_click() else input.nfl_game_click())

    @reactive.effect
    @reactive.event(input.nfl_week)
    def _week():
        week.set(int(input.nfl_week()))
        selected.set(None)

    @reactive.effect
    @reactive.event(input.nfl_rank_sort)
    def _rank_sort():
        col = input.nfl_rank_sort()
        cur, desc = rank_sort()
        rank_sort.set((col, not desc) if col == cur else (col, col != "team"))

    @reactive.effect
    @reactive.event(input.nfl_rank_view)
    def _rank_view():
        rank_view.set(input.nfl_rank_view())

    @reactive.effect
    @reactive.event(input.nfl_clutch_sort)
    def _clutch_sort():
        table, col = input.nfl_clutch_sort().split(":")
        cur, desc = clutch_sort[table]()
        clutch_sort[table].set((col, not desc) if col == cur else (col, col not in ("team", "qb")))

    def tabs():
        return ui.div(*[ui.tags.a(label, class_="tab" + (" active" if current_page() == key else ""),
                                  onclick=f"Shiny.setInputValue('nfl_nav', '{key}', {{priority: 'event'}})")
                        for key, label in PAGES], class_="tabs")

    def page():
        return {"games": games_page, "rankings": rankings_page, "players": players_page, "awards": awards_page, "sim": sim_page, "history": history_page,
                "about": about_page}[current_page()]()

    def updated():
        t = datetime.fromisoformat(meta()["updated_at"])
        return f"Updated {t.strftime('%b %d, %I:%M %p').replace(' 0', ' ')} ET"

    def tm(abbr):
        return teams()[abbr]

    # ---------------------------------------------------------------- player rankings (nfl_players.py)
    players_page = nfl_players.register(input, output, DATA / "players", tm, badge, HEADSHOT)

    # ---------------------------------------------------------------- award leaders
    @reactive.effect
    @reactive.event(input.nfl_aw_season)
    def _aw_season():
        aw_open.set(frozenset())
        aw_sort.set({})

    @reactive.effect
    @reactive.event(input.nfl_aw_expand)
    def _aw_expand():
        aw_open.set(aw_open() ^ {input.nfl_aw_expand()})

    @reactive.effect
    @reactive.event(input.nfl_aw_sort)
    def _aw_sort():
        award, col = input.nfl_aw_sort().split("|")
        c, desc = aw_sort().get(award, ("rank", False))
        aw_sort.set({**aw_sort(), award: (col, not desc) if col == c else (col, col not in AWARD_ASC)})

    def awards_page():
        now, past = awards_now(), awards_past()
        cur = str(now["season"])
        seasons = {**({} if cur in past else {cur: f"{cur} (so far)"}), **{s: s for s in sorted(past, reverse=True)}}
        return ui.TagList(
            ui.div(ui.div(ui.h1("Award Leaders"),
                          ui.input_select("nfl_aw_season", "Season", seasons, selected=cur), class_="card-head aw-head"),
                   ui.p("Win chance: each player's chance of winning the AP award, from his EPA per play, box score, "
                        "position and team success, allowing for the games left. Pick a past season to see who "
                        "the model says should have won: it is predicted without seeing that season's vote, with the actual "
                        "winner highlighted.", class_="muted"), class_="card aw-intro"),
            ui.output_ui("nfl_aw_body"), awards_method())

    def awards_method():
        now, past = awards_now(), awards_past()
        first, last = now["fit_seasons"]

        def picked(key, n):
            return sum(any(r["rank"] <= n and r.get("won") for r in p[key]) for p in past.values())

        def weights(key):
            return ui.div(*[ui.div(ui.span(label, class_="aw-w-name"),
                                   ui.span(f"\u00D7{math.exp(c):.2f}", class_="aw-w-val" + (" strong" if abs(c) >= 0.5 else "")))
                            for label, c in now["weights"][key]], class_="aw-weights")
        rows = [ui.tags.tr(ui.tags.td(title, class_="strong"), ui.tags.td(who), ui.tags.td(weights(key)),
                           ui.tags.td(f"{picked(key, 1)} of {len(past)}", class_="num"),
                           ui.tags.td(f"{picked(key, 3)} of {len(past)}", class_="num"))
                for key, title, _, who in AWARDS]
        steps = [
            ("The model. ", f"A logistic regression for each award, fit to the AP winners from {first} to {last}. A player's "
             "inputs times the weights below give him a score, and the season's candidates split the win chance by score, "
             "so the field matters. For MVP, the winner's share of the vote is used too: close races count as close. "
             f"Recent seasons count more (a season {now['half_life']} years back counts half)."),
            ("Inputs. ", "EPA per play, yards, touchdowns and turnovers are measured against that season's regulars at the "
             "same position; defensive stats against all regular defenders. Totals are on a 17-game pace, so missed games "
             "cost a player. Position dummies are measured against wide receivers on offense and linebackers on defense. "
             "Defensive Player of the Year also counts All-Pro teams from the three seasons before (second team half): "
             "voters favor established names, and box scores miss a lot of what defenders do."),
            ("During the season. ", "Past seasons were rebuilt as they stood every two weeks. Early leads fade, so scores count "
             "about a third as much after two weeks and in full by the end. Favorites were also winning less often than "
             "their scores implied, so chances above 50% are trimmed."),
            ("What it misses. ", "Injuries still to come, blocking, coverage that keeps the ball away, and "
             "storylines. Defensive Player of the Year is the hardest to call."),
        ]
        return ui.div(
            ui.div(ui.h2("Methodology"), class_="card-head col"),
            *[ui.p(ui.span(a, class_="strong"), b) for a, b in steps],
            ui.h3("The fitted weights"),
            ui.p("How much one standard deviation more of each input multiplies a player's odds of winning. \u00D71 means no "
                 "effect; below 1 lowers it. Bold: the strongest effects. Inputs overlap (yards, touchdowns and EPA rise "
                 "together), so read them as a set.", class_="muted"),
            ui.div(ui.tags.table(
                ui.tags.thead(ui.tags.tr(ui.tags.th("Award"), ui.tags.th("Candidates"), ui.tags.th("Weight per 1 SD"),
                                         ui.tags.th("Winner picked"), ui.tags.th("Winner in top 3"))),
                ui.tags.tbody(*rows), class_="vars aw-method"), class_="aw-scroll"),
            ui.p("Winner picked and top 3: past seasons, each predicted without seeing its own vote.", class_="muted"),
            class_="card about")

    @render.ui
    def nfl_aw_body():
        now, past = awards_now(), awards_past()
        season = (input.nfl_aw_season() if "nfl_aw_season" in input else None) or str(now["season"])
        live = season not in past
        ladders, opened, sorts = now["awards"] if live else past[season], aw_open(), aw_sort()

        def value(v, fmt):
            return "-" if v is None else f"{v:+.{fmt[1]}f}" if fmt[0] == "+" else f"{v:.{fmt}f}"

        def pct(p):
            return "<1%" if p < 0.01 else f"{p:.0%}"
        cards = []
        for key, title, cols, _ in AWARDS:
            rows, expanded = ladders[key], key in opened
            col, desc = sorts.get(key, ("rank", False))
            shown = sorted((r for r in rows if r["rank"] <= (20 if expanded else 5) or r.get("won")),
                           key=lambda r: r[col], reverse=desc)

            def th(k, label, tip="Sort", cls="num"):
                arrow = (" \u25BC" if desc else " \u25B2") if k == col else ""
                return ui.tags.th(label + arrow, class_=f"sortable {cls}" + (" sorted" if k == col else ""), title=tip,
                                  onclick=f"Shiny.setInputValue('nfl_aw_sort', '{key}|{k}', {{priority: 'event'}})")
            head = [th("rank", "#", cls="rank"), ui.tags.th("Player"), th("win_pct", "Record", "Team record"),
                    th("gp", "GP", "Games played"), *[th(k, label, tip) for k, label, _, tip in cols],
                    th("chance", "Win chance", "The model's chance that he wins the award", "num share")]
            body = []
            for r in shown:
                pic = ui.tags.img(src=HEADSHOT + r["pic"], class_="headshot", alt="", loading="lazy",
                                  onerror="this.style.visibility='hidden'") if r["pic"] else ui.div(class_="headshot")
                who = ui.div(pic, ui.div(ui.div(r["name"], class_="pname"),
                                         ui.div(badge(tm(r["team"]), "xs"), f"{r['team']} \u00B7 {r['pos']}",
                                                ui.span(f"\u00B7 {r['rec']}", class_="m-only"), class_="aw-team muted")),
                             class_="aw-player")
                body.append(ui.tags.tr(
                    ui.tags.td(str(r["rank"]), class_="rank"), ui.tags.td(who), ui.tags.td(r["rec"], class_="num"),
                    ui.tags.td(str(r["gp"]), class_="num"), *[ui.tags.td(value(r[k], f), class_="num") for k, _, f, _ in cols],
                    ui.tags.td(ui.div(ui.span(class_="aw-bar", style=f"width:{r['chance'] * 100:.0f}%"), class_="aw-track"),
                               ui.span(pct(r["chance"])), class_="num share strong"),
                    class_="aw-won" if r.get("won") else None, title="Won the award" if r.get("won") else None))
            foot = []
            won = [r for r in rows if r.get("won")]
            if won:
                best = won[0]["rank"]
                nth = "th" if best % 100 in (11, 12, 13) else {1: "st", 2: "nd", 3: "rd"}.get(best % 10, "th")
                verdict = ("The model agrees." if best == 1 else
                           f"The model had him {best}{nth}; its pick was {rows[0]['name'].rstrip('.')}.")
                if len(won) > 1:
                    verdict = "Shared. " + ("The model had " + " and ".join(f"{r['name']} #{r['rank']}" for r in won) + ".")
                foot.append(ui.span(ui.span("Winner: ", class_="strong"), f"{' and '.join(r['name'] for r in won).rstrip('.')}. {verdict}",
                                    class_="aw-verdict"))
            if len(rows) > 5:
                foot.append(ui.tags.button("Show top 5" if expanded else "Show top 20", class_="pill small",
                                           onclick=f"Shiny.setInputValue('nfl_aw_expand', '{key}', {{priority: 'event'}})"))
            cards.append(ui.div(
                ui.div(ui.h2(title), class_="card-head"),
                ui.div(ui.tags.table(ui.tags.thead(ui.tags.tr(*head)), ui.tags.tbody(*body), class_="aw-table",
                                     data_m=cols[0][1] + "|Win chance"), class_="aw-scroll")
                if rows else ui.p("No eligible players yet.", class_="muted"),
                ui.div(*foot, class_="aw-foot") if foot else None, class_="card"))
        return ui.TagList(*cards)

    # ---------------------------------------------------------------- game slate
    def cur_week():
        return week() if week() is not None else meta()["current_week"]

    def game_row(g, sel):
        home, away = tm(g["home"]["abbr"]), tm(g["away"]["abbr"])
        p = g["p_win"]
        fav, dog, pf = (home, away, p) if p >= 0.5 else (away, home, 1 - p)

        def line(side, t):
            s = g[side]
            score = s["score"]
            other = g["home" if side == "away" else "away"]["score"]
            win = g["final"] and score is not None and other is not None and score > other
            qb = f" · {s['qb']}" if s.get("qb") else ""
            return ui.div(badge(t), ui.div(ui.div(t["name"], class_="team-name"),
                                           ui.div(f"({s['record']}){qb}", class_="team-record"), class_="team-text"),
                          ui.div("" if score is None else str(score), class_="team-score" + (" winner" if win else "")),
                          class_="team-line")
        where = " · Neutral site" if g["neutral"] else ""
        vt = vegas_text(home, away, g["vegas"])
        return ui.div(
            ui.div(ui.div(ui.span(time_text(g), class_="tip"), ui.span(f" · {g['stadium']}{where}" if g.get("stadium") else where,
                                                                         class_="tv"), class_="when"),
                   line("away", away), line("home", home), class_="col-teams"),
            ui.div(ui.div("Predicted spread", class_="label"), ui.div(spread_text(home, away, g["spread"]), class_="big"),
                   ui.div(f"Vegas: {vt}" if vt else "Vegas: no line", class_="sub"), class_="col-spread"),
            ui.div(ui.div("Win probability", class_="label"), ui.div(f"{fav['abbr']} {pf:.0%}", class_="big"),
                   ui.div(ui.div(class_="bar-fill", style=f"width:{pf * 100:.1f}%;background:{fav['color']}"),
                          class_="bar", style=f"background:{dog['color']}33"),
                   ui.div(f"{MODEL}: regression + drive simulation" + ("" if g["final"] else ", latest injury report"),
                          class_="sub"), class_="col-prob"),
            ui.div(ui.tags.button("Hide" if sel else ("Margin odds" if g["final"] else "Injuries & odds"), class_="pill",
                                  onclick=f"Shiny.setInputValue('nfl_game_click', '{g['id']}', {{priority: 'event'}})"),
                   class_="col-actions"),
            class_="game-row" + (" selected" if sel else ""))

    def games_page():
        gs = games()
        wk = cur_week()
        weeks = sorted({(g["week"], g["type"]) for g in gs})
        types = dict(weeks)
        ws = [w for w, _ in weeks]
        i = ws.index(wk) if wk in ws else 0
        strip = []
        for w in ws[max(0, min(i - 3, len(ws) - 7)):][:7]:
            n_left = sum(1 for g in gs if g["week"] == w and not g["final"])
            strip.append(ui.tags.a(ui.div(week_label(w, types[w]).upper(), class_="dow"),
                                   ui.div("FINAL" if not n_left else f"{n_left} TO PLAY", class_="dom"),
                                   class_="day" + (" active" if w == wk else ""),
                                   onclick=f"Shiny.setInputValue('nfl_week', {w}, {{priority: 'event'}})"))
        prev_w, next_w = ws[max(0, i - 1)], ws[min(len(ws) - 1, i + 1)]
        rows = []
        day = None
        for g in sorted((g for g in gs if g["week"] == wk), key=lambda g: (g["date"], g["time"])):
            if g["date"] != day:
                day = g["date"]
                rows.append(ui.h3(datetime.strptime(day, "%Y-%m-%d").strftime("%A, %B %d").replace(" 0", " "),
                                  class_="slate-day"))
            sel = selected() == g["id"]
            rows.append(game_row(g, sel))
            if sel:
                rows.append(ui.div(ui.output_ui("nfl_detail"), class_="detail"))
        m = meta()
        return ui.TagList(
            ui.div(ui.h1("NFL Slate"),
                   ui.div(ui.tags.a("‹", class_="arrow", onclick=f"Shiny.setInputValue('nfl_week', {prev_w}, {{priority: 'event'}})"),
                          *strip,
                          ui.tags.a("›", class_="arrow", onclick=f"Shiny.setInputValue('nfl_week', {next_w}, {{priority: 'event'}})"),
                          class_="strip"),
                   class_="card"),
            ui.div(ui.div(ui.h2(f"{m['season']} season, {week_label(wk, types.get(wk, 'REG'))}"),
                          ui.span(f"Predictions: {MODEL}", class_="muted"), class_="card-head"),
                   *(rows or [ui.div("No games this week.", class_="empty-note")]), class_="card"))

    @render.ui
    def nfl_detail():
        g = next((x for x in games() if x["id"] == selected()), None)
        if g is None:
            return None
        home, away = tm(g["home"]["abbr"]), tm(g["away"]["abbr"])
        pm = dist_probs(g["dist"])
        result = g["home"]["score"] - g["away"]["score"] if g["final"] else None
        top = max(pm.items(), key=lambda kv: kv[1])
        one_score = sum(p for m, p in pm.items() if 0 < abs(m) <= 8)
        p_tie = pm.get(0, 0.0)
        pv = sum(p for m, p in pm.items() if m - g["vegas"] > 0) if g["vegas"] is not None else None

        def stat(label, value, sub):
            return ui.div(ui.div(label, class_="label"), ui.div(value, class_="big"), ui.div(sub, class_="sub"))
        fav, flip = (home, False) if g["p_win"] >= 0.5 else (away, True)
        pf, pf_l, pf_s = ((1 - g[k]) if flip else g[k] for k in ("p_win", "p_logit", "p_sim"))
        most = "Tie" if top[0] == 0 else f"{(home if top[0] > 0 else away)['abbr']} by {abs(top[0])}"
        stats = [stat("Most likely margin", most, f"{top[1]:.1%} of simulations"),
                 stat("One-score game", f"{one_score:.0%}", "decided by 8 or fewer"),
                 stat("Projected total", f"{g['sim_total']:.0f}" if g.get("sim_total") else "-",
                      f"Vegas {g['total_line']:g}" if g.get("total_line") else "no Vegas total"),
                 stat("Win probability", f"{fav['abbr']} {pf:.0%}",
                      f"logistic {pf_l:.0%}, simulation {pf_s:.0%}")]
        if pv is not None:
            stats.append(stat(f"{home['abbr']} covers {-g['vegas']:+g}", f"{pv:.0%}", "by the simulation"))
        if p_tie >= 0.002:
            stats.append(stat("Tie", f"{p_tie:.1%}", "after overtime"))
        rows = [ui.tags.tr(ui.tags.td(lbl), ui.tags.td("" if v is None or abs(v) < 0.005 else f"{v:+.1f}", class_="num"))
                for lbl, v in g["factors"]]
        table = ui.tags.table(
            ui.tags.thead(ui.tags.tr(ui.tags.th("Factor"), ui.tags.th(f"Points to {home['abbr']}"))),
            ui.tags.tbody(*rows),
            ui.tags.tfoot(ui.tags.tr(ui.tags.td(MODEL), ui.tags.td(f"{g['spread']:+.1f}", class_="num"))),
            class_="breakdown narrow")
        inj = None
        if g["home"].get("injuries") is not None:
            inj = ui.TagList(
                ui.h3("Injuries: expected starters"),
                ui.div(injury_side(away, g["away"]["injuries"]), injury_side(home, g["home"]["injuries"]),
                       class_="sides"),
                ui.p("Starters are players who took at least half the snaps in the games they played of the team's "
                     "last 17. Out and Doubtful on the injury report count as missing the game, as do players on "
                     "injured reserve; Questionable counts as playing. Before a week's report comes out, a player who "
                     "missed the last game while listed Out stays out. An absence counts by how much of the team's "
                     "current rating was built in games he played: in full for a player just hurt, very little for "
                     "one out for months, whose absence the ratings already reflect. Returning players and new starters "
                     "(rookies, signings, trades) count by the part of the rating built without them; a return "
                     "is worth almost nothing on its own, while a new starter usually means the old one left. "
                     "Points are what each moves his team's margin.", class_="muted"))
        return ui.TagList(
            ui.div(*stats, class_="stats"),
            inj,
            ui.h3("Chance of each final margin"),
            dist_svg(home, away, pm, g["spread"], g["vegas"], result),
            ui.p(f"{MODEL} simulates the game drive by drive {10000:,} times, then reweights the results so their "
                 "average matches the regression's margin. Margins of 3 and 7 stand out because that is how "
                 "football is scored.", class_="muted"),
            ui.div(ui.div(ui.h3("Where the spread comes from"), table, class_="half"),
                   ui.div(ui.h3(f"Chance {home['abbr']} covers each spread"), cover_chart(home, pm, g["spread"], g["vegas"]),
                          class_="half"), class_="two-col"))

    # ---------------------------------------------------------------- team rankings
    def rank_rows():
        ts = [{"rating": t["net"], "healthy": t["net"], "hurt": [], **t} for t in teams().values()]     # data built before addbacks has only net
        mean = {k: sum((t[k] or 0) for t in ts) / len(ts) for k in ("off_pass", "off_run", "def_pass", "def_run")}
        rows = []
        for t in ts:
            w = [int(x) for x in t["record"].split("-")]
            rows.append({**t, "wpct": (w[0] + 0.5 * (w[2] if len(w) > 2 else 0)) / max(1, sum(w)),
                         "o_pass": (t["off_pass"] or 0) - mean["off_pass"], "o_run": (t["off_run"] or 0) - mean["off_run"],
                         "missing": t["healthy"] - t["rating"], "d_pass": mean["def_pass"] - (t["def_pass"] or 0), "d_run": mean["def_run"] - (t["def_run"] or 0)})
        return rows

    def view_switch():
        return ui.div(*[ui.tags.a(label, class_="seg" + (" active" if rank_view() == key else ""),
                                  onclick=f"Shiny.setInputValue('nfl_rank_view', '{key}', {{priority: 'event'}})")
                        for key, label in RANK_VIEWS], class_="segs rank-views")

    past_picker, past_open, past_page = team_seasons.register(input, output, "nfl", DATA, lambda r, size: badge(tm(r["id"]), size), meta)

    def rank_title():
        return ui.div(ui.h1("Team Rankings"), past_picker(str(meta()["season"])), class_="rank-title")

    def rankings_page():
        if past_open():
            return past_page(str(meta()["season"]))
        if rank_view() == "clutch":
            return clutch_page()
        col, desc = rank_sort()
        data = rank_rows()
        key = {"team": lambda r: r["full"], "record": lambda r: r["wpct"]}.get(col, lambda r: r[col])
        data.sort(key=key, reverse=desc)
        first_desc = col != "team"
        vals = sorted((key(r) for r in data), reverse=first_desc)
        place = {}
        for i, v in enumerate(vals, 1):
            place.setdefault(v, i)

        def th(k, label, tip="Sort", cls=""):
            arrow = (" \u25BC" if desc else " \u25B2") if k == col else ""
            return ui.tags.th(label + arrow, class_="sortable" + (" sorted" if k == col else "") + cls, title=tip,
                              onclick=f"Shiny.setInputValue('nfl_rank_sort', '{k}', {{priority: 'event'}})")
        body = []
        for r in data:
            body.append(ui.tags.tr(
                ui.tags.td(str(place[key(r)]), class_="rank"),
                ui.tags.td(ui.div(badge(r, "sm"), ui.span(ui.span(f"{r['city']} ", class_="city"), r["name"],
                                                          ui.span(r["record"], class_="m-only"), class_="side-name"), class_="side-head")),
                ui.tags.td(r["record"], class_="num"),
                ui.tags.td(f"{r['rating']:+.1f}", class_="num strong"),
                ui.tags.td(f"{r['healthy']:+.1f}", class_="num"),
                ui.tags.td(f"{r['off_pts']:+.1f}", class_="num stat first grp"),
                ui.tags.td(epa(r["o_pass"]), class_="num stat"),
                ui.tags.td(epa(r["o_run"]), class_="num stat"),
                ui.tags.td(f"{r['def_pts']:+.1f}", class_="num stat first grp"),
                ui.tags.td(epa(r["d_pass"]), class_="num stat"),
                ui.tags.td(epa(r["d_run"]), class_="num stat"),
                ui.tags.td(ui.div(r.get("qb") or "-", class_="qb-name"),
                           ui.div(f"{r['qb_pts']:+.1f} pts", class_="muted small"), class_="stat first qb-cell"),
                injured_cell([p for p in r["hurt"] if abs(p["back"]) >= 0.05]),
            ))
        head = ui.tags.thead(
            ui.tags.tr(ui.tags.th("", colspan="5", class_="grp-blank"),
                       ui.tags.th("Offense", colspan="3", class_="grp-head"),
                       ui.tags.th("Defense", colspan="3", class_="grp-head"),
                       ui.tags.th("", colspan="2", class_="grp-blank"), class_="grp-row"),
            ui.tags.tr(ui.tags.th("#"), th("team", "Team"), th("record", "Record"),
                       th("rating", "Rating", f"Points {MODEL} expects the team to beat an average healthy team by on a "
                                              "neutral field, with today's injuries"),
                       th("healthy", "Healthy", "The same with every injured starter back"),
                       th("off_pts", "Pts", "Offense's share of the rating, in points", " stat first grp"),
                       th("o_pass", "Pass", "Passing offense: EPA per dropback above league average, opponent-adjusted",
                          " stat"),
                       th("o_run", "Rush", "Rushing offense: EPA per run above league average, opponent-adjusted", " stat"),
                       th("def_pts", "Pts", "Defense's share of the rating, in points", " stat first grp"),
                       th("d_pass", "Pass", "Pass defense: EPA per dropback allowed below league average "
                                            "(higher is better)", " stat"),
                       th("d_run", "Rush", "Run defense: EPA per run allowed below league average (higher is better)",
                          " stat"),
                       th("qb_pts", "Quarterback", "Expected starter and his share of the rating, in points", " stat first qb-cell"),
                       th("missing", "Injured", "Starters who miss the next game, and the points each adds back to the rating "
                                                "when he returns. Sort by points missing.")))
        return ui.div(
            ui.div(rank_title(), view_switch(),
                   ui.p(f"Ranked by how many points {MODEL} expects a team to beat an average healthy team by on a neutral "
                        "field. Rating is with today's injuries, Healthy with every injured starter back. The number by an "
                        "injured player is his addback: the points his team's rating gains when he returns. It's small for "
                        "a starter out for months, because the rating already comes from games without him.", class_="muted"),
                   ui.p("The rating adds up offense, defense, quarterback, injuries, and three parts not shown: success rate, "
                        "special teams and how earlier Vegas lines rated the team. Pass and rush columns are "
                        "opponent-adjusted EPA per play against league average; for defenses, positive means allowing less. "
                        "Click a column heading to sort.", class_="muted small"),
                   class_="card-head col"),
            ui.div(ui.tags.table(head, ui.tags.tbody(*body), class_="rank-table grp-table nfl-rank",
                                 data_m="Rating|Healthy|Offense/Pts"), class_="table-scroll"),
            class_="card")

    # ---------------------------------------------------------------- team rankings: clutch view
    def sort_table(table, rows, cols, groups, key_of, pins):
        """A sortable ranking table. cols: (key, label, tip, cell(row) -> td). groups: header row above. pins: columns shown on phones."""
        col, desc = clutch_sort[table]()
        key = key_of.get(col, lambda r: float("-inf") if r[col] is None else r[col])
        rows = sorted(rows, key=key, reverse=desc)
        place, vals = {}, sorted((key(r) for r in rows), reverse=col not in ("team", "qb"))
        for i, v in enumerate(vals, 1):
            place.setdefault(v, i)

        def th(k, label, tip, cls):
            if k is None:
                return ui.tags.th(label, class_=cls)
            arrow = (" \u25BC" if desc else " \u25B2") if k == col else ""
            return ui.tags.th(label + arrow, class_=f"sortable{' sorted' if k == col else ''} {cls}", title=tip,
                              onclick=f"Shiny.setInputValue('nfl_clutch_sort', '{table}:{k}', {{priority: 'event'}})")
        head = ui.tags.thead(
            ui.tags.tr(*[ui.tags.th(g, colspan=str(n), class_="grp-head" if g else "grp-blank") for g, n in groups],
                       class_="grp-row"),
            ui.tags.tr(ui.tags.th("#"), *[th(k, label, tip, cls) for k, label, tip, cls, _ in cols]))
        body = [ui.tags.tr(ui.tags.td(str(place[key(r)]), class_="rank"), *[cell(r) for *_, cell in cols]) for r in rows]
        return ui.div(ui.tags.table(head, ui.tags.tbody(*body), class_="rank-table grp-table nfl-rank",
                                    data_m=pins), class_="table-scroll")

    def team_cell(abbr, name=None):
        t = tm(abbr)
        label = ui.span(name, class_="side-name") if name else ui.span(ui.span(f"{t['city']} ", class_="city"),
                                                                        t["name"], class_="side-name")
        return ui.tags.td(ui.div(badge(t, "sm"), label, class_="side-head"))

    def num(v, cls="num stat"):
        return ui.tags.td(epa(v), class_=cls)

    def clutch_page():
        c = clutch()
        win = c["window"]
        trows = [{**r, "def_better": None if r["def_change"] is None else -r["def_change"],
                  "full": tm(r["team"])["full"],
                  "close_pct": (lambda w: (w[0] + 0.5 * (w[2] if len(w) > 2 else 0)) / max(1, sum(w)))(
                      [int(x) for x in r["close_record"].split("-")])} for r in c["teams"]]
        tcols = [
            ("team", "Team", "Sort", "", lambda r: team_cell(r["team"])),
            ("close_pct", "Close games", "Record in games decided by 8 points or fewer", "",
             lambda r: ui.tags.td(r["close_record"], class_="num")),
            ("total", "Total", "Clutch EPA per play on offense minus clutch EPA per play allowed: how well the "
             "team plays in the clutch", "", lambda r: ui.tags.td(epa(r.get("total")), class_="num strong")),
            ("net", "Change", "Offense's clutch change plus the defense's (both positive when better): how much "
             "better than usual the team plays in the clutch", "", lambda r: ui.tags.td(epa(r["net"]), class_="num")),
            ("off_plays", "Plays", "Clutch plays on offense", " stat first grp",
             lambda r: ui.tags.td(str(r["off_plays"]), class_="num stat first grp")),
            ("off_clutch", "Clutch", "EPA per play on clutch plays", " stat", lambda r: num(r["off_clutch"])),
            ("off_other", "Other", "EPA per play on every other play", " stat", lambda r: num(r["off_other"])),
            ("off_change", "Change", "Clutch minus other", " stat", lambda r: num(r["off_change"], "num stat strong")),
            ("def_plays", "Plays", "Clutch plays on defense", " stat first grp",
             lambda r: ui.tags.td(str(r["def_plays"]), class_="num stat first grp")),
            ("def_clutch", "Clutch", "EPA per play allowed on clutch plays", " stat", lambda r: num(r["def_clutch"])),
            ("def_other", "Other", "EPA per play allowed on every other play", " stat", lambda r: num(r["def_other"])),
            ("def_better", "Change", "Other minus clutch EPA allowed: positive when the defense is better in the clutch",
             " stat", lambda r: num(r["def_better"], "num stat strong")),
            ("qb_change", "Quarterback", f"Expected starter's clutch change on dropbacks, each past season weighted "
                                         f"{c['decay']} times the season after it", " stat first",
             lambda r: ui.tags.td(ui.div(r.get("qb") or "-", class_="qb-name"),
                                  ui.div(f"{epa(r.get('qb_change'))} on {r['qb_clutch_dropbacks']:.0f} dropbacks"
                                         if r.get("qb_change") is not None
                                         else "no clutch dropbacks", class_="muted small"),
                                  class_="stat first qb-cell")),
        ]
        qcols = [
            ("qb", "Quarterback", "Sort", "", lambda r: team_cell(r["team"], r["qb"])),
            ("clutch_dropbacks", "Dropbacks", "Clutch dropbacks, past seasons weighted", " stat first grp",
             lambda r: ui.tags.td(f"{r['clutch_dropbacks']:.0f}", class_="num stat first grp")),
            ("clutch", "Clutch", "EPA per clutch dropback", " stat", lambda r: num(r["clutch"])),
            ("other", "Other", "EPA per other dropback", " stat", lambda r: num(r["other"])),
            ("change", "Change", "Clutch minus other", " stat", lambda r: num(r["change"], "num stat strong")),
            ("season_clutch_dropbacks", "Dropbacks", "Clutch dropbacks this season", " stat first grp",
             lambda r: ui.tags.td(str(r["season_clutch_dropbacks"]), class_="num stat first grp")),
            ("season_change", "Change", "This season's clutch minus other", " stat",
             lambda r: num(r["season_change"])),
        ]
        by_name = {"team": lambda r: r["full"], "qb": lambda r: r["qb"]}
        return ui.TagList(
            ui.div(
                ui.div(rank_title(), view_switch(),
                       ui.p(f"Clutch plays come in the last {win['secs'] // 60} minutes of the 4th quarter, or "
                            f"overtime, with the offense within {win['pts']} points (two scores). Total is the team's EPA "
                            "per play on those plays minus the EPA per play it allows on them. The change is EPA "
                            "per play on those plays minus EPA per play on every other play. For defenses, "
                            "positive means allowing less in the clutch. Click a column heading to sort.",
                            class_="muted"),
                       ui.p(f"These describe what happened; {MODEL} doesn't use them. Clutch EPA doesn't carry over: "
                            "a team's clutch change in odd weeks says nothing about its clutch change in even weeks, "
                            "and adding it made the model's predictions worse.", class_="muted small"),
                       class_="card-head col"),
                ui.h2(f"Teams, {c['season']}", class_="sub-head"),
                sort_table("team", trows, tcols, [("", 3), ("Net", 2), ("Offense", 4), ("Defense", 4), ("", 1)], by_name,
                           "Net/Total|Offense/Change|Defense/Change"),
                class_="card"),
            ui.div(
                ui.div(ui.h2("Quarterbacks"),
                       ui.p("Every QB with 100 or more dropbacks this season. Career columns count this season fully "
                            f"and each season before it {c['decay']} times the season after it (last season "
                            f"{c['decay']}, the one before {c['decay'] ** 2:.2f}, and so on).", class_="muted"),
                       class_="card-head col"),
                sort_table("qb", c["qbs"], qcols, [("", 2), (f"Career, decayed {c['decay']}", 4), ("This season", 2)], by_name,
                           "|".join(f"Career, decayed {c['decay']}/{k}" for k in ("Clutch", "Other", "Change"))),
                class_="card"))

    # ---------------------------------------------------------------- historical comparison
    history_file, history_rosters = reader("history.json", 600), reader("history_players.json", 600)

    @reactive.calc
    def history():
        h = history_file()
        return {**h, "by_key": {t["key"]: t for t in h["teams"]}}

    def history_players(t):
        rows = history_rosters().get(t["key"])
        return (("Player", "POS", "G", "Season"), rows) if rows else None

    history_view_page = history_view.register(
        input, output, "nfl_hist", history, lambda: max(teams().values(), key=lambda t: t["net"])["abbr"], history_players, {
            "since": "2006", "x": "run", "success_cols": ["net", "off", "def", "win_pct", "diff"], "net": "net EPA per play",
            "logo": lambda t: tm(t["team_id"]).get("logo") or "", "badge": lambda t: badge(tm(t["team_id"]), "sm"),
            "short": lambda t: f"{t['abbr']} {t['season']}",
            "stars": {1: "Reached the conference championship", 2: "Reached the Super Bowl", 3: "Won the Super Bowl"},
            "note": " Blitz rate is recorded from 2016; teams before that are compared on the other stats."})

    def history_page():
        used = [st for st in history()["stats"] if st["group"] in ("style", "success")]
        return ui.TagList(history_view_page(), ui.div(
            ui.div(ui.h2("What's compared"), class_="card-head col"),
            ui.p("Distance is the typical gap between two teams across these stats, in standard deviations from the average "
                 "of each team's season and the ones beside it. Overall counts play style and success equally. Regular season only; stars mark playoff "
                 "runs (* conference championship, ** Super Bowl, *** won it)."),
            *[ui.p(ui.span(f"{st['label']}. ", class_="strong"), st["desc"]) for st in used], class_="card about"))

    # ---------------------------------------------------------------- game simulator
    def sim_page():
        ts = teams()
        choices = {a: t["full"] for a, t in sorted(ts.items(), key=lambda kv: kv[1]["full"])}
        top = sorted(ts.values(), key=lambda t: -t["net"])
        return ui.TagList(
            ui.div(
                ui.div(ui.h1("Game Simulator"), class_="card-head col"),
                ui.div(ui.input_select("nfl_sim_away", "Away team", choices, selected=top[1]["abbr"]),
                       ui.tags.button("Swap", class_="pill small swap",
                                      onclick="Shiny.setInputValue('nfl_sim_swap', Date.now(), {priority: 'event'})"),
                       ui.input_select("nfl_sim_home", "Home team", choices, selected=top[0]["abbr"]),
                       class_="sim-pick"),
                ui.div(ui.input_select("nfl_rest_away", "Away team's rest", REST, selected="7"),
                       ui.input_select("nfl_rest_home", "Home team's rest", REST, selected="7"),
                       class_="sim-pick"),
                ui.div(ui.input_checkbox("nfl_sim_neutral", "Neutral site"),
                       ui.input_checkbox("nfl_sim_playoff", "Playoff game"), class_="sim-opts"),
                ui.output_ui("nfl_sim_result"),
                class_="card"),
            ui.div(ui.div(ui.h2("Team comparison"), class_="card-head"), ui.output_ui("nfl_sim_compare"), class_="card"))

    @reactive.effect
    @reactive.event(input.nfl_sim_swap)
    def _swap():
        h, a = input.nfl_sim_home(), input.nfl_sim_away()
        ui.update_select("nfl_sim_home", selected=a)
        ui.update_select("nfl_sim_away", selected=h)
        rh, ra = input.nfl_rest_home(), input.nfl_rest_away()
        ui.update_select("nfl_rest_home", selected=ra)
        ui.update_select("nfl_rest_away", selected=rh)

    @render.ui
    def nfl_sim_result():
        h, a = input.nfl_sim_home(), input.nfl_sim_away()
        if not h or not a:
            return None
        if h == a:
            return ui.div("Pick two different teams.", class_="empty-note")
        m = meta()
        home, away = tm(h), tm(a)
        final, p_logit, rows, div = lamar(home, away, input.nfl_sim_neutral(), input.nfl_sim_playoff(),
                                          int(input.nfl_rest_home()), int(input.nfl_rest_away()), m)
        mu = matchups()[f"{h}|{a}"]
        w = tilt(mu["lo"], mu["n"], final)
        pm = {mu["lo"] + i: p for i, p in enumerate(w)}
        p_sim = win_prob(pm)
        p_home = m["w_logit"] * p_logit + (1 - m["w_logit"]) * p_sim
        top = max(pm.items(), key=lambda kv: kv[1])
        most = "Tie" if top[0] == 0 else f"{(home if top[0] > 0 else away)['abbr']} by {abs(top[0])}"
        hc, ac = colors(home, away)
        table = ui.tags.table(
            ui.tags.thead(ui.tags.tr(ui.tags.th("Factor"), ui.tags.th(f"Points to {home['abbr']}"))),
            ui.tags.tbody(*[ui.tags.tr(ui.tags.td(lbl), ui.tags.td("" if abs(v) < 0.005 else f"{v:+.1f}", class_="num"))
                            for lbl, v in rows]),
            ui.tags.tfoot(ui.tags.tr(ui.tags.td(MODEL), ui.tags.td(f"{final:+.1f}", class_="num"))),
            class_="breakdown narrow")
        note = "Divisional game. " if div else ""
        return ui.div(
            ui.div(
                ui.div(ui.div(MODEL, class_="label"), ui.div(spread_text(home, away, final), class_="big xl"),
                       ui.div(f"Home margin {final:+.1f}. Most likely result: {most} ({top[1]:.1%}).", class_="sub"),
                       ui.div(f"{note}Simulated total {mu['total']:.0f} points.", class_="sub"),
                       class_="sim-spread"),
                ui.div(donut_svg(home, away, p_home),
                       ui.div(ui.span(ui.span(class_="sw", style=f"background:{ac}"), badge(away, "sm"),
                                      f"{away['abbr']} {1 - p_home:.0%}", class_="key"),
                              ui.span(ui.span(class_="sw", style=f"background:{hc}"), badge(home, "sm"),
                                      f"{home['abbr']} {p_home:.0%}", class_="key"),
                              class_="legend"),
                       class_="sim-donut"),
                class_="sim-top"),
            ui.h3("Chance of each final margin"),
            dist_svg(home, away, pm, final),
            ui.p(f"{MODEL} plays this matchup drive by drive {sum(mu['n']):,} times using both teams' current "
                 "ratings, then reweights the results so their average matches the regression's margin. "
                 f"Win probability blends the logistic regression ({p_logit:.0%}) with the simulation "
                 f"({p_sim:.0%}). Injuries other than the expected starting QB are not included here.",
                 class_="muted"),
            ui.h3("Where the spread comes from"), table,
            class_="sim-result")

    @render.ui
    def nfl_sim_compare():
        h, a = input.nfl_sim_home(), input.nfl_sim_away()
        if not h or not a or h == a:
            return None
        data = {r["abbr"]: r for r in rank_rows()}
        home, away = data[h], data[a]
        all_t = list(data.values())
        stats = [  # label, key, format, higher is better
            ("Record", "wpct", lambda r: r["record"], True),
            (f"{MODEL} net rating", "net", lambda r: f"{r['net']:+.1f}", True),
            ("Offense (points)", "off_pts", lambda r: f"{r['off_pts']:+.1f}", True),
            ("Passing offense (EPA/play)", "o_pass", lambda r: epa(r["o_pass"]), True),
            ("Rushing offense (EPA/play)", "o_run", lambda r: epa(r["o_run"]), True),
            ("Defense (points)", "def_pts", lambda r: f"{r['def_pts']:+.1f}", True),
            ("Pass defense (EPA/play)", "d_pass", lambda r: epa(r["d_pass"]), True),
            ("Run defense (EPA/play)", "d_run", lambda r: epa(r["d_run"]), True),
            ("Quarterback (points)", "qb_pts", lambda r: f"{r['qb_pts']:+.1f}", True),
            ("4th-down go rate", "aggr", lambda r: "-" if r["aggr"] is None else f"{r['aggr']:.0%}", None),
            ("Red-zone TD rate", "rz_off", lambda r: "-" if r["rz_off"] is None else f"{r['rz_off']:.0%}", True),
            ("Red-zone TD rate allowed", "rz_def", lambda r: "-" if r["rz_def"] is None else f"{r['rz_def']:.0%}", False),
            ("Seconds per play (vs. average)", "pace", lambda r: "-" if r["pace"] is None else f"{r['pace']:.2f}x", None),
        ]
        rows = []
        for label, k, fmt, high in stats:
            vals = sorted(((r[k] if r[k] is not None else -9) for r in all_t), reverse=high is not False)

            def cell(x, other):
                v = x[k] if x[k] is not None else -9
                ov = other[k] if other[k] is not None else -9
                better = high is not None and v != ov and ((v > ov) == bool(high))
                return ui.tags.td(ui.span(fmt(x), class_="strong" if better else None),
                                  ui.span(ordinal(vals.index(v) + 1), class_="muted rank-of"), class_="num")
            rows.append(ui.tags.tr(cell(away, home), ui.tags.td(label, class_="stat-name"), cell(home, away)))
        rows.append(ui.tags.tr(ui.tags.td(away.get("qb") or "-", class_="num"),
                               ui.tags.td("Expected starting QB", class_="stat-name"),
                               ui.tags.td(home.get("qb") or "-", class_="num")))
        return ui.TagList(
            ui.tags.table(
                ui.tags.thead(ui.tags.tr(ui.tags.th(ui.div(badge(away, "sm"), away["abbr"], class_="th-team")),
                                         ui.tags.th(""),
                                         ui.tags.th(ui.div(badge(home, "sm"), home["abbr"], class_="th-team")))),
                ui.tags.tbody(*rows), class_="compare"),
            ui.p("Rank among 32 teams is in grey, and the better side of each row is bold. EPA per play is "
                 "opponent-adjusted and measured against league average; for defenses, positive means allowing less.",
                 class_="muted"))

    # ---------------------------------------------------------------- about
    def about_page():
        a, m = about(), meta()
        co = m["coefs"]
        c1, sd1, c2 = co["stage1"], co["stage1_sd"], co["stage2"]
        first, last = co["train"]

        def tile(label, value, sub):
            return ui.div(ui.div(label, class_="label"), ui.div(value, class_="big"), ui.div(sub, class_="sub"),
                          class_="tile")
        cur = a.get("current") or {}
        n = cur.get("games", 0)
        ho = a.get("holdout") or {}
        # every stage-1 input on one scale: points of final margin per 1 SD (home is on in nearly every game)
        items = []
        for f, c in c1.items():
            if f.endswith(("_2_diff", "_3_diff")):   # second- and third-tier injury inputs: not listed
                continue
            eff = c2["base"] * c * (1.0 if f in ("home", "playoff") else sd1[f])
            if f in FEATURES:
                label, desc = FEATURES[f]
            else:
                label, desc = injury_label(f)
            items.append((label, desc, eff, c2["base"] * c, None if f in ("home", "playoff") else sd1[f]))
        biggest = max(abs(e) for _, _, e, _, _ in items)
        items.sort(key=lambda it: -abs(it[2]))
        top_items = [it for it in items if abs(it[2]) >= 0.05]

        def var_row(label, desc, e, coef, sd):
            note = "full effect, on or off" if sd is None else f"1 SD = {sd:.3g}"
            return ui.tags.tr(
                ui.tags.td(ui.div(label, class_="strong"), ui.div(desc, class_="muted")),
                ui.tags.td(ui.div(ui.span(class_="eff-bar", style=f"width:{min(1, abs(e) / biggest) * 100:.0f}%"),
                                  class_="eff-track"),
                           ui.div(ui.span(f"{e:+.2f}", class_="strong"), " ", ui.span(note, class_="muted")), class_="eff"),
                ui.tags.td(f"{coef:+.3f}" if abs(coef) < 1 else f"{coef:+.2f}", class_="num"))
        sim = a.get("sim")
        sim_card = None
        if sim:
            sim_card = ui.div(
                ui.div(ui.h2("The drive simulation"), class_="card-head col"),
                ui.p("Each simulated game is played drive by drive. A drive starts where the last one left the ball "
                     "and ends in one of eight ways: reaching the red zone, a long touchdown, a field goal try, a "
                     "punt, a turnover, a defensive touchdown, a turnover on downs or a safety. The odds come from a "
                     "multinomial logistic regression on the offense's passing and rushing ratings, the defense's, "
                     "the QB, the team's 4th-down aggressiveness, weather, field position and the score and clock "
                     "(teams trailing late hurry and take more risk, teams leading run the clock). Red-zone trips "
                     "then end in a touchdown, field goal try or turnover by the teams' red-zone rates. Field goals "
                     "are made or missed by distance, wind and cold. Drive length and the next drive's start come "
                     "from real drives with the same outcome, scaled by each offense's pace."),
                ui.p("Overtime follows the rules in force that season: in the regular season from 2025 on, 10 "
                     "minutes and both teams get the ball even after a touchdown, and the game can end tied; in the "
                     "playoffs both teams get the ball and periods repeat until someone wins."),
                ui.p("The simulated margins are then reweighted so their average equals the regression's margin. "
                     "That keeps every margin a whole number, so the chance of winning by exactly 3 or 7 stays "
                     "realistic, which a bell curve cannot do."),
                ui.div(tile("Margin of exactly 3", f"{sim['pred_abs3']:.1%}", f"actual {sim['actual_abs3']:.1%}"),
                       tile("Margin of exactly 7", f"{sim['pred_abs7']:.1%}", f"actual {sim['actual_abs7']:.1%}"),
                       tile("Ties", f"{sim['pred_tie']:.2%}", f"actual {sim['actual_tie']:.2%}"),
                       tile("Win prob. log loss", f"{sim['logloss_sim']:.3f}",
                            f"logistic {sim['logloss_logit']:.3f}"
                            + (f", blend {sim['logloss_blend']:.3f}" if sim.get("logloss_blend") else "")),
                       class_="tiles"),
                ui.p(f"Out-of-sample backtest, {sim['seasons'][0]} to {sim['seasons'][1]} ({sim['games']:,} games): "
                     "the simulation's predicted share of each margin against how often it happened. Lower log loss "
                     f"is better. The blend's weight is chosen walk-forward: each season uses the mix that did best "
                     f"in the seasons before it ({m['w_logit']:.0%} logistic, {1 - m['w_logit']:.0%} simulation "
                     "this season).",
                     class_="muted"),
                class_="card about")
        return ui.TagList(
            ui.div(
                ui.div(ui.h1(f"About {MODEL}"), class_="card-head col"),
                ui.p(f"{MODEL} predicts each NFL game's final margin, home points minus away points, and the chance "
                     "each team wins. Every input is known before kickoff."),
                ui.p(ui.span("The name. ", class_="strong"),
                     f"{MODEL} stands for Logistic And Monte-carlo Adjusted Ratings: opponent-adjusted team ratings, turned into "
                     "win probabilities by a logistic regression and a Monte Carlo simulation (playing the game out "
                     "thousands of times)."),
                ui.p(ui.span("The margin. ", class_="strong"),
                     f"A ridge regression on games from {first} to {last} with the inputs below, each measured as home "
                     "team minus away team. It is fit to a blend of each past game's final margin (25%) and closing "
                     "Vegas spread (75%), a steadier measure of how much better a team was; the line on the game "
                     "being predicted is never used. A second step adjusts it for divisional games and for how far the model "
                     "has run from the Vegas line in each team's games this season."),
                ui.p(ui.span("Win probability. ", class_="strong"),
                     "NFL margins are lumpy (3s and 7s, rare ties), so instead of a bell curve LAMAR blends two "
                     "estimates: a logistic regression on the same inputs, with ties as half a win, and a drive-by-drive "
                     f"simulation of the game centered on the regression's margin. The mix, {m['w_logit']:.0%} "
                     "logistic this season, is whatever weighting had the lowest log loss over every earlier season "
                     "of the backtest."),
                ui.p(ui.span("Ratings. ", class_="strong"),
                     "Each team has four Elo-style ratings, passing and rushing on offense and defense, in "
                     "opponent-adjusted EPA (expected points added) per play. After every game each rating moves "
                     "part of the way toward what the team did, given the opponent; between seasons they regress "
                     "toward average. Garbage time counts a quarter."),
                class_="card about"),
            ui.div(
                ui.div(ui.h2(f"How it's doing: {a['season']}"), class_="card-head col"),
                ui.div(tile("Standard error", f"{cur['rmse_lamar']:.1f} pts" if n else "-",
                            f"Vegas {cur['rmse_vegas']:.1f}, {n} games" if n else ""),
                       tile("Average miss", f"{cur['mae_lamar']:.1f} pts" if n else "-",
                            f"Vegas {cur['mae_vegas']:.1f}" if n else ""),
                       tile("Winners picked", f"{cur['picked_pct']:.1f}%" if n else "-", "favorite won"),
                       tile("Log loss, logistic", f"{cur['logloss_logit']:.3f}" if n else "-",
                            f"Vegas {cur['logloss_vegas']:.3f}" if n else ""),
                       class_="tiles"),
                ui.p(f"Backtest for comparison, out of sample on games since 2023 (seasons tuning never saw): standard "
                     f"error {ho.get('rmse_lamar', 0):.1f} pts against Vegas {ho.get('rmse_vegas', 0):.1f}, winners "
                     f"picked {ho.get('picked_pct', 0):.1f}%.", class_="muted") if ho else None,
                ui.h3("How far off: actual minus predicted"),
                error_hist_svg(a["pairs"], co["sd"]) if a["pairs"] else ui.div("No games yet.", class_="empty-note"),
                class_="card about"),
            sim_card,
            ui.div(
                ui.div(ui.h2("The variables"), class_="card-head col"),
                ui.p("Sorted by importance. Inputs are home minus away and come in different units, so the first "
                     "column puts them on one scale: how many points of margin a typical gap between two teams (one "
                     "standard deviation, SD) is worth. The coefficient is the points per unit. Variables worth less "
                     "than 0.05 points, and injuries below each position's top tier, are left out.", class_="muted"),
                ui.tags.table(ui.tags.thead(ui.tags.tr(ui.tags.th("Variable"), ui.tags.th("Points per 1 SD"),
                                                       ui.tags.th("Coefficient"))),
                              ui.tags.tbody(*[var_row(*it) for it in top_items],
                                            ui.tags.tr(ui.tags.td(ui.div(STAGE2_TXT["div_base"][0], class_="strong"),
                                                                  ui.div(STAGE2_TXT["div_base"][1], class_="muted")),
                                                       ui.tags.td(f"{c2['div_base']:+.3f} x margin", class_="eff"),
                                                       ui.tags.td(f"{c2['div_base']:+.3f}", class_="num")),
                                            ui.tags.tr(ui.tags.td(ui.div(STAGE2_TXT["bias_diff"][0], class_="strong"),
                                                                  ui.div(STAGE2_TXT["bias_diff"][1], class_="muted")),
                                                       ui.tags.td("per point of gap", class_="eff muted"),
                                                       ui.tags.td(f"{c2['bias_diff']:+.2f}", class_="num"))),
                              class_="vars"),
                class_="card about"),
        )

    return tabs, page, updated
