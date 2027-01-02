"""The NFL tab: Game Slate, Team Rankings, Player Rankings, Award Leaders, Game Simulator, Historical Comps and About, in the NBA tab's style.

Reads app/data/nfl/*.json, written by nfl/site.py (awards: nfl/awards.py). LAMAR's margin is a regression; its win
probability blends a logistic regression with a drive-by-drive simulation whose margins are
recentred on the regression's margin (exponential tilting keeps every margin a whole number, so
the 3s and 7s football is built on stay in place). The Game Simulator does that recentring here,
on simulated margins stored for every home/away pairing.
"""
import json
import math
from datetime import datetime

from shiny import reactive, render, ui

import history_view
import live_data
import look
import nfl_players
import team_seasons
from look import fact, facts, segs, send, sort_th

DATA = live_data.DATA / "nfl"
MODEL = "LAMAR"
PAGES = [("games", "Game Slate"), ("rankings", "Team Rankings"), ("players", "Player Rankings"),
         ("awards", "Award Leaders"), ("sim", "Game Simulator"), ("history", "Historical Comps"), ("about", "About")]
RANK_VIEWS = [("ratings", "Power ratings"), ("clutch", "Clutch")]
ROUND_NAMES = {"WC": "Wild Card", "DIV": "Divisional", "CON": "Conference", "SB": "Super Bowl"}
REST = {"7": "Normal week (7 days)", "4": "Short week (Thursday, 4 days)", "6": "Monday night last week (6 days)",
        "10": "Extra rest (10 days)", "14": "Off a bye (14 days)"}
QB_FEATS = {"qb_diff": "qb_talent", "qb_yoe_diff": "qb_yoe", "qb_change_diff": "qb_vs_team"}
FEATURES = {
    "off_diff": ("Offense", "Opponent-adjusted EPA per play on offense. It's an Elo-style rating that moves after every game. "
                 "Passing counts 58% and rushing 42%, and garbage time counts a quarter."),
    "def_diff": ("Defense", "The same for EPA per play allowed. A lower rating is a better defense, so the "
                 "coefficient is negative."),
    "mkt_diff": ("Earlier Vegas lines", "How the closing spreads of games already played have rated each team, with "
                 "opponents accounted for and recent weeks counting most. The line on the game itself is never used."),
    "succ_diff": ("Success rate", "Share of plays that gain enough to stay on schedule, offense against defense, "
                  "opponent-adjusted. It's steadier than EPA, which big plays and turnovers move a lot."),
    "st_diff": ("Special teams", "EPA per game on kicks, punts and returns, opponent-adjusted."),
    "qb_diff": ("QB talent", "The starter's EPA per dropback (60%) and rushing EPA per snap (40%), this season blended with his past seasons and "
                "pulled toward a replacement-level QB when the sample is small. 0 is an average starter."),
    "qb_yoe_diff": ("QB experience", "Years in the league (capped at 10)."),
    "qb_change_diff": ("QB change", "The starter's talent minus the team's usual starter's. It's positive when a "
                       "better QB returns and negative when a backup plays."),
    "rest_diff": ("Rest days", "Days since the last game (capped at 14)."),
    "short_diff": ("Short week", "1 on 5 or fewer days of rest (Thursday games)."),
    "bye_diff": ("Off a bye", "1 with 12 or more days of rest."),
    "home": ("Home field", "1 at home, 0 at a neutral site (London, Germany, the Super Bowl)."),
    "playoff": ("Playoff game", "1 in the playoffs, where the home team is the higher seed."),
}
HEADSHOT = "https://static.www.nfl.com/image/"
_OFF = [("epa_play", "EPA/play", "+3", "EPA per play, counting dropbacks, carries and targets"),
        ("epa", "EPA", "+1", "Total EPA, the points added passing, rushing and receiving"),
        ("yards", "YDS", "0", "Passing + rushing yards for quarterbacks, rushing + receiving yards for everyone else"),
        ("all_tds", "TD", "0", "Passing, rushing and receiving touchdowns for quarterbacks. Rushing, receiving and return touchdowns for everyone else"),
        ("turnovers", "TO", "0", "Interceptions thrown + fumbles lost")]
_DEF = [("def_sacks", "SACK", "1", "Sacks"), ("def_interceptions", "INT", "0", "Interceptions"),
        ("def_pass_defended", "PD", "0", "Passes defended"), ("def_fumbles_forced", "FF", "0", "Forced fumbles"),
        ("tackles", "TKL", "0", "Tackles, solo + assisted"), ("def_tds", "TD", "0", "Defensive touchdowns"),
        ("def_epa", "Team D", "+3", "Team EPA per play allowed. Negative is better")]
AWARDS = [("mvp", "Most Valuable Player", _OFF, "Regulars at QB, RB, WR and TE."),
          ("opoy", "Offensive Player of the Year", _OFF, "Same as MVP."),
          ("dpoy", "Defensive Player of the Year", [*_DEF, ("all_pro", "All-Pro", "1", "All-Pro teams in the three seasons before (second team counts half)")], "Defenders who have played 60% of their team's games, with regular production."),
          ("oroy", "Offensive Rookie of the Year", _OFF, "Rookies at QB, RB, WR and TE with 5+ plays per team game."),
          ("droy", "Defensive Rookie of the Year", _DEF, "Rookie defenders who have played half their team's games.")]
AWARD_ASC = {"rank", "turnovers", "def_epa"}     # columns whose first click sorts low to high
STAGE2_TXT = {
    "div_base": ("Divisional game", "The margin times 1 for teams in the same division."),
    "bias_diff": ("Vegas gap", "How far the regression has run above the Vegas line in each team's games this "
                  "season, with recent games counting more. A team the model keeps rating above Vegas gets marked "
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
        col = look.solid(hc if m > 0 else ac) if m else "#9aa3b5"
        parts.append(f'<rect x="{px(m) - bw / 2 + 0.8:.1f}" y="{py(p):.1f}" width="{bw - 1.6:.1f}" '
                     f'height="{py(0) - py(p):.1f}" rx="2" fill="{col}" class="dbar">'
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
                     f'<text x="{tx:.1f}" y="{y}" text-anchor="{anchor}" class="mark {cls}-t" style="--up:{19 - 30 * (len(lines) - 1 - row) - 14 * row}px">{label}</text>')   # --up: phones draw the text larger, so the rows sit further apart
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
             f'aria-label="Probability {abbr} covers each spread" data-chart=\'{data}\' style="--c:{look.solid(home.get("color"))}">']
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
                     f'<text x="{tx:.1f}" y="{y}" text-anchor="{anchor}" class="{tcls}" style="--up:{-13 * (len(marks) - 1 - row)}px">{label}</text>')
    parts.append(f'<path d="{path} L{px(-30):.1f},{py(0):.1f} L{px(30):.1f},{py(0):.1f} Z" class="under"/><path d="{path}" class="curve"/>')
    parts.append('<g class="cursor" style="display:none">'
                 f'<line class="cur-h" x1="{L}" x2="{L}" y1="0" y2="0"/>'
                 f'<line class="cur-v" x1="0" x2="0" y1="{T}" y2="{H - B}"/>'
                 '<circle class="cur-dot" r="4.5" cx="0" cy="0"/>'
                 '<rect class="cur-box" rx="4" x="0" y="0" width="0" height="22"/>'
                 '<text class="cur-text" x="0" y="0"></text></g>'
                 f'<rect class="cur-hit" x="{L}" y="{T}" width="{W - L - R}" height="{H - T - B}"/>')
    parts.append("</svg>")
    return ui.HTML("".join(parts))


def side(t):
    """What the shared panels show of a team."""
    return {"badge": badge(t), "abbr": t["abbr"], "name": t["name"]}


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
            chip = ui.span("New starter", class_="chip new", title="Joined the team or became a starter recently. "
                           "Most of the team's rating was built before his first game for it")
        elif st == "Injured reserve":
            chip = ui.span("IR", class_="chip out")
        elif "last week" in st:
            chip = ui.span("Out (carried)", class_="chip doubtful", title="Missed the last game while listed Out. "
                           "This week's report isn't out yet")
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
                  *(rows or [ui.div("No starters out.", class_="muted")]), class_="side")


def injured_cell(players):
    """Team Rankings, every sport: the injured, best first, with the points each adds back to his team's rating when he returns."""
    def points(v):
        return "0.0" if abs(v) < 0.05 else f"{v:+.1f}"
    if not players:
        return ui.tags.td("None", class_="muted")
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
        return look.tabs("NFL", PAGES, current_page())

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
            look.page_top("Award Leaders", "Each player's chance of winning the AP award, allowing for the games left.", ui.input_select("nfl_aw_season", "Season", seasons, selected=cur)),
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
        rows = [ui.tags.tr(ui.tags.td(title, class_="strong"), ui.tags.td(who, data_l="Candidates"), ui.tags.td(weights(key), data_l="Weight per 1 SD"),
                           ui.tags.td(f"{picked(key, 1)} of {len(past)}", class_="num", data_l="Winner picked"),
                           ui.tags.td(f"{picked(key, 3)} of {len(past)}", class_="num", data_l="Winner in top 3"))
                for key, title, _, who in AWARDS]
        steps = [
            ("The model", f"is a logistic regression for each award, fit to the AP winners from {first} to {last}. A player's inputs times the weights below give him a score, and the season's "
             f"candidates split the win chance by score. For MVP, the winner's share of the vote counts too. A season {now['half_life']} years back counts half."),
            ("Inputs", "are EPA per play, yards, touchdowns and turnovers against that season's regulars at the same position, or defensive stats against all regular defenders. Totals are on a "
             "17-game pace, so missed games cost a player. Positions are measured against wide receivers on offense and linebackers on defense. Defensive Player of the Year also counts "
             "All-Pro teams from the three seasons before, because voters favor established names, and box scores miss a lot of what defenders do."),
            ("During the season,", "early leads often shrink, so scores count about a third as much after two weeks and in full by the end. Favorites won less often than their scores implied, "
             "so chances above 50% are trimmed."),
            ("Past seasons", "are predicted without seeing that season's vote. The actual winner is highlighted."),
            ("The model misses", "injuries still to come, blocking, coverage that keeps the ball away, and storylines. Defensive Player of the Year is the hardest to call."),
        ]
        return ui.div(
            ui.h2("How the projections work"),
            look.notes(*steps, title="Read the method"),
            look.notes(ui.p("How much one standard deviation more of each input multiplies a player's odds of winning. \u00D71 means no effect, and below 1 lowers them. The strongest are in bold. "
                            "Inputs overlap (yards, touchdowns and EPA rise together), so read them as a set."),
                       ui.div(ui.tags.table(
                           ui.tags.thead(ui.tags.tr(ui.tags.th("Award"), ui.tags.th("Candidates"), ui.tags.th("Weight per 1 SD"), ui.tags.th("Winner picked"), ui.tags.th("Winner in top 3"))),
                           ui.tags.tbody(*rows), class_="vars aw-method"), class_="aw-scroll"),
                       ui.p("Winner picked and Winner in top 3 count past seasons, each predicted without seeing its own vote."), title="See the weights for each award"),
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
                return sort_th("nfl_aw_sort", f"{key}|{k}", label, (f"{key}|{col}", desc), tip, cls)

            def photo(r):
                return ui.tags.img(src=HEADSHOT + r["pic"], class_="headshot", alt="", loading="lazy", onerror="this.style.visibility='hidden'") if r["pic"] else ui.div(class_="headshot")
            head = [th("rank", "#", cls="rank"), ui.tags.th("Player"), th("win_pct", "Record", "Team record"),
                    th("gp", "GP", "Games played"), *[th(k, label, tip) for k, label, _, tip in cols],
                    th("chance", "Win chance", "The model's chance that he wins the award", "num share")]
            heat = look.heats([x for x in rows if x["rank"] <= 20], [k for k, *_ in cols])
            body = []
            for r in shown:
                who = ui.div(photo(r), ui.div(ui.div(r["name"], look.icon("star") if r.get("won") else None, class_="pname"),
                                              ui.div(badge(tm(r["team"]), "xs"), f"{r['team']} \u00B7 {r['pos']}", ui.span(f"\u00B7 {r['rec']}", class_="m-only"), class_="aw-team muted")),
                             class_="aw-player")
                body.append(ui.tags.tr(
                    ui.tags.td(str(r["rank"]), class_="rank"), ui.tags.td(who), ui.tags.td(r["rec"], class_="num"),
                    ui.tags.td(str(r["gp"]), class_="num"), *[ui.tags.td(value(r[k], f), class_="num" + heat[k](r[k])) for k, _, f, _ in cols],
                    ui.tags.td(ui.HTML(f'<span class="aw-track" aria-hidden="true"><span class="aw-bar" style="width:{r["chance"] * 100:.0f}%;background:{look.solid(tm(r["team"])["color"])}"></span></span>'),
                               ui.span(pct(r["chance"])), class_="num share strong"),
                    class_="aw-won" if r.get("won") else None, title="Won the award" if r.get("won") else None))
            foot = []
            won = [r for r in rows if r.get("won")]
            if won:
                best = won[0]["rank"]
                foot.append(ui.span("Shared. The model had " + " and ".join(f"{r['name']} {ordinal(r['rank'])}" for r in won) + "." if len(won) > 1 else
                                    "The model picked him first." if best == 1 else f"The model had him {ordinal(best)}; its pick was {rows[0]['name'].rstrip('.')}."))
            if len(rows) > 5:
                foot.append(ui.tags.button("Show top 5" if expanded else "Show top 20", type="button", class_="pill small", onclick=send("nfl_aw_expand", key)))
            one = won[0] if won else rows[0] if rows and live else None
            cards.append(look.award_card(
                title, one and {"face": photo(one), "name": " and ".join(r["name"] for r in won) if won else one["name"], "team": f"{tm(one['team'])['name']}, {one['rec']}",
                                "value": pct(one["chance"]), "what": "chance the model gave the winner" if won else "chance to win", "color": tm(one["team"])["color"]},
                ui.div(ui.tags.table(ui.tags.thead(ui.tags.tr(*head)), ui.tags.tbody(*body), class_="aw-table",
                                     data_m=cols[0][1] + "|Win chance"), class_="aw-scroll")
                if rows else ui.p("No eligible players yet.", class_="muted"), foot))
        return ui.TagList(*cards)

    # ---------------------------------------------------------------- game slate
    def cur_week():
        return week() if week() is not None else meta()["current_week"]

    def game_card(g, sel):
        home, away = tm(g["home"]["abbr"]), tm(g["away"]["abbr"])
        hs, as_ = g["home"]["score"], g["away"]["score"]
        over = g["final"] and None not in (hs, as_)

        def team(s, t, won):
            x = g[s]
            return {**side(t), "sub": x["record"] + (f", {x['qb']}" if x.get("qb") else ""), "score": x["score"], "won": over and won}
        return look.game_card("nfl_game_click", g["id"], sel, time_text(g), ", ".join(x for x in (g.get("stadium"), "neutral site" if g["neutral"] else None) if x),
                              team("away", away, over and as_ > hs), team("home", home, over and hs > as_), colors(home, away), g["p_win"], spread_text(home, away, g["spread"]),
                              vegas_text(home, away, g["vegas"]), "Margin odds" if g["final"] else "Injuries & odds", MODEL,
                              (hs > as_) == (g["p_win"] > .5) if over and hs != as_ else None)

    def games_page():
        gs = games()
        wk = cur_week()
        weeks = sorted({(g["week"], g["type"]) for g in gs})
        types = dict(weeks)
        ws = [w for w, _ in weeks]
        i = ws.index(wk) if wk in ws else 0
        days = []
        near = ws[max(0, min(i - 3, len(ws) - 7)):][:7]
        for w in near:
            n_left = sum(1 for g in gs if g["week"] == w and not g["final"])
            days.append(look.day(week_label(w, types[w]), "Final" if not n_left else f"{n_left} to play", w == wk, send("nfl_week", w), " far" if abs(ws.index(w) - i) > 1 and len(near) > 3 else ""))
        prev_w, next_w = ws[max(0, i - 1)], ws[min(len(ws) - 1, i + 1)]
        rows, day = [], None
        for g in sorted((g for g in gs if g["week"] == wk), key=lambda g: (g["date"], g["time"])):
            if g["date"] != day:
                day = g["date"]
                rows.append((datetime.strptime(day, "%Y-%m-%d").strftime("%A, %B %d").replace(" 0", " "), []))
            sel = selected() == g["id"]
            rows[-1][1].append(game_card(g, sel))
            if sel:
                rows[-1][1].append(ui.div(ui.output_ui("nfl_detail"), class_="detail"))
        return ui.TagList(
            look.page_top("NFL Slate", f"{meta()['season']} season, {week_label(wk, types.get(wk, 'REG'))}"),
            look.strip(send("nfl_week", prev_w), days, send("nfl_week", next_w)),
            *([ui.TagList(ui.h2(name, class_="slate-day"), ui.div(*cards, class_="games")) for name, cards in rows]
              or [ui.div(ui.div("No games this week.", class_="empty-note"), class_="card")]))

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

        pf_l, pf_s = (g[k] if g["p_win"] >= .5 else 1 - g[k] for k in ("p_logit", "p_sim"))
        most = "Tie" if top[0] == 0 else f"{(home if top[0] > 0 else away)['abbr']} by {abs(top[0])}"
        inj = None
        if g["home"].get("injuries") is not None:
            inj = ui.TagList(
                ui.h3("Injuries to expected starters"),
                ui.div(injury_side(away, g["away"]["injuries"]), injury_side(home, g["home"]["injuries"]), class_="sides"),
                look.notes(("Points", "are what each player moves his team's margin."),
                           ("Starters", "played at least half the snaps in the games they played of the team's last 17."),
                           ("Players who miss the game", "are Out, Doubtful or on injured reserve. Questionable counts as playing. Before a week's report comes out, a player who missed the last game while listed Out stays out."),
                           ("An absence counts", "by how much of the team's rating was built in games he played. A player just hurt counts in full, and one out for months counts for little."),
                           ("Returning players and new starters", "count by the part of the rating built without them. A return is worth almost nothing on its own, while a new starter usually means the old one left."),
                           title="How injuries count"))
        c = colors(home, away)
        return ui.TagList(
            look.versus(side(away), side(home), c, g["p_win"]),
            facts(fact(f"{MODEL} spread", spread_text(home, away, g["spread"]), f"Vegas {vegas_text(home, away, g['vegas'])}" if g["vegas"] is not None else "No Vegas line"),
                  fact("Most likely margin", most, f"{top[1]:.1%} of simulations"),
                  fact("One-score game", f"{one_score:.0%}", "decided by 8 or fewer"),
                  fact("Projected total", f"{g['sim_total']:.0f}" if g.get("sim_total") else "-", f"Vegas {g['total_line']:g}" if g.get("total_line") else "No Vegas total"),
                  fact(f"{home['abbr']} covers {-g['vegas']:+g}", f"{pv:.0%}", "by the simulation") if pv is not None else None,
                  fact("Tie", f"{p_tie:.1%}", "after overtime") if p_tie >= 0.002 else None),
            inj,
            ui.h3("Chance of each final margin"),
            dist_svg(home, away, pm, g["spread"], g["vegas"], result),
            ui.div(ui.div(ui.h3("Where the spread comes from"), look.factor_bars(home, away, c, [tuple(x) for x in g["factors"]], MODEL, g["spread"])),
                   ui.div(ui.h3(f"Chance the {home['name']} cover each spread"), cover_chart(home, pm, g["spread"], g["vegas"])), class_="two-col"),
            look.notes(("The margins", f"come from {10000:,} drive-by-drive simulations, reweighted so their average matches the regression. 3 and 7 stand out because a field goal is worth 3 points and a touchdown with the extra point 7."),
                       ("Win probability", f"blends a logistic regression ({pf_l:.0%} for the favorite) with the simulation ({pf_s:.0%})."), title="How these are made"))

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

    past_picker, past_open, past_page = team_seasons.register(input, output, "nfl", DATA, lambda r, size: badge(tm(r["id"]), size), meta, lambda r: tm(r["id"])["color"])

    def rank_top(lead):
        return look.page_top("Team Rankings", lead, past_picker(str(meta()["season"])))

    def view_switch():
        return segs("nfl_rank_view", RANK_VIEWS, rank_view())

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
            return sort_th("nfl_rank_sort", k, label, (col, desc), tip, cls)
        heat = look.heats(data, ["healthy", "off_pts", "o_pass", "o_run", "def_pts", "d_pass", "d_run", "qb_pts"])
        ends = look.reach([r["rating"] for r in data])
        body = []
        for r in data:
            def cell(k, show, cls="num stat"):
                return ui.tags.td(show(r[k]), class_=cls + heat[k](r[k]))

            def one(v):
                return f"{v:+.1f}"
            body.append(ui.tags.tr(
                ui.tags.td(str(place[key(r)]), class_="rank"),
                ui.tags.td(ui.div(badge(r, "sm"), ui.span(ui.span(f"{r['city']} ", class_="city"), r["name"], ui.span(r["record"], class_="m-only"), class_="side-name"), class_="side-head")),
                ui.tags.td(r["record"], class_="num"),
                look.bar_td(one(r["rating"]), r["rating"], *ends, look.solid(r["color"])),
                cell("healthy", one, "num"),
                cell("off_pts", one, "num stat first grp"), cell("o_pass", epa), cell("o_run", epa),
                cell("def_pts", one, "num stat first grp"), cell("d_pass", epa), cell("d_run", epa),
                ui.tags.td(ui.div(r.get("qb") or "-", class_="qb-name"), ui.div(f"{r['qb_pts']:+.1f} pts", class_="muted"), class_="stat first qb-cell" + heat["qb_pts"](r["qb_pts"])),
                injured_cell([p for p in r["hurt"] if abs(p["back"]) >= 0.05])))
        head = ui.tags.thead(
            ui.tags.tr(ui.tags.th("", colspan="5", class_="grp-blank"),
                       ui.tags.th("Offense", colspan="3", class_="grp-head"),
                       ui.tags.th("Defense", colspan="3", class_="grp-head"),
                       ui.tags.th("", colspan="2", class_="grp-blank"), class_="grp-row"),
            ui.tags.tr(ui.tags.th("#"), th("team", "Team"), th("record", "Record"),
                       th("rating", "Rating", f"Points {MODEL} expects the team to beat an average healthy team by on a "
                                              "neutral field, with today's injuries", "bar-cell"),
                       th("healthy", "Healthy", "The same with every injured starter back"),
                       th("off_pts", "Pts", "Offense's share of the rating, in points", " stat first grp"),
                       th("o_pass", "Pass", "Passing offense, in EPA per dropback above league average, opponent-adjusted",
                          " stat"),
                       th("o_run", "Rush", "Rushing offense, in EPA per run above league average, opponent-adjusted", " stat"),
                       th("def_pts", "Pts", "Defense's share of the rating, in points", " stat first grp"),
                       th("d_pass", "Pass", "Pass defense, in EPA per dropback allowed below league average. "
                                            "Higher is better", " stat"),
                       th("d_run", "Rush", "Run defense, in EPA per run allowed below league average. Higher is better",
                          " stat"),
                       th("qb_pts", "Quarterback", "Expected starter and his share of the rating, in points", "stat first qb-cell"),
                       th("missing", "Injured", "Starters who miss the next game, and the points each adds back to the rating", "txt")))
        return ui.TagList(
            rank_top(f"Points {MODEL} expects each team to beat an average team by on a neutral field."),
            look.team_map([(badge(r, "sm"), r["name"], r["off_pts"], r["def_pts"]) for r in data], "Offense and defense", "Points each side adds to the rating. Quarterbacks count separately."),
            ui.div(
                ui.div(view_switch(), look.SCALE, class_="card-head"),
                ui.div(ui.tags.table(head, ui.tags.tbody(*body), class_="rank-table grp-table nfl-rank", data_m="Rating|Healthy|Offense/Pts"), class_="table-scroll"),
                look.notes(("Rating", "counts today's injuries. Healthy has every injured starter back."),
                           ("The number by an injured player", "is what his team's rating gains when he returns. It's small for a starter out for months, because the rating already comes from games without him."),
                           ("The rating adds up", "offense, defense, quarterback, injuries, and three parts not shown: success rate, special teams and how earlier Vegas lines rated the team."),
                           ("Pass and Rush", "are opponent-adjusted EPA per play against league average. For defenses, positive means allowing less.")),
                class_="card"))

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
            return sort_th("nfl_clutch_sort", f"{table}:{k}", label, (f"{table}:{col}", desc), tip, cls)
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


    def clutch_page():
        c = clutch()
        win = c["window"]
        trows = [{**r, "def_better": None if r["def_change"] is None else -r["def_change"],
                  "full": tm(r["team"])["full"],
                  "close_pct": (lambda w: (w[0] + 0.5 * (w[2] if len(w) > 2 else 0)) / max(1, sum(w)))(
                      [int(x) for x in r["close_record"].split("-")])} for r in c["teams"]]
        heat = {**look.heats(trows, ["total", "net", "off_clutch", "off_other", "off_change", "def_better", "qb_change"]),
                **{k: look.Heat([r[k] for r in trows], -1) for k in ("def_clutch", "def_other")}}
        qheat = look.heats(c["qbs"], ["clutch", "other", "change", "season_change"])

        def num(r, k, cls="num stat"):
            return ui.tags.td(epa(r.get(k)), class_=cls + (qheat if "clutch_dropbacks" in r else heat)[k](r.get(k)))
        tcols = [
            ("team", "Team", "Sort", "", lambda r: team_cell(r["team"])),
            ("close_pct", "Close games", "Record in games decided by 8 points or fewer", "",
             lambda r: ui.tags.td(r["close_record"], class_="num")),
            ("total", "Total", "Clutch EPA per play on offense minus clutch EPA per play allowed. This is how well the "
             "team plays in the clutch", "", lambda r: num(r, "total", "num strong")),
            ("net", "Change", "Offense's clutch change plus the defense's. Above zero, the team plays "
             "better than usual in the clutch", "", lambda r: num(r, "net", "num")),
            ("off_plays", "Plays", "Clutch plays on offense", " stat first grp",
             lambda r: ui.tags.td(str(r["off_plays"]), class_="num stat first grp")),
            ("off_clutch", "Clutch", "EPA per play on clutch plays", " stat", lambda r: num(r, "off_clutch")),
            ("off_other", "Other", "EPA per play on every other play", " stat", lambda r: num(r, "off_other")),
            ("off_change", "Change", "Clutch minus other", " stat", lambda r: num(r, "off_change", "num stat strong")),
            ("def_plays", "Plays", "Clutch plays on defense", " stat first grp",
             lambda r: ui.tags.td(str(r["def_plays"]), class_="num stat first grp")),
            ("def_clutch", "Clutch", "EPA per play allowed on clutch plays", " stat", lambda r: num(r, "def_clutch")),
            ("def_other", "Other", "EPA per play allowed on every other play", " stat", lambda r: num(r, "def_other")),
            ("def_better", "Change", "Other minus clutch EPA allowed. It's positive when the defense is better in the clutch",
             " stat", lambda r: num(r, "def_better", "num stat strong")),
            ("qb_change", "Quarterback", f"Expected starter's clutch change on dropbacks, each past season weighted "
                                         f"{c['decay']} times the season after it", " stat first txt",
             lambda r: ui.tags.td(ui.div(r.get("qb") or "-", class_="qb-name"),
                                  ui.div(f"{epa(r.get('qb_change'))} on {r['qb_clutch_dropbacks']:.0f} dropbacks"
                                         if r.get("qb_change") is not None
                                         else "no clutch dropbacks", class_="muted"),
                                  class_="stat first qb-cell" + heat["qb_change"](r.get("qb_change")))),
        ]
        qcols = [
            ("qb", "Quarterback", "Sort", "", lambda r: team_cell(r["team"], r["qb"])),
            ("clutch_dropbacks", "Dropbacks", "Clutch dropbacks, past seasons weighted", " stat first grp",
             lambda r: ui.tags.td(f"{r['clutch_dropbacks']:.0f}", class_="num stat first grp")),
            ("clutch", "Clutch", "EPA per clutch dropback", " stat", lambda r: num(r, "clutch")),
            ("other", "Other", "EPA per other dropback", " stat", lambda r: num(r, "other")),
            ("change", "Change", "Clutch minus other", " stat", lambda r: num(r, "change", "num stat strong")),
            ("season_clutch_dropbacks", "Dropbacks", "Clutch dropbacks this season", " stat first grp",
             lambda r: ui.tags.td(str(r["season_clutch_dropbacks"]), class_="num stat first grp")),
            ("season_change", "Change", "This season's clutch minus other", " stat",
             lambda r: num(r, "season_change")),
        ]
        by_name = {"team": lambda r: r["full"], "qb": lambda r: r["qb"]}
        return ui.TagList(
            rank_top("How each team plays when the game is close and late, compared with the rest of its plays."),
            ui.div(
                ui.div(view_switch(), look.SCALE, class_="card-head"),
                ui.h2(f"Teams, {c['season']}", style="margin-bottom:8px"),
                sort_table("team", trows, tcols, [("", 3), ("Net", 2), ("Offense", 4), ("Defense", 4), ("", 1)], by_name,
                           "Net/Total|Offense/Change|Defense/Change"),
                look.notes(("Clutch plays", f"come in the last {win['secs'] // 60} minutes of the 4th quarter, or overtime, with the offense within {win['pts']} points (two scores)."),
                           ("Total", "is the team's EPA per play on those plays minus what it allows on them."),
                           ("Change", "is EPA per play in the clutch minus every other play. For defenses, positive means allowing less in the clutch."),
                           (f"{MODEL} doesn't use these.", "A team's clutch change in odd weeks says nothing about its change in even weeks, and adding it made the predictions worse.")),
                class_="card"),
            ui.div(
                ui.h2("Quarterbacks", style="margin-bottom:8px"),
                ui.p(f"Everyone with 100 or more dropbacks this season. In the career columns, each past season counts {c['decay']} times the one after it.", class_="muted"),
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
            "short": lambda t: f"{t['abbr']} {t['season']}", "color": lambda t: tm(t["team_id"])["color"],
            "stars": {1: "Reached the conference championship", 2: "Reached the Super Bowl", 3: "Won the Super Bowl"},
            "note": " Blitz rate is recorded from 2016. Teams before that are compared on the other stats."})

    def history_page():
        used = [st for st in history()["stats"] if st["group"] in ("style", "success")]
        return ui.TagList(history_view_page(), ui.div(
            ui.h2("What's compared"), look.notes("Regular season only.", *[(f"{st['label']}:", st["desc"]) for st in used], title="See every stat"), class_="card"))

    # ---------------------------------------------------------------- game simulator
    def sim_page():
        ts = teams()
        choices = {a: t["full"] for a, t in sorted(ts.items(), key=lambda kv: kv[1]["full"])}
        top = sorted(ts.values(), key=lambda t: -t["net"])
        return ui.TagList(
            look.page_top("Game Simulator", f"Pick any two teams, and {MODEL} plays the game thousands of times."),
            ui.div(
                ui.div(ui.input_select("nfl_sim_away", "Away team", choices, selected=top[1]["abbr"]),
                       ui.tags.button(look.icon("swap"), "Swap", type="button", class_="pill", onclick="Shiny.setInputValue('nfl_sim_swap', Date.now(), {priority: 'event'})"),
                       ui.input_select("nfl_sim_home", "Home team", choices, selected=top[0]["abbr"]),
                       class_="sim-pick"),
                ui.div(ui.input_select("nfl_rest_away", "Away team's rest", REST, selected="7"),
                       ui.input_select("nfl_rest_home", "Home team's rest", REST, selected="7"),
                       class_="sim-pick"),
                ui.div(ui.input_checkbox("nfl_sim_neutral", "Neutral site"),
                       ui.input_checkbox("nfl_sim_playoff", "Playoff game"), class_="sim-opts"),
                ui.output_ui("nfl_sim_result"),
                class_="card"),
            ui.div(ui.h2("Team comparison", style="margin-bottom:10px"), ui.output_ui("nfl_sim_compare"), class_="card"))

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
        c = colors(home, away)
        return ui.div(
            look.versus(side(away), side(home), c, p_home, [ui.div(spread_text(home, away, final), class_="big"), ui.div(f"{MODEL}'s spread" + (", divisional game" if div else ""), class_="sub")]),
            facts(fact("Most likely result", most, f"{top[1]:.1%} of simulations"), fact("Projected total", f"{mu['total']:.0f}", "points"),
                  fact(f"{(home if p_home >= .5 else away)['abbr']} to win", " and ".join(look.pct(p if p_home >= .5 else 1 - p) for p in (p_logit, p_sim)), "by regression and by simulation")),
            ui.h3("Chance of each final margin"),
            dist_svg(home, away, pm, final),
            ui.h3("Where the spread comes from"), look.factor_bars(home, away, c, rows, MODEL, final),
            look.notes(("The margins", f"come from playing this matchup drive by drive {sum(mu['n']):,} times with both teams' current ratings, reweighted so their average matches the regression."),
                       ("Injuries", "other than the starting quarterback aren't included here."), title="How this is made"))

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
            ("Seconds per play, against average", "pace", lambda r: "-" if r["pace"] is None else f"{r['pace']:.2f}x", None),
        ]
        rows = []
        for label, k, fmt, high in stats:
            vals = sorted(((r[k] if r[k] is not None else -9) for r in all_t), reverse=high is not False)
            va, vh = (x[k] if x[k] is not None else -9 for x in (away, home))
            best = None if high is None or va == vh else "a" if (va > vh) == bool(high) else "h"
            rows.append((label, fmt(away), fmt(home), vals.index(va) + 1, vals.index(vh) + 1, best, len(all_t)))
        rows.append(("Expected starting QB", away.get("qb") or "-", home.get("qb") or "-", None, None, None, len(all_t)))
        return look.compare_table(side(away), side(home), colors(home, away), rows,
                                  "Bars and small numbers show each team's rank. EPA per play is opponent-adjusted, against league average. For defenses, positive means allowing less.")

    # ---------------------------------------------------------------- about
    def about_page():
        a, m = about(), meta()
        co = m["coefs"]
        c1, sd1, c2 = co["stage1"], co["stage1_sd"], co["stage2"]
        first, last = co["train"]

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
            return ui.tags.tr(ui.tags.td(ui.div(label, class_="strong"), ui.div(desc, class_="muted")),
                              look.effect(e, biggest, "full effect, on or off" if sd is None else f"1 SD = {sd:.3g}"),
                              ui.tags.td(f"{coef:+.3f}" if abs(coef) < 1 else f"{coef:+.2f}", class_="num"))
        sim = a.get("sim")
        sim_card = None
        if sim:
            sim_card = ui.div(
                ui.h2("The drive simulation"),
                ui.p(f"{MODEL} plays every game thousands of times, one drive at a time. In past games, these results came up about as often in the simulation as on the field."),
                facts(fact("Margin of exactly 3", f"{sim['pred_abs3']:.1%}", f"actual {sim['actual_abs3']:.1%}"),
                      fact("Margin of exactly 7", f"{sim['pred_abs7']:.1%}", f"actual {sim['actual_abs7']:.1%}"),
                      fact("Ties", f"{sim['pred_tie']:.2%}", f"actual {sim['actual_tie']:.2%}"),
                      fact("Win chance log loss", f"{sim['logloss_sim']:.3f}", f"logistic {sim['logloss_logit']:.3f}" + (f", blend {sim['logloss_blend']:.3f}" if sim.get("logloss_blend") else ""))),
                look.notes(
                    ("A drive", "starts where the last one left the ball and ends in one of eight ways: reaching the red zone, a long touchdown, a field goal try, a punt, a turnover, a defensive "
                     "touchdown, a turnover on downs or a safety."),
                    ("The odds", "come from a multinomial logistic regression on both teams' passing and rushing ratings, the QB, 4th-down aggressiveness, weather, field position, score and clock. "
                     "Trailing teams hurry and take more risk late, and leading teams run the clock."),
                    ("Red-zone trips", "end in a touchdown, field goal try or turnover by the teams' red-zone rates. Field goals are made or missed by distance, wind and cold. Drive length and the "
                     "next drive's start come from real drives, scaled by each offense's pace."),
                    ("Overtime", "follows that season's rules. In the regular season from 2025 on, it lasts 10 minutes, both teams get the ball even after a touchdown, and the game can end tied. In the "
                     "playoffs, periods repeat until someone wins."),
                    ("Reweighting", "shifts the simulated margins so their average equals the regression's, and every margin stays a whole number. A bell curve can't do that."),
                    ("The backtest", f"covers {sim['games']:,} games from {sim['seasons'][0]} to {sim['seasons'][1]}, out of sample. Lower log loss is better. The blend ({m['w_logit']:.0%} logistic, "
                     f"{1 - m['w_logit']:.0%} simulation this season) is the mix that did best in the seasons before."), title="How a game is simulated"),
                class_="card about")
        return ui.TagList(
            look.about_top(MODEL, f"{MODEL} predicts the final margin of every NFL game and each team's chance to win, using only what's known before kickoff.", [
                ("The name", "Logistic And Monte-carlo Adjusted Ratings. A logistic regression and a simulation turn opponent-adjusted team ratings into win chances. The simulation plays each game thousands of times."),
                ("The margin", f"A ridge regression on games from {first} to {last}, each input the home team's number minus the away team's. It's fit to a blend of each past game's final margin (25%) and "
                 "closing Vegas spread (75%). The line on the game being predicted is never used."),
                ("Win probability", f"NFL games end on some margins, such as 3 and 7, far more than others, so {MODEL} blends a logistic regression ({m['w_logit']:.0%} this season) with a drive-by-drive simulation centered on the regression's margin."),
                ("Ratings", "Every team is rated on passing and rushing, on offense and defense, in expected points added (EPA) per play. Each rating moves after every game, given the opponent, and "
                 "regresses toward average between seasons. Garbage time counts a quarter.")]),
            ui.div(
                ui.h2(f"How it's doing in {a['season']}"),
                facts(fact("Winners picked", f"{cur['picked_pct']:.1f}%" if n else "-", f"of {n} games" if n else None),
                      fact("Average miss", f"{cur['mae_lamar']:.1f} pts" if n else "-", f"Vegas {cur['mae_vegas']:.1f}" if n else None),
                      fact("Standard error", f"{cur['rmse_lamar']:.1f} pts" if n else "-", f"Vegas {cur['rmse_vegas']:.1f}" if n else None),
                      fact("Log loss, logistic", f"{cur['logloss_logit']:.3f}" if n else "-", f"Vegas {cur['logloss_vegas']:.3f}" if n else None)),
                ui.h3("How far off each game was"),
                look.error_hist(a["pairs"], co["sd"]) if a["pairs"] else ui.div("No games yet.", class_="empty-note"),
                ui.p(f"Since 2023, on seasons its tuning never saw, its standard error is {ho.get('rmse_lamar', 0):.1f} points against Vegas's {ho.get('rmse_vegas', 0):.1f}, and it picked {ho.get('picked_pct', 0):.1f}% of "
                     "winners.", class_="muted") if ho else None,
                class_="card about"),
            sim_card,
            ui.div(
                ui.h2("The variables"),
                ui.p("How many points a typical gap between two teams is worth, biggest first. A typical gap is one standard deviation (SD). Variables worth under 0.05 points are left out, and so are "
                     "injuries below each position's top tier.", class_="muted"),
                ui.tags.table(ui.tags.thead(ui.tags.tr(ui.tags.th("Variable"), ui.tags.th("Points per 1 SD"), ui.tags.th("Coefficient", title="Points per unit"))),
                              ui.tags.tbody(*[var_row(*it) for it in top_items],
                                            *[ui.tags.tr(ui.tags.td(ui.div(STAGE2_TXT[k][0], class_="strong"), ui.div(STAGE2_TXT[k][1], class_="muted")), ui.tags.td(text, class_="eff"),
                                                         ui.tags.td(coef, class_="num"))
                                              for k, text, coef in (("div_base", f"{c2['div_base']:+.3f} x margin", f"{c2['div_base']:+.3f}"), ("bias_diff", "per point of gap", f"{c2['bias_diff']:+.2f}"))]),
                              class_="vars"),
                class_="card about"),
        )

    return tabs, page, updated
