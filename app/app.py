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

import nfl_pages

HERE = Path(__file__).parent
DATA = HERE / "data"

SPORTS = ["NBA", "CBB", "WNBA", "NFL", "CFB"]
LIVE_SPORTS = {"NBA", "NFL"}
MODEL = "Grayson Alpha"   # the NBA model's name
ROTATION_MPG = 12   # injured players shown on Power Rankings: rotation players only
# Power Rankings stat groups: (key in history.json raw, column label, tooltip, format)
RANK_GROUPS = {
    # ortg/drtg/net here are the season's ratings with 3-point luck taken out (rankings.json season_x)
    "ratings": ("Ratings", [
        ("ortg", "Off. rtg", "Offensive rating, 3P luck-adjusted: points scored per 100 possessions, with "
         "made threes replaced by what the shots were expected to make", "1"),
        ("drtg", "Def. rtg", "Defensive rating, 3P luck-adjusted: points allowed per 100 possessions, with "
         "opponents' made threes replaced by what the shots were expected to make (lower is better)", "1"),
        ("net", "Net rtg", "Net rating, 3P luck-adjusted: off. rating minus def. rating", "+1"),
        ("pace", "Pace", "Possessions per 48 minutes", "1")]),
    "factors": ("Four factors", [
        ("efg", "eFG%", "Effective field goal %: 3s count 1.5 times", "pct"),
        ("tov_pct", "TOV%", "Turnovers per possession (lower is better)", "pct"),
        ("oreb_pct", "OREB%", "Share of their own misses they rebound", "pct"),
        ("ft_rate", "FT rate", "Free throw attempts per field goal attempt", "pct")]),
    "style": ("Shot mix", [
        ("rim", "Rim", "% of shots at the rim", "pct"),
        ("mid", "Mid", "% of shots mid-range", "pct"),
        ("three", "3PT", "% of shots from 3", "pct"),
        ("ast_pct", "AST%", "Share of made baskets that were assisted", "pct")]),
}
RANK_STAT_KEYS = [k for _, cols in RANK_GROUPS.values() for k, *_ in cols]
RANK_ASC = {"team", "drtg", "tov_pct"}   # columns whose first click sorts low to high
LUCK_ADJ = {"ortg", "drtg", "net"}       # Ratings columns taken from rankings.json season_x
PLAYER_VIEWS = [("rapm", "RAPM"), ("threes", "3 Point")]   # Player Rankings: what to rank by
RAPM_ASC = {"name", "team"}               # RAPM columns whose first click sorts low to high
RAPM_SPANS = [("season", "This season"), ("three", "3 years"), ("model", "Model value")]
RAPM_MIN = {"season": [250, 500, 1000, 1500], "three": [1000, 2500, 5000, 7500],   # possessions
            "model": [100, 250, 500, 750]}                                          # minutes
THREES_ASC = {"name", "team"}            # 3 Point columns whose first click sorts low to high
THREES_MIN = [25, 50, 100, 200]          # minimum-attempt choices in the 3 Point view
TALENT_TIP = ("Points of 3P% above what an average NBA shooter would make on the same shots. Recent threes count "
              "most; small samples lean on his volume, free throws and mid-range shooting")
CLUTCH_ASC = {"team", "drtg_clutch", "drtg_other", "drtg_change"}   # same, for the clutch table
PAGES = [("games", "Games Today"), ("rankings", "Power Rankings"), ("players", "Player Rankings"),
         ("sim", "Game Simulator"),
         ("history", "Historical Comparison"), ("awards", "Award Leaders"), ("about", "About")]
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
    note = MODEL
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
                           title=f"Player value {p['value']:+.1f} per 100 possessions (0 = average player, "
                                 "-2 = replacement level). Worth = how much the projected margin moves "
                                 "if he plays instead of sitting."),
                   played, class_="plabel")


def cover_chart(game, spread, sd):
    """Probability the home team covers each line from +30 to -30 (inline SVG)."""
    W, H, L, R, T, B = 640, 296, 48, 16, 50, 36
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
    marks = []   # (line, css class, label): one row each above the plot, so labels never overlap
    fair = -spread
    if -30 <= fair <= 30:
        marks.append((fair, "fair", "mark", f"{MODEL} {fair:+.1f}"))
    v = game.get("vegas")
    if v is not None and -30 <= -v <= 30:
        pv = ncdf((spread - v) / sd)
        marks.append((-v, "vegas", "mark vegas-t", f"Vegas {-v:+.1f}: {pv:.0%}"))
    hs, as_ = game["home"].get("score"), game["away"].get("score")
    if game["category"] == "final" and hs is not None and as_ is not None and hs != as_:
        # the realized result: the spread at which this game would have been a push
        res = as_ - hs
        if -30 <= res <= 30:
            won = game["home"] if hs > as_ else game["away"]
            marks.append((res, "result", "mark result-t", f"Result: {won['abbr']} by {abs(hs - as_)}"))
    for row, (line, cls, tcls, label) in enumerate(marks):
        x, y = px(line), 13 + row * 14
        anchor, tx = ("end", x - 4) if x > L + (W - L - R) * 0.6 else ("start", x + 4)
        parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T - 4}" y2="{H - B}" class="{cls}"/>'
                     f'<text x="{tx:.1f}" y="{y}" text-anchor="{anchor}" class="{tcls}">{label}</text>')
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
     "(each game back counts 3% less) and last season's rating filling in early on. 3-point luck is taken out on both ends: made threes are "
     "replaced by what each shot was expected to make: the league make rate for a three of its "
     "distance and type (corner, pull-up, fastbreak, second chance) plus the shooter's skill above "
     "the quality of his shots, from his past seasons (with a bump for young players, who improve) "
     "and this season, regressed toward what shooters with his volume make."),
    ("rvor_edge", "Roster strength",
     "Each available player's box-score value above a replacement-level player, weighted by the minutes "
     "he's expected to play. Injuries lower it. A player's value starts from his box score and moves with how his teams do with him on the floor "
     "(adjusted plus-minus). The box-score part blends this season with "
     "a prior from his past seasons (each one back counting half as much, adjusted for age: players "
     "improve through about their sixth season, then slip, faster from their tenth)."),
    ("home_court", "Home court", "1 when the home team is at home, 0 at a neutral site."),
    ("no_fans", "No fans", "1 for games without crowds (the 2020 bubble) or with few fans (2020-21)."),
    ("b2b_diff", "Back-to-back", "1 if the team also played the night before."),
    ("sos_diff", "Strength of schedule", "Average net rating of the opponents a team has faced so far."),
    ("momentum_diff", "Momentum", "Net rating over the last 10 games minus the season net rating."),
    ("eliminated_diff", "Eliminated", "Final 20 games: 1 if the team is out of, or more than 4 games from, the play-in."),
    ("tank_diff", "Tanking", "Final 20 games: 1 for a bottom-five record (draft lottery incentive)."),
    ("race_diff", "Seeding race", "Final 20 games: 1 if within 3 games of a playoff or play-in line."),
    ("secure_diff", "Clinched", "Final 20 games: 1 once a playoff spot is locked up (rest risk)."),
]
VEGAS_GAP = ("bias_diff", "Vegas gap",
             "How far the model's predictions have run above the Vegas line in the team's games this season, "
             "recent games counting more. A team the model keeps rating above Vegas gets marked down.")
VARIABLES = FEATURES[:7] + [VEGAS_GAP] + FEATURES[7:]


def std_effects(stage1, no_line, coefs):
    """Points of margin for a 1-standard-deviation change in each input (home minus away).
    Home court is 1 in nearly every game (its SD is about 0.03), so it gets its full effect."""
    sd = dict(stage1.get("x_sd", {}), **no_line.get("x_sd", {}))
    out = {k: (coefs[k] * sd[k], sd[k]) for k in coefs if k in sd}
    out["home_court"] = (coefs["home_court"], None)
    return out


def model_coefs(stage1, no_line):
    """Coefficients (and standard errors) of the single regression the site describes:
    each input's coefficient is its base coefficient times the my-line scale, plus the Vegas gap."""
    c = no_line["coef"]["my_line"]
    coefs = {k: c * v for k, v in stage1["coef"].items()}
    ses = {k: c * v for k, v in stage1["se"].items()}
    coefs["bias_diff"], ses["bias_diff"] = no_line["coef"]["bias_diff"], no_line["se"]["bias_diff"]
    return coefs, ses
def _rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def matchup_colors(home, away):
    """Each team's own color; when the two are hard to tell apart (e.g. two navies or two reds),
    the away team's color is lightened toward white."""
    hc, ac = TEAM_COLORS.get(home["abbr"], "#257de0"), TEAM_COLORS.get(away["abbr"], "#f47230")
    if math.dist(_rgb(hc), _rgb(ac)) < 110:
        ac = "#" + "".join(f"{round(v + (255 - v) * 0.55):02x}" for v in _rgb(ac))
    return hc, ac


def coef_txt(x):
    return f"{x:+.1f}"


def fmt_coef(x):
    return f"{x:+.3f}" if abs(x) < 1 else f"{x:+.2f}"


def error_hist_svg(pairs, sd):
    """Histogram of errors (actual minus predicted home margin), 3-point bins from -45 to +45,
    with the bell curve the model assumes (mean 0, standard deviation sd) scaled to the counts."""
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
    step = next(s for s in (5, 10, 20, 25, 50, 100, 200) if top / s <= 5)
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
        if v == 0:
            continue
        lo_i = lo + i * width
        rng = (f"{lo_i:+d} to {lo_i + width:+d}" if 0 < i < nb - 1
               else (f"{lo + width:+d} or less" if i == 0 else f"{lo_i:+d} or more"))
        parts.append(f'<rect x="{L + i * bw + 1:.1f}" y="{py(v):.1f}" width="{bw - 2:.1f}" '
                     f'height="{py(0) - py(v):.1f}" rx="2" class="h-pred"><title>{v} games where the home team '
                     f'did {rng} points vs. the prediction</title></rect>')
    pts = " ".join(f"{px(x):.1f},{py(curve(x)):.1f}" for x in [lo + i * 0.5 for i in range(int(nb * width / 0.5) + 1)])
    parts.append(f'<polyline points="{pts}" class="h-curve" fill="none"/>')
    lx = sd * 1.15
    parts.append(f'<text x="{px(lx) + 6:.1f}" y="{py(curve(lx)) - 6:.1f}" class="mark">Bell curve the model '
                 f'assumes (SD {sd:.1f})</text>')
    for v in range(-45, 46, 15):
        parts.append(f'<text x="{px(v):.1f}" y="{H - B + 16}" class="axis" text-anchor="middle">{v:+d}</text>'
                     .replace(">+0<", ">0<"))
    parts.append(f'<text x="{L + pw / 2:.1f}" y="{H - 6}" class="axis-title" text-anchor="middle">'
                 'Actual minus predicted home margin (points)</text></svg>')
    return ui.HTML("".join(parts))


def donut_svg(home, away, p_home):
    """Win probability as a two-slice donut in the teams' colors."""
    home_color, away_color = matchup_colors(home, away)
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
        + arc(p_home, 0, home_color, f'{home["abbr"]} wins: {p_home:.1%}')
        + arc(1 - p_home, p_home, away_color, f'{away["abbr"]} wins: {1 - p_home:.1%}')
        + f'<text x="{size / 2}" y="{size / 2 - 4}" text-anchor="middle" class="donut-big">{pf:.0%}</text>'
        f'<text x="{size / 2}" y="{size / 2 + 20}" text-anchor="middle" class="donut-sub">{fav["abbr"]} win</text>'
        '</svg>')


def simulate(home, away, neutral, b2b_h, b2b_a, out_h, out_a, coef, nl):
    """Grayson Alpha for any matchup: (home margin, breakdown rows of (label, home, away, points)).
    Each input's points use the combined coefficient (base coefficient x my-line scale)."""
    c, d = nl["coef"]["my_line"], nl["coef"]["bias_diff"]
    k = {f: c * v for f, v in coef.items()}
    fh, fa = home["feat"], away["feat"]
    rv_h, rv_a = roster(home["players"], out_h), roster(away["players"], out_a)
    standings = sum(k[f"{f}_diff"] * (fh[f] - fa[f]) for f in ("eliminated", "tank", "race", "secure"))
    rows = [
        ("Net rating, 3P luck-adjusted", f"{fh['net']:+.1f}", f"{fa['net']:+.1f}",
         k["net_edge_dc"] * (fh["net"] - fa["net"])),
        ("Roster strength", f"{rv_h:.1f}", f"{rv_a:.1f}", k["rvor_edge"] * (rv_h - rv_a)),
        ("Home court", "neutral" if neutral else "home", "neutral" if neutral else "away",
         0.0 if neutral else k["home_court"]),
        ("Back-to-back", "yes" if b2b_h else "no", "yes" if b2b_a else "no", k["b2b_diff"] * (b2b_h - b2b_a)),
        ("Strength of schedule", f"{fh['sos']:+.1f}", f"{fa['sos']:+.1f}", k["sos_diff"] * (fh["sos"] - fa["sos"])),
        ("Momentum", f"{fh['momentum']:+.1f}", f"{fa['momentum']:+.1f}",
         k["momentum_diff"] * (fh["momentum"] - fa["momentum"])),
        ("Vegas gap", f"{home['bias']:+.2f}", f"{away['bias']:+.2f}", d * (home["bias"] - away["bias"])),
        ("Late-season standings", "", "", standings),
    ]
    return sum(r[3] for r in rows), rows


# --------------------------------------------------------------------- historical comparison
HIST_MODES = {"overall": "Overall", "style": "Play style", "success": "Success", "custom": "Custom stats"}


def fmt_stat(v, fmt):
    if v is None:
        return "-"
    if fmt == "pct":
        return f"{v * 100:.1f}%" if v < 1.5 else f"{v:.1f}%"
    if fmt == "height":
        ft, inch = divmod(v, 12)
        return f"{int(ft)}' {inch:.1f}\""
    if fmt == "+1":
        return f"{v:+.1f}"
    return f"{v:.1f}"


def hist_distance(a, b, mode, style, custom):
    """Gap between two team-seasons in season standard deviations: the root-mean-square difference
    of their standardized stats. Overall gives play style and success equal weight."""
    def rms(keys):
        return math.sqrt(sum((a["z"][k] - b["z"][k]) ** 2 for k in keys) / len(keys)) if keys else 0.0
    if mode == "style":
        return rms(style)
    if mode == "success":
        return rms(["net"])
    if mode == "custom":
        return rms(custom)
    return math.sqrt((rms(style) ** 2 + rms(["net"]) ** 2) / 2)


def hist_map_svg(h, sel, near, xkey):
    """Every team-season by one chosen stat (x) and net rating (y), both standardized within the
    season; the selected team as its logo, its closest matches in blue. Clicking a dot selects it."""
    W, H, L, R, T, B = 760, 440, 46, 16, 16, 52
    teams = h["teams"]
    meta_ = {st["key"]: st for st in h["stats"]}[xkey]
    sdist = {t["key"]: t["z"][xkey] for t in teams}
    xlo = max(-4, math.floor(min(sdist.values())))
    xhi = min(4, math.ceil(max(sdist.values())))
    ylo, yhi = -3.5, 3.5
    pw, ph = W - L - R, H - T - B
    def px(v):
        return L + (max(xlo, min(xhi, v)) - xlo) / (xhi - xlo) * pw
    def py(v):
        return T + ph * (1 - (max(ylo, min(yhi, v)) - ylo) / (yhi - ylo))
    def tip(t):
        return (f'{t["season"]} {t["name"]}, {t["w"]}-{t["l"]}, net rating {t["raw"]["net"]:+.1f}, '
                f'{meta_["label"].lower()} {fmt_stat(t["raw"][xkey], meta_["fmt"])}')
    parts = [f'<svg viewBox="0 0 {W} {H}" class="chart hmap" role="img" aria-label="Map of every team-season '
             'by play style and success" onclick="const k=event.target.dataset.k;'
             'if(k)Shiny.setInputValue(\'hist_pick\',k,{priority:\'event\'})">']
    for v in range(-3, 4):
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
                     f'data-k="{t["key"]}"><title>{tip(t)}</title></circle>')
    sx, sy = px(sdist[sel["key"]]), py(sel["y"])
    taken = [(sx - 17, sy - 17, sx + 17, sy + 17)]   # the logo, the blue dots, then each placed label
    taken += [(px(sdist[t["key"]]) - 6, py(t["y"]) - 6, px(sdist[t["key"]]) + 6, py(t["y"]) + 6) for t, _ in near]
    labels = []
    for i, (t, d) in enumerate(near):
        x, y = px(sdist[t["key"]]), py(t["y"])
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" class="hd near" data-k="{t["key"]}">'
                     f'<title>#{i + 1}: {tip(t)}, distance {d:.2f}</title></circle>')
        if i >= 6:
            continue
        txt = f'{t["abbr"]} {t["season"][2:4]}-{t["season"][5:]}'
        w, hgt = 7.4 * len(txt) + 4, 13
        for bx, by, anchor in ((x + 8, y - 6, "start"), (x - 8 - w, y - 6, "end"), (x - w / 2, y - 22, "middle"),
                               (x - w / 2, y + 9, "middle")):
            box = (bx, by, bx + w, by + hgt)
            if L <= bx and bx + w <= W - R and all(box[2] < o[0] or box[0] > o[2] or box[3] < o[1] or box[1] > o[3]
                                                     for o in taken):
                taken.append(box)
                tx = {"start": bx, "end": bx + w, "middle": bx + w / 2}[anchor]
                labels.append(f'<text x="{tx:.1f}" y="{by + 10:.1f}" class="hd-lbl" text-anchor="{anchor}">{txt}</text>')
                break
    parts += labels
    x, y = sx, sy
    parts.append(f'<image href="{LOGO_URL.format(id=sel["team_id"])}" x="{x - 15:.1f}" y="{y - 15:.1f}" '
                 f'width="30" height="30"><title>{tip(sel)}</title></image>')
    parts.append(f'<text x="{L}" y="{H - 8}" class="axis-title">\u2190 lower</text>'
                 f'<text x="{W - R}" y="{H - 8}" class="axis-title" text-anchor="end">higher \u2192</text>'
                 f'<text x="{L + pw / 2:.1f}" y="{H - 8}" class="axis-title" text-anchor="middle">'
                 f'{meta_["label"]} vs. its season (SD)</text>'
                 f'<text x="14" y="{T + ph / 2:.1f}" class="axis-title" text-anchor="middle" '
                 f'transform="rotate(-90 14 {T + ph / 2:.1f})">Success: net rating vs. its season (SD)</text></svg>')
    return ui.HTML("".join(parts))


# Award Leaders: (key, title, stat columns). A column is (row key, label, format, tooltip).
HEADSHOT_URL = "https://cdn.nba.com/headshots/nba/latest/260x190/{id}.png"
_PTS = ("pts_pg", "PTS", "1", "Points per game")
_REB = ("reb_pg", "REB", "1", "Rebounds per game")
_AST = ("ast_pg", "AST", "1", "Assists per game")
_MIN = ("mpg", "MIN", "1", "Minutes per game")
_BPM = ("bpm", "BPM", "+1", "Box plus/minus: points per 100 possessions above an average player")
_WAR = ("war", "WAR", "1", "Wins above replacement over 82 games at this rate and share of minutes")
AWARD_INFO = [
    ("mvp", "Most Valuable Player", [_PTS, _REB, _AST, ("stocks_pg", "STL+BLK", "1", "Steals plus blocks per game"),
                                     ("ts", "TS%", "pct", "True shooting %"), _BPM, _WAR]),
    ("dpoy", "Defensive Player of the Year", [
        ("blk_pg", "BLK", "1", "Blocks per game"), ("stl_pg", "STL", "1", "Steals per game"),
        ("dreb_pg", "DREB", "1", "Defensive rebounds per game"),
        ("dbpm", "DBPM", "+1", "Defensive box plus/minus"),
        ("dwar", "DWAR", "1", "Defensive wins above replacement over 82 games"),
        ("team_drtg_rel", "Team DRtg", "+1", "Team defensive rating vs. the league (negative is better)")]),
    ("roy", "Rookie of the Year", [_MIN, _PTS, _REB, _AST, _BPM, _WAR]),
    ("smoy", "Sixth Man of the Year", [("bench_gp", "Bench G", "0", "Games off the bench"), _MIN, _PTS, _REB, _AST,
                                       _BPM, _WAR]),
    ("mip", "Most Improved Player", [("pts_pg", "PTS", "chg:pts_pg_chg", "Points per game (change from last season)"),
                                     ("mpg", "MIN", "chg:mpg_chg", "Minutes per game (change from last season)"),
                                     ("war", "WAR", "chg:war_chg", "WAR (change from last season)"), _BPM]),
]
AWARD_ASC = {"rank", "team_drtg_rel"}
# most a single player can get: every first-place vote, as a share of the points on each ballot
AWARD_MAX = {"mvp": 10 / 26, "dpoy": 5 / 9, "roy": 5 / 9, "smoy": 5 / 9, "mip": 5 / 9}
# methodology: (who is a candidate, what the model looks at)
AWARD_METHOD = {
    "mvp": ("Players averaging 20+ minutes who have played at least half their team's games.",
            "WAR, team win %, share of games played, and points, rebounds, assists and steals + blocks "
            "per game."),
    "dpoy": ("Same as MVP.",
             "Defensive WAR, team win %, team defensive rating, blocks, steals and defensive rebounds per "
             "game, and last season's DPOY votes."),
    "roy": ("Rookies who have played at least a quarter of their team's games.",
            "WAR, team win %, share of games played, and points, rebounds, assists and steals + blocks "
            "per game."),
    "smoy": ("Players who came off the bench in more than half their games.",
             "WAR, team win %, share of his games off the bench, share of his team's minutes, and points, "
             "rebounds, assists and steals + blocks per game."),
    "mip": ("Players with 20+ games last season and no MVP votes last season (no MIP winner since "
            "1996-97 had any).",
            "Change from last season in WAR, points and minutes per game, points per game against his best "
            "past season, share of his team's minutes, team win %, and whether he has ever had MVP votes."),
}   # columns whose first click sorts low to high


def win_chance(p):
    return "-" if p is None else "<1%" if p < 0.01 else ">95%" if p > 0.95 else f"{p * 100:.0f}%"


def award_cell(r, key, fmt):
    v = r.get(key)
    if v is None:
        return "-"
    if fmt == "0":
        return f"{v:.0f}"
    if fmt == "pct":
        return f"{v * 100:.1f}"
    if fmt == "+1":
        return f"{v:+.1f}"
    if fmt.startswith("chg:"):
        c = r.get(fmt[4:])
        return ui.TagList(f"{v:.1f}", ui.span(f" {c:+.1f}", class_="muted chg") if c is not None else "")
    return f"{v:.1f}"


# ---------------------------------------------------------------- layout

app_ui = ui.page_fluid(
    ui.head_content(
        ui.tags.title("Mindlin's Metrics"),
        ui.tags.meta(name="viewport", content="width=device-width, initial-scale=1"),
        # the page is English; without this Chrome guesses (often Hungarian) and offers to translate
        ui.tags.meta(name="google", content="notranslate"),
        ui.include_css(HERE / "www" / "styles.css"),
        ui.include_js(HERE / "www" / "chart.js"),
        ui.include_js(HERE / "www" / "leaderboards.js"),
    ),
    ui.div(ui.div(ui.span("Mindlin's", class_="b1"), ui.span(" Metrics", class_="b2"), class_="brand"),
           class_="topbar"),
    ui.output_ui("sport_bar"),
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

    @reactive.file_reader(DATA / "awards.json", interval_secs=60)
    def awards_now():
        return json.loads((DATA / "awards.json").read_text(encoding="utf-8"))

    awards_past = json.loads((DATA / "awards_past.json").read_text(encoding="utf-8"))

    @reactive.file_reader(DATA / "rankings.json", interval_secs=60)
    def rankings():
        return json.loads((DATA / "rankings.json").read_text(encoding="utf-8"))

    @reactive.file_reader(DATA / "threes.json", interval_secs=600)
    def threes():
        return json.loads((DATA / "threes.json").read_text(encoding="utf-8"))

    @reactive.file_reader(DATA / "rapm.json", interval_secs=600)
    def rapm():
        return json.loads((DATA / "rapm.json").read_text(encoding="utf-8"))

    @reactive.file_reader(DATA / "clutch.json", interval_secs=600)
    def clutch():
        return json.loads((DATA / "clutch.json").read_text(encoding="utf-8"))

    @reactive.file_reader(DATA / "teams.json", interval_secs=60)
    def sim_teams():
        return json.loads((DATA / "teams.json").read_text(encoding="utf-8"))

    @reactive.file_reader(DATA / "about.json", interval_secs=60)
    def about():
        return json.loads((DATA / "about.json").read_text(encoding="utf-8"))

    @reactive.file_reader(DATA / "rosters.json", interval_secs=300)
    def hist_rosters():
        return json.loads((DATA / "rosters.json").read_text(encoding="utf-8"))

    @reactive.file_reader(DATA / "history.json", interval_secs=300)
    def hist():
        h = json.loads((DATA / "history.json").read_text(encoding="utf-8"))
        h["by_key"] = {t["key"]: t for t in h["teams"]}
        return h

    def day_games(d):
        meta()  # re-read when the data refreshes
        path = DATA / "games" / f"{d}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    current_page = reactive.value("games")
    selected = reactive.value(None)
    sport = reactive.value("NBA")
    nfl_tabs, nfl_page, nfl_updated = nfl_pages.register(input, output, session)

    @reactive.effect
    @reactive.event(input.sport)
    def _sport():
        if input.sport() in LIVE_SPORTS:
            sport.set(input.sport())

    @render.ui
    def sport_bar():
        items = []
        for s in SPORTS:
            if s in LIVE_SPORTS:
                items.append(ui.tags.a(s, class_="sport" + (" active" if s == sport() else ""),
                                       onclick=f"Shiny.setInputValue('sport', '{s}', {{priority: 'event'}})"))
            else:
                items.append(ui.span(s, class_="sport soon", title="Coming soon"))
        return ui.div(*items, class_="sportbar")
    day = reactive.value(None)

    @reactive.effect
    @reactive.event(input.nav)
    def _nav():
        if input.nav() in {k for k, _ in PAGES}:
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
        if sport() == "NFL":
            return nfl_updated()
        t = datetime.fromisoformat(meta()["updated_at"])
        return f"Updated {t.strftime('%b %d, %I:%M %p').replace(' 0', ' ')} ET"

    @render.ui
    def page_tabs():
        if sport() == "NFL":
            return nfl_tabs()
        items = []
        for key, label in PAGES:
            items.append(ui.tags.a(label, class_="tab" + (" active" if current_page() == key else ""),
                                   onclick=f"Shiny.setInputValue('nav', '{key}', {{priority: 'event'}})"))
        return ui.div(*items, class_="tabs")

    @render.ui
    def page():
        if sport() == "NFL":
            return nfl_page()
        return {"games": games_page, "rankings": rankings_page, "players": players_page, "sim": sim_page,
                "history": history_page,
                "awards": awards_page, "about": about_page}[current_page()]()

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
        # change measured against the default players out
        dh = [str(p["id"]) for p in g["players"]["home"] if p["out"]]
        da = [str(p["id"]) for p in g["players"]["away"] if p["out"]]
        delta = spread - project(g, meta()["coef_roster"], dh, da)[0]
        fav = g["home"] if spread >= 0 else g["away"]
        fav_wp = wp if spread >= 0 else 1 - wp
        actual = None
        if g["category"] == "final" and g["home"].get("score") is not None:
            m = g["home"]["score"] - g["away"]["score"]
            actual = f"Actual: {g['home']['abbr']} {m:+d}"
        return ui.div(
            ui.div(
                ui.div(ui.div(MODEL, class_="label"), ui.div(spread_text(g, spread), class_="big")),
                ui.div(ui.div("Win probability", class_="label"), ui.div(f"{fav['abbr']} {fav_wp:.0%}", class_="big")),
                ui.div(ui.div("Change from default", class_="label"),
                       ui.div("none" if abs(delta) < 0.05 else f"{g['home']['abbr']} {delta:+.1f} pts",
                              class_="big")),
                ui.div(ui.div("Vegas", class_="label"), ui.div(vegas_text(g) or "no line", class_="big")),
                *([ui.div(ui.div("Result", class_="label"), ui.div(actual, class_="big"))] if actual else []),
                class_="stats"),
            ui.h3(f"Chance {g['home']['abbr']} covers each spread"),
            cover_chart(g, spread, g["sd"]),
            class_="result")

    # ---------------------------------------------------------------- rankings page
    rank_sort = reactive.value(("rating", True))   # (column, descending)
    rank_group = reactive.value("ratings")
    clutch_sort = reactive.value(("net_clutch", True))

    @reactive.effect
    @reactive.event(input.rank_sort)
    def _rank_sort():
        col = input.rank_sort()
        cur, desc = rank_sort()
        # clicking the same column flips the order; a new column starts at its natural order
        rank_sort.set((col, not desc) if col == cur else (col, col not in RANK_ASC))

    @reactive.effect
    @reactive.event(input.rank_group)
    def _rank_group():
        g = input.rank_group()
        rank_group.set(g)
        if g == "clutch":
            return
        if rank_sort()[0] in RANK_STAT_KEYS and rank_sort()[0] not in {k for k, *_ in RANK_GROUPS[g][1]}:
            rank_sort.set(("rating", True))

    @reactive.effect
    @reactive.event(input.clutch_sort)
    def _clutch_sort():
        col = input.clutch_sort()
        cur, desc = clutch_sort()
        clutch_sort.set((col, not desc) if col == cur else (col, col not in CLUTCH_ASC))

    def group_switch(group):
        return ui.div(ui.span("Team stats:", class_="muted"),
                      *[ui.tags.a(label, class_="seg" + (" active" if g == group else ""),
                                  onclick=f"Shiny.setInputValue('rank_group', '{g}', {{priority: 'event'}})")
                        for g, label in [*((g, label) for g, (label, _) in RANK_GROUPS.items()), ("clutch", "Clutch")]],
                      class_="segs")

    def clutch_rank_page():
        c = clutch()
        col, desc = clutch_sort()

        def win_pct(r):
            w, l = (int(x) for x in r["clutch_record"].split("-"))
            return w / (w + l) if w + l else 0.0
        keys = {"team": lambda r: f"{r['city']} {r['name']}", "clutch_record": win_pct}
        key = keys.get(col, lambda r: r[col])
        data = sorted(c["teams"], key=key, reverse=desc)
        vals = sorted((key(r) for r in data), reverse=col not in CLUTCH_ASC)
        place = {}
        for i, v in enumerate(vals, 1):
            place.setdefault(v, i)

        def th(k, label, tip="Sort", cls=""):
            arrow = (" \u25BC" if desc else " \u25B2") if k == col else ""
            return ui.tags.th(label + arrow, class_="sortable" + (" sorted" if k == col else "") + cls, title=tip,
                              onclick=f"Shiny.setInputValue('clutch_sort', '{k}', {{priority: 'event'}})")
        groups = [("Net rating", "net", "+1", "points scored minus allowed per 100 possessions"),
                  ("Off. rating", "ortg", "1", "points per 100 possessions"),
                  ("Def. rating", "drtg", "1", "points allowed per 100 possessions (lower is better)"),
                  ("TS%", "ts", "pct", "true shooting: points / (2 x (FGA + 0.44 x FTA))")]
        heads = []
        for name, k, _, tip in groups:
            heads += [th(f"{k}_clutch", "Clutch", f"Clutch time: {tip}", " stat first grp"),
                      th(f"{k}_other", "Other", f"The rest of the game: {tip}", " stat"),
                      th(f"{k}_change", "Change", "Clutch minus other", " stat")]

        def chg(v, fmt):
            if fmt == "pct":
                return f"{v * 100:+.1f}"
            return f"{v:+.1f}"
        rows = []
        for r in data:
            cells = []
            for name, k, fmt, _ in groups:
                cells += [ui.tags.td(fmt_stat(r[f"{k}_clutch"], fmt), class_="num stat first grp" + (" strong" if k == "net" else "")),
                          ui.tags.td(fmt_stat(r[f"{k}_other"], fmt), class_="num stat"),
                          ui.tags.td(chg(r[f"{k}_change"], fmt), class_="num stat")]
            rows.append(ui.tags.tr(
                ui.tags.td(str(place[key(r)]), class_="rank"),
                ui.tags.td(ui.div(badge({"abbr": r["abbr"], "id": r["id"]}, "sm"),
                                  ui.span(ui.span(f"{r['city']} ", class_="city"), r["name"], class_="side-name"),
                                  class_="side-head")),
                ui.tags.td(r["clutch_record"], class_="num"),
                ui.tags.td(f"{r['minutes']:.0f}", class_="num"),
                *cells))
        head = ui.tags.thead(
            ui.tags.tr(ui.tags.th("", colspan="4", class_="grp-blank"),
                       *[ui.tags.th(name, colspan="3", class_="grp-head") for name, *_ in groups], class_="grp-row"),
            ui.tags.tr(ui.tags.th("#"), th("team", "Team"),
                       th("clutch_record", "Clutch games", "Record in games that had clutch time"),
                       th("minutes", "Min", "Minutes of clutch time played"), *heads))
        win = c["window"]
        return ui.div(
            ui.div(ui.h1("Power Rankings"),
                   ui.p(f"Clutch time is the NBA's definition: the last {win['secs'] // 60} minutes of the 4th "
                        f"quarter or overtime with the score within {win['pts']} points. Each column compares a "
                        "team's clutch time with the rest of its games this season; the change is clutch minus "
                        "the rest. Possessions are the NBA's estimate (FGA + TOV + 0.44 x FTA - OREB). Click a "
                        "column heading to sort.", class_="muted"),
                   ui.p(f"These describe what happened; {MODEL} doesn't use them. Clutch results don't carry over "
                        "well, and adding them didn't improve the model's predictions.", class_="muted small"),
                   group_switch("clutch"),
                   class_="card-head col"),
            ui.div(ui.tags.table(head, ui.tags.tbody(*rows), class_="rank-table grp-table",
                                 data_m="Net rating/Clutch|Net rating/Other|Net rating/Change"), class_="table-scroll"),
            class_="card")

    def rankings_page():
        col, desc = rank_sort()
        group = rank_group()
        if group == "clutch":
            return clutch_rank_page()
        stat_cols = RANK_GROUPS[group][1]
        h = hist()
        raw = {t["team_id"]: t["raw"] for t in h["teams"] if t["season"] == h["current_season"]}

        def win_pct(r):
            w, l = (int(x) for x in r["record"].split("-"))
            return w / (w + l) if w + l else 0.0

        def rotation_out(r):
            return [p for p in r["out"] if p["mpg"] >= ROTATION_MPG]

        def stat(r, k):
            v = (r.get("season_x") or {}).get(k) if k in LUCK_ADJ else raw.get(r["id"], {}).get(k)
            return float("-inf") if v is None else v
        keys = {"rank": lambda r: -r["rank"], "team": lambda r: f"{r['city']} {r['name']}",
                "record": win_pct, "rating": lambda r: r["rating"],
                "healthy": lambda r: r["rating_healthy"],
                "luck": lambda r: (r.get("season_x") or {}).get("luck", 0.0),
                "out": lambda r: sum(p["mpg"] for p in rotation_out(r))}
        for k in RANK_STAT_KEYS:
            keys[k] = (lambda k: lambda r: stat(r, k))(k)
        data = sorted(rankings(), key=keys[col], reverse=desc)
        # "#" ranks teams by the sorted column, counted from that column's first-click direction
        # (best rating, most wins, best defense, most minutes out first; teams A-Z); ties share a number
        first_desc = col not in RANK_ASC
        vals = sorted((keys[col](r) for r in data), reverse=first_desc)
        place = {}
        for i, v in enumerate(vals, 1):
            place.setdefault(v, i)

        def out_cell(r):
            if r["report"] is None:
                return ui.tags.td("no report yet", class_="muted")
            out = rotation_out(r)
            if not out:
                return ui.tags.td("none", class_="muted")
            return ui.tags.td(ui.div(*[ui.span(p["name"], class_="out-item") for p in out], class_="out-list"))

        rows = []
        for r in data:
            team = {"abbr": r["abbr"], "id": r["id"]}
            tr = {**raw.get(r["id"], {}), **{k: v for k, v in (r.get("season_x") or {}).items() if k in LUCK_ADJ}}
            rows.append(ui.tags.tr(
                ui.tags.td(str(place[keys[col](r)]), class_="rank"),
                ui.tags.td(ui.div(badge(team, "sm"), ui.span(ui.span(f"{r['city']} ", class_="city"), r["name"],
                                                                 ui.span(r["record"], class_="m-only"), class_="side-name"),
                                  class_="side-head")),
                ui.tags.td(r["record"], class_="num"),
                ui.tags.td(f"{r['rating']:+.1f}", class_="num strong"),
                ui.tags.td(f"{r['rating_healthy']:+.1f}", class_="num"),
                ui.tags.td(f"{keys['luck'](r):+.1f}", class_="num"),
                *[ui.tags.td(fmt_stat(tr.get(k), f), class_="num stat" + (" first" if i == 0 else ""))
                  for i, (k, _, _, f) in enumerate(stat_cols)],
                out_cell(r),
            ))

        def th(key, label, tip="Sort", cls=""):
            arrow = (" \u25BC" if desc else " \u25B2") if key == col else ""
            return ui.tags.th(label + arrow, class_="sortable" + (" sorted" if key == col else "") + cls,
                              title=tip,
                              onclick=f"Shiny.setInputValue('rank_sort', '{key}', {{priority: 'event'}})")
        seg = group_switch(group)
        return ui.div(
            ui.div(ui.h1("Power Rankings"),
                   ui.p(f"Ranked by {MODEL}'s predicted margin against a league-average team on a neutral "
                        "court. Click a column heading to sort.", class_="muted"),
                   ui.p("Ratings are this season's with 3-point luck taken out on both ends: made threes are "
                        "replaced by what each shot was expected to make, given the shot and the shooter. 3P luck is how much the "
                        "actual net rating differs.", class_="muted small") if group == "ratings" else None,
                   seg,
                   class_="card-head col"),
            ui.div(ui.tags.table(
                ui.tags.thead(ui.tags.tr(th("rank", "#"), th("team", "Team"), th("record", "Record"),
                                         th("rating", "Rating"), th("healthy", "Healthy"),
                                         th("luck", "3P luck", "3-point luck this season, points per 100 "
                                            "possessions: the team's actual net rating minus its luck-adjusted net "
                                            "rating. Positive = lucky."),
                                         *[th(k, label, tip, " stat" + (" first" if i == 0 else ""))
                                           for i, (k, label, tip, _) in enumerate(stat_cols)],
                                         th("out", "Injured", f"Rotation players ({ROTATION_MPG}+ minutes a game) "
                                            "listed Out or Doubtful. Sort by minutes missing."))),
                ui.tags.tbody(*rows), class_="rank-table",
                data_m="Rating|Healthy|" + ("3P luck" if group == "ratings" else stat_cols[0][1])), class_="table-scroll"),
            class_="card")

    # ---------------------------------------------------------------- Player Rankings page
    player_view = reactive.value("rapm")

    @reactive.effect
    @reactive.event(input.player_view)
    def _player_view():
        if input.player_view() in {v for v, _ in PLAYER_VIEWS}:
            player_view.set(input.player_view())

    def segs(name, choices, current, label=None):
        """A row of pill buttons that set input `name`."""
        return ui.div(ui.span(label, class_="muted") if label else None,
                      *[ui.tags.a(text, class_="seg" + (" active" if v == current else ""),
                                  onclick=f"Shiny.setInputValue('{name}', '{v}', {{priority: 'event'}})")
                        for v, text in choices], class_="segs")

    def players_page():
        return {"rapm": rapm_page, "threes": threes_page}[player_view()]()

    def players_head():
        return ui.TagList(ui.h1("Player Rankings"), segs("player_view", PLAYER_VIEWS, player_view(), "Rank by:"))

    # ---- RAPM
    rapm_sort = reactive.value(("rapm", True))
    rapm_span = reactive.value("season")
    rapm_min = reactive.value({})   # by span; missing: the highest choice at least 100 players meet

    @reactive.effect
    @reactive.event(input.rapm_sort)
    def _rapm_sort():
        col = input.rapm_sort()
        cur, desc = rapm_sort()
        rapm_sort.set((col, not desc) if col == cur else (col, col not in RAPM_ASC))

    @reactive.effect
    @reactive.event(input.rapm_span)
    def _rapm_span():
        if input.rapm_span() in RAPM_MIN:
            rapm_span.set(input.rapm_span())
            if rapm_sort()[0] not in ("off", "def", "rapm", "box", "adj", "name", "team") or (
                    input.rapm_span() == "model" and rapm_sort()[0] in ("off", "def")):
                rapm_sort.set(("rapm", True))   # the new view doesn't have the sorted column

    @reactive.effect
    @reactive.event(input.rapm_min)
    def _rapm_min():
        rapm_min.set({**rapm_min(), rapm_span(): int(input.rapm_min())})

    def rapm_page():
        teams = sim_teams()
        everyone = rapm()["players"]
        spans = [(k, label) for k, label in RAPM_SPANS if k == "model" or any(k in r.get("spans", {}) for r in everyone)]
        span = rapm_span() if rapm_span() in dict(spans) else "model"
        model = span == "model"
        rows_all = everyone if model else [{"name": r["name"], "team_id": r["team_id"], **r["spans"][span]}
                                           for r in everyone if span in r.get("spans", {})]
        size, unit = ("min", "min") if model else ("poss", "poss")
        col, desc = rapm_sort()
        if model and col in ("off", "def"):
            col, desc = "rapm", True
        choices = RAPM_MIN[span]
        least = rapm_min().get(span) or max((n for n in choices if sum(r[size] >= n for r in rows_all) >= 100),
                                            default=choices[0])

        def abbr(r):
            return teams.get(str(r["team_id"]), {}).get("abbr", "")
        keys = {"name": lambda r: r["name"], "team": abbr}
        key = keys.get(col, lambda r: r[col])
        data = sorted((r for r in rows_all if r[size] >= least), key=key, reverse=desc)
        place = {}
        for i, v in enumerate(sorted((key(r) for r in data), reverse=col not in RAPM_ASC), 1):
            place.setdefault(v, i)

        def th(k, label, tip="Sort", cls=""):
            arrow = (" \u25BC" if desc else " \u25B2") if k == col else ""
            return ui.tags.th(label + arrow, class_="sortable" + (" sorted" if k == col else "") + cls, title=tip,
                              onclick=f"Shiny.setInputValue('rapm_sort', '{k}', {{priority: 'event'}})")
        # key, label, format, tooltip, cell class
        total = ("rapm", "RAPM", "+.1f", "Points per 100 possessions better than an average player", " stat first strong")
        box = ("box", "Box value", "+.1f", "His value from the box score alone, where his RAPM starts", " stat")
        adj = ("adj", "Lineup effect", "+.1f", "RAPM minus box value: what his teams' results with him on the floor add "
               "or take away", " stat")
        if model:
            cols = [("games", "G", "d", "Games played", ""), ("min", "Min", ",d", "Minutes this season", ""),
                    ("mpg", "MPG (last 10)", ".1f", "Minutes a game over his last 10 games", ""), total, box, adj,
                    ("impact", "Impact", "+.1f", "Points a game above a replacement-level player in his minutes: what he "
                     "adds to his team's roster strength (his last-10 minutes)", " stat first strong")]
        else:
            cols = [("games", "G", "d", "Games played, playoffs included", ""),
                    ("poss", "Poss", ",d", "His team's possessions on offense with him on the floor", ""),
                    ("off", "Offense", "+.1f", "Points per 100 possessions he adds on offense", " stat first"),
                    ("def", "Defense", "+.1f", "Points per 100 possessions he takes away on defense: higher is better",
                     " stat"), total, box, adj]
        rows = [ui.tags.tr(
            ui.tags.td(str(place[key(r)]), class_="rank"),
            ui.tags.td(r["name"], ui.span(abbr(r), class_="m-only"), class_="strong"),
            ui.tags.td(ui.div(badge({"abbr": abbr(r), "id": r["team_id"]}, "sm"), ui.span(abbr(r)),
                              class_="side-head")),
            *[ui.tags.td(format(r[k], f), class_="num" + cls) for k, _, f, _, cls in cols]) for r in data]
        head = ui.tags.thead(ui.tags.tr(
            ui.tags.th("#"), th("name", "Player"), th("team", "Team"),
            *[th(k, label, tip, cls.replace(" strong", "")) for k, label, _, tip, cls in cols]))
        what = ("Regularized adjusted plus-minus: how many points per 100 possessions better than average a player is, "
                "given the nine others on the floor. Each player starts at his box-score value and moves as far as his "
                "teams' results with him on the floor support. ")
        note = {"season": "This season only, so expect big swings from week to week. RAPM = offense + defense, and "
                          "defense is the less certain half.",
                "three": "This season and the two before it, playoffs included, each season back counting 80% as much. "
                         "RAPM = offense + defense. Only players on a team now.",
                "model": f"The version {MODEL} uses for roster strength and injuries: this season and the three before "
                         "it, with its own box-score value, offense and defense together. Not on the same scale as the "
                         "other two views."}[span]
        return ui.div(
            ui.div(players_head(), ui.p(what + note, class_="muted"),
                   segs("rapm_span", spans, span, "Years:"),
                   segs("rapm_min", [(n, f"{n:,} {unit}") for n in choices], least, "At least:"),
                   class_="card-head col"),
            ui.div(ui.tags.table(head, ui.tags.tbody(*rows), class_="rank-table",
                                 data_m="Min|RAPM|Impact" if model else "Offense|Defense|RAPM"), class_="table-scroll")
            if data else ui.div("No players have played that much yet.", class_="empty-note"),
            class_="card")

    # ---- 3 Point
    threes_sort = reactive.value(("above", True))
    threes_min = reactive.value(100)
    threes_view = reactive.value("expected")

    @reactive.effect
    @reactive.event(input.threes_view)
    def _threes_view():
        threes_view.set(input.threes_view())
        threes_sort.set(("above", True) if input.threes_view() == "expected" else ("fg3a", True))

    @reactive.effect
    @reactive.event(input.threes_sort)
    def _threes_sort():
        col = input.threes_sort()
        cur, desc = threes_sort()
        threes_sort.set((col, not desc) if col == cur else (col, col not in THREES_ASC))

    @reactive.effect
    @reactive.event(input.threes_min)
    def _threes_min():
        threes_min.set(int(input.threes_min()))

    def threes_page():
        d = threes()
        teams = sim_teams()
        col, desc = threes_sort()
        least = threes_min()

        def abbr(r):
            return teams.get(str(r["team_id"]), {}).get("abbr", "")
        keys = {"name": lambda r: r["name"], "team": abbr}
        key = keys.get(col, lambda r: float("-inf") if r.get(col) is None else r[col])
        data = sorted((r for r in d["players"] if r["fg3a"] >= least), key=key, reverse=desc)
        vals = sorted((key(r) for r in data), reverse=col not in THREES_ASC)
        place = {}
        for i, v in enumerate(vals, 1):
            place.setdefault(v, i)

        def th(k, label, tip="Sort", cls=""):
            arrow = (" \u25BC" if desc else " \u25B2") if k == col else ""
            return ui.tags.th(label + arrow, class_="sortable" + (" sorted" if k == col else "") + cls, title=tip,
                              onclick=f"Shiny.setInputValue('threes_sort', '{k}', {{priority: 'event'}})")

        def pct(v):
            return f"{v * 100:.1f}"

        def talent(r):
            return "-" if r.get("skill") is None else f"{r['skill'] * 100:+.1f}"
        rows = [ui.tags.tr(
            ui.tags.td(str(place[key(r)]), class_="rank"),
            ui.tags.td(r["name"], ui.span(abbr(r), class_="m-only"), class_="strong"),
            ui.tags.td(ui.div(badge({"abbr": abbr(r), "id": r["team_id"]}, "sm"), ui.span(abbr(r)),
                              class_="side-head")),
            ui.tags.td(str(r["games"]), class_="num"),
            ui.tags.td(f"{r['fg3m']}-{r['fg3a']}", class_="num"),
            ui.tags.td(pct(r["pct"]), class_="num stat first"),
            ui.tags.td(pct(r["xpct"]), class_="num stat"),
            ui.tags.td(f"{r['diff'] * 100:+.1f}", class_="num stat strong"),
            ui.tags.td(f"{r['above']:+.1f}", class_="num stat"),
            ui.tags.td(pct(r["now"]), class_="num stat first"),
            ui.tags.td(talent(r), class_="num stat strong"),
        ) for r in data]
        head = ui.tags.thead(ui.tags.tr(
            ui.tags.th("#"), th("name", "Player"), th("team", "Team"), th("games", "G", "Games played"),
            th("fg3a", "3PM-3PA", "Made and attempted threes this season (sorts by attempts)"),
            th("pct", "3P%", "His 3P% this season", " stat first"),
            th("xpct", "Expected", "Shot quality + talent, going into each game", " stat"),
            th("diff", "Diff", "3P% minus expected 3P%, in percentage points", " stat"),
            th("above", "Makes vs exp.", "Threes made minus expected makes", " stat"),
            th("now", "Expected now", "Expected 3P% for his next game",
               " stat first"),
            th("skill", "3P talent", TALENT_TIP, " stat")))
        view = threes_view()
        if view == "detail":
            head, rows = threes_detail(data, place, key, th, abbr)
        views = segs("threes_view", (("expected", "Vs. expected"), ("detail", "Shot detail")), view, "Show:")
        filt = segs("threes_min", [(n, f"{n} 3PA") for n in THREES_MIN], least, "At least:")
        return ui.div(
            ui.div(players_head(),
                   ui.p("Expected 3P% = shot quality (what an average NBA shooter makes from that spot, off the catch "
                        "or the dribble, with that much time left) + 3P talent (how much he beats it). Talent counts "
                        "recent threes most, and a small sample is pulled toward what his volume, free throws, "
                        "mid-range shooting and NBA experience suggest.", class_="muted"),
                   ui.p("This season vs. his past seasons, from play-by-play since 2019-20. Heaves (35+ ft) "
                        "excluded.", class_="muted small") if view == "detail" else None,
                   views, filt,
                   class_="card-head col"),
            ui.div(ui.tags.table(head, ui.tags.tbody(*rows), class_="rank-table" + (" grp-table" if view == "detail" else ""),
                                 data_m="3P%|Shot quality|3P talent" if view == "detail" else "3P%|Expected|Makes vs exp."), class_="table-scroll"),
            class_="card")

    def threes_detail(data, place, key, th, abbr):
        """3 Point, shot-detail view: this season's average distance, corner and pull-up shares and
        shot quality, each against his past seasons."""
        def val(r, k, fmt):
            v = r.get(k)
            if v is None:
                return "-"
            return f"{v:.1f}" if fmt == "ft" else f"{v * 100:.0f}%"

        def chg(r, k, fmt):
            a, b = r.get(k), r.get(f"past_{k}")
            if a is None or b is None:
                return ui.span("-", class_="muted")
            d = a - b
            return f"{d:+.1f}" if fmt == "ft" else f"{d * 100:+.0f}"
        groups = [("Distance (ft)", "dist", "ft", "Average distance of his threes"),
                  ("Corner", "corner", "pct", "Share of his threes from the corners"),
                  ("Pull-up", "pullup", "pct", "Share of his threes that were pull-ups, step-backs or on the run")]
        heads = []
        for name, k, _, tip in groups:
            heads += [th(k, "This season", tip, " stat first grp"),
                      th(f"past_{k}", "Before", f"{tip}, past seasons", " stat"),
                      ui.tags.th("Change", class_="stat")]
        rows = [ui.tags.tr(
            ui.tags.td(str(place[key(r)]), class_="rank"),
            ui.tags.td(r["name"], ui.span(abbr(r), class_="m-only"), class_="strong"),
            ui.tags.td(ui.div(badge({"abbr": abbr(r), "id": r["team_id"]}, "sm"), ui.span(abbr(r)),
                              class_="side-head")),
            ui.tags.td(f"{r['fg3m']}-{r['fg3a']}", class_="num"),
            ui.tags.td(f"{r['pct'] * 100:.1f}", class_="num stat first"),
            ui.tags.td("-" if r.get("quality") is None else f"{r['quality'] * 100:.1f}", class_="num stat strong"),
            ui.tags.td("-" if r.get("skill") is None else f"{r['skill'] * 100:+.1f}", class_="num stat"),
            *[c for _, k, fmt, _ in groups for c in (
                ui.tags.td(val(r, k, fmt), class_="num stat first grp"),
                ui.tags.td(val(r, f"past_{k}", fmt), class_="num stat"),
                ui.tags.td(chg(r, k, fmt), class_="num stat"))],
        ) for r in data]
        head = ui.tags.thead(
            ui.tags.tr(ui.tags.th("", colspan="7", class_="grp-blank"),
                       *[ui.tags.th(name, colspan="3", class_="grp-head") for name, *_ in groups], class_="grp-row"),
            ui.tags.tr(ui.tags.th("#"), th("name", "Player"), th("team", "Team"),
                       th("fg3a", "3PM-3PA", "Made and attempted threes this season (sorts by attempts)"),
                       th("pct", "3P%", "His 3P% this season", " stat first"),
                       th("quality", "Shot quality", "What an average NBA shooter makes on his mix of threes (distance, corner, pull-up, time left)", " stat"),
                       th("skill", "3P talent", TALENT_TIP, " stat"),
                       *heads))
        return head, rows

    # ---------------------------------------------------------------- about page
    def about_page():
        a = about()
        nl, s1 = a["no_line"], a["stage1"]
        first, last = s1["seasons"]
        coefs, ses = model_coefs(s1, nl)
        eff = std_effects(s1, nl, coefs)
        biggest = max(abs(e) for e, _ in eff.values())
        def effect_cell(key):
            e, sd = eff[key]
            note = "home edge, on in nearly every game" if sd is None else f"1 SD = {sd:.2f}".rstrip("0").rstrip(".")
            return ui.tags.td(
                ui.div(ui.span(class_="eff-bar", style=f"width:{abs(e) / biggest * 100:.0f}%"), class_="eff-track"),
                ui.div(ui.span(f"{e:+.2f}", class_="strong"), " ", ui.span(note, class_="muted")),
                class_="eff")
        def coef_rows(items, coefs, ses):
            items = sorted(items, key=lambda it: -abs(eff[it[0]][0]))
            return [ui.tags.tr(ui.tags.td(ui.div(label, class_="strong"), ui.div(desc, class_="muted")),
                               effect_cell(key),
                               ui.tags.td(fmt_coef(coefs[key]), class_="num"),
                               ui.tags.td(f"{ses[key]:.3f}", class_="num"))
                    for key, label, desc in items]
        head = ui.tags.thead(ui.tags.tr(ui.tags.th("Variable"), ui.tags.th("Points per 1 SD"),
                                        ui.tags.th("Coefficient"), ui.tags.th("Std. error")))
        def tile(label, value, sub):
            return ui.div(ui.div(label, class_="label"), ui.div(value, class_="big"), ui.div(sub, class_="sub"),
                          class_="tile")
        n = a["n"]
        return ui.TagList(
            ui.div(
                ui.div(ui.h1(f"About {MODEL}"), class_="card-head col"),
                ui.p(f"{MODEL} predicts each NBA game's final margin: home points minus away points. It is a "
                     "linear regression, and every input is something known before tip-off."),
                ui.p(ui.span("The regression. ", class_="strong"),
                     f"Ordinary least squares on regular-season games from {first} to {last}, with the inputs "
                     "below, each measured as home team minus away team."),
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
                ui.p(f"Backtest for comparison, out of sample, on past games with a Vegas line: "
                     f"standard error {nl['sd']:.1f} pts, average miss "
                     f"{nl['mae']:.1f} pts.", class_="muted"),
                ui.h3("How far off: actual minus predicted"),
                error_hist_svg(a["pairs"], nl["sd"]),
                ui.p("Each bar counts games by how much better (right) or worse (left) the home team did than "
                     f"{MODEL} predicted. Past games use the players who actually played. "
                     + ("Vegas lines have been collected since Dec 15, 2026, so the Vegas gap is zero for earlier "
                        "games this season " if a["trained_through"] == "2025-26" else "")
                     + f"({a['n_with_line']} finished games have a line so far).", class_="muted"),
                class_="card about"),
            ui.div(
                ui.div(ui.h2("The variables"), class_="card-head col"),
                ui.p("Sorted by importance. Inputs are home minus away, and they come in different units, so "
                     "the first column puts them on one scale: how many points of margin a typical gap "
                     "between two teams (one standard deviation, SD) is worth. The coefficient is the points "
                     f"per unit, for example {coef_txt(coefs['home_court'])} points for playing at home.",
                     class_="muted"),
                ui.tags.table(head, ui.tags.tbody(*coef_rows(VARIABLES, coefs, ses)), class_="vars"),
                class_="card about"),
        )

    # ---------------------------------------------------------------- award leaders
    aw_open = reactive.value(frozenset())   # awards expanded to the top 20
    aw_sort = reactive.value({})            # award -> (column, descending)

    @reactive.effect
    @reactive.event(input.aw_expand)
    def _aw_expand():
        k = input.aw_expand()
        aw_open.set(aw_open() ^ {k})

    @reactive.effect
    @reactive.event(input.aw_sort)
    def _aw_sort():
        award, col = input.aw_sort().split("|")
        cur = dict(aw_sort())
        c, desc = cur.get(award, ("rank", False))
        cur[award] = (col, not desc) if col == c else (col, col not in AWARD_ASC)
        aw_sort.set(cur)

    @reactive.effect
    @reactive.event(input.aw_season)
    def _aw_season():
        aw_open.set(frozenset())
        aw_sort.set({})

    def awards_page():
        cur = awards_now()["season"]
        seasons = {cur: f"{cur} (so far)", **{s_: s_ for s_ in sorted(awards_past, reverse=True)}}
        return ui.TagList(
            ui.div(
                ui.div(ui.h1("Award Leaders"),
                       ui.input_select("aw_season", "Season", seasons, selected=cur),
                       class_="card-head aw-head"),
                ui.p("Projected: each player's expected share of all ballot points in the final vote, allowing for "
                     "how much can change in the games left. The shares add up to 100%; a unanimous winner gets 38% "
                     "for MVP (10 of the 26 points on each ballot) and 56% for the other awards (5 of 9; before 2002-03 voters named one player, so 100%). Win "
                     "chance: how often a player in his position has gone on to win. Past seasons are predicted "
                     "without seeing that season's vote, with the actual winner highlighted.", class_="muted"),
                ui.output_ui("aw_rule"),
                class_="card aw-intro"),
            ui.output_ui("aw_body"),
            awards_method(),
        )

    def awards_method():
        now = awards_now()
        first, last = now.get("fit_seasons", ["1996-97", ""])
        hl = now.get("half_life", 10)

        def picked(key):
            seasons = [s_ for s_ in awards_past if key in awards_past[s_]]
            hits = sum(any(r["rank"] == 1 and r["won"] for r in awards_past[s_][key]) for s_ in seasons)
            return f"{hits} of {len(seasons)}"

        def weights(key):
            items = now.get("weights", {}).get(key, [])
            return ui.div(*[ui.div(ui.span(label.replace(" (z)", ""), class_="aw-w-name"),
                                   ui.span(f"\u00D7{math.exp(c):.2f}", class_="aw-w-val strong" if abs(c) >= 0.5
                                           else "aw-w-val"))
                            for label, c in items], class_="aw-weights")
        rows = [ui.tags.tr(ui.tags.td(title, class_="strong"), ui.tags.td(AWARD_METHOD[key][0]),
                           ui.tags.td(weights(key)), ui.tags.td(picked(key), class_="num"))
                for key, title, _ in AWARD_INFO]
        steps = [
            ("What it predicts. ", f"Each player's share of all the ballot points cast for an award, learned "
             f"from the actual vote splits from {first} to {last}. Every player gets a score: his stats "
             "multiplied by the weights below and added up. The vote is then split among that season's "
             "candidates by score, with a higher score getting a much bigger slice. Because it is a split, "
             "the field matters: the same stat line wins easily against weak competition and gets a small "
             "slice against strong competition."),
            ("From scores to ballots. ", "Each voter names players in turn, and a higher score makes a player "
             "more likely to be named at every spot. Projected is his expected share of the points (10-7-5-3-1 "
             "for MVP, 5-3-1 for the others; before 2002-03 voters named one player for everything but MVP)."),
            ("How the weights were set. ", f"They are the weights whose ballots best reproduce the actual votes, "
             f"with recent seasons counting more (a season {hl} years back counts half)."),
            ("Early in the season. ", "Past ladders were rebuilt after 12, 29, 42, 55 and 70 games and compared "
             "with the final votes. Early leads fade, so scores count about half as much after 12 games and in "
             "full by the end. Win chance is set the same way: over all five awards, players given 20-35% won "
             "27% of the time and players given 50-70% won 56%. Favorites above 95% won about 90% of the "
             "time, so nothing higher is shown. It does not know about injuries still to come, including "
             "ones that would leave a player short of 65 games."),
            ("Checking it. ", "Each past season on this page is predicted by a model that never saw that "
             "season's vote, so the highlighted winners are a fair test."),
            ("Inputs. ", "Box scores only, refreshed daily. WAR estimates the wins a player adds over a "
             "replacement-level player, and per-game stats are measured against the season's other "
             "candidates."),
        ]
        return ui.div(
            ui.div(ui.h2("Methodology"), class_="card-head col"),
            *[ui.p(ui.span(a, class_="strong"), b) for a, b in steps],
            ui.h3("The fitted weights"),
            ui.p("How much one standard deviation more of each input multiplies a player's odds of being named "
                 "first on a ballot. \u00D71 means no effect; below 1 "
                 "lowers it. Bold: the strongest effects.", class_="muted"),
            ui.div(ui.tags.table(
                ui.tags.thead(ui.tags.tr(ui.tags.th("Award"), ui.tags.th("Candidates"),
                                         ui.tags.th("Weight per 1 SD"),
                                         ui.tags.th("Winner picked", title="Seasons where the model's top pick "
                                                    "won, predicted without seeing that season's vote"))),
                ui.tags.tbody(*rows), class_="vars aw-method"), class_="aw-scroll"),
            ui.p("Winner picked: seasons where the model's first choice won, out of sample.", class_="muted"),
            class_="card about")

    @render.ui
    def aw_rule():
        season = input.aw_season() if "aw_season" in input else None
        if season and season != awards_now()["season"]:
            return None
        return ui.p("Live ladders leave out players who can no longer reach 65 games of 20+ minutes (two "
                    "games of 15-20 minutes also count). Rookie of the Year has no minimum.", class_="muted")

    @render.ui
    def aw_body():
        now = awards_now()
        season = (input.aw_season() if "aw_season" in input else None) or now["season"]
        live = season == now["season"]
        ladders = now["awards"] if live else awards_past.get(season, {})
        opened, sorts = aw_open(), aw_sort()
        cards = []
        for key, title, cols in AWARD_INFO:
            rows = ladders.get(key)
            if rows is None:
                continue
            expanded = key in opened
            most = 1 if key != "mvp" and int(season[:4]) < 2002 else AWARD_MAX[key]   # one-name ballots
            shown = [r for r in rows if r["rank"] <= (20 if expanded else 5) or r.get("won")]
            col, desc = sorts.get(key, ("rank", False))
            missing = float("-inf") if desc else float("inf")   # players without a value go last
            shown.sort(key=lambda r: missing if r.get(col) is None else r[col], reverse=desc)

            def th(k, label, tip="Sort", cls="num"):
                arrow = (" \u25BC" if desc else " \u25B2") if k == col else ""
                return ui.tags.th(label + arrow, class_=f"sortable {cls}" + (" sorted" if k == col else ""),
                                  title=tip,
                                  onclick=f"Shiny.setInputValue('aw_sort', '{key}|{k}', {{priority: 'event'}})")
            head = [th("rank", "#", cls="rank"), ui.tags.th("Player"), th("win_pct", "Record", "Team record"),
                    th("gp", "GP", "Games played")]
            head += [th(k, label, tip) for k, label, _, tip in cols]
            head += [th("proj", "Projected", "Projected share of all ballot points", "num share")]
            if live:
                head += [th("win", "Win chance", "How often a player in his position has gone on to win the award",
                            "num strong")]
            else:
                head += [th("actual", "Actual", "Actual share of all ballot points", "num share")]
            body = []
            for r in shown:
                team = {"abbr": r.get("abbr", ""), "id": r["team_id"]}
                pic = ui.tags.img(src=HEADSHOT_URL.format(id=r["id"]), class_="headshot", alt="", loading="lazy",
                                  onerror="this.style.visibility='hidden'")
                who = ui.div(pic, ui.div(ui.div(r["name"], class_="pname"),
                                         ui.div(badge(team, "xs"), r.get("abbr", ""), ui.span(f"\u00B7 {r['rec']}", class_="m-only"), class_="aw-team muted")),
                             class_="aw-player")
                cells = [ui.tags.td(str(r["rank"]), class_="rank"), ui.tags.td(who),
                         ui.tags.td(r["rec"], class_="num"), ui.tags.td(str(r["gp"]), class_="num")]
                cells += [ui.tags.td(award_cell(r, k, f), class_="num") for k, _, f, _ in cols]
                cells.append(ui.tags.td(ui.div(ui.span(class_="aw-bar", style=f"width:{min(r['proj'] / most, 1) * 100:.0f}%"),
                                               class_="aw-track"),
                                        ui.span(f"{r['proj'] * 100:.0f}%"), class_="num share"))
                if live:
                    cells.append(ui.tags.td(win_chance(r.get("win")), class_="num strong"))
                else:
                    cells.append(ui.tags.td(f"{r['actual'] * 100:.0f}%" if r["actual"] else "-",
                                            class_="num share strong" if r.get("won") else "num share"))
                body.append(ui.tags.tr(*cells, class_="aw-won" if r.get("won") else None,
                                       title="Won the award" if r.get("won") else None))
            foot = []
            if not live:
                w = next((r for r in rows if r.get("won")), None)
                if w:
                    nth = {1: "st", 2: "nd", 3: "rd"}.get(w["rank"] % 10 if w["rank"] not in (11, 12, 13) else 0, "th")
                    verdict = ("The model picked him first." if w["rank"] == 1 else
                               f"The model had him {w['rank']}{nth}.")
                    foot.append(ui.span(ui.span("Winner: ", class_="strong"), f"{w['name']} ({w['actual'] * 100:.0f}% "
                                        f"of ballot points). {verdict}", class_="aw-verdict"))
            more = len([r for r in rows if r["rank"] <= 20]) > 5
            if more:
                foot.append(ui.tags.button("Show top 5" if expanded else "Show top 20", class_="pill small",
                                           onclick=f"Shiny.setInputValue('aw_expand', '{key}', {{priority: 'event'}})"))
            cards.append(ui.div(
                ui.div(ui.h2(title), class_="card-head"),
                ui.div(ui.tags.table(ui.tags.thead(ui.tags.tr(*head)), ui.tags.tbody(*body),
                                     class_="aw-table", data_m="Projected|" + ("Win chance" if live else "Actual")), class_="aw-scroll")
                if rows else ui.p("No eligible players yet.", class_="muted"),
                ui.div(*foot, class_="aw-foot") if foot else None,
                class_="card"))
        return ui.TagList(*cards)

    # ---------------------------------------------------------------- historical comparison
    hist_key = reactive.value(None)
    hist_open = reactive.value(None)
    hist_sort = reactive.value("distance")   # "distance" or a stat key: closest in that stat first

    @reactive.effect
    @reactive.event(input.hist_sort)
    def _hist_sort():
        hist_sort.set(input.hist_sort())

    @reactive.effect
    @reactive.event(input.hist_expand)
    def _hist_expand():
        k = input.hist_expand()
        hist_open.set(None if hist_open() == k else k)

    def hist_sel():
        h = hist()
        k = hist_key()
        if k not in h["by_key"]:
            top = min(rankings(), key=lambda r: r["rank"])
            k = f'{h["current_season"]}|{top["id"]}'
            if k not in h["by_key"]:
                k = h["teams"][-1]["key"]
        return h["by_key"][k]

    def season_teams(season):
        return {str(t["team_id"]): t["name"] for t in sorted(hist()["teams"], key=lambda t: t["name"])
                if t["season"] == season}

    def history_page():
        h = hist()
        with reactive.isolate():   # picking a team updates the inputs, not the whole page (keeps the x-axis)
            sel = hist_sel()
        cur = h["current_season"]
        seasons = {s_: (f"{s_} (so far)" if s_ == cur else s_) for s_ in h["seasons"]}
        stats = {st["key"]: st["label"] for st in h["stats"]}
        style = [st["key"] for st in h["stats"] if st["group"] == "style"]
        return ui.TagList(
            ui.div(
                ui.div(ui.h1("Historical Comparison"), class_="card-head col"),
                ui.div(
                    ui.input_select("hist_season", "Season", seasons, selected=sel["season"]),
                    ui.input_select("hist_team", "Team", season_teams(sel["season"]), selected=str(sel["team_id"])),
                    ui.input_radio_buttons("hist_mode", "Compare by", HIST_MODES, selected="overall", inline=True),
                    class_="sim-pick hist-pick"),
                ui.panel_conditional(
                    "input.hist_mode === 'custom'",
                    ui.input_checkbox_group("hist_stats", "Stats to compare", stats, selected=style, inline=True)),
                class_="card"),
            ui.div(
                ui.div(ui.h2("Every team since 1996-97"),
                       ui.input_select("hist_x", "X-axis", {st["key"]: st["label"] for st in h["stats"]
                                                            if st["key"] != "net"}, selected="three"),
                       class_="card-head hist-map-head"),
                ui.output_ui("hist_map"),
                class_="card"),
            ui.div(ui.output_ui("hist_table"), class_="card"),
        )

    @reactive.effect
    @reactive.event(input.hist_season)
    def _hist_season():
        season = input.hist_season()
        teams = season_teams(season)
        prev = hist_key() or f"|{hist_sel()['team_id']}"
        tid = prev.split("|")[1]
        if tid not in teams:
            tid = next(iter(teams))
        hist_key.set(f"{season}|{tid}")
        ui.update_select("hist_team", choices=teams, selected=tid)

    @reactive.effect
    @reactive.event(input.hist_team)
    def _hist_team():
        k = f"{input.hist_season()}|{input.hist_team()}"
        if k in hist()["by_key"]:
            hist_key.set(k)

    @reactive.effect
    @reactive.event(input.hist_pick)
    def _hist_pick():
        k = input.hist_pick()
        if k not in hist()["by_key"]:
            return
        hist_key.set(k)
        season, tid = k.split("|")
        ui.update_select("hist_season", selected=season)
        ui.update_select("hist_team", choices=season_teams(season), selected=tid)

    def hist_neighbors(n=15):
        h = hist()
        sel = hist_sel()
        style = [st["key"] for st in h["stats"] if st["group"] == "style"]
        mode = (input.hist_mode() if "hist_mode" in input else None) or "overall"
        custom = list(input.hist_stats() or []) if "hist_stats" in input else style
        if mode == "custom" and not custom:
            custom = style
        ranked = sorted(((t, hist_distance(sel, t, mode, style, custom)) for t in h["teams"] if t["key"] != sel["key"]),
                        key=lambda td: td[1])
        if mode == "overall":
            cols = style + ["net"]
        elif mode == "style":
            cols = style
        elif mode == "success":
            cols = ["net", "win_pct", "ortg", "drtg"]
        else:
            cols = custom
        return sel, ranked[:n], mode, cols

    @render.ui
    def hist_map():
        h = hist()
        sel, near, mode, _ = hist_neighbors(10)
        xkey = (input.hist_x() if "hist_x" in input else None) or "three"
        return ui.TagList(
            ui.div(ui.span(ui.span(class_="sw hd-key-near"), f"10 most similar ({HIST_MODES[mode].lower()})",
                           class_="key"),
                   ui.span(ui.span(class_="sw hd-key"), "Other teams (click to select)", class_="key"),
                   class_="legend"),
            hist_map_svg(h, sel, near, xkey),
            ui.p("Both axes are standardized within each season, so teams are placed by where they stood in "
                 "their league, not by raw numbers that drift by era.", class_="muted"))

    @render.ui
    def hist_table():
        h = hist()
        sel, near, mode, cols = hist_neighbors(15)
        sort = hist_sort() if hist_sort() in cols else "distance"
        if sort != "distance":
            near = sorted(near, key=lambda td: (abs(td[0]["z"][sort] - sel["z"][sort]), td[1]))
        meta_ = {st["key"]: st for st in h["stats"]}
        ros = hist_rosters()
        opened = hist_open()
        def roster_row(t):
            players = ros.get(t["key"], [])
            body = [ui.tags.tr(ui.tags.td(n, class_="pname"), ui.tags.td(gp), ui.tags.td(f"{mp:.1f}"),
                               ui.tags.td(f"{pt:.1f}"), ui.tags.td(f"{rb:.1f}"), ui.tags.td(f"{a_:.1f}"))
                    for n, gp, mp, pt, rb, a_ in players]
            mini = ui.tags.table(ui.tags.thead(ui.tags.tr(*[ui.tags.th(x) for x in
                                                            ("Player", "GP", "MIN", "PTS", "REB", "AST")])),
                                 ui.tags.tbody(*body), class_="roster-mini") if body else ui.p("No roster data.",
                                                                                               class_="muted")
            return ui.tags.tr(ui.tags.td(mini, colspan=str(4 + len(cols))), class_="roster-row")
        def row(t, rank, d, cls=None):
            mark = "*" * t.get("stars", 0)
            star = (ui.span(mark, class_="po-star", title={1: "Reached the conference finals",
                                                           2: "Reached the NBA Finals",
                                                           3: "Won the NBA Finals"}[len(mark)])
                    if mark else None)
            caret = "\u25be" if opened == t["key"] else "\u25b8"
            cells = [ui.tags.td(rank, class_="num rank"),
                     ui.tags.td(ui.div(ui.span(caret, class_="caret"), badge({"id": t["team_id"], "abbr": t["abbr"]}, "sm"),
                                       ui.div(ui.div(t["name"], star, class_="strong"),
                                              ui.div(t["season"] + (" (so far)" if t["season"] == h["current_season"] else ""),
                                                     class_="muted")),
                                       class_="th-team")),
                     ui.tags.td(f'{t["w"]}-{t["l"]}', class_="num"),
                     ui.tags.td("-" if d is None else f"{d:.2f}", class_="num strong")]
            for k in cols:
                z = t["z"][k]
                cells.append(ui.tags.td(fmt_stat(t["raw"][k], meta_[k]["fmt"]),
                                        ui.div(f"{z:+.1f} SD", class_="zsub"), class_="num",
                                        title=f"{z:+.2f} standard deviations from the {t['season']} average"))
            tr = ui.tags.tr(*cells, class_=" ".join(c for c in (cls, "clickable") if c),
                            onclick=f"Shiny.setInputValue('hist_expand', '{t['key']}', {{priority: 'event'}})",
                            title="Show roster")
            return [tr, roster_row(t)] if opened == t["key"] else [tr]
        def sort_th(key, label, tip):
            on = sort == key
            return ui.tags.th(label, ui.span(" \u25b2" if on else "", class_="sort-arrow"),
                              class_="sortable" + (" sorted" if on else ""), title=tip,
                              onclick=f"Shiny.setInputValue('hist_sort', '{key}', {{priority: 'event'}})")
        head = ui.tags.tr(ui.tags.th("#"), ui.tags.th("Team"), ui.tags.th("Record"),
                          sort_th("distance", "Distance", "Sort by overall distance (average gap per stat, in "
                                                          "season standard deviations)"),
                          *[sort_th(k, meta_[k]["label"], f"{meta_[k]['desc']} Click to sort by the closest "
                                                          "to the selected team in this stat.") for k in cols])
        return ui.TagList(
            ui.div(ui.h2(f"Most similar to the {sel['season']} {sel['name']}"), class_="card-head col"),
            ui.div(ui.tags.table(ui.tags.thead(head),
                                 ui.tags.tbody(*row(sel, "", None, "sel-row"),
                                               *[r for i, (t, d) in enumerate(near) for r in row(t, i + 1, d)]),
                                 class_="hist-table"),
                   class_="table-scroll"))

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
                ui.div(ui.h1("Game Simulator"), class_="card-head col"),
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
                                       ui.tags.td(pts(v), class_="num"))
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
                       ui.div(ui.span(ui.span(class_="sw", style=f"background:{matchup_colors(home, away)[1]}"), badge(away, "sm"),
                                      f"{away['abbr']} {1 - p_home:.0%}", class_="key"),
                              ui.span(ui.span(class_="sw", style=f"background:{matchup_colors(home, away)[0]}"), badge(home, "sm"),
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
            ("Net rating", lambda x: x["stats"]["off"] - x["stats"]["def"],
             lambda x: f"{x['stats']['off'] - x['stats']['def']:+.1f}", True),
            ("Net rating, 3P luck-adjusted", lambda x: x["feat"]["net"], lambda x: f"{x['feat']['net']:+.1f}", True),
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
