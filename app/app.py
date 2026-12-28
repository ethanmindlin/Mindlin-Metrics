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
from functools import lru_cache
from pathlib import Path

from shiny import App, reactive, render, ui

import box_stats
import cbb_pages
import cfb_pages
import compare_view
import history_view
import player_comp as PC
import player_history_view
import nfl_pages
import skill_view
import team_seasons
from history_view import fmt_stat

HERE = Path(__file__).parent
DATA = HERE / "data"

SPORTS = ["NBA", "CBB", "WNBA", "NFL", "CFB"]
LIVE_SPORTS = {"NBA", "CBB", "NFL", "CFB"}
MODEL = "SHAQ"   # the NBA model's name
ROTATION_MPG = 12   # injured players shown on Team Rankings: rotation players only
# Team Rankings stat groups: (key in history.json raw, column label, tooltip, format)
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
PLAYER_VIEWS = [("rapm", "RAPM"), ("threes", "3 Point"), ("skills", "Skills")]   # Player Rankings: what to rank by
RAPM_ASC = {"name", "team"}               # RAPM columns whose first click sorts low to high
RAPM_VIEWS = [("detail", "RAPM breakdown"), ("stats", "Box score")]
RAPM_SPANS = [("season", "This season"), ("model", "Model value")]
ALL_ROWS = 200                            # most players shown in All Time
_RAPM = ("rapm", "RAPM", "+.1f", "Points per 100 possessions better than an average player", " stat first strong")
_VALUE = [("box", "Box value", "+.1f", "His value from the box score alone, where his RAPM starts", " stat"),
          ("adj", "Lineup effect", "+.1f", "RAPM minus box value: what his teams' results with him on the floor add or take away", " stat")]
_IMPACT = ("impact", "Impact", "+.1f", "Points a game above a replacement-level player in his minutes: what he adds to his team's roster "
           "strength (his last-10 minutes)", " stat first strong")
_THREE = ("rapm3", "3-yr RAPM", "+.1f", "RAPM over that season and the two before it, each season back counting 80% as much", " stat")
_OFF, _DEF = "Points per 100 possessions he adds on offense", "Points per 100 possessions he takes away on defense: higher is better"
_SIDES = [("off", "Offense", "+.1f", _OFF, " stat first"), ("def", "Defense", "+.1f", _DEF, " stat")]
_SKILLS = ("skills", "Primary skills", "", "First his best skill against others at his position, then his best against all players, as on Historical Comps. Players with few minutes have none", "")
_BOX = [_SKILLS, ("g", "G", "d", "Regular-season games played", ""), *box_stats.COLS]
RAPM_COLS = {   # (view, model value or not): key, label, format, tooltip, cell class
    ("stats", True): [*_BOX, ("off", "Off.", "+.1f", _OFF, " stat first"), ("def", "Def.", "+.1f", _DEF, " stat"), _RAPM, _IMPACT],
    ("stats", False): [*_BOX, ("off", "Off.", "+.1f", _OFF, " stat first"), ("def", "Def.", "+.1f", _DEF, " stat"), _RAPM, _THREE],
    ("detail", True): [_SKILLS, *_SIDES, _RAPM, *_VALUE, _IMPACT],
    ("detail", False): [_SKILLS, ("poss", "Poss", ",d", "His team's possessions on offense with him on the floor", ""),
                        *_SIDES, _RAPM, *_VALUE, _THREE]}


def rapm_cols(view, span, longer=True):
    """The view's columns. 3-yr RAPM is only for one season with others before it."""
    return [c for c in RAPM_COLS[view, span == "model"] if (span == "season" and longer) or c is not _THREE]


THREES_ASC = {"name", "team"}            # 3 Point columns whose first click sorts low to high
THREES_MIN = 1                           # threes for every game of the season so far, to be on the 3 Point view
TALENT_TIP = ("Points of 3P% above what an average NBA shooter would make on the same shots. Recent threes count "
              "most; small samples lean on his volume, free throws and mid-range shooting")
VOL_TIP = ("How far its games typically land from the spread against an average opponent, in points (one standard "
           "deviation). Teams that take and give up more threes are more volatile")
CLUTCH_ASC = {"team", "drtg_clutch", "drtg_other", "drtg_change"}   # same, for the clutch table
PAGES = [("compare", "Comparisons") if page[0] == "sim" else page for page in nfl_pages.PAGES]     # the NFL's tabs, with its simulator part of Comparisons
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


def sim_sd(home, away, model):
    """SD of the margin around the spread, from both teams' volatility (site_model.py)."""
    vol = home["feat"].get("vol", 0.0) + away["feat"].get("vol", 0.0)
    return model["no_line"]["sd"] * math.exp(model.get("vol", {}).get("coef", 0.0) / 2 * vol)


def simulate(home, away, neutral, b2b_h, b2b_a, out_h, out_a, coef, nl):
    """SHAQ for any matchup: (home margin, breakdown rows of (label, home, away, points)).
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


@lru_cache(8)
def player_season(season, stamp):
    """One finished season of Player Rankings, as the rows the page shows for this one."""
    d = json.loads((DATA / "players" / f"{season}.json").read_text(encoding="utf-8"))
    who = ("id", "name", "team_id", "abbr")
    rapm = [{**dict(zip(who, r)), "spans": {k: dict(zip(d["span"], v)) for k, v in zip(("season", "three"), r[4:6]) if v},
             "stats": dict(zip(("season", "three"), r[6:]))} for r in d["rapm"]]
    return {"season": season, "stats": d.get("stats"), "rapm": rapm, "threes": [dict(zip((*who, *d["three"]), r)) for r in d["threes"]]}


def season_games(rapm, names):
    """Regular-season games so far: the most any player has played (at most 82, as a traded player can have more)."""
    g = names.index("g")
    return min(82, max((r["stats"]["season"][g] for r in rapm if r.get("stats", {}).get("season")), default=0))


def enough_minutes(rapm, names):
    """The players who have played MIN_MPG minutes for every game of the season."""
    if not names:                              # a file from before box scores were added
        return rapm
    least, m = box_stats.MIN_MPG * season_games(rapm, names), names.index("mins")
    return [r for r in rapm if r.get("stats", {}).get("season") and r["stats"]["season"][m] >= least]


def enough_threes(rows, games):
    return [r for r in rows if r["fg3a"] >= THREES_MIN * games]


@lru_cache(1)
def all_players(stamps):
    """Every finished season of Player Rankings in one list, each row with its season, for All Time. Only players with enough minutes, or threes."""
    out = {"season": team_seasons.ALL, "stats": None, "rapm": [], "threes": []}
    for season, stamp in stamps:
        d = player_season.__wrapped__(season, stamp)
        out["stats"] = d["stats"]
        out["rapm"] += [{**r, "season": season} for r in enough_minutes(d["rapm"], d["stats"]) if "season" in r["spans"]]
        out["threes"] += [{**r, "season": season} for r in enough_threes(d["threes"], season_games(d["rapm"], d["stats"]))]
    return out


STARS = {1: "Reached the conference finals", 2: "Reached the NBA Finals", 3: "Won the NBA Finals"}
# Award Leaders: (key, title, stat columns). A column is (row key, label, format, tooltip).
HEADSHOT_URL = "https://cdn.nba.com/headshots/nba/latest/260x190/{id}.png"


def headshot(player_id):
    """His photo from the NBA's image server; blank if it has none."""
    return ui.tags.img(src=HEADSHOT_URL.format(id=player_id), class_="headshot", alt="", loading="lazy",
                       onerror="this.style.visibility='hidden'")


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
            "past season, share of his team's minutes, team win %, whether he has ever had MVP votes, and whether he's a lottery pick in his second season "
            "(voters expect those players to improve, and none has won since 1996-97)."),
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

    def player_seasons():
        return sorted((f.stem for f in (DATA / "players").glob("*.json")), reverse=True)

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

    @reactive.file_reader(DATA / "factors.json", interval_secs=300)
    def factors():
        d = json.loads((DATA / "factors.json").read_text(encoding="utf-8"))
        return {f"{s}|{i}": v for s, teams in d["seasons"].items() for i, v in teams.items()}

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
    cfb_tabs, cfb_page, cfb_updated = cfb_pages.register(input, output, session)
    cbb_tabs, cbb_page, cbb_updated = cbb_pages.register(input, output, session)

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
        if sport() == "CFB":
            return cfb_updated()
        if sport() == "CBB":
            return cbb_updated()
        t = datetime.fromisoformat(meta()["updated_at"])
        return f"Updated {t.strftime('%b %d, %I:%M %p').replace(' 0', ' ')} ET"

    @render.ui
    def page_tabs():
        if sport() == "NFL":
            return nfl_tabs()
        if sport() == "CFB":
            return cfb_tabs()
        if sport() == "CBB":
            return cbb_tabs()
        items = []
        for key, label in PAGES:
            items.append(ui.tags.a(label, class_="tab" + (" active" if current_page() == key else ""),
                                   onclick=f"Shiny.setInputValue('nav', '{key}', {{priority: 'event'}})"))
        return ui.div(*items, class_="tabs")

    @render.ui
    def page():
        if sport() == "NFL":
            return nfl_page()
        if sport() == "CFB":
            return cfb_page()
        if sport() == "CBB":
            return cbb_page()
        return {"games": games_page, "rankings": rankings_page, "players": players_page,
                "history": history_page, "compare": compare_page,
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
            ui.div(ui.h1("NBA Slate"),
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
            ui.p(f"Volatility: {g['sd']:.1f} points (an average game is {meta()['model']['no_line']['sd']:.1f}). The more threes "
                 "these teams take and give up, the higher it is and the flatter the curve.", class_="muted small"),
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

    past_picker, past_open, past_page = team_seasons.register(
        input, output, "nba", DATA, badge, meta, stats=lambda s, i: hist()["by_key"].get(f"{s}|{i}", {}).get("raw"),
        groups=[g for k, g in RANK_GROUPS.items() if k != "ratings"])

    def rank_title():
        return ui.div(ui.h1("Team Rankings"), past_picker(hist()["current_season"]), class_="rank-title")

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
            ui.div(rank_title(),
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
        if past_open():
            return past_page(hist()["current_season"])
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
                "vol": lambda r: r.get("volatility", 0.0),
                "out": lambda r: r["rating_healthy"] - r["rating"]}
        for k in RANK_STAT_KEYS:
            keys[k] = (lambda k: lambda r: stat(r, k))(k)
        data = sorted(rankings(), key=keys[col], reverse=desc)
        # "#" ranks teams by the sorted column, counted from that column's first-click direction
        # (best rating, most wins, best defense, most points missing first; teams A-Z); ties share a number
        first_desc = col not in RANK_ASC
        vals = sorted((keys[col](r) for r in data), reverse=first_desc)
        place = {}
        for i, v in enumerate(vals, 1):
            place.setdefault(v, i)

        def out_cell(r):
            if r["report"] is None:
                return ui.tags.td("no report yet", class_="muted")
            return nfl_pages.injured_cell(rotation_out(r))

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
                ui.tags.td(f"{keys['vol'](r):.1f}", class_="num"),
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
            ui.div(rank_title(),
                   ui.p(f"Ranked by {MODEL}'s predicted margin against a league-average team on a neutral "
                        "court. Rating is with today's injuries, Healthy with everyone back. The number by an injured player is his "
                        "addback: the points his team's rating gains when he returns (below zero if the model likes the players "
                        "taking his minutes more). Click a column heading to sort.", class_="muted"),
                   ui.p("Ratings are this season's with 3-point luck taken out on both ends: made threes are "
                        "replaced by what each shot was expected to make, given the shot and the shooter. 3P luck is how much the "
                        "actual net rating differs.", class_="muted small") if group == "ratings" else None,
                   seg,
                   class_="card-head col"),
            ui.div(ui.tags.table(
                ui.tags.thead(ui.tags.tr(th("rank", "#"), th("team", "Team"), th("record", "Record"),
                                         th("rating", "Rating", "Predicted margin against an average healthy team, with today's injuries"),
                                         th("healthy", "Healthy", "The same with every injured player back"),
                                         th("luck", "3P luck", "3-point luck this season, points per 100 "
                                            "possessions: the team's actual net rating minus its luck-adjusted net "
                                            "rating. Positive = lucky."),
                                         th("vol", "Volatility", VOL_TIP),
                                         *[th(k, label, tip, " stat" + (" first" if i == 0 else ""))
                                           for i, (k, label, tip, _) in enumerate(stat_cols)],
                                         th("out", "Injured", f"Rotation players ({ROTATION_MPG}+ minutes a game) "
                                            "listed Out or Doubtful, or gone for a long time, and the points each adds back to the "
                                            "rating when he alone returns. Below zero: the model likes the players taking his "
                                            "minutes more. Sort by points missing."))),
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

    def players_page():   # the menu stays put while the table below it is redrawn
        with reactive.isolate():
            now, chosen = rapm()["season"], players_season()
        seasons = {now: f"{now} (so far)", team_seasons.ALL: "All time", **{s: s for s in player_seasons() if s != now}}
        return ui.TagList(
            ui.div(ui.div(ui.h1("Player Rankings"),
                          ui.div(ui.input_text("players_find", "Find a player or team", placeholder="Name"),
                                 ui.input_select("players_skill", "Primary skill", ["Any", *PC.SKILL_CHOICES]),
                                 ui.input_select("players_season", "Season", seasons, selected=chosen or now), class_="rapm-pick"),
                          class_="card-head aw-head"),
                   ui.output_ui("players_views"), class_="card"),
            ui.output_ui("players_body"))

    @render.ui
    def players_views():
        return segs("player_view", PLAYER_VIEWS, player_view(), "Rank by:")

    @render.ui
    def players_body():
        return {"rapm": rapm_page, "threes": threes_page, "skills": skills_page}[player_view()]()

    players_season = reactive.value(None)    # None: this season

    @reactive.effect
    @reactive.event(input.players_season)
    def _players_season():
        s = input.players_season()
        players_season.set(None if s == rapm()["season"] else s)
        if players_season() and rapm_span() == "model":   # this season only
            rapm_span.set("season")
            rapm_sort.set(("rapm", True))

    def past_players():
        """The chosen finished season's rows (nba_player_history.py), every season's for All Time, or None for this season."""
        if not players_season():
            return None
        if players_season() == team_seasons.ALL:
            now = rapm()
            past = all_players(tuple((s, (DATA / "players" / f"{s}.json").stat().st_mtime_ns) for s in player_seasons() if s != now["season"]))
            if max(r["spans"].get("season", {}).get("games", 0) for r in now["players"]) < team_seasons.ENOUGH["nba"]:
                return {**past, "now": None}
            return {**past, "now": now["season"], **{k: past[k] + [{**r, "season": now["season"]} for r in rows]
                                                     for k, rows in (("rapm", enough_minutes(now["players"], now["stats"])),
                                                                     ("threes", enough_threes(threes()["players"], season_games(now["players"], now["stats"]))))}}
        return player_season(players_season(), (DATA / "players" / f"{players_season()}.json").stat().st_mtime_ns)

    @reactive.calc
    def skill_league():      # kept between calls: comp_league looks at every file, too slow to do for each player
        return comp_league()

    def skills_of(r):
        """His two primary skills that season (player_comp.py), or none if he played too little."""
        L = skill_league()
        i = L.by_id.get((r.get("season") or players_season() or rapm()["season"], int(r["id"]))) if L else None
        return [] if i is None else L.skill_names(i)

    def find_players(rows):
        """The rows that match the primary skill menu and the search box: every word in the player's name, team or season."""
        if input.players_skill() != "Any":
            rows = [r for r in rows if input.players_skill() in skills_of(r)]
        words = (input.players_find() or "").lower().split()
        return [r for r in rows if all(w in f"{r['name']} {player_abbr(r)} {r.get('season') or ''}".lower() for w in words)]

    def under_name(r):   # on phones, where the team, season and skills columns are hidden
        return ui.span(" · ".join([player_abbr(r), *([r["season"]] if r.get("season") else []), *skills_of(r)]), class_="m-only")

    def season_cell(r, now):
        return ui.tags.td(r["season"] + ("*" if r["season"] == now else ""), class_="num season")

    def count_note(n, rows, now):
        """How many players an All Time table has."""
        return ui.p(f"{n:,} player-seasons qualify" + (f"; {len(rows):,} match" if len(rows) != n else "")
                    + (f"; showing the first {ALL_ROWS}." if len(rows) > ALL_ROWS else ".")
                    + (f" * {now} is still going." if now else f" This season joins once teams have played {team_seasons.ENOUGH['nba']} games."),
                    class_="muted small")

    def player_abbr(r):   # past rows carry the name their team had then
        return r.get("abbr") or sim_teams().get(str(r["team_id"]), {}).get("abbr", "")

    # ---- RAPM
    rapm_sort = reactive.value(("impact", True))     # the page opens on Model value, by Impact
    rapm_span = reactive.value("model")
    rapm_view = reactive.value("detail")

    @reactive.effect
    @reactive.event(input.rapm_sort)
    def _rapm_sort():
        col = input.rapm_sort()
        cur, desc = rapm_sort()
        rapm_sort.set((col, not desc) if col == cur else (col, col not in RAPM_ASC))

    @reactive.effect
    @reactive.event(input.rapm_span)
    def _rapm_span():
        if input.rapm_span() in dict(RAPM_SPANS):
            rapm_span.set(input.rapm_span())
            if input.rapm_span() == "model" and rapm_sort() == ("rapm", True):
                rapm_sort.set(("impact", True))
            rapm_resort()

    @reactive.effect
    @reactive.event(input.rapm_view)
    def _rapm_view():
        if input.rapm_view() in dict(RAPM_VIEWS):
            rapm_view.set(input.rapm_view())
            rapm_resort()

    def rapm_resort():
        """Back to sorting by RAPM if the new view doesn't have the sorted column."""
        if rapm_sort()[0] not in ("name", "team", "season", *(c[0] for c in rapm_cols(rapm_view(), rapm_span()) if c is not _SKILLS)):
            rapm_sort.set(("rapm", True))

    def rapm_page():
        past = past_players()
        ever = bool(past) and past["season"] == team_seasons.ALL
        everyone = (past or rapm())["players" if past is None else "rapm"]
        spans = [(k, label) for k, label in RAPM_SPANS
                 if (k == "model" and not past) or any(k in r.get("spans", {}) for r in everyone)]
        span = rapm_span() if rapm_span() in dict(spans) else spans[0][0] if past else "model"
        model = span == "model"
        names = (past or rapm()).get("stats")       # None: a file from before box scores were added
        view = rapm_view() if names else "detail"
        games = season_games(everyone, names) if names else 0
        everyone = [r for r in (everyone if ever else enough_minutes(everyone, names)) if model or span in r.get("spans", {})]
        longer = any("three" in r.get("spans", {}) for r in everyone)
        cols = rapm_cols(view, span, longer)
        if model and not any("off" in r for r in everyone):      # a file from before the split was added
            cols = [c for c in cols if c[0] not in ("off", "def")]
        col, desc = rapm_sort()
        if col not in ("name", "team", *(["season"] if ever else []), *(c[0] for c in cols if c is not _SKILLS)):
            col, desc = "rapm", True
        rows = []
        for r in everyone:
            row = r if model else {"id": r["id"], "name": r["name"], "team_id": r["team_id"], "abbr": player_abbr(r), "season": r.get("season"), **r["spans"][span], "rapm3": r["spans"].get("three", {}).get("rapm")}
            box = r["stats"].get("season" if model else span) if view == "stats" else None
            rows.append({**row, **(box_stats.line(dict(zip(names, box))) if box else
                                   {"g": 0, "few": set(box_stats.SHOTS), **dict.fromkeys(c[0] for c in box_stats.COLS)} if view == "stats" else {"few": ()})})

        abbr = player_abbr
        keys = {"name": lambda r: r["name"], "team": abbr}
        key = keys.get(col, lambda r: r[col])
        data = sorted((r for r in rows if box_stats.ranked(r, col)), key=key, reverse=desc)
        place = {}
        for i, v in enumerate(sorted((key(r) for r in data), reverse=col not in RAPM_ASC), 1):
            place.setdefault(v, i)
        data += sorted((r for r in rows if not box_stats.ranked(r, col)), key=lambda r: -r["rapm"])    # too few shots to rank: last
        n, data = len(data), find_players(data)

        def th(k, label, tip="Sort", cls=""):
            arrow = (" \u25BC" if desc else " \u25B2") if k == col else ""
            return ui.tags.th(label + arrow, class_="sortable" + (" sorted" if k == col else "") + cls, title=tip,
                              onclick=f"Shiny.setInputValue('rapm_sort', '{k}', {{priority: 'event'}})")
        rows = [ui.tags.tr(
            ui.tags.td(str(place[key(r)]) if box_stats.ranked(r, col) else "", class_="rank"),
            ui.tags.td(ui.div(headshot(r["id"]), ui.div(r["name"], under_name(r)), class_="aw-player"),
                       class_="strong"),
            ui.tags.td(ui.div(badge({"abbr": abbr(r), "id": r["team_id"]}, "sm"), ui.span(abbr(r)),
                              class_="side-head")),
            season_cell(r, past["now"]) if ever else None,
            *[ui.tags.td(ui.div(*[ui.span(n, class_="skill") for n in skills_of(r)], class_="skills")) if k == "skills" else box_stats.cell(r, k, f, cls) for k, _, f, _, cls in cols]) for r in (data[:ALL_ROWS] if ever else data)]
        head = ui.tags.thead(ui.tags.tr(
            ui.tags.th("#"), th("name", "Player"), th("team", "Team"), th("season", "Season") if ever else None,
            *[ui.tags.th(label, title=tip) if k == "skills" else th(k, label, tip, cls.replace(" strong", "")) for k, label, _, tip, cls in cols]))
        what = ("Regularized adjusted plus-minus: how many points per 100 possessions better than average a player is, "
                "given the nine others on the floor. Each player starts at his box-score value and moves as far as his "
                "teams' results with him on the floor support. ")
        note = {"season": "This season only, so expect big swings from week to week. RAPM = offense + defense, and "
                          "defense is the less certain half.",
                "model": f"The version {MODEL} uses for roster strength and injuries: this season and the three before "
                         "it, each season back counting 80% as much, with its own box-score value. RAPM = offense + defense. Not "
                         "on the same scale as This season."}[span]
        if past:
            note = "One season, playoffs included. RAPM = offense + defense, and defense is the less certain half."
        if ever:
            note = "Every season since 1996-97, playoffs included. RAPM = offense + defense, and defense is the less certain half."
        over = "that season" if ever else past["season"] if past else "this season"
        if span == "season" and longer:
            note += " 3-yr RAPM adds the two seasons before, which makes it steadier: sort by it to rank players that way."
        return ui.div(
            ui.div(ui.p(what + note, class_="muted"),
                   ui.p("RAPM is already measured against that season's average player, and the spread between players hardly changes: one standard deviation "
                        "is 2.8 to 3.1 points every season, no more than chance would do. So it's compared as it is, not standardized.", class_="muted") if ever else None,
                   ui.p(f"Box scores are per-game averages over {over}, regular season only. " + box_stats.FEW_NOTE, class_="muted")
                   if view == "stats" else None,
                   segs("rapm_view", RAPM_VIEWS, view, "Show:") if names else None,
                   segs("rapm_span", [(k, "One season" if past and k == "season" else label) for k, label in spans], span,
                        "Years:") if len(spans) > 1 else None,
                   ui.p(f"Players need {box_stats.MIN_MPG} minutes for every game of the season" + (": 410 over 82 games." if ever else f", so {box_stats.MIN_MPG * games:,} {'that season' if past else 'so far'}."),
                        class_="muted small") if names else None,
                   count_note(n, data, past["now"]) if ever else None,
                   class_="card-head col"),
            ui.div(ui.tags.table(head, ui.tags.tbody(*rows), class_="rank-table" + (" box-table" if view == "stats" else ""),
                                 data_m="PTS|REB|RAPM" if view == "stats" else "Offense|Defense|Impact" if model else "Offense|Defense|RAPM"), class_="table-scroll")
            if data else ui.div("No players match." if n else "No players have played that much yet.", class_="empty-note"),
            class_="card")

    # ---- 3 Point
    threes_sort = reactive.value(("above", True))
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

    def threes_page():
        past = past_players()
        ever = bool(past) and past["season"] == team_seasons.ALL
        d = {"players": past["threes"]} if past else threes()
        col, desc = threes_sort()
        games = 0 if ever else season_games(past["rapm"], past["stats"]) if past else season_games(rapm()["players"], rapm()["stats"])

        abbr = player_abbr
        keys = {"name": lambda r: r["name"], "team": abbr}
        key = keys.get(col, lambda r: float("-inf") if r.get(col) is None else r[col])
        data = sorted(enough_threes(d["players"], games), key=key, reverse=desc)
        vals = sorted((key(r) for r in data), reverse=col not in THREES_ASC)
        place = {}
        for i, v in enumerate(vals, 1):
            place.setdefault(v, i)
        n, data = len(data), find_players(data)
        shown = data[:ALL_ROWS] if ever else data

        def th(k, label, tip="Sort", cls=""):
            arrow = (" \u25BC" if desc else " \u25B2") if k == col else ""
            return ui.tags.th(label + arrow, class_="sortable" + (" sorted" if k == col else "") + cls, title=tip,
                              onclick=f"Shiny.setInputValue('threes_sort', '{k}', {{priority: 'event'}})")

        when = "that season" if past else "this season"

        def pct(v):
            return f"{v * 100:.1f}"

        def talent(r):
            return "-" if r.get("skill") is None else f"{r['skill'] * 100:+.1f}"
        rows = [ui.tags.tr(
            ui.tags.td(str(place[key(r)]), class_="rank"),
            ui.tags.td(ui.div(headshot(r["id"]), ui.div(r["name"], under_name(r)), class_="aw-player"),
                       class_="strong"),
            ui.tags.td(ui.div(badge({"abbr": abbr(r), "id": r["team_id"]}, "sm"), ui.span(abbr(r)),
                              class_="side-head")),
            season_cell(r, past["now"]) if ever else None,
            ui.tags.td(str(r["games"]), class_="num"),
            ui.tags.td(f"{r['fg3m']}-{r['fg3a']}", class_="num"),
            ui.tags.td(pct(r["pct"]), class_="num stat first"),
            ui.tags.td(pct(r["xpct"]), class_="num stat"),
            ui.tags.td(f"{r['diff'] * 100:+.1f}", class_="num stat strong"),
            ui.tags.td(f"{r['above']:+.1f}", class_="num stat"),
            ui.tags.td(pct(r["now"]), class_="num stat first"),
            ui.tags.td(talent(r), class_="num stat strong"),
        ) for r in shown]
        head = ui.tags.thead(ui.tags.tr(
            ui.tags.th("#"), th("name", "Player"), th("team", "Team"), th("season", "Season") if ever else None, th("games", "G", "Games played"),
            th("fg3a", "3PM-3PA", f"Made and attempted threes {when} (sorts by attempts)"),
            th("pct", "3P%", f"His 3P% {when}", " stat first"),
            th("xpct", "Expected", "Shot quality + talent, going into each game", " stat"),
            th("diff", "Diff", "3P% minus expected 3P%, in percentage points", " stat"),
            th("above", "Makes vs exp.", "Threes made minus expected makes", " stat"),
            th("now", "Expected after" if past else "Expected now",
               "Expected 3P% going forward, as of the end of the season" if past else "Expected 3P% for his next game",
               " stat first"),
            th("skill", "3P talent", TALENT_TIP, " stat")))
        view = threes_view()
        if view == "detail":
            head, rows = threes_detail(shown, place, key, th, abbr, past)
        views = segs("threes_view", (("expected", "Vs. expected"), ("detail", "Shot detail")), view, "Show:")
        return ui.div(
            ui.div(ui.p("Expected 3P% = shot quality (what an average NBA shooter makes from that spot, off the catch "
                        "or the dribble, with that much time left) + 3P talent (how much he beats it). Talent counts "
                        "recent threes most, and a small sample is pulled toward what his volume, free throws, "
                        "mid-range shooting and NBA experience suggest.", class_="muted"),
                   ui.p("Each season is measured against what NBA shooters had been making in the few seasons before it, so it compares across years without being "
                        "standardized. Players take far more threes now, though, which makes a big total easier to reach.", class_="muted") if ever else None,
                   ui.p(f"{'Each season' if ever else past['season']} vs. his seasons before it, from play-by-play since 1996-97. Heaves (35+ ft) excluded. "
                        "Pull-ups are only reliable from 2021-22 on." if past else
                        "This season vs. his past seasons, from play-by-play since 2019-20. Heaves (35+ ft) "
                        "excluded.", class_="muted small") if view == "detail" else None,
                   ui.p("The first season on record, so talent here knows nothing about a player's earlier years.",
                        class_="muted small") if past and past["season"] == "1996-97" else None,
                   views,
                   ui.p("Players need one 3-point attempt for every game of the season" + (": 82 in a full one." if ever else f", so {games} {'that season' if past else 'so far'}."), class_="muted small"),
                   count_note(n, data, past["now"]) if ever else None,
                   class_="card-head col"),
            ui.div(ui.tags.table(head, ui.tags.tbody(*rows), class_="rank-table" + (" grp-table" if view == "detail" else ""),
                                 data_m="3P%|Shot quality|3P talent" if view == "detail" else "3P%|Expected|Makes vs exp."), class_="table-scroll"),
            class_="card")

    def threes_detail(data, place, key, th, abbr, past):
        """3 Point, shot-detail view: this season's average distance, corner and pull-up shares and
        shot quality, each against his past seasons."""
        ever = bool(past) and past["season"] == team_seasons.ALL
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
            heads += [th(k, "That season" if past else "This season", tip, " stat first grp"),
                      th(f"past_{k}", "Before", f"{tip}, past seasons", " stat"),
                      ui.tags.th("Change", class_="stat")]
        rows = [ui.tags.tr(
            ui.tags.td(str(place[key(r)]), class_="rank"),
            ui.tags.td(ui.div(headshot(r["id"]), ui.div(r["name"], under_name(r)), class_="aw-player"),
                       class_="strong"),
            ui.tags.td(ui.div(badge({"abbr": abbr(r), "id": r["team_id"]}, "sm"), ui.span(abbr(r)),
                              class_="side-head")),
            season_cell(r, past["now"]) if ever else None,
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
            ui.tags.tr(ui.tags.th("", colspan="8" if ever else "7", class_="grp-blank"),
                       *[ui.tags.th(name, colspan="3", class_="grp-head") for name, *_ in groups], class_="grp-row"),
            ui.tags.tr(ui.tags.th("#"), th("name", "Player"), th("team", "Team"), th("season", "Season") if ever else None,
                       th("fg3a", "3PM-3PA", f"Made and attempted threes {'that' if past else 'this'} season (sorts by attempts)"),
                       th("pct", "3P%", f"His 3P% {'that' if past else 'this'} season", " stat first"),
                       th("quality", "Shot quality", "What an average NBA shooter makes on his mix of threes (distance, corner, pull-up, time left)", " stat"),
                       th("skill", "3P talent", TALENT_TIP, " stat"),
                       *heads))
        return head, rows

    # ---- Skills
    skill_table = skill_view.register(input, "skill", lambda: skill_league(), {
        "player": lambda L, i, ever: ui.div(headshot(int(L.c["id"][i])), ui.div(L.c["name"][i], ui.span(f"{L.c['abbr'][i]} · " + (f"{L.c['season'][i]} · " if ever else "") + PC.POSITIONS[L.pos[i]], class_="m-only")), class_="aw-player"),
        "team": lambda L, i: ui.div(badge({"abbr": L.c["abbr"][i], "id": int(L.c["team"][i])}, "sm"), ui.span(L.c["abbr"][i]), class_="side-head"),
        "who": "12 minutes a game in at least 30% of the season's games", "enough": team_seasons.ENOUGH["nba"]})

    def skills_page():
        season, want, words = players_season() or rapm()["season"], input.players_skill(), (input.players_find() or "").lower().split()

        def keep(L, i):
            return (want == "Any" or want in L.skill_names(i)) and all(w in f"{L.c['name'][i]} {L.c['abbr'][i]} {L.c['season'][i]}".lower() for w in words)
        return skill_table(None if season == team_seasons.ALL else season, keep=keep if words or want != "Any" else None)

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
                ui.p(ui.span("The name. ", class_="strong"),
                     f"{MODEL} stands for Spread from Home court, Availability and Quality: how good each team is, "
                     "who is available to play and where the game is, turned into a point spread."),
                ui.p(ui.span("The regression. ", class_="strong"),
                     f"Ordinary least squares on regular-season games from {first} to {last}, with the inputs "
                     "below, each measured as home team minus away team."),
                ui.p(ui.span("Win probability. ", class_="strong"),
                     f"Actual margins scatter around the prediction roughly like a bell curve with a standard "
                     f"deviation of {nl['sd']:.1f} points (the backtest's error), so the chance the home team "
                     f"wins is the share of that curve above zero."),
                ui.p(ui.span("Volatility. ", class_="strong"),
                     "That standard deviation is for an average game. It widens when the two teams take and give up more threes "
                     "than the league does, and narrows when they take fewer. This changes win and cover probabilities, not the spread."),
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
                who = ui.div(headshot(r["id"]), ui.div(ui.div(r["name"], class_="pname"),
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
    def top_team():
        return min(rankings(), key=lambda r: r["rank"])["id"]

    def history_players(t):
        players = hist_rosters().get(t["key"], [])
        if not players:
            return None
        return ("Player", "GP", "MIN", "PTS", "REB", "AST"), [
            (n, gp, f"{mp:.1f}", f"{pt:.1f}", f"{rb:.1f}", f"{a_:.1f}") for n, gp, mp, pt, rb, a_ in players]

    history_teams = history_view.register(input, output, "hist", hist, top_team, history_players, {
        "since": "1996-97", "x": "three", "success_cols": ["net", "win_pct", "ortg", "drtg"], "net": "net rating",
        "logo": lambda t: LOGO_URL.format(id=t["team_id"]), "badge": lambda t: badge({"id": t["team_id"], "abbr": t["abbr"]}, "sm"),
        "short": lambda t: f'{t["abbr"]} {t["season"][2:4]}-{t["season"][5:]}',
        "stars": STARS})

    def comp_league():
        meta()       # re-read when the data refreshes
        return PC.league(DATA / "comp", PC.NBA)

    history_one = player_history_view.register(input, output, "comp", comp_league, {
        "since": "1996-97", "teams": lambda L, season: {t["team_id"]: t["name"] for t in hist()["teams"] if t["season"] == season},
        "photo": lambda L, i: headshot(int(L.c["id"][i])),
        "face": lambda L, i: HEADSHOT_URL.format(id=int(L.c["id"][i])), "headshots": lambda L, i: True,
        "impact": "Impact is the points a game a player adds over a replacement-level one: (RAPM + 2) x minutes / 48. RAPM here covers that season and the two "
                  "before it, so it differs a little from Model value on Player Rankings."})
    history_page = player_history_view.switch(input, "hist_kind", history_teams, history_one)

    compare_page = compare_view.register(input, output, "cmp", hist, comp_league, {
        "folder": DATA / "comp", "file": lambda season: f"{season}.json", "since": "1996-97", "factors": factors, "roster": lambda t: hist_rosters().get(t["key"], []),
        "ratings": [("ortg", "Rating", "Points scored per 100 possessions", "1", 1), ("drtg", "Rating", "Points allowed per 100 possessions", "1", -1)],
        "net": "Points scored minus allowed per 100 possessions", "stars": STARS,
        "badge": lambda t, size: badge({"id": t["team_id"], "abbr": t["abbr"]}, size), "colors": lambda t: (TEAM_COLORS.get(t["abbr"]), None), "top_team": top_team,
        "short": lambda t: f'{t["abbr"]} {t["season"][2:]}', "teams": lambda L, season: {t["team_id"]: t["name"] for t in hist()["teams"] if t["season"] == season},
        "face": lambda season, team, name, i, t: headshot(i) if i else None, "player_colors": lambda L, i: (TEAM_COLORS.get(L.c["abbr"][i]), None),
        "sim_teams": sim_teams, "sim": lambda a, b: sim_page(a, b), "sim_more": lambda a, b: sim_more(a, b), "slope": .70, "pull": 10, "game": PC.NBA["game"], "replacement": PC.NBA["replacement"]})

    # ---------------------------------------------------------------- game simulator
    # part of Comparisons: the first team picked is a, the second b
    sim_reset = reactive.value(0)

    def sim_page(a, b):
        a, b = sim_teams()[a], sim_teams()[b]
        return ui.TagList(
            ui.div(ui.div(ui.h2("Game simulator"), class_="card-head"),
                   ui.input_radio_buttons("sim_court", None, {"neutral": "Neutral court", "a": f"{a['name']} at home", "b": f"{b['name']} at home"}, inline=True),
                   ui.div(ui.input_checkbox("sim_b2b_a", f"{a['name']} on a back-to-back"),
                          ui.input_checkbox("sim_b2b_b", f"{b['name']} on a back-to-back"), class_="sim-opts"),
                   ui.output_ui("sim_result"), class_="card"),
            ui.div(ui.div(ui.h2("Who's out"), ui.tags.button(
                       "Reset to injury report", class_="pill small",
                       onclick="Shiny.setInputValue('sim_reset', Date.now(), {priority: 'event'})"),
                       class_="card-head"),
                   ui.output_ui("sim_rosters"), class_="card"))

    def sim_more(a, b):
        return ui.div(ui.div(ui.h2("This season"), class_="card-head"), ui.output_ui("sim_compare"), class_="card")

    @reactive.effect
    @reactive.event(input.sim_reset)
    def _sim_reset():
        sim_reset.set(sim_reset() + 1)

    @render.ui
    def sim_rosters():
        sim_reset()
        two = compare_page.pair()
        if not two:
            return None

        def group(side, tid):
            team = sim_teams()[tid]
            ps = sorted(team["players"], key=lambda p: (not p.get("recent", True), -p["mpg"]))
            return ui.div(
                ui.div(badge(team, "sm"), ui.span(f"{team['city']} {team['name']}", class_="side-name"), class_="side-head"),
                ui.input_checkbox_group(f"sim_out_{side}", "Checked = out",
                                        {str(p["id"]): player_label(p) for p in ps},
                                        selected=[str(p["id"]) for p in ps if p["out"]]),
                class_="side")
        return ui.div(group("a", two[0]), group("b", two[1]), class_="sides")

    def sim_inputs():
        """(home, away, who's out for each, neutral court, whether each is on a back-to-back), or None. On a neutral court the second team is "home"."""
        two = compare_page.pair()
        if not two:
            return None

        def side(s, tid):
            team = sim_teams()[tid]
            ids = {str(p["id"]) for p in team["players"]}
            listed = {str(p["id"]) for p in team["players"] if p["out"]}
            out = set(input[f"sim_out_{s}"]() or ()) if f"sim_out_{s}" in input else listed
            return team, listed if out and not out & ids else out & ids, int(input[f"sim_b2b_{s}"]())     # the injury report until the boxes catch up with a new team
        court = input.sim_court()
        h, a = [side(s, tid) for s, tid in zip("ab", two)][::1 if court == "a" else -1]
        return h[0], a[0], h[1], a[1], court == "neutral", h[2], a[2]

    @render.ui
    def sim_result():
        if not sim_inputs():
            return None
        home, away, oh, oa, neutral, b2b_h, b2b_a = sim_inputs()
        m = meta()["model"]
        spread, rows = simulate(home, away, neutral, b2b_h, b2b_a, oh, oa, m["stage1"], m["no_line"])
        sd = sim_sd(home, away, m)
        p_home = ncdf(spread / sd)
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
                       ui.div(f"{home['abbr']} margin {spread:+.1f}, volatility {sd:.1f} pts", class_="sub"),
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
        if not sim_inputs():
            return None
        t = sim_teams()
        home, away, oh, oa, *_ = sim_inputs()
        rk = {r["id"]: r for r in rankings()}
        all_t = list(t.values())
        def wpct(rec):
            return rec[0] / max(1, rec[0] + rec[1])
        STATS = [  # label, value function, format, higher is better (None = no better side)
            ("Record", lambda x: wpct(x["record"]), lambda x: f"{x['record'][0]}-{x['record'][1]}", True),
            ("Home record", lambda x: wpct(x["home"]), lambda x: f"{x['home'][0]}-{x['home'][1]}", True),
            ("Away record", lambda x: wpct(x["away"]), lambda x: f"{x['away'][0]}-{x['away'][1]}", True),
            (f"{MODEL} rating", lambda x: rk[x["id"]]["rating"], lambda x: f"{rk[x['id']]['rating']:+.1f}", True),
            ("Net rating, 3P luck-adjusted", lambda x: x["feat"]["net"], lambda x: f"{x['feat']['net']:+.1f}", True),
            ("Volatility", lambda x: rk[x["id"]].get("volatility", 0.0), lambda x: f"{rk[x['id']].get('volatility', 0.0):.1f}", None),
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
            ui.p("The net rating is per 100 possessions with recent games weighted more; rank among 30 teams is in grey, "
                 "and the better side of each row is bold.", class_="muted"))

app = App(app_ui, server)
