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

import balance_view
import box_stats
import cbb_pages
import cfb_pages
import compare_view
import history_view
import live_data
import look
import player_comp as PC
import player_history_view
import nfl_pages
import skill_view
import team_seasons
from history_view import fmt_stat
from look import fact, facts, segs, send, sort_th

HERE = Path(__file__).parent
DATA = live_data.DATA

SPORTS = ["NBA", "CBB", "WNBA", "NFL", "CFB"]
LIVE_SPORTS = {"NBA", "CBB", "NFL", "CFB"}
MODEL = "SHAQ"   # the NBA model's name
ROTATION_MPG = 12   # injured players shown on Team Rankings: rotation players only
# Team Rankings stat groups: (key in history.json raw, column label, tooltip, format)
RANK_GROUPS = {
    # ortg/drtg/net here are the season's ratings with 3-point luck taken out (rankings.json season_x)
    "ratings": ("Ratings", [
        ("ortg", "Off. rtg", "Offensive rating with 3-point luck removed. Points scored per 100 possessions, counting "
         "each three for the points it was expected to make", "1"),
        ("drtg", "Def. rtg", "Defensive rating with 3-point luck removed. Points allowed per 100 possessions, counting "
         "each opponent's three for the points it was expected to make. Lower is better", "1"),
        ("net", "Net rtg", "Net rating with 3-point luck removed. Offensive rating minus defensive rating", "+1"),
        ("pace", "Pace", "Possessions per 48 minutes", "1")]),
    "factors": ("Four factors", [
        ("efg", "eFG%", "Field goal % with threes counted 1.5 times", "pct"),
        ("tov_pct", "TOV%", "Turnovers per possession. Lower is better", "pct"),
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
PLAYER_VIEWS = [("rapm", "RAPM"), ("skills", "Skills")]   # Player Rankings: what to rank by
RAPM_ASC = {"name", "team"}               # RAPM columns whose first click sorts low to high
RAPM_VIEWS = [("detail", "RAPM breakdown"), ("stats", "Box score")]
RAPM_SPANS = [("season", "This season"), ("model", "Model value")]
ALL_ROWS = 200                            # most players shown in All Time
_RAPM = ("rapm", "RAPM", "+.1f", "Points per 100 possessions better than an average player", " stat first strong")
_VALUE = [("box", "Box value", "+.1f", "His value from the box score alone, where his RAPM starts", " stat"),
          ("adj", "Lineup effect", "+.1f", "RAPM minus box value. This is what his teams' results with him on the floor add or take away", " stat")]
_IMPACT = ("impact", "Impact", "+.1f", "Points a game he adds over a replacement-level player, at his minutes over the last 10 games. "
           "It's his part of the team's roster strength", " stat first strong")
_THREE = ("rapm3", "3-yr RAPM", "+.1f", "RAPM over that season and the two before it, each season back counting 80% as much", " stat")
_OFF, _DEF = "Points per 100 possessions he adds on offense", "Points per 100 possessions he takes away on defense. Higher is better"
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


VOL_TIP = ("How far its games typically land from the spread against an average opponent, in points (one standard "
           "deviation). Teams that take and give up more threes are more volatile")
CLUTCH_ASC = {"team", "drtg_clutch", "drtg_other", "drtg_change"}   # same, for the clutch table
PAGES = [("compare", "Comparisons") if page[0] == "sim" else page for page in nfl_pages.PAGES]     # the NFL's tabs, with its simulator part of Comparisons
PAGES.insert([k for k, _ in PAGES].index("players") + 1, ("balance", "Balance Sheet"))
TEAM_COLORS = {
    "ATL": "#C8102E", "BOS": "#007A33", "BKN": "#000000", "CHA": "#1D1160", "CHI": "#CE1141",
    "CLE": "#860038", "DAL": "#00538C", "DEN": "#0E2240", "DET": "#C8102E", "GSW": "#1D428A",
    "HOU": "#CE1141", "IND": "#002D62", "LAC": "#C8102E", "LAL": "#552583", "MEM": "#5D76A9",
    "MIA": "#98002E", "MIL": "#00471B", "MIN": "#0C2340", "NOP": "#0C2340", "NYK": "#F58426",
    "OKC": "#007AC1", "ORL": "#0077C0", "PHI": "#006BB6", "PHX": "#1D1160", "POR": "#E03A3E",
    "SAC": "#5A2D81", "SAS": "#1B1D1F", "TOR": "#CE1141", "UTA": "#002B5C", "WAS": "#002B5C",
}
OLD_COLORS = {"SEA": "#00653A", "NJN": "#002A60", "VAN": "#00A19A", "NOH": "#00778B", "NOK": "#00778B", "CHH": "#1D8CAB"}      # teams that moved or changed names
SECOND_COLORS = {     # the away team's when the two first colors are hard to tell apart
    "ATL": "#FDB927", "BOS": "#BA9653", "BKN": "#707271", "CHA": "#00788C", "CHI": "#000000", "CLE": "#FDBB30", "DAL": "#B8C4CA", "DEN": "#FEC524",
    "DET": "#1D42BA", "GSW": "#FFC72C", "HOU": "#373A36", "IND": "#FDBB30", "LAC": "#1D428A", "LAL": "#FDB927", "MEM": "#12173F", "MIA": "#F9A01B",
    "MIL": "#EEE1C6", "MIN": "#78BE20", "NOP": "#C8102E", "NYK": "#006BB6", "OKC": "#EF3B24", "ORL": "#000000", "PHI": "#ED174C", "PHX": "#E56020",
    "POR": "#000000", "SAC": "#63727A", "SAS": "#8A8D8F", "TOR": "#753BBD", "UTA": "#F9A01B", "WAS": "#E31837",
}
STATUS_CLASS = {"Out": "out", "Doubtful": "doubtful", "Questionable": "questionable",
                "Probable": "probable", "Available": "available"}


# ---------------------------------------------------------------- math

def ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


REPLACEMENT = -2.0


def team_color(abbr):
    return TEAM_COLORS.get(abbr) or OLD_COLORS.get(abbr) or "#4b5468"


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


def side(t):
    """What the shared panels show of a team."""
    return {"badge": badge(t), "abbr": t["abbr"], "name": t["name"]}


def game_card(game, coef_roster, selected):
    spread, p_home = project(game, coef_roster)
    shown = game["category"] == "final" or game["status"] >= 2
    score = {s: game[s].get("score") if shown else None for s in ("home", "away")}
    over = game["category"] == "final" and None not in score.values()

    def team(s, other):
        t = game[s]
        return {**side(t), "sub": f"{t['record']}, {t['split']}", "score": score[s], "won": over and score[s] > score[other]}
    return look.game_card("game_click", game["id"], selected, tip_text(game), game.get("tv"), team("away", "home"), team("home", "away"),
                          matchup_colors(game["home"], game["away"]), p_home, spread_text(game, spread), vegas_text(game), "Injuries & odds", MODEL,
                          (score["home"] > score["away"]) == (spread > 0) if over else None)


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
                           title=f"Player value is {p['value']:+.1f} points per 100 possessions. An average player is 0 and a "
                                 "replacement-level player is -2. Worth is how much the projected margin moves "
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
             f'aria-label="Probability {abbr} covers each spread" data-chart=\'{data}\' style="--c:{look.solid(team_color(abbr))}">']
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
                     f'<text x="{tx:.1f}" y="{y}" text-anchor="{anchor}" class="{tcls}" style="--up:{-13 * (len(marks) - 1 - row)}px">{label}</text>')
    parts.append(f'<path d="{path} L{px(-30):.1f},{py(0):.1f} L{px(30):.1f},{py(0):.1f} Z" class="under"/><path d="{path}" class="curve"/>')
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
     "Points scored minus points allowed per 100 possessions. Each game back counts 3% less, and last season's "
     "rating fills in early on. 3-point luck is taken out on both ends, so a three counts for what the shot was "
     "expected to make. That starts from the league's make rate for a three of its distance and type (corner, "
     "pull-up, fastbreak, second chance). It adds how far the shooter has beaten the quality of his shots, in past "
     "seasons and this one, pulled toward what shooters with his volume make. Young players' past seasons get a "
     "bump, because they improve."),
    ("rvor_edge", "Roster strength",
     "Each available player's box-score value above a replacement-level player, weighted by the minutes "
     "he's expected to play. Injuries lower it. A player's value starts from his box score and moves with how his teams do with him on the floor "
     "(adjusted plus-minus). The box-score part blends this season with his past seasons, each one back counting "
     "half as much. It adjusts for age, because players improve through about their sixth season and then decline, "
     "faster from their tenth."),
    ("home_court", "Home court", "1 when the home team is at home, 0 at a neutral site."),
    ("no_fans", "No fans", "1 for games without crowds (the 2020 bubble) or with few fans (2020-21)."),
    ("b2b_diff", "Back-to-back", "1 if the team also played the night before."),
    ("sos_diff", "Strength of schedule", "Average net rating of the opponents a team has faced so far."),
    ("momentum_diff", "Momentum", "Net rating over the last 10 games minus the season net rating."),
    ("eliminated_diff", "Eliminated", "In the final 20 games, 1 if the team is out of the play-in race or more than 4 games back."),
    ("tank_diff", "Tanking", "In the final 20 games, 1 for a bottom-five record, which helps in the draft lottery."),
    ("race_diff", "Seeding race", "In the final 20 games, 1 if within 3 games of a playoff or play-in line."),
    ("secure_diff", "Clinched", "In the final 20 games, 1 once a playoff spot is clinched, when teams may rest players."),
]
VEGAS_GAP = ("bias_diff", "Vegas gap",
             "How far the model's predictions have run above the Vegas line in the team's games this season, "
             "with recent games counting more. A team the model keeps rating above Vegas gets marked down.")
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


def matchup_colors(home, away):
    """(home, away): each team's own color, or the away team's second one when the two are hard to tell apart (two navies or two reds)."""
    return nfl_pages.colors(*({"color": team_color(t["abbr"]), "color2": SECOND_COLORS.get(t["abbr"])} for t in (home, away)))


def coef_txt(x):
    return f"{x:+.1f}"


def fmt_coef(x):
    return f"{x:+.3f}" if abs(x) < 1 else f"{x:+.2f}"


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
        ("Net rating, 3P luck removed", f"{fh['net']:+.1f}", f"{fa['net']:+.1f}",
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
    return {"season": season, "stats": d.get("stats"), "rapm": rapm}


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


@lru_cache(1)
def all_players(stamps):
    """Every finished season of Player Rankings in one list, each row with its season, for All Time. Only players with enough minutes."""
    out = {"season": team_seasons.ALL, "stats": None, "rapm": []}
    for season, stamp in stamps:
        d = player_season.__wrapped__(season, stamp)
        out["stats"] = d["stats"]
        out["rapm"] += [{**r, "season": season} for r in enough_minutes(d["rapm"], d["stats"]) if "season" in r["spans"]]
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
_BPM = ("bpm", "BPM", "+1", "Box plus/minus, in points per 100 possessions above an average player")
_WAR = ("war", "WAR", "1", "Wins above replacement over 82 games at this rate and share of minutes")
AWARD_INFO = [
    ("mvp", "Most Valuable Player", [_PTS, _REB, _AST, ("stocks_pg", "STL+BLK", "1", "Steals plus blocks per game"),
                                     ("ts", "TS%", "pct", "True shooting %"), _BPM, _WAR]),
    ("dpoy", "Defensive Player of the Year", [
        ("blk_pg", "BLK", "1", "Blocks per game"), ("stl_pg", "STL", "1", "Steals per game"),
        ("dreb_pg", "DREB", "1", "Defensive rebounds per game"),
        ("dbpm", "DBPM", "+1", "Defensive box plus/minus"),
        ("dwar", "DWAR", "1", "Defensive wins above replacement over 82 games"),
        ("team_drtg_rel", "Team DRtg", "+1", "Team defensive rating against the league. Negative is better")]),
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
        ui.tags.meta(name="theme-color", content="#1d46c2"),
        # the page is English; without this Chrome guesses (often Hungarian) and offers to translate
        ui.tags.meta(name="google", content="notranslate"),
        ui.tags.meta(name="description", content="Point spreads, win chances and rankings for the NBA, NFL and college basketball and football."),
        *[ui.tags.link(rel="preconnect", href=u) for u in ("https://cdn.nba.com", "https://a.espncdn.com", "https://fonts.googleapis.com")],
        ui.tags.link(rel="preconnect", href="https://fonts.gstatic.com", crossorigin=""),
        ui.tags.link(rel="stylesheet", href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@100..112,400..800&display=swap"),
        ui.include_css(HERE / "www" / "styles.css"),
        ui.include_js(HERE / "www" / "chart.js"),
        ui.include_js(HERE / "www" / "leaderboards.js"),
        ui.include_js(HERE / "www" / "nav.js"),
    ),
    ui.tags.a("Skip to the page", href="#main", class_="skip"),
    ui.tags.header(ui.div(ui.tags.a("Mindlin's Metrics", href="#nba/games", class_="brand"), ui.output_ui("sport_bar"), class_="site-in"),
                   ui.output_ui("page_tabs"), class_="site"),
    ui.tags.main(ui.output_ui("page"), id="main", class_="wrap", tabindex="-1"),
    ui.tags.footer(ui.span("Mindlin's Metrics", class_="brand"), ui.output_text("updated", inline=True), class_="footer"),
    class_="app",
    lang="en",
)


live_data.start()


def server(input, output, session):
    live_data.visitor(session)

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
    cbb_tabs, cbb_page, cbb_updated = cbb_pages.register(input, output, session, team_color)

    @reactive.effect
    @reactive.event(input.sport)
    def _sport():
        if input.sport() in LIVE_SPORTS:
            sport.set(input.sport())

    @render.ui
    def sport_bar():
        return ui.tags.nav(*[ui.tags.a(s, href=f"#{s.lower()}", class_="sport" + (" active" if s == sport() else ""), aria_current="true" if s == sport() else None)
                             if s in LIVE_SPORTS else ui.span(s, ui.tags.small("soon"), class_="sport soon") for s in SPORTS], class_="sportbar", aria_label="Sports")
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
        return look.tabs("NBA", PAGES, current_page())

    @render.ui
    def page():
        if sport() == "NFL":
            return nfl_page()
        if sport() == "CFB":
            return cfb_page()
        if sport() == "CBB":
            return cbb_page()
        return {"games": games_page, "rankings": rankings_page, "players": players_page,
                "history": history_page, "compare": compare_page, "balance": balance_page,
                "awards": awards_page, "about": about_page}[current_page()]()

    balance_page = balance_view.register(input, output, session, DATA, {
        "badge": badge, "headshot": headshot, "color": team_color, "teams": lambda: {t["abbr"]: t for t in sim_teams().values()},
        "ratings": lambda: {t["abbr"]: t["rating_healthy"] for t in rankings()}})

    # ---------------------------------------------------------------- games page
    def games_page():
        d = meta()
        cur = date.fromisoformat(current_day())
        have = set(dates())
        days = []
        for off in range(-3, 4):
            dd = cur + timedelta(days=off)
            days.append(look.day(dd.strftime("%a"), dd.strftime("%b %d").replace(" 0", " "), off == 0, send("pick_day", dd.isoformat()),
                                 ("" if dd.isoformat() in have else " empty") + (" far" if abs(off) == 3 else "")))
        cards = []
        for g in sorted(day_games(cur.isoformat()), key=lambda g: g["tip_et"]):
            cards.append(game_card(g, d["coef_roster"], selected() == g["id"]))
            if selected() == g["id"]:
                cards.append(ui.div(ui.output_ui("detail"), class_="detail"))
        shift = "Shiny.setInputValue('shift', {{by: {}}}, {{priority: 'event'}})"
        return ui.TagList(
            look.page_top("NBA Slate", cur.strftime("%A, %B %d, %Y").replace(" 0", " ")),
            look.strip(shift.format(-1), days, shift.format(1),
                       ui.div(ui.input_date("calendar", None, value=cur, min=min(dates()), max=max(dates()), format="M d, yyyy"), class_="cal")),
            ui.div(*cards, class_="games") if cards else ui.div(ui.div("No games on this date.", class_="empty-note"), class_="card"))

    def sel_game():
        gid = selected()
        return next((g for g in day_games(current_day()) if g["id"] == gid), None)

    @render.ui
    def detail():
        g = sel_game()
        if g is None:
            return None
        def group(s):
            ps = g["players"][s]
            return ui.div(
                ui.div(badge(g[s], "sm"), ui.span(f"{g[s]['city']} {g[s]['name']}", class_="side-name"), class_="side-head"),
                ui.input_checkbox_group(f"out_{s}", None, {str(p["id"]): player_label(p) for p in ps}, selected=[str(p["id"]) for p in ps if p["out"]]),
                class_="side")
        explain = {
            "final": "Checked players didn't play. The Vegas line is the last one before tip-off.",
            "today": "Checked players are Out or Doubtful on the latest injury report.",
            "future": "Checked players are Out or Doubtful on each team's latest injury report, until this game has its own.",
        }[g["category"]]
        return ui.TagList(
            ui.output_ui("detail_result"),
            ui.div(ui.div(ui.h3("Who's out"), ui.div(group("away"), group("home"), class_="sides"),
                          ui.div(ui.span(explain, class_="muted"), ui.input_action_button("reset", "Reset", class_="pill small"), class_="detail-foot")),
                   ui.output_ui("detail_chart"), class_="two-col"))

    @reactive.effect
    @reactive.event(input.reset)
    def _reset():
        g = sel_game()
        if g:
            for side in ("home", "away"):
                ui.update_checkbox_group(f"out_{side}",
                                         selected=[str(p["id"]) for p in g["players"][side] if p["out"]])

    def chosen_out(g):
        """Who's out, by side: the checked players, or the default ones before the boxes are drawn."""
        listed = {s: [str(p["id"]) for p in g["players"][s] if p["out"]] for s in ("home", "away")}
        return listed, {s: list(input[f"out_{s}"]() or ()) if f"out_{s}" in input else listed[s] for s in listed}

    @render.ui
    def detail_result():
        g = sel_game()
        if g is None:
            return None
        listed, out = chosen_out(g)
        k = meta()["coef_roster"]
        spread, p_home = project(g, k, out["home"], out["away"])
        delta = spread - project(g, k, listed["home"], listed["away"])[0]
        hs, as_ = g["home"].get("score"), g["away"].get("score")
        final = g["category"] == "final" and hs is not None
        return ui.TagList(
            look.versus(side(g["away"]), side(g["home"]), matchup_colors(g["home"], g["away"]), p_home),
            facts(fact(f"{MODEL} spread", spread_text(g, spread)), fact("Vegas", vegas_text(g) or "No line"),
                  fact("Your changes", "None" if abs(delta) < 0.05 else f"{(g['home'] if delta > 0 else g['away'])['abbr']} +{abs(delta):.1f}", "points from the players you check"),
                  fact("Result", f"{(g['home'] if hs > as_ else g['away'])['abbr']} by {abs(hs - as_)}") if final and hs != as_ else None,
                  fact("Volatility", f"{g['sd']:.1f}", f"points. An average game is {meta()['model']['no_line']['sd']:.1f}")))

    @render.ui
    def detail_chart():
        g = sel_game()
        if g is None:
            return None
        out = chosen_out(g)[1]
        return ui.div(ui.h3(f"Chance the {g['home']['name']} cover each spread"),
                      cover_chart(g, project(g, meta()["coef_roster"], out["home"], out["away"])[0], g["sd"]),
                      ui.p("Teams that take and give up more threes are more volatile, which flattens the curve.", class_="muted"))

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
        input, output, "nba", DATA, badge, meta, lambda r: team_color(r["abbr"]), stats=lambda s, i: hist()["by_key"].get(f"{s}|{i}", {}).get("raw"),
        groups=[g for k, g in RANK_GROUPS.items() if k != "ratings"])

    def rank_top(lead):
        return look.page_top("Team Rankings", lead, past_picker(hist()["current_season"]))

    def group_switch(group):
        return segs("rank_group", [*((g, label) for g, (label, _) in RANK_GROUPS.items()), ("clutch", "Clutch")], group, "Team stats:")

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
            return sort_th("clutch_sort", k, label, (col, desc), tip, cls)
        groups = [("Net rating", "net", "+1", "points scored minus allowed per 100 possessions"),
                  ("Off. rating", "ortg", "1", "points per 100 possessions"),
                  ("Def. rating", "drtg", "1", "points allowed per 100 possessions. Lower is better"),
                  ("TS%", "ts", "pct", "true shooting, which is points / (2 x (FGA + 0.44 x FTA))")]
        heads = []
        for name, k, _, tip in groups:
            heads += [th(f"{k}_clutch", "Clutch", f"In clutch time, {tip}", " stat first grp"),
                      th(f"{k}_other", "Other", f"In the rest of the game, {tip}", " stat"),
                      th(f"{k}_change", "Change", "Clutch minus other", " stat")]

        def chg(v, fmt):
            return f"{v * 100:+.1f}" if fmt == "pct" else f"{v:+.1f}"
        heat = look.heats(data, [f"{k}_{part}" for _, k, *_ in groups for part in ("clutch", "other", "change")])
        rows = []
        for r in data:
            cells = []
            for name, k, fmt, _ in groups:
                for part, show, cls in (("clutch", fmt_stat, " first grp" + (" strong" if k == "net" else "")), ("other", fmt_stat, ""), ("change", chg, "")):
                    v = r[f"{k}_{part}"]
                    cells.append(ui.tags.td(show(v, fmt), class_="num stat" + cls + heat[f"{k}_{part}"](v)))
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
        return ui.TagList(rank_top("How each team plays in close games, compared with the rest of its season."), ui.div(
            ui.div(group_switch("clutch"), look.SCALE, class_="card-head"),
            ui.div(ui.tags.table(head, ui.tags.tbody(*rows), class_="rank-table grp-table",
                                 data_m="Net rating/Clutch|Net rating/Other|Net rating/Change"), class_="table-scroll"),
            look.notes(("Clutch time", f"is the last {win['secs'] // 60} minutes of the 4th quarter or overtime with the score within {win['pts']} points, the NBA's definition."),
                       ("Change", "is clutch minus the rest of the team's games."),
                       ("Possessions", "are the NBA's estimate, FGA + TOV + 0.44 x FTA - OREB."),
                       (f"{MODEL} doesn't use these.", "Clutch results don't carry over well, and adding them didn't improve its predictions.")),
            class_="card"))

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

        lines = {r["id"]: {**raw.get(r["id"], {}), **{k: v for k, v in (r.get("season_x") or {}).items() if k in LUCK_ADJ},
                           "healthy": r["rating_healthy"], "luck": keys["luck"](r), "vol": keys["vol"](r)} for r in data}
        heat = look.heats(list(lines.values()), ["healthy", "luck", "vol", *(k for k, *_ in stat_cols)])
        ends = look.reach([r["rating"] for r in data])
        rows = []
        for r in data:
            t = lines[r["id"]]
            rows.append(ui.tags.tr(
                ui.tags.td(str(place[keys[col](r)]), class_="rank"),
                ui.tags.td(ui.div(badge({"abbr": r["abbr"], "id": r["id"]}, "sm"),
                                  ui.span(ui.span(f"{r['city']} ", class_="city"), r["name"], ui.span(r["record"], class_="m-only"), class_="side-name"), class_="side-head")),
                ui.tags.td(r["record"], class_="num"),
                look.bar_td(f"{r['rating']:+.1f}", r["rating"], *ends, look.solid(team_color(r["abbr"]))),
                ui.tags.td(f"{t['healthy']:+.1f}", class_="num" + heat["healthy"](t["healthy"])),
                ui.tags.td(f"{t['luck']:+.1f}", class_="num" + heat["luck"](t["luck"])),
                ui.tags.td(f"{t['vol']:.1f}", class_="num" + heat["vol"](t["vol"])),
                *[ui.tags.td(fmt_stat(t.get(k), f), class_="num stat" + (" first" if i == 0 else "") + heat[k](t.get(k))) for i, (k, _, _, f) in enumerate(stat_cols)],
                out_cell(r)))

        def th(key, label, tip="Sort", cls=""):
            return sort_th("rank_sort", key, label, (col, desc), tip, cls)
        x = [r["season_x"] for r in data if r.get("season_x")]
        mean = {k: sum(v[k] for v in x) / len(x) for k in ("ortg", "drtg")} if x else {}
        return ui.TagList(
            rank_top(f"{MODEL}'s predicted margin against an average team on a neutral court."),
            look.team_map([(badge({"abbr": r["abbr"], "id": r["id"]}, "sm"), r["name"], r["season_x"]["ortg"] - mean["ortg"], mean["drtg"] - r["season_x"]["drtg"])
                           for r in data if r.get("season_x")], "Offense and defense", "Points per 100 possessions better than average this season, with 3-point luck removed."),
            ui.div(
                ui.div(group_switch(group), look.SCALE, class_="card-head"),
                ui.div(ui.tags.table(
                    ui.tags.thead(ui.tags.tr(th("rank", "#"), th("team", "Team"), th("record", "Record"),
                                             th("rating", "Rating", "Predicted margin against an average healthy team, with today's injuries", "bar-cell"),
                                             th("healthy", "Healthy", "The same with every injured player back"),
                                             th("luck", "3P luck", "Points per 100 possessions that came from 3-point luck. Above zero is lucky"),
                                             th("vol", "Volatility", VOL_TIP),
                                             *[th(k, label, tip, "stat" + (" first" if i == 0 else "")) for i, (k, label, tip, _) in enumerate(stat_cols)],
                                             th("out", "Injured", f"Rotation players ({ROTATION_MPG}+ minutes a game) who are out, and the points each adds back to the rating", "txt"))),
                    ui.tags.tbody(*rows), class_="rank-table",
                    data_m="Rating|Healthy|" + ("3P luck" if group == "ratings" else stat_cols[0][1])), class_="table-scroll"),
                look.notes(("Rating", "counts today's injuries. Healthy has everyone back."),
                           ("The number by an injured player", "is what his team's rating gains when he returns. Below zero, the model prefers the players taking his minutes. "
                            f"The column lists rotation players ({ROTATION_MPG}+ minutes a game) who are Out, Doubtful or gone for a long time."),
                           ("3P luck", "is how many points of net rating came from threes going in more or less often than expected, given the shot and the shooter. "
                            "The offensive, defensive and net ratings here leave it out."),
                           ("Volatility", "is how far a team's games typically land from the spread. Teams that take and give up more threes are more volatile."),
                           ("Purple", "marks more of something that isn't better or worse, such as pace.")),
                class_="card"))

    # ---------------------------------------------------------------- Player Rankings page
    player_view = reactive.value("rapm")

    @reactive.effect
    @reactive.event(input.player_view)
    def _player_view():
        if input.player_view() in {v for v, _ in PLAYER_VIEWS}:
            player_view.set(input.player_view())

    def players_page():   # the menu stays put while the table below it is redrawn
        with reactive.isolate():
            now, chosen = rapm()["season"], players_season()
        seasons = {now: f"{now} (so far)", team_seasons.ALL: "All time", **{s: s for s in player_seasons() if s != now}}
        return ui.TagList(
            look.page_top("Player Rankings"),
            ui.div(ui.div(ui.input_text("players_find", "Find a player or team", placeholder="Name"),
                          ui.input_select("players_skill", "Primary skill", ["Any", *PC.SKILL_CHOICES]),
                          ui.input_select("players_season", "Season", seasons, selected=chosen or now), class_="rapm-pick"),
                   ui.div(ui.output_ui("players_views"), style="margin-top:14px"), class_="card"),
            ui.output_ui("players_body"))

    @render.ui
    def players_views():
        return segs("player_view", PLAYER_VIEWS, player_view(), "Rank by:")

    @render.ui
    def players_body():
        return {"rapm": rapm_page, "skills": skills_page}[player_view()]()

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
            return {**past, "now": now["season"], "rapm": past["rapm"] + [{**r, "season": now["season"]} for r in enough_minutes(now["players"], now["stats"])]}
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

    def under_name(r):   # on phones, where the team and season columns are hidden
        return ui.span(" · ".join([player_abbr(r), *([r["season"]] if r.get("season") else [])]), class_="m-only")

    def season_cell(r, now):
        return ui.tags.td(r["season"] + ("*" if r["season"] == now else ""), class_="num season")

    def count_note(n, rows, now):
        """How many players an All Time table has."""
        return ui.p(f"{n:,} player-seasons qualify" + (f", {len(rows):,} matching" if len(rows) != n else "")
                    + (f", showing the first {ALL_ROWS}." if len(rows) > ALL_ROWS else ".")
                    + (f" * {now} is still going." if now else f" This season joins once teams have played {team_seasons.ENOUGH['nba']} games."),
                    class_="muted")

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
            return sort_th("rapm_sort", k, label, (col, desc), tip, cls)
        main = "impact" if model else "rapm"
        numbers = [c for c in cols if c is not _SKILLS]
        heat = look.heats(rows, [c[0] for c in numbers], lambda r, k: None if k in r["few"] else r.get(k))
        ends = look.reach([r[main] for r in rows])

        def stat(r, k, f, cls):
            if k == "skills":
                return ui.tags.td(look.skills(skills_of(r)))
            if k == main:
                return look.bar_td(box_stats.text(r, k, f), r[k], *ends, look.solid(team_color(abbr(r))), "num" + cls)
            return box_stats.cell(r, k, f, cls, heat[k])
        by = next((c for c in numbers if c[0] == col), next(c for c in numbers if c[0] == main))
        top = sorted((r for r in data if box_stats.ranked(r, by[0])), key=lambda r: r[by[0]], reverse=look.GOOD.get(by[0], 1) >= 0)[:5]
        rows = [ui.tags.tr(
            ui.tags.td(str(place[key(r)]) if box_stats.ranked(r, col) else "", class_="rank"),
            ui.tags.td(ui.div(headshot(r["id"]), ui.div(r["name"], under_name(r)), class_="aw-player"), class_="strong"),
            ui.tags.td(ui.div(badge({"abbr": abbr(r), "id": r["team_id"]}, "sm"), ui.span(abbr(r)), class_="side-head")),
            season_cell(r, past["now"]) if ever else None,
            *[stat(r, k, f, cls) for k, _, f, _, cls in cols]) for r in (data[:ALL_ROWS] if ever else data)]
        head = ui.tags.thead(ui.tags.tr(
            ui.tags.th("#"), th("name", "Player"), th("team", "Team", cls="txt"), th("season", "Season") if ever else None,
            *[ui.tags.th(label, title=tip, class_="txt") if k == "skills" else th(k, label, tip, cls.replace(" strong", "") + (" bar-cell" if k == main else "")) for k, label, _, tip, cls in cols]))
        over = "that season" if ever else past["season"] if past else "this season"
        return ui.TagList(
            look.leaders([{"face": headshot(r["id"]), "name": r["name"], "team": abbr(r) + (f" {r['season']}" if ever else ""), "value": box_stats.text(r, by[0], by[2]),
                           "color": team_color(abbr(r))} for r in top], by[1]),
            ui.div(
                ui.div(ui.div(segs("rapm_view", RAPM_VIEWS, view, "Show:") if names else None,
                              segs("rapm_span", [(k, "One season" if past and k == "season" else label) for k, label in spans], span, "Years:") if len(spans) > 1 else None),
                       look.SCALE, class_="card-head"),
                count_note(n, data, past["now"]) if ever else None,
                ui.div(ui.tags.table(head, ui.tags.tbody(*rows), class_="rank-table" + (" box-table" if view == "stats" else ""),
                                     data_m="PTS|REB|RAPM" if view == "stats" else "Offense|Defense|Impact" if model else "Offense|Defense|RAPM"), class_="table-scroll")
                if data else ui.div("No players match." if n else "No players have played that much yet.", class_="empty-note"),
                look.notes(
                    ("RAPM", "is how many points per 100 possessions better than average a player is, given the nine others on the floor. He starts at his box-score value, and his teams' results "
                     "with him on the floor move him up or down. It's offense plus defense, and the defense half is less certain."),
                    ("Model value", f"is the RAPM {MODEL} uses for roster strength and injuries. It covers this season and the three before it, with each one back counting 80% as much. It isn't on the same scale as This season.") if model else
                    ("This season", "is a small sample, so ratings can move a lot from week to week.") if not past else "Playoffs are included." + (" Seasons go back to 1996-97." if ever else ""),
                    ("Impact", "turns RAPM and minutes into points a game above a replacement-level player.") if model else None,
                    ("3-yr RAPM", "adds the two seasons before, which makes it steadier.") if span == "season" and longer else None,
                    ("Across seasons,", "RAPM isn't standardized. The spread between players is 2.8 to 3.1 points every season, and chance alone would move it that much.") if ever else None,
                    ("Box scores", f"are per-game averages over {over}, regular season only. " + box_stats.FEW_NOTE) if view == "stats" else None,
                    ("Listed players", f"have played at least {box_stats.MIN_MPG} minutes for every game of the season" + (", or 410 over 82 games." if ever else f", {box_stats.MIN_MPG * games:,} {'that season' if past else 'so far'}.")) if names else None),
                class_="card"))

    # ---- Skills
    skill_table = skill_view.register(input, "skill", lambda: skill_league(), {
        "player": lambda L, i, ever: ui.div(headshot(int(L.c["id"][i])), ui.div(L.c["name"][i], ui.span(f"{L.c['abbr'][i]} · " + (f"{L.c['season'][i]} · " if ever else "") + PC.POSITIONS[L.pos[i]], class_="m-only")), class_="aw-player"),
        "team": lambda L, i: ui.div(badge({"abbr": L.c["abbr"][i], "id": int(L.c["team"][i])}, "sm"), ui.span(L.c["abbr"][i]), class_="side-head"),
        "face": lambda L, i: headshot(int(L.c["id"][i])), "color": lambda L, i: team_color(L.c["abbr"][i]),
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

        def effect(key):
            e, sd = eff[key]
            return look.effect(e, biggest, "for every home game" if sd is None else f"1 SD = {sd:.2f}".rstrip("0").rstrip("."))
        rows = [ui.tags.tr(ui.tags.td(ui.div(label, class_="strong"), ui.div(desc, class_="muted")), effect(key),
                           ui.tags.td(fmt_coef(coefs[key]), class_="num"), ui.tags.td(f"{ses[key]:.3f}", class_="num se"))
                for key, label, desc in sorted(VARIABLES, key=lambda v: -abs(eff[v[0]][0]))]
        n = a["n"]
        return ui.TagList(
            look.about_top(MODEL, f"{MODEL} predicts the final margin of every NBA game, using only what's known before tip-off.", [
                ("The name", "Spread from Home court, Availability and Quality. Those are where the game is, who can play and how good each team is."),
                ("The regression", f"Ordinary least squares on regular-season games from {first} to {last}. Each input is the home team's number minus the away team's."),
                ("Win probability", f"Results land around the prediction in a bell curve with a standard deviation of {nl['sd']:.1f} points. The home team's chance is the share of that curve above zero."),
                ("Volatility", "The curve widens when two teams take and give up more threes than usual, and narrows when they take fewer. That moves win and cover chances, not the spread.")]),
            ui.div(
                ui.h2(f"How it's doing in {a['season']}"),
                facts(fact("Winners picked", f"{a['picked_pct']:.1f}%" if n else "-", f"of {n} games"),
                      fact("Average miss", f"{a['mae']:.1f} pts" if n else "-", f"{nl['mae']:.1f} in the backtest"),
                      fact("Standard error", f"{a['rmse']:.1f} pts" if n else "-", f"{nl['sd']:.1f} in the backtest"),
                      fact("Average bias", f"{a['mean_error']:+.1f} pts" if n else "-", "predicted minus actual, home team")),
                ui.h3("How far off each game was"),
                look.error_hist(a["pairs"], nl["sd"]),
                ui.p(f"Right of zero, the home team did better than {MODEL} predicted.", class_="muted"),
                look.notes(("The backtest", "covers past games with a Vegas line, each predicted without seeing it."),
                           "Finished games use the players who actually played.",
                           (f"{a['n_with_line']} finished games have a Vegas line so far." + (" Lines have been collected since Dec 15, 2026, so the Vegas gap is zero for earlier games."
                                                                                            if a["trained_through"] == "2025-26" else ""))),
                class_="card about"),
            ui.div(
                ui.h2("The variables"),
                ui.p("How many points a typical gap between two teams is worth, biggest first. A typical gap is one standard deviation (SD).", class_="muted"),
                ui.tags.table(ui.tags.thead(ui.tags.tr(ui.tags.th("Variable"), ui.tags.th("Points per 1 SD"), ui.tags.th("Coefficient", title="Points per unit"), ui.tags.th("Std. error", class_="se"))),
                              ui.tags.tbody(*rows), class_="vars"),
                class_="card about"))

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
            look.page_top("Award Leaders", "Each player's projected share of the final vote.", ui.input_select("aw_season", "Season", seasons, selected=cur)),
            ui.output_ui("aw_body"),
            awards_method())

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
        rows = [ui.tags.tr(ui.tags.td(title, class_="strong"), ui.tags.td(AWARD_METHOD[key][0], data_l="Candidates"),
                           ui.tags.td(weights(key), data_l="Weight per 1 SD"), ui.tags.td(picked(key), class_="num", data_l="Winner picked"))
                for key, title, _ in AWARD_INFO]
        steps = [
            ("Projected", "is a player's expected share of all ballot points, allowing for how much can change in the games left. Shares add up to 100%. A unanimous winner gets 38% for MVP "
             "(10 of the 26 points on each ballot) and 56% for the others (5 of 9). Before 2002-03, voters named one player for the others, so a unanimous winner got 100%."),
            ("Win chance", "is how often a player in his position has gone on to win. Over all five awards, players given 20-35% won 27% of the time and players given 50-70% won 56%. "
             "Favorites above 95% won about 90% of the time, so nothing higher is shown."),
            ("Eligible players", "on this season's lists can still reach 65 games of 20+ minutes. Two games of 15 to 20 minutes also count. Rookie of the Year has no minimum."),
            ("The score.", f"Each candidate's stats are multiplied by the weights below and added up. The weights are the ones whose ballots best reproduce the actual votes from {first} to {last}, "
             f"with recent seasons counting more (a season {hl} years back counts half)."),
            ("From scores to votes.", "The model has each voter name players in turn, and a higher score makes a player more likely at every spot. The same stat line can win "
             "against weak candidates and get few votes against strong ones."),
            ("Early in the season,", "leads often shrink, so scores count about half as much after 12 games and in full by the end. The model doesn't predict injuries still to come, including ones that would "
             "leave a player short of 65 games."),
            ("Past seasons", "are each predicted by a model that never saw that season's vote, so the highlighted winners are a fair test."),
            ("Inputs", "are box scores, refreshed daily. WAR estimates the wins a player adds over a replacement-level one. Per-game stats are measured against the season's other candidates."),
        ]
        return ui.div(
            ui.h2("How the projections work"),
            look.notes(*steps, title="Read the method"),
            look.notes(ui.p("How much one standard deviation more of each input multiplies a player's odds of being named first. \u00D71 means no effect, and below 1 lowers them. The strongest are in bold."),
                       ui.div(ui.tags.table(
                           ui.tags.thead(ui.tags.tr(ui.tags.th("Award"), ui.tags.th("Candidates"), ui.tags.th("Weight per 1 SD"), ui.tags.th("Winner picked"))),
                           ui.tags.tbody(*rows), class_="vars aw-method"), class_="aw-scroll"),
                       ui.p("Winner picked counts the seasons where the model's first choice won. It predicted each one without seeing that season's vote."), title="See the weights for each award"),
            class_="card about")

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
                return sort_th("aw_sort", f"{key}|{k}", label, (f"{key}|{col}", desc), tip, cls)
            head = [th("rank", "#", cls="rank"), ui.tags.th("Player"), th("win_pct", "Record", "Team record"), th("gp", "GP", "Games played")]
            head += [th(k, label, tip) for k, label, _, tip in cols]
            head += [th("proj", "Projected", "Projected share of all ballot points", "num share"),
                     th("win", "Win chance", "How often a player in his position has gone on to win the award") if live else
                     th("actual", "Actual", "Actual share of all ballot points", "num share")]
            heat = look.heats([x for x in rows if x["rank"] <= 20], [k for k, *_ in cols])
            body = []
            for r in shown:
                color = team_color(r.get("abbr", ""))
                who = ui.div(headshot(r["id"]), ui.div(ui.div(r["name"], look.icon("star") if r.get("won") else None, class_="pname"),
                                         ui.div(badge({"abbr": r.get("abbr", ""), "id": r["team_id"]}, "xs"), r.get("abbr", ""), ui.span(f"\u00B7 {r['rec']}", class_="m-only"), class_="aw-team muted")),
                             class_="aw-player")
                body.append(ui.tags.tr(
                    ui.tags.td(str(r["rank"]), class_="rank"), ui.tags.td(who), ui.tags.td(r["rec"], class_="num"), ui.tags.td(str(r["gp"]), class_="num"),
                    *[ui.tags.td(award_cell(r, k, f), class_="num" + heat[k](r.get(k))) for k, _, f, _ in cols],
                    look.share_td(r["proj"], most, color),
                    ui.tags.td(win_chance(r.get("win")), class_="num strong") if live else
                    look.share_td(r["actual"] or 0, most, color, "num share strong" if r.get("won") else "num share"),
                    class_="aw-won" if r.get("won") else None, title="Won the award" if r.get("won") else None))
            foot = []
            best = next((r for r in rows if r["rank"] == 1), None) if live else next((r for r in rows if r.get("won")), None)
            if best and not live:
                foot.append(ui.span("The model picked him first." if best["rank"] == 1 else f"The model had him {nfl_pages.ordinal(best['rank'])}."))
            if len([r for r in rows if r["rank"] <= 20]) > 5:
                foot.append(ui.tags.button("Show top 5" if expanded else "Show top 20", type="button", class_="pill small", onclick=send("aw_expand", key)))
            cards.append(look.award_card(
                title, best and {"face": headshot(best["id"]), "name": best["name"], "team": f"{best.get('abbr', '')}, {best['rec']}", "color": team_color(best.get("abbr", "")),
                                 "value": win_chance(best.get("win")) if live else f"{(best['actual'] or 0) * 100:.0f}%", "what": "chance to win" if live else "of the vote, won"},
                ui.div(ui.tags.table(ui.tags.thead(ui.tags.tr(*head)), ui.tags.tbody(*body),
                                     class_="aw-table", data_m="Projected|" + ("Win chance" if live else "Actual")), class_="aw-scroll")
                if rows else ui.p("No eligible players yet.", class_="muted"), foot))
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
        "short": lambda t: f'{t["abbr"]} {t["season"][2:4]}-{t["season"][5:]}', "color": lambda t: team_color(t["abbr"]),
        "stars": STARS})

    def comp_league():
        meta()       # re-read when the data refreshes
        return PC.league(DATA / "comp", PC.NBA)

    history_one = player_history_view.register(input, output, "comp", comp_league, {
        "since": "1996-97", "teams": lambda L, season: {t["team_id"]: t["name"] for t in hist()["teams"] if t["season"] == season},
        "photo": lambda L, i: headshot(int(L.c["id"][i])),
        "face": lambda L, i: HEADSHOT_URL.format(id=int(L.c["id"][i])), "headshots": lambda L, i: True,
        "color": lambda L, i: team_color(L.c["abbr"][i]),
        "impact": "is the points a game a player adds over a replacement-level one. The formula is (RAPM + 2) x minutes / 48. RAPM here covers that season and the two "
                  "before it, so it differs a little from Model value on Player Rankings."})
    history_page = player_history_view.switch(input, "hist_kind", history_teams, history_one)

    compare_page = compare_view.register(input, output, "cmp", hist, comp_league, {
        "folder": DATA / "comp", "file": lambda season: f"{season}.json", "since": "1996-97", "factors": factors, "roster": lambda t: hist_rosters().get(t["key"], []),
        "ratings": [("ortg", "Rating", "Points scored per 100 possessions", "1", 1), ("drtg", "Rating", "Points allowed per 100 possessions", "1", -1)],
        "net": "Points scored minus allowed per 100 possessions", "stars": STARS,
        "badge": lambda t, size: badge({"id": t["team_id"], "abbr": t["abbr"]}, size), "colors": lambda t: (team_color(t["abbr"]), SECOND_COLORS.get(t["abbr"])), "top_team": top_team,
        "short": lambda t: f'{t["abbr"]} {t["season"][2:]}', "teams": lambda L, season: {t["team_id"]: t["name"] for t in hist()["teams"] if t["season"] == season},
        "face": lambda season, team, name, i, t: headshot(i) if i else None, "player_colors": lambda L, i: (team_color(L.c["abbr"][i]), SECOND_COLORS.get(L.c["abbr"][i])),
        "sim_teams": sim_teams, "sim": lambda a, b: sim_page(a, b), "sim_more": lambda a, b: sim_more(a, b), "slope": .70, "pull": 10, "game": PC.NBA["game"], "replacement": PC.NBA["replacement"]})

    # ---------------------------------------------------------------- game simulator
    # part of Comparisons: the first team picked is a, the second b
    sim_reset = reactive.value(0)

    def sim_page(a, b):
        a, b = sim_teams()[a], sim_teams()[b]
        return ui.TagList(
            ui.div(ui.h2("Game simulator", style="margin-bottom:10px"),
                   ui.input_radio_buttons("sim_court", None, {"neutral": "Neutral court", "a": f"{a['name']} at home", "b": f"{b['name']} at home"}, inline=True),
                   ui.div(ui.input_checkbox("sim_b2b_a", f"{a['name']} on a back-to-back"),
                          ui.input_checkbox("sim_b2b_b", f"{b['name']} on a back-to-back"), class_="sim-opts"),
                   ui.output_ui("sim_result"), class_="card"),
            ui.div(ui.div(ui.h2("Who's out"), ui.tags.button(
                       "Reset to injury report", type="button", class_="pill small",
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
                ui.input_checkbox_group(f"sim_out_{side}", None,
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
        def why(hv, av):      # what each team brings, unless it's the same for both
            return None if hv == av else f"{home['abbr']} at home" if hv == "home" else f"{away['abbr']} {av}, {home['abbr']} {hv}"
        tint = matchup_colors(home, away)
        return ui.div(
            look.versus(side(away), side(home), tint, p_home, [ui.div(spread_text({"home": home, "away": away}, spread), class_="big"), ui.div(f"{MODEL}'s spread, volatility {sd:.1f} points", class_="sub")]),
            ui.h3("Where the spread comes from"),
            look.factor_bars(home, away, tint, [(name, v, why(hv, av)) if why(hv, av) else (name, v) for name, hv, av, v in rows], MODEL, spread))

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
            ("Net rating, 3P luck removed", lambda x: x["feat"]["net"], lambda x: f"{x['feat']['net']:+.1f}", True),
            ("Volatility", lambda x: rk[x["id"]].get("volatility", 0.0), lambda x: f"{rk[x['id']].get('volatility', 0.0):.1f}", None),
            ("Strength of schedule", lambda x: x["feat"]["sos"], lambda x: f"{x['feat']['sos']:+.1f}", None),
            ("Momentum", lambda x: x["feat"]["momentum"], lambda x: f"{x['feat']['momentum']:+.1f}", True),
        ]
        rows = []
        for label, val, fmt, high in STATS:
            vals = sorted((val(x) for x in all_t), reverse=high is not False)
            va, vh = val(away), val(home)
            best = None if high is None or va == vh else "a" if (va > vh) == bool(high) else "h"
            rows.append((label, fmt(away), fmt(home), vals.index(va) + 1, vals.index(vh) + 1, best, len(all_t)))
        rv_h, rv_a = roster(home["players"], oh), roster(away["players"], oa)
        rows.append(("Roster strength, available players", f"{rv_a:.1f}", f"{rv_h:.1f}", None, None, "a" if rv_a > rv_h else "h", len(all_t)))
        return look.compare_table(side(away), side(home), matchup_colors(home, away), rows, "Bars and small numbers show each team's rank in the league. The net rating counts recent games more.")


app = App(app_ui, server)
