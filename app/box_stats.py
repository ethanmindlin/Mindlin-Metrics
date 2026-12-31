"""Box-score columns of the NBA and CBB Player Rankings pages: per-game averages and shooting percentages from a player's totals."""
from shiny import ui

COLS = [   # key, label, format, tooltip, cell class
    ("mpg", "MIN", ".1f", "Minutes a game", ""), ("ppg", "PTS", ".1f", "Points a game", ""), ("rpg", "REB", ".1f", "Rebounds a game", ""),
    ("apg", "AST", ".1f", "Assists a game", ""), ("spg", "STL", ".1f", "Steals a game", ""), ("bpg", "BLK", ".1f", "Blocks a game", ""),
    ("topg", "TO", ".1f", "Turnovers a game", ""),
    ("fg", "FG%", ".1%", "Field goal percentage. Ranked with at least 4 shots a game", ""),
    ("tp", "3P%", ".1%", "3-point percentage. Ranked with at least 2 threes a game", ""),
    ("ft", "FT%", ".1%", "Free throw percentage. Ranked with at least 2 free throws a game", "")]
SHOTS = {"fg": ("fgm", "fga", 4), "tp": ("tpm", "tpa", 2), "ft": ("ftm", "fta", 2)}       # made, tried, tries a game to be ranked
FEW_NOTE = "Shooting percentages in gray come from too few tries to rank (under 4 shots, 2 threes or 2 free throws a game)."

MIN_MPG = 5              # Player Rankings lists players with this many minutes for every game of the season so far


def line(t):
    """A player's averages and percentages from his totals; "few" holds the percentages with too few tries to rank."""
    g = max(t["g"], 1)
    out = {"g": t["g"], **{k: t[c] / g for k, c in (("mpg", "mins"), ("ppg", "pts"), ("apg", "ast"), ("spg", "stl"), ("bpg", "blk"), ("topg", "tov"))},
           "rpg": (t["orb"] + t["drb"]) / g, "few": {k for k, (_, a, least) in SHOTS.items() if t[a] < least * g}}
    return {**out, **{k: t[m] / t[a] if t[a] else None for k, (m, a, _) in SHOTS.items()}}


def ranked(r, col):
    """Whether he has a place when the table is sorted by col."""
    return r.get(col, 0) is not None and col not in r["few"]


def text(r, k, fm):
    v = r.get(k)
    out = "-" if v is None else f"{100 * v + 1e-9:.1f}" if fm == ".1%" else format(v + 1e-9 if fm == ".1f" else v, fm)     # 7.25 is 7.3, as in official averages
    return "+" + out[1:] if out.startswith("-") and len(out) > 1 and not float(out) else out       # no -0.0


def cell(r, k, fm, cls, heat=None):
    few, words = k in r["few"], text(r, k, fm)
    tint = heat(r.get(k)) if heat and not few else ""
    return ui.tags.td(ui.span(words, class_="few") if few else words, class_="num" + cls + tint, _add_ws=False)     # spaces would make it a long value on phones
