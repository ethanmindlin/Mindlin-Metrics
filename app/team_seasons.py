"""Past seasons and All Time on the four Team Rankings pages, from team_seasons.json and team_season.json (team_history.py).

Each sport's page calls register() and puts picker() beside its title. When a past season or All Time is picked, page() takes the
whole page's place.
"""
import json
from functools import lru_cache

from shiny import reactive, render, ui

ROWS = 200                                       # most teams shown in All Time
ALL = "all"
ENOUGH = {"nba": 50, "cbb": 22, "nfl": 11, "cfb": 10}        # games most teams have played before this season joins All Time
FINISH = ["Champions", "Finals", "Title game", "Super Bowl", "Conf. finals", "Conf. title game", "Final Four", "Playoff", "2nd round", "Divisional", "Elite Eight",
          "1st round", "Wild card", "Sweet 16", "Round of 32", "Round of 64", "First Four", "Won bowl", "Lost bowl"]
TWO_WORDS = ("Trail Blazers", "Football Team")
_EPA = [("o_pass", "Pass", "EPA per dropback above average, opponent-adjusted"), ("o_run", "Rush", "EPA per run above average, opponent-adjusted"),
        ("d_pass", "Pass", "EPA per dropback prevented, opponent-adjusted (higher is better)"), ("d_run", "Rush", "EPA per run prevented, opponent-adjusted (higher is better)")]
BASKET = [("off", "Off.", "+.1f", "Points scored per 100 possessions above that season's average, opponent-adjusted", " stat first"),
          ("def", "Def.", "+.1f", "Points prevented per 100 possessions compared with that season's average, opponent-adjusted (higher is better)", " stat"),
          ("sos", "SOS", "+.1f", "Strength of schedule: average rating of the opponents played", " stat"),
          ("pace", "Pace", ".1f", "Possessions a game", " stat")]
SOS = ("sos", "SOS", "+.1f", "Strength of schedule: average rating of the opponents played", "")
FOOTBALL = [("off", "Pts", "+.1f", "Offense's share of the rating, in points", " stat first grp"), *[(k, n, "epa", tip, " stat") for k, n, tip in _EPA[:2]],
            ("def", "Pts", "+.1f", "Defense's share of the rating, in points", " stat first grp"), *[(k, n, "epa", tip, " stat") for k, n, tip in _EPA[2:]]]
NEARBY = {0: 1, 1: .75, 2: .5, 3: .25}          # how much each season counts in the standard deviation, by how many years away it is
STANDARD = ("nba", "cbb")                        # sports whose All Time ratings are standardized
WHY = {   # why ratings are standardized in All Time, or aren't. {lo} and {hi}: the smallest and largest standard deviation used
    "nba": "Ratings are standardized to their era: how many standard deviations better the team was than that season's average team. The gap between good and bad teams shifts over the years "
           "(one standard deviation goes from {lo:.1f} to {hi:.1f} points), so a point meant more in some eras than in others. The standard deviation is averaged over nearby seasons, up to three on each "
           "side, so a season with several great teams doesn't mark them all down. Offense and defense are standardized the same way.",
    "cbb": "Ratings are standardized to their era: how many standard deviations better the team was than that season's average Division I team. The gap between good and bad teams shifts over the "
           "years (one standard deviation goes from {lo:.1f} to {hi:.1f} points). The standard deviation is averaged over nearby seasons, up to three on each side, so a season with several great teams "
           "doesn't mark them all down. Offense and defense are standardized the same way.",
    "cfb": "Ratings are in points, not standardized: the gap between good and bad FBS teams changes no more from year to year than it would if teams were dealt to seasons at random, so a point "
           "means about the same in every season.",
    "nfl": "Ratings are in points, not standardized: the gap between good and bad NFL teams hardly changes from year to year beyond what chance would do, so a point means about the same "
           "in every season."}
HOW = {   # what the ratings are
    "nba": "Rating is how many points a team would beat that season's average team by on a neutral court, from a regression on every game, playoffs included, that accounts for opponents and "
           "home court. Offense and defense are per 100 possessions.",
    "cbb": "Rating is how many points a team would beat that season's average Division I team by on a neutral court, from a regression on every game between Division I teams that accounts for "
           "opponents and home court. Offense and defense are per 100 possessions.",
    "nfl": "Rating is how many points a team would beat that season's average team by on a neutral field, from a regression on every game, playoffs included, that accounts for opponents and home "
           "field. It splits into offense and defense. Pass and Rush are EPA per play against that season's average, and the quarterback is the one who started most.",
    "cfb": "Rating is how many points a team would beat that season's average FBS team by on a neutral field, from a regression on every game, bowls and playoffs included, that accounts for "
           "opponents and home field. It splits into offense and defense. Pass and Rush are EPA per play against that season's average, from 2014 on (2022 for FCS)."}
EARLY = {   # what the earliest seasons lack
    "nba": (" The free data starts in 1993-94, and box scores in 1996-97, so earlier seasons have no offense, defense or pace.", "1996-97"),
    "cbb": (" ESPN's schedules start in 2001-02 and miss a few games in the first seasons; its box scores start in 2004-05, so earlier seasons have no offense, defense or pace.", "2004-05"),
    "nfl": (" The free data starts in 1999.", "1999"),
    "cfb": (" ESPN's schedules start in 2001, and in 2003 for FCS teams. FCS playoffs are only in them from 2013 on.", "2013")}


def show(v, fm):
    if v is None:
        return "-"
    if fm == "pct":
        return f"{100 * v:.1f}%"
    if fm == "epa":
        return f"{v:+.3f}".replace("0.", ".", 1)
    text = f"{v:{fm}}"
    return text.replace("-", "+", 1) if fm[0] == "+" and not float(text) else text        # no -0.0


def split_name(full):
    nick = next((n for n in TWO_WORDS if full.endswith(n)), full.rsplit(" ", 1)[-1])
    return full[:-len(nick)], nick


def spreads(parts, k):
    """{season: standard deviation of the teams' ratings (or offense, defense) around that season}. One season's own depends too much on how many great and
    awful teams it happened to have, so nearby seasons count too."""
    names = sorted(parts)
    out = {}
    for i, s in enumerate(names):
        near = [(NEARBY[abs(i - j)] * len(parts[t]["rows"]), parts[t]["sd"][k]) for j, t in enumerate(names) if abs(i - j) in NEARBY and parts[t]["sd"].get(k)]
        out[s] = (sum(w * v * v for w, v in near) / sum(w for w, _ in near)) ** .5 if near else None
    return out


@lru_cache(maxsize=8)
def load(folder, stamps):
    """(season names newest first, {season: rows}, the season in progress if it's in there, smallest and largest standard deviation). Rows have every column,
    plus standardized z, z_off and z_def."""
    old = json.loads((folder / "team_seasons.json").read_text(encoding="utf-8"))
    sport = folder.name if folder.name in ENOUGH else "nba"
    parts, names, now = dict(old["seasons"]), dict(old.get("teams", {})), None
    f = folder / "team_season.json"
    if f.exists():
        new = json.loads(f.read_text(encoding="utf-8"))
        g = sorted(sum(v for c, v in zip(new["cols"], r) if c in ("w", "l", "t")) for r in new["rows"])
        if new["season"] not in parts and new["cols"] == old["cols"] and g and g[len(g) // 2] >= ENOUGH[sport]:
            now = new["season"]
            parts[now] = new
            names.update(new.get("teams", {}))
    out, sd = {}, {k: spreads(parts, k) for k in ("rating", "off", "def")}
    for s, d in parts.items():
        rows = out[s] = []
        for x in d["rows"]:
            r = {**dict(zip(old["cols"], x)), "season": s}
            if names:
                r["name"], r["abbr"] = names[str(r["id"])]
                r["logo"] = f"https://a.espncdn.com/i/teamlogos/ncaa/500/{r['id']}.png"
            t = r.get("t") or 0
            r["record"] = f"{r['w']}-{r['l']}" + (f"-{t}" if t else "")
            r["wpct"] = (r["w"] + t / 2) / max(1, r["w"] + r["l"] + t)
            for k, z in (("rating", "z"), ("off", "z_off"), ("def", "z_def")):
                r[z] = None if r[k] is None else r[k] / sd[k][s]
            rows.append(r)
    return sorted((s for s in parts if s != now), reverse=True), out, now, {"lo": min(sd["rating"].values()), "hi": max(sd["rating"].values())}


def register(input, output, sport, folder, badge, fresh, levels=(), stats=None, groups=()):
    """sport: also the prefix of its inputs. levels: (key, label, keep(row)) buttons, with a conference menu. stats(season, id): a team's raw stats that season for
    groups: (label, [(key, label, tooltip, format)]). fresh(): read when the sport's data changes. Returns picker(this season), whether another one is open, and
    page(this season)."""
    p = f"{sport}_past"
    standard = sport in STANDARD
    football = sport in ("nfl", "cfb")
    season, opened = reactive.value(None), reactive.value(False)       # opened changes only between this season and the rest, so the page is drawn once
    sort, group, level, conf, champs = reactive.value((None, True)), reactive.value(-1), reactive.value(levels[0][0] if levels else None), reactive.value(""), reactive.value(False)

    def data():
        fresh()
        f = [folder / n for n in ("team_seasons.json", "team_season.json")]
        return load(folder, tuple(x.stat().st_mtime_ns if x.exists() else 0 for x in f)) if f[0].exists() else None

    def on(name, act):
        """Runs act(value) when the browser sets input `name`."""
        @reactive.effect
        @reactive.event(input[f"{p}_{name}"])
        def _():
            act(input[f"{p}_{name}"]())

    def set_season(v):
        with reactive.isolate():
            d = data()
        season.set(v if d and (v == ALL or v in d[0]) else None)
        opened.set(season() is not None)
        sort.set((None, True))
        if v != ALL:
            champs.set(False)

    def set_sort(k):
        cur, desc = sort()
        cur = cur or "score"
        first = k not in ("team", *(c for _, cols in groups for c, *_ in cols if c == "tov_pct"))
        sort.set((k, not desc) if k == cur else (k, first))

    def set_group(v):
        group.set(int(v))
        sort.set((None, True))

    def set_level(v):
        if v in {k for k, *_ in levels}:
            level.set(v)
            conf.set("")
    for name, act in (("season", set_season), ("sort", set_sort), ("group", set_group), ("level", set_level), ("conf", conf.set), ("champs", lambda v: champs.set(v == "yes"))):
        on(name, act)

    def picker(now):
        """The season menu, or None before the data is there."""
        with reactive.isolate():
            d = data()
            chosen = season()
        if not d:
            return None
        items = [("", f"{now} (so far)"), (ALL, "All time"), *((s, s) for s in d[0] if s != now)]
        return ui.div(ui.tags.label("Season", class_="control-label", for_=f"{p}_season"),
                      ui.tags.select(*[ui.tags.option(label, value=v, selected="" if v == (chosen or "") else None) for v, label in items], id=f"{p}_season", class_="form-select",
                                     onchange=f"Shiny.setInputValue('{p}_season', this.value, {{priority: 'event'}})"), class_="form-group season-pick")

    def segs(name, choices, now, label=None):
        return [ui.span(label, class_="muted") if label else None, *[ui.tags.a(text, class_="seg" + (" active" if v == now else ""),
                onclick=f"Shiny.setInputValue('{p}_{name}', '{v}', {{priority: 'event'}})") for v, text in choices]]

    def page(now):       # the menu and search box stay put while the table below them is redrawn
        return ui.TagList(
            ui.div(ui.div(ui.h1("Team Rankings"), ui.div(ui.input_text(f"{p}_find", "Find a team", placeholder="Name or season"), picker(now), class_="rapm-pick"),
                          class_="card-head aw-head rapm-head"), class_="card"),
            ui.output_ui(f"{p}_body"))

    @output(id=f"{p}_body")
    @render.ui
    def _body():
        got, s = data(), season()
        if not got or s is None:
            return None
        names, by, now, spread = got
        everything = s == ALL
        rows = [r for x in by.values() for r in x] if everything else by[s]
        total = len(by)
        if levels:
            keep = next(f for k, _, f in levels if k == level())
            rows = [r for r in rows if keep(r)]
            confs = sorted({r["conf"] for r in rows if r["conf"]})
            if conf() in confs:
                rows = [r for r in rows if r["conf"] == conf()]
        if champs() and everything:
            rows = [r for r in rows if r["finish"] == "Champions"]

        # columns: key, label, format, tooltip, cell class
        score = "z" if everything and standard else "rating"
        unit = "standard deviations (averaged over nearby seasons) better than that season's average"
        cols = [(score, "Rating", "+.2f" if score == "z" else "+.1f", f"Standardized: {unit} team" if score == "z" else "Points better than that season's average team on a neutral "
                 + ("field" if football else "court"), " strong")]
        if score == "z":
            cols.append(("rating", "Points", "+.1f", "The rating before standardizing: points better than that season's average team", ""))
        # stats of that season's page: not in All Time, since they aren't measured against their season
        shown = [(i, g) for i, g in enumerate(groups) if not everything and stats and any(stats(s, r["id"]) for r in rows[:1])]
        picked = group() if group() in {i for i, _ in shown} else -1
        if football:
            cols += [SOS, *FOOTBALL]
        elif picked < 0:
            cols += BASKET
        else:
            cols += [(k, label, fm, tip, " stat" + (" first" if j == 0 else "")) for j, (k, label, tip, fm) in enumerate(groups[picked][1])]
            rows = [{**(stats(s, r["id"]) or {}), **r} for r in rows]
        if score == "z":
            cols = [({"off": "z_off", "def": "z_def"}[k], label, "+.2f", f"{'Offense' if k == 'off' else 'Defense'}, standardized: {unit}", cls) if k in ("off", "def") else (k, label, fm, tip, cls)
                    for k, label, fm, tip, cls in cols]
        if sport == "nfl":
            cols.append(("qb", "Quarterback", None, "The quarterback who started most", " stat first qb-cell"))
        cols.append(("finish", "Finish", None, "How far the team got in the playoffs" if sport != "cfb" else "Bowl or playoff result", " stat first"))

        col, desc = sort()
        col = col if col in ("team", "season", "record", *(c[0] for c in cols)) else score
        low = {"team", "tov_pct", "qb"}
        key = {"team": lambda r: (r["name"], r["season"]), "record": lambda r: (r["wpct"], r["w"]), "finish": lambda r: -FINISH.index(r["finish"])}.get(col, lambda r: r[col])

        def has(r):
            return col in ("team", "record") or r.get(col) is not None
        known = sorted((r for r in rows if has(r)), key=lambda r: r["rating" if score == "rating" else "z"], reverse=True)       # ties: the better team first
        known.sort(key=key, reverse=desc)
        place = {}
        for i, v in enumerate(sorted((key(r) for r in known), reverse=col not in low), 1):
            place.setdefault(v, i)
        rows = known + [r for r in rows if not has(r)]
        n = len(rows)
        find = (input[f"{p}_find"]() or "").lower().split()
        if find:
            rows = [r for r in rows if all(w in f"{r['name']} {r['season']} {r.get('conf') or ''}".lower() for w in find)]

        def th(k, label, tip="Sort", cls=""):
            arrow = (" \u25BC" if desc else " \u25B2") if k == col else ""
            return ui.tags.th(label + arrow, class_="sortable" + (" sorted" if k == col else "") + cls, title=tip,
                              onclick=f"Shiny.setInputValue('{p}_sort', '{k}', {{priority: 'event'}})")

        def cell(r, k, fm, cls):
            v = r.get(k)
            if k == "qb":
                return ui.tags.td(ui.div(v or "-", class_="qb-name"), ui.div(f"{r['starts']} starts", class_="muted small") if v else None, class_=cls.strip())
            if k == "finish":
                return ui.tags.td(ui.span(v, class_="strong") if v == "Champions" else v or "-", class_=cls.strip(), _add_ws=False)
            return ui.tags.td(show(v, fm), class_="num" + cls, _add_ws=False)

        def who(r):
            under = [r["season"] + (" (so far)" if r["season"] == now else "")] if everything else []
            under = " · ".join([*under, r["record"], *([r["conf"]] if r.get("conf") else []), *(["Champions"] if r["finish"] == "Champions" else [])])
            if "conf" in r:
                name = [r["name"], ui.span(under, class_="m-only"), ui.div(r["conf"] or r.get("level", ""), class_="muted small city")]
            else:
                city, nick = split_name(r["name"])
                name = [ui.span(city, class_="city"), nick, ui.span(under, class_="m-only")]
            return ui.div(badge(r, "sm"), ui.span(*name, class_="side-name"), class_="side-head")
        trs = [ui.tags.tr(ui.tags.td(str(place[key(r)]) if has(r) else "", class_="rank"), ui.tags.td(who(r)),
                          ui.tags.td(r["season"] + ("*" if r["season"] == now else ""), class_="num season") if everything else None,
                          ui.tags.td(r["record"], class_="num season"), *[cell(r, k, fm, cls) for k, _, fm, _, cls in cols])
               for r in (rows[:ROWS] if everything else rows)]
        heads = [ui.tags.tr(ui.tags.th("#"), th("team", "Team"), th("season", "Season") if everything else None, th("record", "Record", "Sort by winning percentage"),
                            *[th(k, label, tip, cls.replace(" strong", "")) for k, label, _, tip, cls in cols])]
        if football:
            before = 3 + everything + 2
            after = len(cols) - 1 - 1 - 6
            heads.insert(0, ui.tags.tr(ui.tags.th("", colspan=str(before), class_="grp-blank"), ui.tags.th("Offense", colspan="3", class_="grp-head"),
                                       ui.tags.th("Defense", colspan="3", class_="grp-head"), ui.tags.th("", colspan=str(after), class_="grp-blank"), class_="grp-row"))
        last = f"{groups[picked][1][0][1]}|{groups[picked][1][1][1]}" if picked >= 0 else "Offense/Pts|Defense/Pts" if football else "Off.|Def."
        pins = "Rating|" + ("Points|Off." if score == "z" else last)

        missing, first = EARLY[sport]
        if everything:
            old = f"Every team since {min(by)}." + missing
            joins = (f" * {now} is still going." if now else f" This season joins once most teams have played {ENOUGH[sport]} games.")
            notes = [ui.p(WHY[sport].format(**spread), class_="muted"), ui.p(HOW[sport].replace("Rating is", "Points is" if standard else "Rating is", 1), class_="muted"),
                     ui.p(old + joins, class_="muted small")]
        else:
            notes = [ui.p(HOW[sport] + " It looks back at the finished season, so it isn't on the same scale as this season's page, which looks ahead and counts injuries.", class_="muted"),
                     ui.p(missing.strip(), class_="muted small") if s < first else None]
        count = f"{n:,} teams" + (f" from {total} seasons" if everything else "") + (f"; {len(rows):,} match the search" if find else "") + (f"; showing the first {ROWS}." if everything and len(rows) > ROWS else ".")
        return ui.div(
            ui.div(ui.div(*segs("level", [(k, label) for k, label, _ in levels], level()),
                          ui.tags.select(ui.tags.option("All conferences", value=""), *[ui.tags.option(c, value=c, selected="" if c == conf() else None) for c in confs],
                                         class_="form-select cfb-conf", aria_label="Conference", onchange=f"Shiny.setInputValue('{p}_conf', this.value, {{priority: 'event'}})"),
                          class_="segs rank-views") if levels else None,
                   ui.div(*segs("champs", [("no", "All teams"), ("yes", "Champions")], "yes" if champs() else "no", "Show:"), class_="segs") if everything else None,
                   ui.div(*segs("group", [(-1, "Ratings"), *((i, g[0]) for i, g in shown)], picked, "Team stats:"), class_="segs") if shown else None,
                   *notes, ui.p(count, class_="muted small"), class_="card-head col"),
            ui.div(ui.tags.table(ui.tags.thead(*heads), ui.tags.tbody(*trs), class_="rank-table" + (" grp-table nfl-rank" if football else ""), data_m=pins), class_="table-scroll")
            if trs else ui.div("No teams match.", class_="empty-note"), class_="card")
    return picker, opened, page
