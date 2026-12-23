"""The CFB tab: Team Rankings, Game Simulator and About, in the NFL tab's style.

Reads app/data/cfb/*.json, written by cfb/site.py. BURROW's margin is a regression; its win probability blends a logistic
regression with a drive-by-drive simulation. 266 teams make about 70,000 pairings, too many to simulate ahead of time,
so the Game Simulator plays the picked game here (cfb_sim.py, a fraction of a second).
"""
import json
import math
from collections import defaultdict
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
from shiny import reactive, render, ui

import cfb_sim
from nfl_pages import badge, colors, dist_svg, donut_svg, epa, ordinal, spread_text

DATA = Path(__file__).parent / "data" / "cfb"
MODEL = "BURROW"
PAGES = [("rankings", "Team Rankings"), ("sim", "Game Simulator"), ("about", "About")]
LEVELS = [("all", "All Division I"), ("FBS", "FBS"), ("FCS", "FCS")]
REST = {"7": "Normal week (7 days)", "5": "Short week (5 days)", "10": "Extra rest (10 days)", "14": "Off a bye (14+ days)"}
SIMS = 6000
HFA = 2.5              # home edge taken out when comparing results against shared opponents
FEATURES = {
    "score_diff": ("Team rating", "Margins of every game this season (big wins count less past 28 points), solved for all of Division I at once, so "
                   "beating good teams counts more. It starts the season at last year's rating pulled toward roster talent, returning "
                   "production and whether the coach is new."),
    "gap_diff": ("Mismatch", "Rating gap beyond 25 points: very lopsided games end a little closer than the ratings say."),
    "succ_diff": ("Success rate", "Share of plays that stay on schedule, offense against defense, opponent-adjusted, compared with the team rating."),
    "mkt_diff": ("Earlier Vegas lines", "How the closing spreads of games already played rate each team, compared with the team rating. The line on the "
                 "game itself is never used."),
    "qb_diff": ("QB talent", "The starter's EPA per dropback: his recruiting grade and year in college, updated by every college dropback."),
    "qb_change_diff": ("QB change", "The starter's talent minus the QBs the team has been playing: negative when a backup starts."),
    "rest_diff": ("Rest days", "Days since the last game (capped at 14)."),
    "home": ("Home field", "1 at home, 0 at a neutral site."),
}


def burrow(home, away, qh, qa, neutral, rest_h, rest_a, meta):
    """BURROW's margin and logistic win probability for a game between two teams with the given quarterbacks."""
    c = meta["coefs"]
    c1, c2, cl = c["stage1"], c["stage2"], c["logit"]
    sd = home["score"] - away["score"]
    x = {"score_diff": sd, "gap_diff": math.copysign(max(0.0, abs(sd) - 25), sd),
         "succ_diff": c["slope_succ"] * (home["succ"] - away["succ"]) - sd if home["has_plays"] and away["has_plays"] else 0.0,
         "mkt_diff": home["mkt"] - away["mkt"] - sd if home["has_lines"] and away["has_lines"] else 0.0,
         "qb_diff": qh["talent"] - qa["talent"] if qh and qa else 0.0,
         "qb_change_diff": (qh["talent"] - qh["level"]) - (qa["talent"] - qa["level"]) if qh and qa else 0.0,
         "rest_diff": min(rest_h, 14) - min(rest_a, 14), "home": 0 if neutral else 1}
    lev = 0.0 if home["level"] == away["level"] else c["level_gap"] * (1 if home["level"] == "FBS" else -1)
    base = sum(c1[f] * v for f, v in x.items()) + lev
    conf = int(home["conf"] == away["conf"] and home["conf"] is not None and "Independent" not in home["conf"])
    x.update(level_adj=lev, conf_base=conf * base, bias_diff=home["bias"] - away["bias"])
    final = c2["base"] * base + c2["conf_base"] * x["conf_base"] + c2["bias_diff"] * x["bias_diff"]
    z = sum(cl[f] * v for f, v in x.items())
    b = c2["base"]
    rows = [("Team ratings", b * (c1["score_diff"] * sd + c1["gap_diff"] * x["gap_diff"])), ("Success rate", b * c1["succ_diff"] * x["succ_diff"]),
            ("Earlier Vegas lines", b * c1["mkt_diff"] * x["mkt_diff"]),
            ("Quarterback", b * (c1["qb_diff"] * x["qb_diff"] + c1["qb_change_diff"] * x["qb_change_diff"])),
            ("FBS against FCS", b * lev), ("Rest", b * c1["rest_diff"] * x["rest_diff"]), ("Home field", b * c1["home"] * x["home"]),
            ("Conference game", c2["conf_base"] * x["conf_base"]), ("Vegas gap", c2["bias_diff"] * x["bias_diff"])]
    return final, 1 / (1 + math.exp(-z)), rows, bool(conf)


def side(team, opp, qb):
    """A team's numbers when it has the ball, as the drive models take them."""
    op, orun, dp, drun = team["off_pass"], team["off_run"], opp["def_pass"], opp["def_run"]
    return {"off_pass": op, "off_run": orun, "opp_def_pass": dp, "opp_def_run": drun, "edge": 0.5 * (op + dp) + 0.5 * (orun + drun),
            "qb": qb["talent"] - qb["level"] if qb else 0.0, "aggr": team["aggr"], "rz_off": team["rz_off"], "rz_def": opp["rz_def"], "pace": team["pace"]}


@lru_cache(maxsize=2)
def sim_model(stamp):   # stamp: the data's update time, so new data loads a new model
    return cfb_sim.Model.load(DATA / "sim.json")


@lru_cache(maxsize=512)
def play(stamp, home, away):
    """Simulated margins and totals; home and away are side() items, sorted, so repeat requests come from the cache."""
    rng = np.random.default_rng(11)
    h, a = cfb_sim.simulate(sim_model(stamp), [dict(home), dict(away)], SIMS, rng)
    return h - a, h + a


def shared_opponents(home, away):
    """Opponents both teams have played: [(name, home team's games, away team's games, edge)], and the average edge
    (home team's margin minus the away team's, at a neutral site)."""
    logs = []
    for t in (home, away):
        d = defaultdict(list)
        for g in t["games"]:
            d[g["opp"]].append(g)
        logs.append(d)

    def avg(gs):
        return sum(g["margin"] - HFA * {"h": 1, "a": -1, "n": 0}[g["site"]] for g in gs) / len(gs)
    rows = [(logs[0][o][0]["name"], logs[0][o], logs[1][o], avg(logs[0][o]) - avg(logs[1][o])) for o in logs[0] if o in logs[1] and o > 0]
    rows.sort(key=lambda r: r[0])
    return rows, (sum(r[3] for r in rows) / len(rows) if rows else None)


def stars(n):
    return "\u2605" * int(n) if n else "unrated"


def class_year(y):
    return {1: "1st year", 2: "2nd year", 3: "3rd year"}.get(y, f"{y}th year")


def register(input, output, session):
    """Defines the CFB outputs; returns tabs(), page() and updated() for app.py to place."""

    def reader(name, secs=60):
        @reactive.file_reader(DATA / name, interval_secs=secs)
        def f():
            return json.loads((DATA / name).read_text(encoding="utf-8"))
        return f
    meta, teams, about = reader("meta.json"), reader("teams.json"), reader("about.json")
    current_page = reactive.value("rankings")
    rank_sort, level, conf = reactive.value(("net", True)), reactive.value("all"), reactive.value("")

    @reactive.effect
    @reactive.event(input.cfb_nav)
    def _nav():
        if input.cfb_nav() in {k for k, _ in PAGES}:
            current_page.set(input.cfb_nav())

    @reactive.effect
    @reactive.event(input.cfb_rank_sort)
    def _sort():
        col = input.cfb_rank_sort()
        cur, desc = rank_sort()
        rank_sort.set((col, not desc) if col == cur else (col, col != "team"))

    @reactive.effect
    @reactive.event(input.cfb_level)
    def _level():
        if input.cfb_level() in {k for k, _ in LEVELS}:
            level.set(input.cfb_level())
            conf.set("")

    @reactive.effect
    @reactive.event(input.cfb_conf)
    def _conf():
        conf.set(input.cfb_conf())

    def tabs():
        return ui.div(*[ui.tags.a(label, class_="tab" + (" active" if current_page() == key else ""),
                                  onclick=f"Shiny.setInputValue('cfb_nav', '{key}', {{priority: 'event'}})") for key, label in PAGES], class_="tabs")

    def page():
        return {"rankings": rankings_page, "sim": sim_page, "about": about_page}[current_page()]()

    def updated():
        t = datetime.fromisoformat(meta()["updated_at"])
        return f"Updated {t.strftime('%b %d, %I:%M %p').replace(' 0', ' ')} ET"

    @reactive.calc
    def ranked():
        """Every team with its columns' values and, for the comparison, its rank among all and within its level."""
        rows = []
        for t in teams().values():
            w, n = (int(v) for v in t["record"].split("-"))
            p = t["has_plays"]
            rows.append({**t, "wpct": w / max(1, w + n), "o_pass": t["off_pass"] if p else None, "o_run": t["off_run"] if p else None,
                         "d_pass": -t["def_pass"] if p else None, "d_run": -t["def_run"] if p else None, "qb": t["qbs"][0] if t["qbs"] else None})
        return rows

    # ---------------------------------------------------------------- team rankings
    def rankings_page():
        col, desc = rank_sort()
        rows = [r for r in ranked() if level() == "all" or r["level"] == level()]
        confs = sorted({r["conf"] for r in rows if r["conf"]})
        if conf() in confs:
            rows = [r for r in rows if r["conf"] == conf()]
        key = {"team": lambda r: r["name"], "record": lambda r: (r["wpct"], r["net"])}.get(col, lambda r: -1e9 if r[col] is None else r[col])
        rows.sort(key=key, reverse=desc)
        place = {}
        for i, v in enumerate(sorted((key(r) for r in rows), reverse=col != "team"), 1):
            place.setdefault(v, i)

        def th(k, label, tip="Sort", cls=""):
            arrow = (" \u25BC" if desc else " \u25B2") if k == col else ""
            return ui.tags.th(label + arrow, class_="sortable" + (" sorted" if k == col else "") + cls, title=tip,
                              onclick=f"Shiny.setInputValue('cfb_rank_sort', '{k}', {{priority: 'event'}})")

        def pts(v, cls="num"):
            return ui.tags.td("-" if v is None else f"{v:+.1f}", class_=cls)
        body = []
        for r in rows:
            q = r["qb"]
            body.append(ui.tags.tr(
                ui.tags.td(str(place[key(r)]), class_="rank"),
                ui.tags.td(ui.div(badge(r, "sm"), ui.span(r["name"], ui.span(f"{r['record']} · {r['conf'] or r['level']}", class_="m-only"),
                                                          ui.div(r["conf"] or r["level"], class_="muted small city"), class_="side-name"), class_="side-head")),
                ui.tags.td(r["record"], class_="num"), pts(r["net"], "num strong"), pts(r["sos"]),
                pts(r["off_pts"], "num stat first grp"), ui.tags.td(epa(r["o_pass"]), class_="num stat"), ui.tags.td(epa(r["o_run"]), class_="num stat"),
                pts(r["def_pts"], "num stat first grp"), ui.tags.td(epa(r["d_pass"]), class_="num stat"), ui.tags.td(epa(r["d_run"]), class_="num stat"),
                ui.tags.td(ui.div(q["name"] if q else "-", class_="qb-name"),
                           ui.div(f"{q['pts']:+.1f} pts · {stars(q['stars'])} · {class_year(q['year'])}", class_="muted small") if q else None,
                           class_="stat first qb-cell")))
        head = ui.tags.thead(
            ui.tags.tr(ui.tags.th("", colspan="5", class_="grp-blank"), ui.tags.th("Offense", colspan="3", class_="grp-head"),
                       ui.tags.th("Defense", colspan="3", class_="grp-head"), ui.tags.th("", class_="grp-blank"), class_="grp-row"),
            ui.tags.tr(ui.tags.th("#"), th("team", "Team"), th("record", "Record", "Sort by winning percentage"),
                       th("net", "Net", f"Points {MODEL} expects the team to beat an average FBS team by on a neutral field"),
                       th("sos", "SOS", "Strength of schedule: the average net rating of the opponents played"),
                       th("off_pts", "Pts", "Offense's share of the net rating, in points", " stat first grp"),
                       th("o_pass", "Pass", "EPA per dropback above an average FBS defense's allowance, opponent-adjusted", " stat"),
                       th("o_run", "Rush", "EPA per run, the same way", " stat"),
                       th("def_pts", "Pts", "Defense's share of the net rating, in points", " stat first grp"),
                       th("d_pass", "Pass", "EPA per dropback prevented, opponent-adjusted (higher is better)", " stat"),
                       th("d_run", "Rush", "EPA per run prevented, opponent-adjusted (higher is better)", " stat"),
                       th("qb_pts", "Quarterback", "Latest starter and his share of the net rating, with his recruiting stars and year in college", " stat first")))
        return ui.div(
            ui.div(ui.h1("Team Rankings"),
                   ui.div(*[ui.tags.a(label, class_="seg" + (" active" if level() == k else ""),
                                      onclick=f"Shiny.setInputValue('cfb_level', '{k}', {{priority: 'event'}})") for k, label in LEVELS],
                          ui.tags.select(ui.tags.option("All conferences", value=""),
                                         *[ui.tags.option(c, value=c, selected="" if c == conf() else None) for c in confs],
                                         class_="form-select cfb-conf", aria_label="Conference",
                                         onchange="Shiny.setInputValue('cfb_conf', this.value, {priority: 'event'})"),
                          class_="segs rank-views"),
                   ui.p(f"All {len(ranked())} Division I teams on one scale, ranked by {MODEL}'s net rating: how many points it expects a team to beat an "
                        "average FBS team by on a neutral field. Net = offense + defense + quarterback + the Vegas gap (not shown). SOS is the "
                        "average net rating of the opponents a team has played. Pass and rush are opponent-adjusted EPA per play; for defenses, "
                        "positive means allowing less. Click a column heading to sort.", class_="muted"), class_="card-head col"),
            ui.div(ui.tags.table(head, ui.tags.tbody(*body), class_="rank-table grp-table nfl-rank", data_m="Net|SOS"),
                   class_="table-scroll"), class_="card")

    # ---------------------------------------------------------------- game simulator
    def qb_choices(t):
        return {f"{t['id']}:{i}": f"{q['name']}{' (starter)' if q['starter'] else ''}" for i, q in enumerate(t["qbs"])} or {f"{t['id']}:-": "Unknown"}

    def sim_page():
        with reactive.isolate():
            ts = teams()
            top = sorted(ts.values(), key=lambda t: -t["net"])
        groups = {lev: {str(t["id"]): t["name"] for t in sorted(ts.values(), key=lambda t: t["name"]) if t["level"] == lev} for lev in ("FBS", "FCS")}
        away, home = top[1], top[0]
        return ui.TagList(
            ui.div(
                ui.div(ui.h1("Game Simulator"), class_="card-head col"),
                ui.div(ui.input_selectize("cfb_away", "Away team", groups, selected=str(away["id"])),
                       ui.tags.button("Swap", class_="pill small swap", onclick="Shiny.setInputValue('cfb_swap', Date.now(), {priority: 'event'})"),
                       ui.input_selectize("cfb_home", "Home team", groups, selected=str(home["id"])), class_="sim-pick"),
                ui.div(ui.input_select("cfb_qb_away", "Away quarterback", qb_choices(away)), ui.input_select("cfb_qb_home", "Home quarterback", qb_choices(home)),
                       class_="sim-pick"),
                ui.div(ui.input_select("cfb_rest_away", "Away team's rest", REST, selected="7"),
                       ui.input_select("cfb_rest_home", "Home team's rest", REST, selected="7"), class_="sim-pick"),
                ui.div(ui.input_checkbox("cfb_neutral", "Neutral site"), class_="sim-opts"),
                ui.output_ui("cfb_sim_result"), class_="card"),
            ui.div(ui.div(ui.h2("Mutual opponents"), class_="card-head"), ui.output_ui("cfb_mutual"), class_="card"),
            ui.div(ui.div(ui.h2("Team comparison"), class_="card-head"), ui.output_ui("cfb_compare"), class_="card"))

    def picked():
        """The two chosen teams, or None while a box is empty."""
        h, a = teams().get(input.cfb_home() or ""), teams().get(input.cfb_away() or "")
        return (h, a) if h and a and h["id"] != a["id"] else None

    def quarterback(team, choice):
        """The chosen QB; the latest starter until the menu has caught up with a new team."""
        tid, _, i = (choice or "").partition(":")
        if tid == str(team["id"]) and i.isdigit() and int(i) < len(team["qbs"]):
            return team["qbs"][int(i)]
        return team["qbs"][0] if team["qbs"] else None

    for s in ("home", "away"):
        def bind(s=s):
            @reactive.effect
            @reactive.event(input[f"cfb_{s}"])
            def _team():
                t = teams().get(input[f"cfb_{s}"]() or "")
                if t:
                    keep = input[f"cfb_qb_{s}"]()
                    ch = qb_choices(t)
                    ui.update_select(f"cfb_qb_{s}", choices=ch, selected=keep if keep in ch else next(iter(ch)))
        bind()

    @reactive.effect
    @reactive.event(input.cfb_swap)
    def _swap():
        for kind in ("cfb_{}", "cfb_rest_{}"):
            h, a = input[kind.format("home")](), input[kind.format("away")]()
            up = ui.update_selectize if kind == "cfb_{}" else ui.update_select
            up(kind.format("home"), selected=a)
            up(kind.format("away"), selected=h)

    @render.ui
    def cfb_sim_result():
        two = picked()
        if not two:
            return ui.div("Pick two different teams.", class_="empty-note")
        home, away = two
        m = meta()
        qh, qa = quarterback(home, input.cfb_qb_home()), quarterback(away, input.cfb_qb_away())
        final, p_logit, rows, conf_game = burrow(home, away, qh, qa, input.cfb_neutral(), int(input.cfb_rest_home()), int(input.cfb_rest_away()), m)
        margins, totals = play(m["updated_at"], tuple(sorted(side(home, away, qh).items())), tuple(sorted(side(away, home, qa).items())))
        w = cfb_sim.tilt(margins, final)
        vals, inv = np.unique(margins.astype(int), return_inverse=True)
        pm = dict(zip(vals.tolist(), np.bincount(inv, w).tolist()))
        p_sim = float(w[margins > 0].sum())
        p_home = m["w_logit"] * p_logit + (1 - m["w_logit"]) * p_sim
        top = max(pm.items(), key=lambda kv: kv[1])
        most = f"{(home if top[0] > 0 else away)['abbr']} by {abs(top[0])}"
        hc, ac = colors(home, away)
        table = ui.tags.table(
            ui.tags.thead(ui.tags.tr(ui.tags.th("Factor"), ui.tags.th(f"Points to {home['abbr']}"))),
            ui.tags.tbody(*[ui.tags.tr(ui.tags.td(lbl), ui.tags.td("" if abs(v) < 0.05 else f"{v:+.1f}", class_="num")) for lbl, v in rows]),
            ui.tags.tfoot(ui.tags.tr(ui.tags.td(MODEL), ui.tags.td(f"{final:+.1f}", class_="num"))), class_="breakdown narrow")
        thin = [t["name"] for t in two if not t["has_plays"]]
        return ui.div(
            ui.div(
                ui.div(ui.div(MODEL, class_="label"), ui.div(spread_text(home, away, final), class_="big xl"),
                       ui.div(f"Home margin {final:+.1f}. Most likely result: {most} ({top[1]:.1%}).", class_="sub"),
                       ui.div(f"{'Conference game. ' if conf_game else ''}Simulated total {float(totals @ w):.0f} points.", class_="sub"), class_="sim-spread"),
                ui.div(donut_svg(home, away, p_home),
                       ui.div(ui.span(ui.span(class_="sw", style=f"background:{ac}"), badge(away, "sm"), f"{away['abbr']} {pct(1 - p_home)}", class_="key"),
                              ui.span(ui.span(class_="sw", style=f"background:{hc}"), badge(home, "sm"), f"{home['abbr']} {pct(p_home)}", class_="key"),
                              class_="legend"), class_="sim-donut"), class_="sim-top"),
            ui.h3("Chance of each final margin"),
            dist_svg(home, away, pm, final, model=MODEL),
            ui.p(f"{MODEL} plays this game drive by drive {SIMS:,} times with both teams' current ratings and college overtime, then reweights the results so "
                 f"their average matches the regression's margin. Win probability blends the logistic regression ({pct(p_logit)}) with the simulation "
                 f"({pct(p_sim)}). Injuries and opt-outs aren't included; change the quarterback above if the usual starter is out."
                 + (f" No play-by-play for {' or '.join(thin)}, so ratings there rest on scores." if thin else ""), class_="muted"),
            ui.h3("Where the spread comes from"), table, class_="sim-result")

    def pct(p):
        return ">99%" if p > 0.995 else "<1%" if p < 0.005 else f"{p:.0%}"

    @render.ui
    def cfb_mutual():
        two = picked()
        if not two:
            return None
        home, away = two
        rows, edge = shared_opponents(home, away)
        met = [g for g in home["games"] if g["opp"] == away["id"]]

        def result(g):
            d = date.fromisoformat(g["date"])
            return ui.div(ui.span(f"{'W' if g['margin'] > 0 else 'L'} {g['for']}-{g['against']}", class_="strong" if g["margin"] > 0 else None),
                          ui.span(f" {({'h': 'home', 'a': 'away', 'n': 'neutral'})[g['site']]}, {d.strftime('%b')} {d.day}", class_="muted small"))
        first = [ui.p(ui.span("Head to head: ", class_="strong"), "; ".join(
            f"{(home if g['margin'] > 0 else away)['name']} won {max(g['for'], g['against'])}-{min(g['for'], g['against'])} on "
            f"{date.fromisoformat(g['date']).strftime('%b')} {date.fromisoformat(g['date']).day}" for g in met) + ".")] if met else []
        if not rows:
            return ui.TagList(*first, ui.p(f"{home['name']} and {away['name']} have no opponents in common this season.", class_="muted"))
        lead = home if edge > 0 else away
        return ui.TagList(
            *first,
            ui.p(f"Against {len(rows)} shared opponent{'s' if len(rows) > 1 else ''}, ", ui.span(f"{lead['name']} did {abs(edge):.1f} points better", class_="strong"),
                 " on average, after taking out home field." if len(rows) > 1 else ", after taking out home field."),
            ui.tags.table(
                ui.tags.thead(ui.tags.tr(ui.tags.th(ui.div(badge(away, "sm"), away["abbr"], class_="th-team")), ui.tags.th("Opponent"),
                                         ui.tags.th(ui.div(badge(home, "sm"), home["abbr"], class_="th-team")))),
                ui.tags.tbody(*[ui.tags.tr(ui.tags.td(*[result(g) for g in ga]),
                                           ui.tags.td(name, ui.div(f"{(home if e > 0 else away)['abbr']} by {abs(e):.0f}", class_="small muted"), class_="stat-name"),
                                           ui.tags.td(*[result(g) for g in gh])) for name, gh, ga, e in rows]), class_="compare"),
            ui.p(f"Shown for context. Adding this comparison to {MODEL} didn't improve predictions in seasons it hadn't seen, because the ratings already "
                 "weigh every result by the opponent.", class_="muted small"))

    @render.ui
    def cfb_compare():
        two = picked()
        if not two:
            return None
        data = {r["id"]: r for r in ranked()}
        home, away = data[two[0]["id"]], data[two[1]["id"]]
        pool = [r for r in data.values() if r["level"] in (home["level"], away["level"])]
        stats = [("Record", "wpct", lambda r: r["record"], True), (f"{MODEL} net rating", "net", lambda r: f"{r['net']:+.1f}", True),
                 ("Strength of schedule", "sos", lambda r: "-" if r["sos"] is None else f"{r['sos']:+.1f}", None), ("Offense (points)", "off_pts", lambda r: f"{r['off_pts']:+.1f}", True),
                 ("Passing offense (EPA/play)", "o_pass", lambda r: epa(r["o_pass"]), True), ("Rushing offense (EPA/play)", "o_run", lambda r: epa(r["o_run"]), True),
                 ("Defense (points)", "def_pts", lambda r: f"{r['def_pts']:+.1f}", True), ("Pass defense (EPA/play)", "d_pass", lambda r: epa(r["d_pass"]), True),
                 ("Run defense (EPA/play)", "d_run", lambda r: epa(r["d_run"]), True), ("Quarterback (points)", "qb_pts", lambda r: f"{r['qb_pts']:+.1f}", True),
                 ("4th-down go rate", "aggr", lambda r: f"{r['aggr']:.0%}", None), ("Red-zone TD rate", "rz_off", lambda r: f"{r['rz_off']:.0%}", True),
                 ("Red-zone TD rate allowed", "rz_def", lambda r: f"{r['rz_def']:.0%}", False), ("Seconds per play (vs. average)", "pace", lambda r: f"{r['pace']:.2f}x", None)]
        rows = []
        for label, k, fmt, high in stats:
            vals = sorted((r[k] for r in pool if r[k] is not None), reverse=high is not False)

            def cell(x, other):
                v, ov = x[k], other[k]
                if v is None:
                    return ui.tags.td("-", class_="num")
                better = high is not None and ov is not None and v != ov and ((v > ov) == bool(high))
                return ui.tags.td(ui.span(fmt(x), class_="strong" if better else None),
                                  ui.span(ordinal(vals.index(v) + 1), class_="muted rank-of"), class_="num")
            rows.append(ui.tags.tr(cell(away, home), ui.tags.td(label, class_="stat-name"), cell(home, away)))
        who = "Division I" if home["level"] != away["level"] else home["level"]
        return ui.TagList(
            ui.tags.table(
                ui.tags.thead(ui.tags.tr(ui.tags.th(ui.div(badge(away, "sm"), away["abbr"], class_="th-team")), ui.tags.th(""),
                                         ui.tags.th(ui.div(badge(home, "sm"), home["abbr"], class_="th-team")))),
                ui.tags.tbody(*rows), class_="compare"),
            ui.p(f"Rank among the {len(pool)} {who} teams is in grey, and the better side of each row is bold.", class_="muted"))

    # ---------------------------------------------------------------- about
    def about_page():
        a, m = about(), meta()
        c, ho, cur, sim = m["coefs"], a["holdout"], a["current"], a["sim"]
        first, last = c["train"]

        def tr(*cells):
            return ui.tags.tr(ui.tags.td(cells[0]), *[ui.tags.td(v, class_="num") for v in cells[1:]])

        def acc(d):
            return [tr({"all": "All games", "FBS": "FBS", "FBS vs FCS": "FBS vs. FCS", "FCS": "FCS"}[k], f"{v['lined']:,}", f"{v['rmse_lined']:.1f}", f"{v['rmse_vegas']:.1f}",
                       f"{v['picked_pct']:.0f}%", f"{v['vegas_picked_pct']:.0f}%") for k, v in d.items() if v["lined"]]

        def acc_table(d):
            if not acc(d):
                return ui.div("No games yet.", class_="empty-note")
            return ui.div(ui.tags.table(ui.tags.thead(ui.tags.tr(*[ui.tags.th(h) for h in ("Games", "Number", "Error", "Vegas error", "Winners", "Vegas winners")])),
                                        ui.tags.tbody(*acc(d)), class_="vars"), class_="table-scroll")
        imp = sorted(((k, c["stage1"][k], c["stage1_sd"][k]) for k in c["stage1"]), key=lambda t: -abs(t[1] * t[2]))
        return ui.TagList(
            ui.div(
                ui.div(ui.h1(f"About {MODEL}"), class_="card-head col"),
                ui.p(f"{MODEL} (Blue-chip Updated Ratings, Regression and Opponent Weighting) predicts games between any two Division I teams, FBS or FCS. "
                     "Every input is known before kickoff."),
                ui.p(ui.span("Ratings and schedule. ", class_="strong"), "One rating per team, solved from every Division I result at once, so each margin is judged "
                     "against the opponent and strength of schedule is built in. Early in the season it leans on last year's rating pulled toward "
                     "roster talent, returning production and whether the coach is new; games then take over. The gap between FBS and FCS has been widening "
                     f"since about 2022, so {MODEL} also corrects it from recent FBS-FCS results."),
                ui.p(ui.span("The margin. ", class_="strong"), f"A ridge regression on {c['n_train']:,} games from {first} to {last}, adjusted for conference games and for how "
                     "far the model has run from the Vegas line in each team's games this season."),
                ui.p(ui.span("Win probability. ", class_="strong"), f"{m['w_logit']:.0%} logistic regression, {1 - m['w_logit']:.0%} drive-by-drive simulation centered on the "
                     "regression's margin. The mix is whatever did best in earlier seasons."),
                ui.p(ui.span("Data limits. ", class_="strong"), "FBS play-by-play starts in 2014, FCS in 2022, so older FCS ratings rest on scores. Injuries and bowl opt-outs "
                     "aren't in the data."), class_="card about"),
            ui.div(
                ui.div(ui.h2("Quarterbacks"), class_="card-head col"),
                ui.p("A quarterback starts at the average for his high-school recruiting grade and year in college, in EPA per dropback against an average FBS defense. "
                     "His own dropbacks then move him above or below that curve, recent seasons counting more, and he keeps that gap as he ages.", class_="muted"),
                ui.div(ui.tags.table(ui.tags.thead(ui.tags.tr(ui.tags.th("Recruit"), *[ui.tags.th(h) for h in ("1st year", "2nd", "3rd", "4th", "5th")])),
                                     ui.tags.tbody(*[tr(r["label"], *[epa(v) for v in r["epa"]]) for r in a["aging"]]), class_="vars"), class_="table-scroll")
                if a["aging"] else None, class_="card about"),
            ui.div(
                ui.div(ui.h2("Accuracy"), class_="card-head col"),
                ui.p("Error is the standard error of the predicted margin, in points, on games with a closing line. Every season is predicted by a model fit only on "
                     "earlier ones.", class_="muted"),
                ui.h3(f"{a['season']} so far"), acc_table(cur), ui.h3("Since 2023"), acc_table(ho),
                ui.p("Settings were tuned on 2019 to 2022. The one later change is the FBS-FCS correction, added after seeing misses since 2023, so that row "
                     "is a little flattering.", class_="muted"), class_="card about"),
            ui.div(
                ui.div(ui.h2("The simulation"), class_="card-head col"),
                ui.p(f"On {sim['games']:,} games it didn't train on, the simulation put {sim['pred_abs3']:.1%} on 3-point margins ({sim['actual_abs3']:.1%} happened) and "
                     f"{sim['pred_abs7']:.1%} on 7-point margins ({sim['actual_abs7']:.1%}), and averaged {sim['total_sim']:.0f} total points ({sim['total']:.0f} happened). Log loss, "
                     f"lower is better: logistic {sim['logloss_logit']:.4f}, simulation {sim['logloss_sim']:.4f}, blend {sim['logloss_blend']:.4f}.", class_="muted"),
                class_="card about"),
            ui.div(
                ui.div(ui.h2("The variables"), class_="card-head col"),
                ui.p("Home minus away, sorted by how many points a typical gap between two teams (one standard deviation, SD) is worth.", class_="muted"),
                ui.tags.table(ui.tags.thead(ui.tags.tr(ui.tags.th("Variable"), ui.tags.th("Points per 1 SD"), ui.tags.th("Coefficient"))),
                              ui.tags.tbody(*[ui.tags.tr(ui.tags.td(ui.div(FEATURES[k][0], class_="strong"), ui.div(FEATURES[k][1], class_="muted")),
                                                         ui.tags.td(f"{v * s:+.2f}", class_="eff"), ui.tags.td(f"{v:+.3f}", class_="num")) for k, v, s in imp]), class_="vars"),
                ui.p("Tested and left out because they didn't improve predictions on unseen seasons: results against mutual opponents, transfer-portal gains (roster "
                     "talent already includes them), separate offense and defense ratings, byes, and bowl games.", class_="muted"), class_="card about"))

    return tabs, page, updated
