"""The CFB tab: Game Slate, Team Rankings, Game Simulator, Playoff and About, in the NFL tab's style.

Reads app/data/cfb/*.json, written by cfb/site.py. LAMAR's margin is a regression; its win probability blends a logistic
regression with a drive-by-drive simulation. 266 teams make about 70,000 pairings, too many to simulate ahead of time,
so the Game Simulator plays the picked game here (cfb_sim.py, a fraction of a second).
"""
import json
from collections import defaultdict
from datetime import date, datetime
from functools import lru_cache

import numpy as np
from shiny import reactive, render, ui

import cfb_sim
import live_data
import look
import team_seasons
from look import fact, facts, pct, segs, send, sort_th
from nfl_pages import badge, colors, cover_chart, dist_svg, epa, side, spread_text, vegas_text

DATA = live_data.DATA / "cfb"
MODEL = "LAMAR"
PAGES = [("games", "Game Slate"), ("rankings", "Team Rankings"), ("sim", "Game Simulator"), ("playoff", "Playoff"), ("about", "About")]
SLATE_LEVELS = [("top25", "Top 25"), ("FBS", "FBS"), ("FCS", "FCS"), ("all", "All")]
REACH = ["Quarterfinal", "Semifinal", "Final", "Title"]
ROUND_TITLES = ["First round", "Quarterfinals", "Semifinals", "National championship"]
LEVELS = [("all", "All Division I"), ("FBS", "FBS"), ("FCS", "FCS")]
REST = {"7": "Normal week (7 days)", "5": "Short week (5 days)", "10": "Extra rest (10 days)", "14": "Off a bye (14+ days)"}
SIMS = 6000
HFA = 2.5              # home edge taken out when comparing results against shared opponents
FEATURES = {
    "score_diff": ("Team rating", "Margins of every game this season (big wins count less past 28 points), solved for all of Division I at once, so "
                   "beating good teams counts more. It starts the season at last year's rating pulled toward roster talent, returning "
                   "production and whether the coach is new."),
    "gap_diff": ("Mismatch", "The rating gap beyond 25 points, because lopsided games end a little closer than the ratings say."),
    "succ_diff": ("Success rate", "Share of plays that stay on schedule, offense against defense, opponent-adjusted, compared with the team rating."),
    "mkt_diff": ("Earlier Vegas lines", "How the closing spreads of games already played rate each team, compared with the team rating. The line on the "
                 "game itself is never used."),
    "qb_diff": ("QB talent", "The starter's EPA per dropback. It starts from his recruiting grade and year in college, and every college dropback updates it."),
    "qb_change_diff": ("QB change", "The starter's talent minus the QBs the team has been playing. It's negative when a backup starts."),
    "rest_diff": ("Rest days", "Days since the last game (capped at 14)."),
    "home": ("Home field", "1 at home, 0 at a neutral site."),
}


@lru_cache(maxsize=2)
def sim_model(stamp):   # stamp: the data's update time, so new data loads a new model
    return cfb_sim.Model.load(DATA / "sim.json")


@lru_cache(maxsize=512)
def play(stamp, home, away):
    """Simulated margins and totals; home and away are cfb_sim.side() items, sorted, so repeat requests come from the cache."""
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
    return f"{int(n)}-star" if n else "unrated"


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
    slate, playoff = reader("games.json"), reader("playoff.json")
    current_page = reactive.value("games")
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
        return look.tabs("CFB", PAGES, current_page())

    def page():
        return {"games": games_page, "playoff": playoff_page, "rankings": rankings_page, "sim": sim_page, "about": about_page}[current_page()]()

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

    # ---------------------------------------------------------------- game slate
    week, selected, slate_level, slate_conf = reactive.value(None), reactive.value(None), reactive.value("FBS"), reactive.value("")

    @reactive.effect
    @reactive.event(input.cfb_week)
    def _week():
        week.set(int(input.cfb_week()))
        selected.set(None)

    @reactive.effect
    @reactive.event(input.cfb_game_click)
    def _click():
        selected.set(None if selected() == input.cfb_game_click() else input.cfb_game_click())

    @reactive.effect
    @reactive.event(input.cfb_slate_level)
    def _slate_level():
        if input.cfb_slate_level() in {k for k, _ in SLATE_LEVELS}:
            slate_level.set(input.cfb_slate_level())
            slate_conf.set("")
            selected.set(None)

    @reactive.effect
    @reactive.event(input.cfb_slate_conf)
    def _slate_conf():
        slate_conf.set(input.cfb_slate_conf())
        selected.set(None)

    def tm(i):
        return teams()[str(i)]

    def span_text(a, b):
        a, b = date.fromisoformat(a), date.fromisoformat(b)
        end = "" if a == b else f"-{b.day}" if a.month == b.month else f"-{b.strftime('%b')} {b.day}"
        return f"{a.strftime('%b')} {a.day}{end}"

    def game_card(g, sel):
        home, away = tm(g["home"]["id"]), tm(g["away"]["id"])
        hs, as_ = g["home"]["score"], g["away"]["score"]

        def team(s, t, won):
            x = g[s]
            return {**side(t), "sub": x["record"] + (f", {x['qb']}" if x["qb"] else ""), "score": x["score"], "won": g["final"] and won, "rank": x["rank"]}
        when = "Final" if g["final"] else datetime.strptime(g["time"], "%H:%M").strftime("%I:%M %p").lstrip("0") + " ET" if g["time"] else "Time TBD"
        return look.game_card("cfb_game_click", g["id"], sel, when, ", ".join(v for v in (g["note"] or g["venue"], "neutral site" if g["neutral"] and not g["note"] else None) if v),
                              team("away", away, g["final"] and as_ > hs), team("home", home, g["final"] and hs > as_), colors(home, away), g["p_win"], spread_text(home, away, g["spread"]),
                              vegas_text(home, away, g["vegas"]), "Margin odds", MODEL, (hs > as_) == (g["p_win"] > .5) if g["final"] else None)

    def games_page():
        d, lev = slate(), slate_level()

        def keep(g):
            h, a = tm(g["home"]["id"]), tm(g["away"]["id"])
            return lev == "all" or (bool(g["home"]["rank"] or g["away"]["rank"]) if lev == "top25" else lev in (h["level"], a["level"]))
        gs = [g for g in d["games"] if keep(g)]
        confs = sorted({tm(g[s]["id"])["conf"] for g in gs for s in ("home", "away")} - {None})
        if slate_conf() in confs:
            gs = [g for g in gs if slate_conf() in (tm(g["home"]["id"])["conf"], tm(g["away"]["id"])["conf"])]
        ws = [w for w in d["weeks"] if any(g["slot"] == w["slot"] for g in gs)]
        if not ws:
            return ui.TagList(look.page_top("CFB Slate"), ui.div(ui.div("No games yet.", class_="empty-note"), class_="card"))
        want = week() if week() is not None else next((g["slot"] for g in gs if not g["final"]), ws[-1]["slot"])
        i = next((k for k, w in enumerate(ws) if w["slot"] >= want), len(ws) - 1)      # the nearest week with games under this filter
        cur = ws[i]

        near = ws[max(0, min(i - 1, len(ws) - 3)):][:3]      # phones show only these
        days = [look.day(w["label"], span_text(w["from"], w["to"]), w is cur, send("cfb_week", w["slot"]), "" if w in near else " far") for w in ws[max(0, min(i - 3, len(ws) - 7)):][:7]]
        rows, day = [], None
        for g in sorted((g for g in gs if g["slot"] == cur["slot"]), key=lambda g: (g["date"], g["time"] or "99", g["id"])):
            if g["date"] != day:
                day = g["date"]
                rows.append((date.fromisoformat(day).strftime("%A, %B %d").replace(" 0", " "), []))
            sel = selected() == g["id"]
            rows[-1][1].append(game_card(g, sel))
            if sel:
                rows[-1][1].append(ui.div(ui.output_ui("cfb_detail"), class_="detail"))
        return ui.TagList(
            look.page_top("CFB Slate", f"{meta()['season']} season, {cur['label']}", filters("cfb_slate_level", SLATE_LEVELS, lev, "cfb_slate_conf", confs, slate_conf())),
            look.strip(send("cfb_week", ws[max(0, i - 1)]["slot"]), days, send("cfb_week", ws[min(len(ws) - 1, i + 1)]["slot"])),
            *[ui.TagList(ui.h2(name, class_="slate-day"), ui.div(*cards, class_="games")) for name, cards in rows])

    def filters(level_id, levels, lev, conf_id, confs, chosen):
        return segs(level_id, levels, lev, None, look.conferences(conf_id, confs, chosen))

    @render.ui
    def cfb_detail():
        g = next((x for x in slate()["games"] if x["id"] == selected()), None)
        if g is None:
            return None
        d = json.loads((DATA / "games" / f"{g['slot']}.json").read_text(encoding="utf-8"))[str(g["id"])]
        home, away = tm(g["home"]["id"]), tm(g["away"]["id"])
        pm = {d["dist"]["lo"] + i: p for i, p in enumerate(d["dist"]["p"])}
        result = g["home"]["score"] - g["away"]["score"] if g["final"] else None
        top = max(pm.items(), key=lambda kv: kv[1])

        pf_l, pf_s = (g[k] if g["p_win"] >= .5 else 1 - g[k] for k in ("p_logit", "p_sim"))
        c = colors(home, away)
        return ui.TagList(
            look.versus(side(away), side(home), c, g["p_win"]),
            facts(fact(f"{MODEL} spread", spread_text(home, away, g["spread"]), f"Vegas {vegas_text(home, away, g['vegas'])}" if g["vegas"] is not None else "No Vegas line"),
                  fact("Most likely margin", f"{(home if top[0] > 0 else away)['abbr']} by {abs(top[0])}" + ("+" if abs(top[0]) == -d["dist"]["lo"] else ""), f"{top[1]:.1%} of simulations"),
                  fact("One-score game", f"{sum(p for m, p in pm.items() if abs(m) <= 8):.0%}", "decided by 8 or fewer"),
                  fact("Projected total", f"{g['sim_total']:.0f}", f"Vegas {g['total_line']:g}" if g["total_line"] else "No Vegas total"),
                  fact(f"{home['abbr']} covers {-g['vegas']:+g}", f"{sum(p for m, p in pm.items() if m > g['vegas']):.0%}", "by the simulation") if g["vegas"] is not None else None),
            ui.h3("Chance of each final margin"), dist_svg(home, away, pm, g["spread"], g["vegas"], result, model=MODEL),
            ui.p("Predicted before kickoff, with the quarterback who started." if g["final"] else
                 "Injuries and opt-outs aren't included. To change a quarterback, use the Game Simulator.", class_="muted"),
            ui.div(ui.div(ui.h3("Where the spread comes from"), look.factor_bars(home, away, c, [tuple(x) for x in d["factors"]], MODEL, g["spread"])),
                   ui.div(ui.h3(f"Chance {home['name']} covers each spread"), cover_chart(home, pm, g["spread"], g["vegas"], model=MODEL)), class_="two-col"),
            look.notes(("The margins", "come from a drive-by-drive simulation centered on the regression's margin."),
                       ("Win probability", f"blends a logistic regression ({pct(pf_l)} for the favorite) with the simulation ({pct(pf_s)})."), title="How these are made"))

    # ---------------------------------------------------------------- playoff
    po_start, po_sim = reactive.value("now"), reactive.value(None)

    @reactive.effect
    @reactive.event(input.cfb_po_start)
    def _po_start():
        if input.cfb_po_start() in ("now", "open"):
            po_start.set(input.cfb_po_start())
            po_sim.set(None)

    @reactive.effect
    @reactive.event(input.cfb_po_run)
    def _po_run():
        po_sim.set(int(np.random.default_rng().integers(1 << 31)) if input.cfb_po_run() == "run" else None)

    def playoff_page():
        d = playoff()
        if not d:
            return ui.TagList(look.page_top("College Football Playoff"), ui.div(ui.div("The bracket appears here once the field is announced in December.", class_="empty-note"), class_="card"))
        T = {int(s): tm(t) for s, t in d["seeds"].items()}
        pairs, now = d["pairs"], po_start() == "now"

        def pair(a, b, first):
            return pairs[f"{min(a, b)}|{max(a, b)}" + ("|first" if first else "")]

        def prob(a, b, first=False):
            p = pair(a, b, first)["p"]
            return p if a < b else 1 - p
        listed = {(g["round"], g["place"]): g for g in d["games"]}
        played = {k: g for k, g in listed.items() if g["score"] and now}
        results = {k: (g["home"] if g["score"][0] > g["score"][1] else g["away"]) for k, g in played.items()}
        odds = cfb_sim.bracket_odds(prob, results)
        lost = {s for k, g in played.items() for s in (g["home"], g["away"]) if results[k] != s}

        # ---- odds table
        def cell(v, s, i):
            if s in lost and v == 0:
                return ui.tags.td("-", class_="num muted")
            return ui.tags.td("Yes" if v > 0.99999 else "<1%" if v < 0.005 else ">99%" if v > 0.995 else f"{v:.0%}",
                              class_="num odds" + (" strong" if i == 3 else ""), style=f"--v:{v:.3f}")
        order = sorted(T, key=lambda s: (tuple(-v for v in reversed(odds[s])), s))
        body = [ui.tags.tr(ui.tags.td(str(s), class_="rank"),
                           ui.tags.td(ui.div(badge(T[s], "sm"), ui.span(T[s]["name"], ui.span("Eliminated" if s in lost else f"{T[s]['net']:+.1f} net", class_="m-only"),
                                                                        class_="side-name"), class_="side-head")),
                           ui.tags.td(f"{T[s]['net']:+.1f}", class_="num"), *[cell(v, s, i) for i, v in enumerate(odds[s])],
                           class_="po-out" if s in lost else None) for s in order]
        table = ui.div(ui.tags.table(
            ui.tags.thead(ui.tags.tr(ui.tags.th("Seed"), ui.tags.th("Team"), ui.tags.th("Net", title=f"{MODEL}'s net rating"), *[ui.tags.th(ui.span(h, class_="po-long"), ui.span(k, class_="m-only"), title=h) for h, k in zip(REACH, ("QF", "SF", "Final", "Title"))])),
            ui.tags.tbody(*body), class_="rank-table po-table"), class_="table-scroll")

        # ---- bracket, with one simulated run filled in
        rng = np.random.default_rng(po_sim()) if po_sim() is not None else None

        def game(rnd, place, a, b):
            """One matchup's box and its winner (None while undecided). a, b: seeds or None."""
            g = played.get((rnd, place))
            sched = listed.get((rnd, place))
            sub, score, win, p = "", {}, None, None
            if g:
                score, win, sub = {g["home"]: g["score"][0], g["away"]: g["score"][1]}, results[rnd, place], "Final"
            elif a and b:
                p = prob(a, b, rnd == 0)
                if rng is not None:
                    lo, hi = min(a, b), max(a, b)
                    x = pair(a, b, rnd == 0)
                    win = a if rng.random() < p else b
                    pts = x["home" if win == lo else "away"][int(rng.integers(len(x["home"])))]
                    score, sub = {lo: pts[0], hi: pts[1]}, "Simulated"
            if sched and (now or rnd == 0) and sub != "Final":
                dt = date.fromisoformat(sched["date"])
                sub = " · ".join(v for v in (f"{dt.strftime('%b')} {dt.day}", (sched["bowl"] or "").split(" Presented")[0], sub) if v)

            def line(s):
                if s is None:
                    return ui.div(ui.span("", class_="po-seed"), ui.span("To be decided", class_="muted"), class_="po-line")
                q = p if s == a else None if p is None else 1 - p
                return ui.div(ui.span(str(s), class_="po-seed"), badge(T[s], "xs"), ui.span(T[s]["name"], class_="po-name"),
                              ui.span(str(score[s]) if s in score else pct(q) if q is not None else "", class_="po-val" + ("" if s in score else " muted")),
                              class_="po-line" + (" po-win" if win == s else " po-loss" if win else ""))
            return ui.div(ui.div(sub or "\u00a0", class_="po-sub"), line(a), line(b), class_="po-game" + (" po-simmed" if rng is not None and not g and win else "")), win
        cols, winners = [], []
        for rnd in range(4):
            if rnd == 0:
                match = cfb_sim.FIRST_ROUND
            elif rnd == 1:
                match = list(zip(cfb_sim.BYES, winners))
            else:
                match = list(zip(winners[::2], winners[1::2]))
            made = [game(rnd, i, a, b) for i, (a, b) in enumerate(match)]
            winners = [w for _, w in made]
            cols.append(ui.div(ui.div(ROUND_TITLES[rnd], class_="po-round"), ui.div(*[m for m, _ in made], class_="po-games"), class_="po-col"))
        champ = winners[0]
        banner = ui.div(ui.span(badge(T[champ], "md"), class_="plate"), ui.div(ui.div("Champion" if (3, 0) in played else "Simulated champion", class_="label"),
                                                      ui.div(T[champ]["name"], class_="big"),
                                                      ui.div(f"Title chance: {odds[champ][3]:.1%}", class_="sub") if (3, 0) not in played else None),
                        class_="po-champ", style=look.paint(T[champ]["color"])) if champ else None

        done = (3, 0) in played
        return ui.TagList(
            look.page_top("College Football Playoff", "Each team's chance of reaching each round" + (", given the games already played." if now else
                          ", as if no playoff game had been played, with today's ratings."), segs("cfb_po_start", [("now", "From today"), ("open", "From the first round")], po_start())),
            look.leaders([{"face": badge(T[s], "lg"), "name": T[s]["name"], "team": f"No. {s} seed", "value": pct(odds[s][3]), "color": T[s]["color"], "whole": True} for s in order if s not in lost and odds[s][3] < .99999][:5], "chance to win it all") if not done else None,
            ui.div(table, class_="card"),
            ui.div(ui.div(ui.h2("Bracket"),
                          ui.div(ui.tags.button("Clear", type="button", class_="pill", onclick=send("cfb_po_run", "clear")) if rng is not None else None,
                                 ui.tags.button("Simulate again" if rng is not None else "Simulate the tournament", type="button", class_="pill po-run", onclick=send("cfb_po_run", "run")),
                                 class_="po-actions") if not done else None, class_="card-head"),
                   banner, ui.div(*cols, class_="po-bracket", tabindex="0", role="region", aria_label="Bracket"),
                   look.notes(("Percentages", "are each team's chance to win that game. First-round games are at the higher seed, and the rest are at neutral sites."),
                              ("Simulating", f"plays the rest of the bracket once, with scores from {MODEL}'s drive-by-drive simulation. The odds in the table combine every way it can play out, so they don't change from run to run."),
                              "Injuries and opt-outs aren't included."), class_="card"))

    # ---------------------------------------------------------------- team rankings
    past_picker, past_open, past_page = team_seasons.register(
        input, output, "cfb", DATA, badge, meta, lambda r: teams().get(str(r["id"]), {}).get("color"),
        [("all", "All Division I", lambda r: True), *((k, k, lambda r, k=k: r["level"] == k) for k in ("FBS", "FCS"))])

    def rankings_page():
        if past_open():
            return past_page(str(meta()["season"]))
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
            return sort_th("cfb_rank_sort", k, label, (col, desc), tip, cls)
        heat = look.heats(rows, ["sos", "off_pts", "o_pass", "o_run", "def_pts", "d_pass", "d_run", "qb_pts"])
        ends = look.reach([r["net"] for r in rows])

        def points(v):
            return "-" if v is None else f"{v:+.1f}"

        def cell(r, k, show=epa, cls="num stat"):
            return ui.tags.td(show(r[k]), class_=cls + heat[k](r[k]))
        body = []
        for r in rows:
            q = r["qb"]
            body.append(ui.tags.tr(
                ui.tags.td(str(place[key(r)]), class_="rank"),
                ui.tags.td(ui.div(badge(r, "sm"), ui.span(ui.span(str(r["ap"]), class_="seed", title="AP poll rank") if r.get("ap") else None, r["name"], ui.span(f"{r['record']} · {r['conf'] or r['level']}", class_="m-only"),
                                                          ui.div(r["conf"] or r["level"], class_="muted city"), class_="side-name"), class_="side-head")),
                ui.tags.td(r["record"], class_="num"), look.bar_td(points(r["net"]), r["net"], *ends, look.solid(r["color"])), cell(r, "sos", points, "num"),
                cell(r, "off_pts", points, "num stat first grp"), cell(r, "o_pass"), cell(r, "o_run"),
                cell(r, "def_pts", points, "num stat first grp"), cell(r, "d_pass"), cell(r, "d_run"),
                ui.tags.td(ui.div(q["name"] if q else "-", class_="qb-name"),
                           ui.div(f"{q['pts']:+.1f} pts, {stars(q['stars'])}, {class_year(q['year'])}", class_="muted") if q else None,
                           class_="stat first qb-cell" + heat["qb_pts"](r["qb_pts"]))))
        head = ui.tags.thead(
            ui.tags.tr(ui.tags.th("", colspan="5", class_="grp-blank"), ui.tags.th("Offense", colspan="3", class_="grp-head"),
                       ui.tags.th("Defense", colspan="3", class_="grp-head"), ui.tags.th("", class_="grp-blank"), class_="grp-row"),
            ui.tags.tr(ui.tags.th("#"), th("team", "Team"), th("record", "Record", "Sort by winning percentage"),
                       th("net", "Net", f"Points {MODEL} expects the team to beat an average FBS team by on a neutral field", "bar-cell"),
                       th("sos", "SOS", "Strength of schedule, the average net rating of the opponents played"),
                       th("off_pts", "Pts", "Offense's share of the net rating, in points", " stat first grp"),
                       th("o_pass", "Pass", "EPA per dropback above an average FBS defense's allowance, opponent-adjusted", " stat"),
                       th("o_run", "Rush", "EPA per run, the same way", " stat"),
                       th("def_pts", "Pts", "Defense's share of the net rating, in points", " stat first grp"),
                       th("d_pass", "Pass", "EPA per dropback prevented, opponent-adjusted. Higher is better", " stat"),
                       th("d_run", "Rush", "EPA per run prevented, opponent-adjusted. Higher is better", " stat"),
                       th("qb_pts", "Quarterback", "Latest starter and his share of the net rating, with his recruiting stars and year in college", "stat first qb-cell")))
        ap_date = meta().get("ap_date")
        return ui.TagList(
            look.page_top("Team Rankings", f"Points {MODEL} expects each Division I team to beat an average FBS team by on a neutral field.", past_picker(str(meta()["season"]))),
            look.team_map([(badge(r, "sm"), r["name"], r["off_pts"], r["def_pts"]) for r in sorted(rows, key=lambda r: r["net"])[-40:]], "Offense and defense",
                          "Points each side adds to the net rating" + (", for the top 40 here." if len(rows) > 40 else ".")),
            ui.div(
                ui.div(filters("cfb_level", LEVELS, level(), "cfb_conf", confs, conf()), look.SCALE, class_="card-head"),
                ui.div(ui.tags.table(head, ui.tags.tbody(*body), class_="rank-table grp-table nfl-rank", data_m="Net|SOS"), class_="table-scroll"),
                look.notes(("Net", "is offense plus defense, quarterback and the Vegas gap (not shown)."),
                           ("SOS", "is the average net rating of the opponents a team has played. Purple means a harder schedule."),
                           ("Pass and Rush", "are opponent-adjusted EPA per play. For defenses, positive means allowing less."),
                           ("The number by a team's name", f"is its AP poll rank ({ap_date}).") if ap_date else None),
                class_="card"))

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
            look.page_top("Game Simulator", f"Pick any two Division I teams, and {MODEL} plays the game thousands of times."),
            ui.div(
                ui.div(ui.input_selectize("cfb_away", "Away team", groups, selected=str(away["id"])),
                       ui.tags.button(look.icon("swap"), "Swap", type="button", class_="pill", onclick="Shiny.setInputValue('cfb_swap', Date.now(), {priority: 'event'})"),
                       ui.input_selectize("cfb_home", "Home team", groups, selected=str(home["id"])), class_="sim-pick"),
                ui.div(ui.input_select("cfb_qb_away", "Away quarterback", qb_choices(away)), ui.input_select("cfb_qb_home", "Home quarterback", qb_choices(home)),
                       class_="sim-pick"),
                ui.div(ui.input_select("cfb_rest_away", "Away team's rest", REST, selected="7"),
                       ui.input_select("cfb_rest_home", "Home team's rest", REST, selected="7"), class_="sim-pick"),
                ui.div(ui.input_checkbox("cfb_neutral", "Neutral site"), class_="sim-opts"),
                ui.output_ui("cfb_sim_result"), class_="card"),
            ui.div(ui.h2("Mutual opponents", style="margin-bottom:10px"), ui.output_ui("cfb_mutual"), class_="card"),
            ui.div(ui.h2("Team comparison", style="margin-bottom:10px"), ui.output_ui("cfb_compare"), class_="card"))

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
        final, p_logit, rows, conf_game = cfb_sim.lamar(home, away, qh, qa, input.cfb_neutral(), int(input.cfb_rest_home()), int(input.cfb_rest_away()), m)
        margins, totals = play(m["updated_at"], tuple(sorted(cfb_sim.side(home, away, qh).items())), tuple(sorted(cfb_sim.side(away, home, qa).items())))
        w = cfb_sim.tilt(margins, final)
        vals, inv = np.unique(margins.astype(int), return_inverse=True)
        pm = dict(zip(vals.tolist(), np.bincount(inv, w).tolist()))
        p_sim = float(w[margins > 0].sum())
        p_home = m["w_logit"] * p_logit + (1 - m["w_logit"]) * p_sim
        top = max(pm.items(), key=lambda kv: kv[1])
        most = f"{(home if top[0] > 0 else away)['abbr']} by {abs(top[0])}"
        c = colors(home, away)
        thin = [t["name"] for t in two if not t["has_plays"]]
        return ui.div(
            look.versus(side(away), side(home), c, p_home, [ui.div(spread_text(home, away, final), class_="big"), ui.div(f"{MODEL}'s spread" + (", conference game" if conf_game else ""), class_="sub")]),
            facts(fact("Most likely result", most, f"{top[1]:.1%} of simulations"), fact("Projected total", f"{float(totals @ w):.0f}", "points"),
                  fact(f"{(home if p_home >= .5 else away)['abbr']} to win", " and ".join(pct(p if p_home >= .5 else 1 - p) for p in (p_logit, p_sim)), "by regression and by simulation")),
            ui.h3("Chance of each final margin"),
            dist_svg(home, away, pm, final, model=MODEL),
            ui.h3("Where the spread comes from"), look.factor_bars(home, away, c, rows, MODEL, final),
            look.notes(("The margins", f"come from playing this game drive by drive {SIMS:,} times with both teams' current ratings and college overtime, reweighted so their average matches the regression."),
                       ("Injuries and opt-outs", "aren't included. If the usual starter is out, change the quarterback above."),
                       ("No play-by-play", f"is available for {' or '.join(thin)}, so ratings there come from scores alone.") if thin else None, title="How this is made"))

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
                          ui.span(f" {({'h': 'home', 'a': 'away', 'n': 'neutral'})[g['site']]}, {d.strftime('%b')} {d.day}", class_="muted"))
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
                                           ui.tags.td(name, ui.div(f"{(home if e > 0 else away)['abbr']} by {abs(e):.0f}", class_="muted"), class_="stat-name"),
                                           ui.tags.td(*[result(g) for g in gh])) for name, gh, ga, e in rows]), class_="compare"),
            ui.p(f"This is for context only. {MODEL} doesn't use this, because its ratings already weigh every result by the opponent.", class_="muted"))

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
                 ("Red-zone TD rate allowed", "rz_def", lambda r: f"{r['rz_def']:.0%}", False), ("Seconds per play, against average", "pace", lambda r: f"{r['pace']:.2f}x", None)]
        rows = []
        for label, k, fmt, high in stats:
            vals = sorted((r[k] for r in pool if r[k] is not None), reverse=high is not False)
            va, vh = away[k], home[k]
            best = None if high is None or None in (va, vh) or va == vh else "a" if (va > vh) == bool(high) else "h"
            rows.append((label, *("-" if x[k] is None else fmt(x) for x in (away, home)), *(None if v is None else vals.index(v) + 1 for v in (va, vh)), best, len(vals)))
        who = "Division I" if home["level"] != away["level"] else home["level"]
        return look.compare_table(side(away), side(home), colors(home, away), rows, f"Bars and small numbers show each team's rank among the {len(pool)} {who} teams.")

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
        age = look.Heat([v for r in a["aging"] or () for v in r["epa"]])
        imp = sorted(((k, c["stage1"][k], c["stage1_sd"][k]) for k in c["stage1"]), key=lambda t: -abs(t[1] * t[2]))
        return ui.TagList(
            look.about_top(MODEL, f"{MODEL} predicts games between any two Division I teams, FBS or FCS, using only what's known before kickoff.", [
                ("The name", "Logistic And Monte-carlo Adjusted Ratings. A logistic regression and a simulation turn opponent-adjusted team ratings into win chances. The simulation plays each game "
                 "thousands of times. It's the NFL tab's method, fit separately to college games."),
                ("Ratings and schedule", "Each team has one rating, solved from every Division I result at once, so strength of schedule is built in. Early on it depends more on last year's rating, roster talent, "
                 f"returning production and whether the coach is new. {MODEL} also corrects the gap between FBS and FCS, which has been widening since about 2022."),
                ("The margin", f"A ridge regression on {c['n_train']:,} games from {first} to {last}, adjusted for conference games and for how far the model has run from Vegas in each team's games this season."),
                ("Win probability", f"{m['w_logit']:.0%} logistic regression, {1 - m['w_logit']:.0%} drive-by-drive simulation centered on the regression's margin. The mix is the one that did best in earlier seasons."),
                ("Playoff", "Every possible matchup gets a win probability, and a team's chance of reaching a round combines every path to it."),
                ("Data limits", "FBS play-by-play starts in 2014, FCS in 2022, so older FCS ratings come from scores alone. Injuries and bowl opt-outs aren't in the data.")]),
            ui.div(
                ui.h2("Quarterbacks"),
                ui.p("Where a quarterback starts, by recruiting grade and year in college, in EPA per dropback against an average FBS defense. His own dropbacks then move him above or below that curve, "
                     "with recent seasons counting more.", class_="muted"),
                ui.div(ui.tags.table(ui.tags.thead(ui.tags.tr(ui.tags.th("Recruit"), *[ui.tags.th(h) for h in ("1st year", "2nd", "3rd", "4th", "5th")])),
                                     ui.tags.tbody(*[ui.tags.tr(ui.tags.td(r["label"]), *[ui.tags.td(epa(v), class_="num" + age(v)) for v in r["epa"]]) for r in a["aging"]]), class_="vars"), class_="table-scroll")
                if a["aging"] else None, class_="card about"),
            ui.div(
                ui.h2("Accuracy"),
                ui.p("Error is the standard error of the predicted margin, in points, on games with a closing line. Every season is predicted by a model fit only on earlier ones.", class_="muted"),
                ui.h3(f"{a['season']} so far"), acc_table(cur), ui.h3("Since 2023"), acc_table(ho),
                ui.p("Settings were tuned on 2019 to 2022. The FBS-FCS correction came later, after seeing misses since 2023, so that row looks a little better than it should.", class_="muted"), class_="card about"),
            ui.div(
                ui.h2("The simulation"),
                ui.p(f"These results are from {sim['games']:,} games it didn't train on."),
                facts(fact("Margin of exactly 3", f"{sim['pred_abs3']:.1%}", f"actual {sim['actual_abs3']:.1%}"), fact("Margin of exactly 7", f"{sim['pred_abs7']:.1%}", f"actual {sim['actual_abs7']:.1%}"),
                      fact("Total points", f"{sim['total_sim']:.0f}", f"actual {sim['total']:.0f}"),
                      fact("Win chance log loss", f"{sim['logloss_blend']:.4f}", f"blended, logistic {sim['logloss_logit']:.4f}, simulation {sim['logloss_sim']:.4f}")),
                ui.p("Lower log loss is better.", class_="muted"),
                class_="card about"),
            ui.div(
                ui.h2("The variables"),
                ui.p("How many points a typical gap between two teams is worth, biggest first. A typical gap is one standard deviation (SD).", class_="muted"),
                ui.tags.table(ui.tags.thead(ui.tags.tr(ui.tags.th("Variable"), ui.tags.th("Points per 1 SD"), ui.tags.th("Coefficient"))),
                              ui.tags.tbody(*[ui.tags.tr(ui.tags.td(ui.div(FEATURES[k][0], class_="strong"), ui.div(FEATURES[k][1], class_="muted")),
                                                         look.effect(v * s, max(abs(v * s) for _, v, s in imp)), ui.tags.td(f"{v:+.3f}", class_="num")) for k, v, s in imp]), class_="vars"),
                ui.p("Tested and left out, because they didn't improve predictions on unseen seasons: results against mutual opponents, transfer-portal gains, separate offense and defense "
                     "ratings, byes, and bowl games.", class_="muted"), class_="card about"))

    return tabs, page, updated
