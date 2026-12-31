"""The Skills view of Player Rankings, shared by the NBA (app.py) and CBB (cbb_pages.py) tabs: every player ranked in one of the skills
behind the primary skills. player_comp.py has the math."""
import numpy as np
from shiny import reactive, ui

import look
import player_comp as C

ROWS = 400               # most players shown at once: all of an NBA season's
PARTS = {   # the two numbers behind each skill: column of League.c, label, format, tooltip
    "play": [("apg", "AST", "1", "Assists a game"), ("ato", "AST/TO", "1", "Assists per turnover")],
    "three": [("talent", "3P talent", "+pct", "Points of 3P% better than an average shooter, pulled toward average when he has few attempts"),
              ("tpm36", "3PM/36", "1", "Threes made per 36 minutes")],
    "perimeter": [("stl36", "STL/36", "1", "Steals per 36 minutes"), ("def", "Def. RAPM", "+1", "Points per 100 possessions he takes away on defense. Higher is better")],
    "interior": [("blk36", "BLK/36", "1", "Blocks per 36 minutes"), ("def", "Def. RAPM", "+1", "Points per 100 possessions he takes away on defense. Higher is better")],
    "volume": [("fgapg", "FGA", "1", "Shots a game"), ("off", "Off. RAPM", "+1", "Points per 100 possessions he adds on offense")],
    "rebound": [("orb_pct", "OREB%", "pct", "Share of the available offensive rebounds he got while on the floor"),
                ("drb_pct", "DREB%", "pct", "Share of the available defensive rebounds he got while on the floor")],
    "rim": [("rim_sh", "Rim share", "pct", "Share of his shots taken at the rim"), ("rim_pct", "Rim FG%", "pct", "How many of them go in")],
    "mid": [("mid_sh", "Mid share", "pct", "Share of his shots that were twos away from the rim"), ("mid_pct", "Mid FG%", "pct", "How many of them go in")],
    "efficient": [("ts", "TS%", "pct", "True shooting percentage, which is scoring per shot with threes and free throws counted"),
                  ("off", "Off. RAPM", "+1", "Points per 100 possessions he adds on offense")],
    "fouls": [("ftr", "FTA/FGA", "2", "Free throw attempts per shot"), ("ftm36", "FTM/36", "1", "Free throws made per 36 minutes")]}
KEYS = [k for k, *_ in C.SKILLS]
VIEWS = [*C.NAMES.items(), ("stretch", "Stretch Big")]        # Stretch Big: 3-point talent among centers


def show(v, fmt):
    if v != v:
        return "-"
    if fmt in ("pct", "+pct"):
        return f"{100 * v:{'+' if fmt[0] == '+' else ''}.1f}" + ("%" if fmt == "pct" else "")
    return f"{v:+.1f}" if fmt == "+1" else f"{v:.{fmt}f}"


def register(input, p, league, cfg):
    """Returns page(season, keep, extra): the ranking for a season (None: All time). keep(L, i): the players to show, of those ranked;
    rank(L): which players are ranked (a mask); extra: more filters for the top of the card.
    cfg: player(L, i) and team(L, i) cells, face(L, i) and color(L, i) for the top five, who (who is included), enough (games before the season in progress joins All time)."""
    pick, spot, order = reactive.value("play"), reactive.value("all"), reactive.value(("score", True))

    @reactive.effect
    @reactive.event(input[f"{p}_pick"])
    def _pick():
        if input[f"{p}_pick"]() in dict(VIEWS):
            pick.set(input[f"{p}_pick"]())
            order.set(("score", True))

    @reactive.effect
    @reactive.event(input[f"{p}_pos"])
    def _pos():
        spot.set(input[f"{p}_pos"]())

    @reactive.effect
    @reactive.event(input[f"{p}_sort"])
    def _sort():
        k, (now, desc) = input[f"{p}_sort"](), order()
        order.set((k, not desc) if k == now else (k, k != "name"))

    def page(season, rank=None, keep=None, extra=None):
        L = league()
        if L is None:
            return ui.div(ui.div("The skill rankings appear after the next morning update.", class_="empty-note"), class_="card")
        c, view = L.c, pick()
        big, ever = view == "stretch", season is None
        key = "three" if big else view
        j, at = KEYS.index(key), 4 if big else None if spot() == "all" else C.POSITIONS.index(spot())
        score = L.score[0 if big else 1, :, j]
        ok = np.ones(L.n, bool) if ever else c["season"] == season
        going = ever and L.current and c["g"][c["season"] == L.current].max(initial=0) >= cfg["enough"]
        if ever and L.current and not going:
            ok &= c["season"] != L.current
        if at is not None:
            ok &= L.pos == at
        if rank:
            ok &= rank(L)
        cols = [("score", "Score", "+2", f"Standard deviations above the average {'center' if big else 'player'} of his time, over the two numbers beside it", " stat strong first"),
                *[(k, label, fmt, tip, " stat") for k, label, fmt, tip in PARTS[key]],
                ("all", "Percentile", "", "Share of all players of his time he's better than", " stat"),
                ("mine", "At position", "", "Share of players at his position he's better than. The first primary skill is the one he ranks highest in here", " stat")]
        cols = [x for x in cols if not (big and x[0] == "all")]
        value = {"score": score, "all": L.pct[1, :, j], "mine": L.pct[0, :, j], **{k: c[k] for k, *_ in PARTS[key]}}
        by, desc = order()
        by = by if by in value or by == "name" else "score"
        i = np.flatnonzero(ok)
        if by == "name":
            i = np.array(sorted(i, key=lambda x: c["name"][x], reverse=desc), int)
            place = {int(x): n for n, x in enumerate(i, 1)}
        else:
            v = value[by][i]
            i, v = i[~np.isnan(v)], v[~np.isnan(v)]
            i = i[np.lexsort((-score[i], -v))]                           # best first, ties by score
            place = {int(x): n for n, x in enumerate(i, 1)}
            i = i if desc else i[::-1]
        n = len(i)
        found = [int(x) for x in i if keep(L, x)] if keep else i.tolist()

        def th(k, label, tip="Sort", cls=""):
            return look.sort_th(f"{p}_sort", k, label, (by, desc), tip, cls.replace(" strong", "") + (" bar-cell" if k == "score" else ""))
        ranked = np.flatnonzero(ok)
        ends = look.reach([float(v) for v in score[ranked]])
        heat = {k: look.Heat([float(v) for v in c[k][ranked]], look.GOOD.get(k, 1)) for k, *_ in PARTS[key]}

        def cell(x, k, fmt):
            if k == "score":
                return f"{score[x]:+.2f}"
            return f"{min(int(100 * value[k][x]), 99)}%" if k in ("all", "mine") else show(c[k][x], fmt)
        rows = [ui.tags.tr(ui.tags.td(str(place[x]), class_="rank"), ui.tags.td(cfg["player"](L, x, ever), class_="strong"), ui.tags.td(cfg["team"](L, x)),
                           ui.tags.td(c["season"][x] + ("*" if c["season"][x] == L.current else ""), class_="num season") if ever else None,
                           ui.tags.td(C.POSITIONS[L.pos[x]], class_="txt"), *[look.bar_td(cell(x, k, fmt), float(score[x]), *ends, look.solid(cfg["color"](L, x)), "num" + cls) if k == "score" else
                                                             ui.tags.td(cell(x, k, fmt), class_="num" + cls + (look.tint(float(value[k][x])) if k in ("all", "mine") else heat[k](float(c[k][x]))))
                                                             for k, _, fmt, _, cls in cols]) for x in found[:ROWS]]
        head = ui.tags.thead(ui.tags.tr(ui.tags.th("#"), th("name", "Player"), ui.tags.th("Team", class_="txt"), ui.tags.th("Season") if ever else None,
                                        ui.tags.th("Pos.", class_="txt", title="Estimated from his listed position, height, assists, rebounds and blocks"), *[th(k, label, tip, cls) for k, label, _, tip, cls in cols]))
        what = {k: w for k, _, w in C.SKILLS}[key].split(" (")[0]
        top = [x for x in (found if by == "score" and desc else sorted(found, key=lambda x: -score[x]))[:5]]
        name = dict(VIEWS)[view]
        return ui.TagList(
            look.leaders([{"face": cfg["face"](L, x), "name": c["name"][x], "team": c["abbr"][x] + (f" {c['season'][x]}" if ever else ""), "value": f"{score[x]:+.2f}", "color": cfg["color"](L, x)} for x in top], name),
            ui.div(
                ui.div(ui.div(look.segs(f"{p}_pick", VIEWS, view, "Skill:"), None if big else look.segs(f"{p}_pos", [("all", "All"), *[(x, x) for x in C.POSITIONS]], spot(), "Position:"), extra),
                       look.SCALE, class_="card-head"),
                ui.p(f"{n:,} {'player-seasons' if ever else 'players'} ranked" + (f", {len(found):,} matching" if len(found) != n else "") + (f", showing the first {ROWS}." if len(found) > ROWS else "."), class_="muted"),
                ui.div(ui.tags.table(head, ui.tags.tbody(*rows), class_="rank-table", data_m="|".join(["Score", *[x[1] for x in PARTS[key]]])), class_="table-scroll")
                if rows else ui.div("No players match.", class_="empty-note"),
                look.notes((f"{name}:", f"{what}, half each" + (", among centers." if big else ".")),
                           ("Score", f"is how many standard deviations above the average {'center' if big else 'player'} he is. Each season is measured against the players of three: the one before, his own and the one after."),
                           ("Primary skills", "come from these scores."),
                           ("Ranked players", f"play {cfg['who']}." + (f" * {L.current} is still going." if going else f" This season joins once teams have played {cfg['enough']} games." if ever and L.current else ""))),
                class_="card"))
    return page
