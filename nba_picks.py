"""Future draft picks for the NBA's Balance Sheet: site_data/nba_picks.txt -> app/data/picks.json.

    python nba_picks.py                     # build
    python nba_picks.py check <saved text>  # compare every team's picks with RealGM's detailed list, pasted into a file

nba_picks.txt says once who ends up with each pick, and every team's row is made from that, so two teams can't disagree. After a
trade, edit it and run check. RealGM blocks automated access, so its page has to be copied by hand:
https://basketball.realgm.com/nba/draft/future_drafts/detailed

A team's cell is a list of chips: {k: kind, t: [teams], r: range, m: may not happen, to: [teams], n: words}. Kinds: own; in (another
team's, outright); best, mid or worst of the teams in t; out (its own pick, gone to the teams in "to", p: the teams it was pooled with); forfeited;
frozen.
"""
import json
import re
import sys
from collections import Counter, defaultdict

from config import ROOT

SRC = ROOT / "site_data" / "nba_picks.txt"
OUT = ROOT / "app" / "data" / "picks.json"
TEAMS = "ATL BKN BOS CHA CHI CLE DAL DEN DET GSW HOU IND LAC LAL MEM MIA MIL MIN NOP NYK OKC ORL PHI PHX POR SAC SAS TOR UTA WAS".split()
T = "|".join(TEAMS)
RANKS = {"best": "best", "2nd": "mid", "3rd": "mid", "worst": "worst", "own": "own", "in": "in"}
WORDS = {"best": "best", "2nd": "second best", "3rd": "third best", "worst": "worst"}
REALGM = {"GOS": "GSW", "PHL": "PHI", "SAN": "SAS", "UTH": "UTA", "BRK": "BKN"}


def rest(r, rnd):
    """The picks of the round outside a range that touches one end of it."""
    lo, hi = map(int, r.split("-"))
    first, last = (1, 30) if rnd == "first" else (31, 60)
    a, b = (first, lo - 1) if hi == last else (hi + 1, last)
    if lo != first and hi != last:
        raise SystemExit(f"range {r} is in the middle of the round")
    return str(a) if a == b else f"{a}-{b}"


def members(s):
    """'LAC 4-30 PHI' -> [(LAC, 4-30), (PHI, None)]"""
    out = re.findall(rf"({T})(?: (\d+-\d+))?", s)
    if " ".join(f"{t} {r}".strip() for t, r in out) != s.strip():
        raise SystemExit(f"can't read the picks in: {s}")
    return [(t, r or None) for t, r in out]


def chip(k, t, **more):
    return {"k": k, "t": t, **{a: b for a, b in more.items() if b}}


def read():
    """({(year, round): {team: [chips]}}, {team: note}, date)"""
    cells, other, asof, year, rnd = defaultdict(lambda: defaultdict(list)), {}, None, None, None
    used, pool = set(), None

    def use(ts):
        for t in ts:
            if (year, rnd, t) in used and (year, rnd, t) not in partial:
                raise SystemExit(f"{year} {rnd}: {t}'s pick is listed twice")
            used.add((year, rnd, t))
    partial = set()          # picks two lines share, by range
    for line in SRC.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        if line.startswith("as of "):
            asof = line[6:].strip()
            continue
        if m := re.fullmatch(r"== (?:(\d{4}) (first|second)|other)", line):
            year, rnd, pool = m[1], m[2], None
            continue
        body, _, note = (x.strip() for x in line.partition("|"))
        if rnd is None:
            other[body] = note
            continue
        cell = cells[year, rnd]
        if line.startswith("  "):
            m = re.fullmatch(rf"({T}) (best|2nd|3rd|worst|own|in)(\??) ((?:{T})(?:/(?:{T}))*)(?: (\d+-\d+))?", body)
            if not m:
                raise SystemExit(f"can't read: {line}")
            cell[m[1]].append(chip(RANKS[m[2]], m[4].split("/"), r=m[5], m=bool(m[3]), n=note))
            pool[1].add(m[1])
        elif body.startswith("pool "):
            pool = (members(body[5:]), set())
            pools.append((year, rnd, pool))
            for t, r in pool[0]:
                if r:
                    partial.add((year, rnd, t))
            use([t for t, _ in pool[0]])
        elif m := re.fullmatch(rf"({T}) (forfeited|frozen)", body):
            use([m[1]])
            cell[m[1]].append(chip(m[2], [m[1]], n=note))
        else:
            left, _, right = body.partition(" > ")
            who = members(left)
            if len(who) == 1:          # one pick
                (t, r), = who
                m = re.fullmatch(rf"({T})(?: if (.+?))?(?: else ({T}))?", right)
                if not m:
                    raise SystemExit(f"can't read: {line}")
                to, cond, other_to = m.groups()
                use([t])
                sure = not r and not cond
                words = f"If {cond}." if cond else ""
                cell[to].append(chip("in", [t], r=r, m=not sure, n=" ".join(filter(None, [words, note]))))
                if other_to:
                    cell[other_to].append(chip("in", [t], r=rest(r, rnd) if r else None, m=True, n=f"Unless {cond}; then it goes to {to}." if cond else ""))
                if r and not other_to:
                    cell[t].append(chip("own", [t], r=rest(r, rnd), m=True))
                elif cond and not other_to:
                    cell[t].append(chip("own", [t], m=True, n=f"Goes to {to} if {cond}."))
                cell[t].append(chip("out", [t], r=r, to=[x for x in (to, other_to) if x], m=not sure and not other_to, n=f"To {to} if {cond}, otherwise to {other_to}." if cond and other_to else words))
            else:                      # a swap or a pool
                ts, ranges = [t for t, _ in who], [(t, r) for t, r in who if r]
                use(ts)
                note = " ".join([*(f"Only if {t}'s lands {r}." for t, r in ranges), *([note] if note else [])])
                got = re.findall(rf"({T}) (best|2nd|3rd|worst)", right)
                if len(got) != len(ts) or ", ".join(map(" ".join, got)) != right:
                    raise SystemExit(f"{len(ts)} picks, {len(got)} of them given out: {line}")
                for to, rank in got:
                    words = f"The {'better' if rank == 'best' else 'worse'} of the two." if len(ts) == 2 else f"The {WORDS[rank]} of the {len(ts)}."
                    cell[to].append(chip(RANKS[rank], ts, n=f"{words} {note}".strip()))
                for t, r in ranges:
                    if t not in {a for a, _ in got}:
                        raise SystemExit(f"{t} must keep something: {line}")
                pools.append((year, rnd, (who, {a for a, _ in got})))
    for year, rnd, (who, got) in pools:
        for t, r in who:
            if t not in got:
                cells[year, rnd][t].append(chip("out", [t], r=r, to=[x for x in TEAMS if x in got and any(t in c["t"] for c in cells[year, rnd][x])], p=[x for x, _ in who if x != t]))
                if r and (year, rnd, t) != ("2028", "first", "PHI"):      # the rest of its range is in another pool
                    cells[year, rnd][t].append(chip("own", [t], r=rest(r, rnd), m=True))
    for (year, rnd), cell in cells.items():
        for t in TEAMS:
            if (year, rnd, t) not in used:
                cell[t].insert(0, chip("own", [t]))
            for c in cell[t]:                          # its own pick first: PHX/WAS on Phoenix's row, WAS/PHX on Washington's
                c["t"] = sorted(c["t"], key=lambda x: x != t)
            order = {"own": 0, "frozen": 0, "best": 1, "mid": 2, "worst": 3, "in": 4, "out": 5, "forfeited": 6}
            cell[t].sort(key=lambda c: (order[c["k"]] if c["k"] in ("own", "frozen", "out", "forfeited") else 1 if t in c["t"] else 2, order[c["k"]]))
    return cells, other, asof


pools = []


def build():
    cells, other, asof = read()
    years = sorted({y for y, _ in cells})
    out = {"as_of": asof, "years": years, "teams": {t: [[cells[y, r][t] for r in ("first", "second")] for y in years] for t in TEAMS}, "notes": other}
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return out


def realgm(path):
    """{(team, year, round): (text, picks counted)} from the page's text."""
    names = {v["city"] + " " + v["name"]: v["abbr"] for v in json.loads((ROOT / "app/data/teams.json").read_text(encoding="utf-8")).values()}
    names |= {"Los Angeles Clippers": "LAC", "Philadelphia Sixers": "PHI", "Philadelphia 76ers": "PHI"}
    parts = re.split(r"(?m)^(.+) Future NBA Draft Picks\s*$", open(path, encoding="utf-8").read())[1:]
    out = {}
    for name, body in zip(parts[::2], parts[1::2]):
        rows = re.split(r"(?m)^(20\d\d)\s*$", body)[1:]
        for y, c in zip(rows[::2], rows[1::2]):
            cells = re.split(r"(?m)^(\d(?: \+ \d)?)\s*$", c)
            for i, r in enumerate(("first", "second")):
                s = re.sub("|".join(REALGM), lambda m: REALGM[m[0]], cells[2 * i])
                out[names[name.strip()], y, r] = (re.sub(r"\s+", " ", s).strip(), [int(x) for x in cells[2 * i + 1].split(" + ")])
    return out


def check(path):
    """Each team's picks here against RealGM's: how many it has for sure and may have, and whose they can be."""
    data, bad, swaps = build(), 0, [0]
    for (t, y, r), (words, count) in realgm(path).items():
        chips = [c for c in data["teams"][t][data["years"].index(y)][r == "second"] if c["k"] not in ("out", "forfeited")]
        sure, may = sum(not c.get("m") for c in chips), sum(bool(c.get("m")) for c in chips)
        plain = re.sub(r"\(via [^()]*\)", "", words)
        theirs = set(re.findall(rf"\b(?:{T})\b", plain))
        ours = {x for c in chips for x in c["t"]} - {t}
        pooled = {x for c in data["teams"][t][data["years"].index(y)][r == "second"] for x in c.get("p", [])}
        lines = []
        if not (count[0] <= sure + may and sure <= sum(count) and sure + may >= sum(count)):
            lines.append(f"{sure} sure + {may} maybe here, {' + '.join(map(str, count))} there")
        if ours - theirs:
            lines.append(f"only here: {', '.join(sorted(ours - theirs))}")
        gone = set(re.findall(rf"\bTo ({T})\b", plain))
        to = {x for c in data["teams"][t][data["years"].index(y)][r == "second"] if c["k"] == "out" for x in c["to"]}
        if gone - to:
            lines.append(f"goes to {', '.join(sorted(gone - to))} there")
        missing = {x for x in theirs - ours - pooled - gone - {t} if not re.search(rf"\bto [^;]*\b{x}\b|{x} (?:may|can|will)|\b{x} conveys|if {x}|if [^;]*\b{x}\b", plain)}
        if missing:
            lines.append(f"only there: {', '.join(sorted(missing))}")
        # who has the better side of each plain swap
        want = [(k, {t, x}) for k, x in [("best", x) for x in re.findall(rf"Own or swap for ({T})", words)]
                + [("worst", x) for x in re.findall(rf"Own or ({T}) (?:\[|\(|$)", words)]]
        for how, ts, after in re.findall(rf"(?:^|; )(More|Less|Most|Least|Second most|Third most) favorable of ((?:{T})(?:(?:, | and |, and )(?:{T}))*)([^;]*)", re.sub(r" \d+-\d+", "", plain)):
            if not re.match(r" to |,| \(cannot| 1", after):
                want.append(({"More": "best", "Most": "best", "Less": "worst", "Least": "worst"}.get(how, "mid"), set(re.findall(T, ts))))
        for k, ts in want:
            if not any(c["k"] == k and ts <= set(c["t"]) for c in chips):
                lines.append(f"no '{k}' of {'/'.join(sorted(ts))} here")
        swaps[0] += len(want)
        if lines:
            bad += 1
            print(f"{t} {y} {r}: {'; '.join(lines)}\n    RealGM: {plain}\n    here: {[(c['k'], '/'.join(c['t']), c.get('r'), c.get('m')) for c in chips]}")
    print(f"{swaps[0]} swaps compared; {bad} of 420 cells to look at")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "check":
        check(sys.argv[2])
    else:
        d = build()
        print(Counter(c["k"] for t in d["teams"].values() for y in t for r in y for c in r))
