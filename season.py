"""The yearly work, online (.github/workflows/season.yml): move the site to a new season and refit the models.

A new season starts once every team has finished a game (two or three days in: the ratings need a
game from each team). Then this script, in order:
  1. sets LAST_SEASON_START in config.py, writes the new schedule and empties last season's running files
     (betting lines, injury reports, shot zones)
  2. rebuilds every past season's raw data from public files (sdv_pull.py, nba_threes.py)
  3. refits the game model (features.py, models.py, site_model.py), the 3-point priors (nba_talent.py) and
     the award models (awards.py), and adds the finished season to the History page
  4. builds the site's data as the daily update does

Usage:
    python season.py             # start the new season if every team has played, else do nothing
    python season.py refit       # redo steps 2-4 for the season the site already shows
    python season.py check       # the same refit, then compare it with the committed files
"""
import json
import re
import subprocess
import sys

import numpy as np
import pandas as pd

from config import CURRENT_SEASON, LAST_SEASON_START, RAW, ROOT, season_str

SITE = ROOT / "site_data"
TEAMS = 30


def run(*args):
    print(f"\n--- {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def start_season():
    """Step 1. True if a new season has begun and the site was moved to it."""
    from cdn_pull import league_schedule
    season, sched, teams = league_schedule()
    final = sched[sched.status == 3]
    played = len(set(final.home_id) | set(final.away_id))
    print(f"posted schedule: {season}, {len(final)} of {len(sched)} games final, {played} teams have played; "
          f"the site shows {CURRENT_SEASON}")
    if season != season_str(LAST_SEASON_START + 1) or played < TEAMS:
        return False
    path = ROOT / "config.py"
    text, n = re.subn(r"^LAST_SEASON_START = \d+.*$", f"LAST_SEASON_START = {LAST_SEASON_START + 1}  # {season}, in progress",
                      path.read_text(encoding="utf-8"), flags=re.M)
    if n != 1:
        raise SystemExit("LAST_SEASON_START not found in config.py")
    path.write_text(text, encoding="utf-8")
    sched.to_csv(SITE / "schedule.csv", index=False)
    teams.to_csv(SITE / "teams.csv", index=False)
    for name in ("lines.csv", "injuries.csv", "shot_zones.csv"):
        pd.read_csv(SITE / name, nrows=0).to_csv(SITE / name, index=False)
    return True


def refit(current):
    """Steps 2-4, each in its own process so it reads the new config.py."""
    last = season_str(current - 1)
    # copies of last season saved while it was still being played are incomplete
    for f in [*(RAW / "sdv").glob(f"*_{last}.parquet"), *(RAW / "possessions").glob(f"*_{current - 1}.parquet")]:
        f.unlink()
    run("cdn_pull.py")
    run("sdv_pull.py")
    past = [season_str(y) for y in range(2019, current)]
    run("nba_threes.py", *past)
    run("nba_threes.py", *past)     # again for games cdn.nba.com refused the first time
    run("nba_threes.py")
    run("features.py")
    run("models.py")
    run("site_model.py")
    run("nba_talent.py", "prior")
    run("sdv_pull.py", "history", last)
    run("history.py", "shots")
    run("history.py", "build")      # the award ladders take team names from it
    run("awards.py", "frame")
    run("awards.py", "fit")
    run("nba_rapm.py")
    run("site_build.py", "--no-stats")
    run("site_live.py")
    run("awards.py", "build")
    run("nba_clutch.py")
    run("nba_player_history.py")    # the finished season joins Player Rankings
    run("nba_player_comp.py")       # and Historical Comparison's players
    run("team_history.py", "nba")   # and Team Rankings


def committed(path):
    return json.loads(subprocess.run(["git", "show", f"HEAD:{path}"], cwd=ROOT, check=True, capture_output=True).stdout)


def compare():
    """How far the refit is from the committed models."""
    old, new = committed("site_data/model.json"), json.loads((SITE / "model.json").read_text())
    for k in ("stage1", "no_line"):
        print(f"\n{k}: {old[k]['n']} -> {new[k]['n']} games")
        for f, c in old[k]["coef"].items():
            print(f"  {f:16} {c:8.4f} -> {new[k]['coef'][f]:8.4f}   ({(new[k]['coef'][f] - c) / old[k]['se'][f]:+.2f} se)")
    print(f"error (points): {old['no_line']['sd']} -> {new['no_line']['sd']}")
    old, new = committed("site_data/priors.json"), json.loads((SITE / "priors.json").read_text())
    for k in ("prior_net", "player_prior"):
        ids = set(old[k]) & set(new[k])
        d = np.abs([old[k][i] - new[k][i] for i in ids])
        print(f"{k}: {len(old[k])} -> {len(new[k])}, mean difference {d.mean():.3f}, largest {d.max():.3f}")
    print("3-point shot model:", *(np.round(p["three_prior"]["shot_model"], 3) for p in (old, new)), sep="\n  ")
    old, new = committed("site_data/award_model.json"), json.loads((SITE / "award_model.json").read_text())
    for a in old["models"]:
        print(a, *(np.round(m["models"][a]["coef"], 2) for m in (old, new)), sep="\n  ")
    from awards import parse_votes, voting, voting_page
    try:   # the next changeover needs basketball-reference to answer from here
        page, saved = parse_votes(voting_page(LAST_SEASON_START), LAST_SEASON_START), voting(LAST_SEASON_START)
        print("votes page:", {a: (len(page[page.award == a]), len(saved[saved.award == a])) for a in page.award.unique()},
              "winners agree:", set(page.player[page.won]) == set(saved.player[saved.won]))
    except (OSError, SystemExit) as e:
        print(f"::warning::basketball-reference did not answer: {e}")
    print("\nchanged files:", subprocess.run(["git", "diff", "--stat"], cwd=ROOT, capture_output=True, text=True).stdout, sep="\n")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "start"
    if mode == "start":
        if start_season():
            refit(LAST_SEASON_START + 1)
        else:
            print("no new season to start")
    elif mode in ("refit", "check"):
        refit(LAST_SEASON_START)
        if mode == "check":
            compare()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
