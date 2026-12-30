"""Daily NFL refresh on the PC (GitHub Actions runs the same steps on a schedule: .github/workflows/nfl.yml):

    1. nfl.pull      new games, play-by-play, snaps, rosters and injury reports
    2. nfl.features  ratings, QB talent and injuries (incl. the injury report for upcoming games)
    3. nfl.site      LAMAR's predictions, simulations and rankings -> app/data/nfl
    4. nfl.awards    this season's award ladders
    5. nfl.history   team styles for the Historical Comps page
    6. nfl.player_rankings   positional rankings
    7. team_history  finished seasons for Team Rankings
    8. data_branch.py   push app/data/nfl to the data branch, which the site downloads from

Each step runs in its own process; the chain stops at the first failure. The model backtests
(nfl.models, nfl.simulate) are not rerun here: they are slow and the site refits LAMAR itself.


Usage:
    python -m nfl.daily --log nfl_daily.log
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime

from nfl.config import ROOT

STEPS = [["data_branch", "load"], ["nfl.pull"], ["nfl.features"], ["nfl.site"], ["nfl.awards", "build"], ["nfl.history"], ["nfl.player_rankings"], ["team_history", "nfl"],
         ["data_branch", "publish", "NFL data update", "--only", "app/data/nfl", "site_data/nfl"], ["data_branch", "reset"]]
NO_WINDOW = 0x08000000   # Windows: don't open a console for the child processes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", help="append output to this file (Task Scheduler has no console)")
    args = ap.parse_args()
    out = open(args.log, "a", encoding="utf-8", buffering=1) if args.log else None
    say = (lambda s: print(s, file=out)) if out else print
    say(f"\n===== NFL daily refresh {datetime.now():%Y-%m-%d %H:%M} =====")
    for step in STEPS:
        t0 = time.time()
        say(f"--- {' '.join(step)}")
        r = subprocess.run([sys.executable, "-m", *step], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT if out else None,
                           creationflags=NO_WINDOW if sys.platform == "win32" else 0,
                           env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})
        say(f"--- {step[0]} finished in {time.time() - t0:.0f}s with exit code {r.returncode}")
        if r.returncode:
            say("stopping: later steps need this one")
            sys.exit(r.returncode)
    say("NFL daily refresh done")


if __name__ == "__main__":
    main()
