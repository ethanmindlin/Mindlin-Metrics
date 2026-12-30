"""Optional home-PC fallback for the daily update. Nothing needs it: every update, the yearly ones included,
runs on GitHub Actions, so its Windows Task Scheduler entry can be switched off.

GitHub Actions tries the daily update first (.github/workflows/daily.yml). stats.nba.com
often blocks cloud servers, so this script checks whether today's update already reached
GitHub; if not, it pulls the current season here, rebuilds and pushes.

Usage:
    python update_daily.py           # skip if today's update is already on GitHub
    python update_daily.py --force   # always rebuild
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from config import CURRENT_SEASON, ROOT

PY = sys.executable
LOG = ROOT / "update_daily.log"


def run(*cmd, check=True):
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT, check=check, stdout=sys.stdout, stderr=sys.stderr).returncode


def built_today():
    state = json.loads((ROOT / "site_data" / "state.json").read_text())
    return state["built_at"][:10] == datetime.now(ZoneInfo("America/New_York")).date().isoformat()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    run("git", "pull", "--rebase", "--autostash")
    run(PY, "data_branch.py", "load")
    try:
        if built_today() and not args.force:
            print("today's update is already on GitHub; nothing to do")
            return
        run(PY, "pull_data.py", "--seasons", CURRENT_SEASON, "--refresh-current")
        steps = [["nba_threes.py"], ["nba_rapm.py"], ["site_build.py"], ["site_live.py"], ["history.py", "shots"], ["history.py", "build"],
                 ["awards.py", "build"], ["nba_clutch.py"], ["nba_contracts.py", "build"], ["nba_player_comp.py"], ["team_history.py", "nba"]]
        for step in steps:
            run(PY, *step)
        rebuild = " && ".join(" ".join([f"'{Path(PY).as_posix()}'", *step]) for step in steps)
        run(PY, "data_branch.py", "publish", "Daily update (home PC)", rebuild)
    finally:
        run(PY, "data_branch.py", "reset")      # leave the checkout as it was


if __name__ == "__main__":
    with open(LOG, "a", encoding="utf-8") as log:   # pythonw has no console: keep a log
        sys.stdout = sys.stderr = log
        print(f"\n=== {datetime.now():%Y-%m-%d %H:%M}", flush=True)
        try:
            main()
        except subprocess.CalledProcessError as e:
            print(f"FAILED: {e}", flush=True)
            raise SystemExit(1)
