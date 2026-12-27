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
    if built_today() and not args.force:
        print("today's update is already on GitHub; nothing to do")
        return
    run(PY, "pull_data.py", "--seasons", CURRENT_SEASON, "--refresh-current")
    for attempt in range(3):
        run(PY, "nba_threes.py")
        run(PY, "nba_rapm.py")
        run(PY, "site_build.py")
        run(PY, "site_live.py")
        run(PY, "history.py", "shots")
        run(PY, "history.py", "build")
        run(PY, "awards.py", "build")
        run(PY, "nba_clutch.py")
        run(PY, "nba_player_comp.py")
        run(PY, "team_history.py", "nba")
        run("git", "add", "site_data", "app/data")
        if run("git", "diff", "--cached", "--quiet", "--", "site_data", "app/data", check=False) == 0:
            print("no data changes")
            return
        stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M")
        # commit only the data folders, whatever else is staged or edited in this checkout
        run("git", "commit", "-q", "-m", f"Daily update {stamp} ET (home PC)", "--", "site_data", "app/data")
        if (run("git", "pull", "--rebase", "--autostash", check=False) == 0
                and run("git", "push", "-q", check=False) == 0):
            print("pushed")
            return
        # a cloud update landed meanwhile: drop our data commit (files stay as they are),
        # take the cloud's saved lines and injuries, and rebuild on top of it
        run("git", "rebase", "--abort", check=False)
        run("git", "fetch", "-q", "origin")
        run("git", "reset", "-q", "--mixed", "@{u}")
        run("git", "checkout", "@{u}", "--", "site_data/lines.csv", "site_data/injuries.csv")
    raise SystemExit("could not push after 3 attempts")


if __name__ == "__main__":
    with open(LOG, "a", encoding="utf-8") as log:   # pythonw has no console: keep a log
        sys.stdout = sys.stderr = log
        print(f"\n=== {datetime.now():%Y-%m-%d %H:%M}", flush=True)
        try:
            main()
        except subprocess.CalledProcessError as e:
            print(f"FAILED: {e}", flush=True)
            raise SystemExit(1)
