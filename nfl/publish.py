"""Push the NFL site data (app/data/nfl) to GitHub main, which republishes the site.

Works in its own worktree (.site-publish, detached at origin/main), so the working folder and
whatever branch is checked out there are never touched. Only app/data/nfl is committed. If the
push is rejected (the NBA GitHub Actions push data to main every 30 minutes), it rebases on the
new main and tries again.

Skips, without error, until main has the NFL tab (app/nfl_pages.py): until then the data would
not be shown, and committing it to main would conflict with the branch that brings the tab.

Usage:
    python -m nfl.publish
"""
import shutil
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from nfl.config import ROOT

WT = ROOT / ".site-publish"
DATA = "app/data/nfl"
NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


def git(*args, cwd=WT, check=True):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, creationflags=NO_WINDOW)
    if check and r.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip() or r.stdout.strip()}")
    return r


def main():
    git("fetch", "-q", "origin", "main", cwd=ROOT)
    if not (WT / ".git").exists():
        git("worktree", "prune", cwd=ROOT)
        git("worktree", "add", "-q", "--detach", str(WT), "origin/main", cwd=ROOT)
    git("checkout", "-q", "--detach", "--force", "origin/main")
    git("reset", "-q", "--hard", "origin/main")
    if not (WT / "app" / "nfl_pages.py").exists():
        print("main doesn't have the NFL tab yet (merge the branch that adds it); not pushing NFL data")
        return
    shutil.rmtree(WT / DATA, ignore_errors=True)
    shutil.copytree(ROOT / DATA, WT / DATA)
    git("add", "-A", "-f", DATA)
    if git("diff", "--cached", "--quiet", check=False).returncode == 0:
        print("NFL data unchanged; nothing to push")
        return
    now = datetime.now(ZoneInfo("America/New_York"))
    git("commit", "-q", "-m", f"NFL data update {now:%Y-%m-%d %H:%M} ET")
    for attempt in (1, 2, 3):
        if git("push", "-q", "origin", "HEAD:refs/heads/main", check=False).returncode == 0:
            print(f"pushed NFL data to main ({git('rev-parse', '--short', 'HEAD').stdout.strip()})")
            return
        print(f"push rejected (attempt {attempt}); rebasing on the latest main")
        git("fetch", "-q", "origin", "main")
        if git("rebase", "-q", "origin/main", check=False).returncode:
            git("rebase", "--abort", check=False)
            raise RuntimeError("rebase onto origin/main failed")
    raise RuntimeError("could not push after 3 attempts")


if __name__ == "__main__":
    main()
