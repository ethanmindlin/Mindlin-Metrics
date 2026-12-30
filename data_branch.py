"""The site's data lives on its own branch, `data`, so that updating it does not republish the site.

Posit Connect Cloud republishes the app on every push to main, and publishing uses up the plan's credits. So the update
jobs push only here, and the app downloads the changed files itself (app/live_data.py). main keeps the copy it had when
the code was last merged; the app starts from it.

The branch holds the files under PATHS and manifest.json: each app/data file's git blob id and size, and `main`, the
main commit those files were last brought up to date with. When main has since changed one of the files (a merged pull
request, a yearly refit), main's version wins.

    python data_branch.py load [--only P ...] [--skip P ...]          # put the newest data files in this checkout
    python data_branch.py publish "<message>" ["<command>"] [--only P ...]   # push the changed ones; the command
                                        # rebuilds them, for when another job changed the same files meanwhile
    python data_branch.py reset         # put back this checkout's own data files
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).parent
BRANCH = "data"
PATHS = ["app/data", "site_data", "cbb/recruits.csv"]
MANIFEST = "manifest.json"
BOT = {f"GIT_{who}_{what}": v for who in ("AUTHOR", "COMMITTER")
       for what, v in (("NAME", "github-actions[bot]"), ("EMAIL", "41898282+github-actions[bot]@users.noreply.github.com"))}


def git(*args, check=True, stdin=None, env=None):
    r = subprocess.run(["git", *args], cwd=ROOT, input=None if stdin is None else stdin.encode(), capture_output=True,
                       env={**os.environ, **(env or {})})
    if check and r.returncode:
        raise SystemExit(f"git {' '.join(args)} failed: {r.stderr.decode(errors='replace').strip()}")
    return r.stdout.decode() if r.returncode == 0 else None


def marker():
    return ROOT / git("rev-parse", "--git-path", "data_loaded.json").strip()


def files(tree):
    """{path: (mode, blob id, size)} of a commit's data files."""
    out = {}
    for line in git("ls-tree", "-r", "-l", "-z", tree, "--", *PATHS).split("\0"):
        if line:
            meta, path = line.split("\t", 1)
            mode, _, blob, size = meta.split()
            out[path] = (mode, blob, int(size))
    return out


def fetch():
    """The data branch's newest commit, or None if there is no such branch yet."""
    if not git("ls-remote", "origin", f"refs/heads/{BRANCH}").strip():
        return None
    git("fetch", "-q", "--depth=1", "origin", f"refs/heads/{BRANCH}")
    return git("rev-parse", "FETCH_HEAD").strip()


def base(commit):
    return json.loads(git("show", f"{commit}:{MANIFEST}"))["main"] if commit else None


def wanted(path, only, skip):
    return (not only or any(path.startswith(p) for p in only)) and not any(path.startswith(p) for p in skip or [])


def load(only=None, skip=None):
    if not marker().exists() and git("status", "--porcelain", "--", *PATHS).strip():
        raise SystemExit("this checkout has data files of its own that aren't committed; commit or restore them first")
    head, data = git("rev-parse", "HEAD").strip(), fetch()
    if data is None:
        print(f"no {BRANCH} branch yet: using this checkout's data files")
        marker().write_text(json.dumps({"data": None, "main": head}))
        return
    was, ours, theirs = base(data), files("HEAD"), files(data)
    # what main changed since: only a checkout of main's newest commit may say so
    changed = set()
    if was != head and git("ls-remote", "origin", "refs/heads/main").split()[:1] == [head]:
        git("fetch", "-q", "--depth=1", "origin", was)
        old = files(was)
        changed = {p for p in old.keys() | ours.keys() if old.get(p) != ours.get(p)}
        was = head
    take = [p for p in theirs if p not in changed and wanted(p, only, skip)]
    if take:
        git("restore", f"--source={data}", "--worktree", "--pathspec-from-file=-", "--pathspec-file-nul", stdin="\0".join(take))
    for p in ours.keys() - theirs.keys() - changed:
        if wanted(p, only, skip):
            (ROOT / p).unlink(missing_ok=True)
    marker().write_text(json.dumps({"data": data, "main": was}))
    print(f"loaded {len(take)} data files from {data[:8]}" + (f"; kept main's {len(changed)}" if changed else ""))


def built(only):
    """The checkout's data files, as they are on disk, stored as git blobs."""
    with tempfile.TemporaryDirectory() as tmp:
        env = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
        git("read-tree", "--empty", env=env)
        git("add", "-A", "-f", "--", *[p for p in PATHS if (ROOT / p).exists()], env=env)
        tree = git("write-tree", env=env).strip()
    return {p: f for p, f in files(tree).items() if wanted(p, only, None)}


def commit(tree_files, parent, main, message):
    manifest = {"main": main, "files": {p[len("app/data/"):]: [b, n] for p, (_, b, n) in sorted(tree_files.items()) if p.startswith("app/data/")}}
    blob = git("hash-object", "-w", "--stdin", stdin=json.dumps(manifest, separators=(",", ":"))).strip()
    with tempfile.TemporaryDirectory() as tmp:
        env = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
        git("read-tree", "--empty", env=env)
        lines = [f"{m} {b}\t{p}" for p, (m, b, _) in tree_files.items()] + [f"100644 {blob}\t{MANIFEST}"]
        # the parent's unchanged files are only named here: a shallow fetch has them all
        git("update-index", "-z", "--index-info", stdin="".join(f"{x}\0" for x in lines), env=env)
        tree = git("write-tree", env=env).strip()
    if parent and tree == git("rev-parse", f"{parent}^{{tree}}").strip():
        return None
    return git("commit-tree", tree, *(["-p", parent] if parent else []), "-m", message, env=BOT).strip()


def stamp():
    try:
        from zoneinfo import ZoneInfo
        return f"{datetime.now(ZoneInfo('America/New_York')):%Y-%m-%d %H:%M} ET"
    except Exception:      # Windows without tzdata
        return f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC"


def publish(message, rebuild=None, only=None):
    if not marker().exists():
        raise SystemExit("run `python data_branch.py load` before building the data")
    for attempt in range(1, 6):
        start = json.loads(marker().read_text())
        mine, before, now = built(only), {}, fetch()
        if start["data"]:
            before = {p: f for p, f in files(start["data"]).items() if wanted(p, only, None)}
        elif now:
            before = {p: f for p, f in files("HEAD").items() if wanted(p, only, None)}    # the branch was made meanwhile
        there = files(now) if now else {}
        main = base(now) or start["main"]
        advanced = start["main"] != (base(start["data"]) if start["data"] else None)
        edits = {p for p in mine.keys() | before.keys() if mine.get(p) != before.get(p)}
        clash = [p for p in edits if there.get(p) != before.get(p) and there.get(p) != mine.get(p)] if now else []
        if now != start["data"] and advanced and main not in (start["main"], base(start["data"]) if start["data"] else None):
            clash = clash or ["main's newer files"]
        if clash:
            print(f"another update changed {len(clash)} of the same files ({clash[0]}); rebuilding on it")
            load()
            if rebuild:
                subprocess.run(["bash", "-c", rebuild], cwd=ROOT, check=True)
            continue
        if advanced:
            main = start["main"]
        merged = {p: f for p, f in there.items() if p not in edits} | {p: mine[p] for p in edits if p in mine}
        new = commit(merged, now, main, f"{message} {stamp()}")
        if new is None:
            print("no data changes")
            return
        # an update that got there first makes this fail, and the loop starts from it
        if git("push", "-q", "origin", f"{new}:refs/heads/{BRANCH}", check=False) is not None:
            marker().write_text(json.dumps({"data": new, "main": main}))
            print(f"pushed {len(edits)} changed data files to {BRANCH} ({new[:8]})")
            return
        print(f"push failed (attempt {attempt})")
    raise SystemExit("could not push the data after 5 attempts")


def reset():
    if not marker().exists():
        return
    git("checkout", "HEAD", "--", *PATHS)
    git("clean", "-fdq", "--", *PATHS)
    marker().unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="do", required=True)
    a = sub.add_parser("load")
    a.add_argument("--only", nargs="+")
    a.add_argument("--skip", nargs="+")
    a = sub.add_parser("publish")
    a.add_argument("message")
    a.add_argument("rebuild", nargs="?")
    a.add_argument("--only", nargs="+")
    sub.add_parser("reset")
    args = ap.parse_args()
    if args.do == "load":
        load(args.only, args.skip)
    elif args.do == "publish":
        publish(args.message, args.rebuild, args.only)
    else:
        reset()


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    main()
