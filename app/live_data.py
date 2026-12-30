"""Keeps the site's data current without republishing it: downloads the files that changed on GitHub's `data` branch.

The update jobs push there (data_branch.py), and Posit Connect Cloud watches only main. The app starts from the data
files it was published with, catches up as it starts, and then looks for new ones every couple of minutes while someone
has the site open. Pages already follow their files (reactive.file_reader, or a cache keyed on the file's time), so a
downloaded file shows up by itself.

It runs on the published site (Linux). On a Windows PC the app reads the checkout's own files; set MM_LIVE=1 to try it.
"""
import gzip
import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

SOURCE = os.environ.get("MM_DATA_URL", "https://raw.githubusercontent.com/ethanmindlin/Mindlin-Metrics/data")
ON = os.environ.get("MM_LIVE", "0" if os.name == "nt" else "1") == "1"
EVERY = 150          # seconds between looks while the site is open
START_WAIT = 20      # the longest start-up waits for the first download; the rest goes on behind the open site
HERE = Path(__file__).parent / "data"


def _folder():
    """The folder the pages read: the app's own, or a copy where that one can't be written to."""
    if not ON:
        return HERE
    own = os.environ.get("MM_DATA_DIR")
    if not own:
        try:
            probe = HERE / ".write"
            probe.write_bytes(b"")
            probe.unlink()
            return HERE
        except OSError:
            own = Path(tempfile.gettempdir()) / "mindlin-data"
    shutil.copytree(HERE, own, dirs_exist_ok=True)
    return Path(own)


DATA = _folder()
_have = {}           # path -> (time, size, blob id) of files already checked
_lock, _wake = threading.Lock(), threading.Event()
_open = 0


def _get(path):
    req = urllib.request.Request(f"{SOURCE}/{path}", headers={"Accept-Encoding": "gzip", "User-Agent": "mindlins-metrics"})
    with urllib.request.urlopen(req, timeout=20) as r:
        body = r.read()
        return gzip.decompress(body) if r.headers.get("Content-Encoding") == "gzip" else body


def _blob(body):
    """Git's id for a file's content, which is how the manifest names it."""
    return hashlib.sha1(b"blob %d\0" % len(body) + body).hexdigest()


def _current(path, blob):
    f = DATA / path
    try:
        s = f.stat()
        if _have.get(path, ())[:2] != (s.st_mtime_ns, s.st_size):
            _have[path] = (s.st_mtime_ns, s.st_size, _blob(f.read_bytes()))
        return _have[path][2] == blob
    except FileNotFoundError:
        return False


def _update(path, blob):
    body = _get(f"app/data/{path}")
    if _blob(body) != blob:      # GitHub can serve a file up to 5 minutes old: leave it for the next look
        return False
    f = DATA / path
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.part")
    tmp.write_bytes(body)
    os.replace(tmp, f)           # never half a file for a page to read
    s = f.stat()
    _have[path] = (s.st_mtime_ns, s.st_size, blob)
    return True


def sync(limit=None):
    """Download what changed. Returns (files that differed, files updated)."""
    with _lock:
        t = time.monotonic()
        files = json.loads(_get("manifest.json"))["files"]
        # a file name comes from the manifest: keep it inside the data folder
        old = [(p, b) for p, (b, _) in files.items() if ".." not in Path(p).parts and not Path(p).is_absolute() and not _current(p, b)]
        old.sort(key=lambda x: (x[0].count("/"), x[0]))      # the sports' main files before the single games
        pool = ThreadPoolExecutor(12)
        jobs = [pool.submit(_update, *x) for x in old]
        done, late = wait(jobs, limit)
        pool.shutdown(wait=False)
        ok = sum(1 for j in done if not j.exception() and j.result())
        if old:
            print(f"live data: {ok} of {len(old)} changed files updated in {time.monotonic() - t:.1f}s"
                  + (f", {len(late)} still downloading" if late else ""), flush=True)
        return len(old), ok


def _try(limit=None):
    try:
        sync(limit)
    except Exception as e:       # GitHub is down or the branch isn't there: the site keeps the files it has
        print(f"live data: {type(e).__name__}: {e}", flush=True)


def _loop():
    last = time.monotonic()
    while True:
        _wake.wait(None if not _open else EVERY)
        _wake.clear()
        if _open and time.monotonic() - last >= EVERY - 5:
            _try()
            last = time.monotonic()


def start():
    """Called once, as the app starts."""
    if ON:
        _try(START_WAIT)
        threading.Thread(target=_loop, daemon=True, name="live-data").start()


def visitor(session):
    """Called for each browser that opens the site."""
    global _open
    if not ON:
        return
    _open += 1
    _wake.set()

    @session.on_ended
    def _():
        global _open
        _open -= 1
