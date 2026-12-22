#!/usr/bin/env bash
# Commit and push the site's data files. If another update was pushed meanwhile, start
# from it, rerun the update command ($2) and try again.
# Usage: commit_data.sh "<message>" "<command that regenerates predictions>" ["<more paths to commit>"]
set -euo pipefail
msg="$1"
regen="$2"
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"

for attempt in 1 2 3; do
  git add site_data app/data ${3:-}   # unquoted: may be several paths
  if git diff --cached --quiet; then
    echo "no data changes"
    exit 0
  fi
  git commit -q -m "$msg $(TZ=America/New_York date '+%Y-%m-%d %H:%M') ET"
  if git pull -q --rebase && git push -q; then
    echo "pushed"
    exit 0
  fi
  echo "push failed (attempt $attempt); rebuilding on the latest data"
  git rebase --abort 2>/dev/null || true
  git fetch -q origin
  git reset -q --hard "origin/$(git rev-parse --abbrev-ref HEAD)"
  bash -c "$regen"
done
echo "could not push after 3 attempts"
exit 1
