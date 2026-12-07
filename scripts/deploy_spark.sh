#!/usr/bin/env bash
# Copy the committed tree to the Spark (~/inferx/repo) and record which commit it is.
# The Spark copy is not a git checkout, so run headers read the commit from .commit.
set -euo pipefail
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)" || { echo "commit first: the working tree has changes" >&2; exit 1; }
commit=$(git rev-parse HEAD)
git archive --format=tar HEAD | ssh -o BatchMode=yes spark \
  "rm -rf ~/inferx/repo.new && mkdir -p ~/inferx/repo.new && tar xf - -C ~/inferx/repo.new && echo $commit > ~/inferx/repo.new/.commit && rm -rf ~/inferx/repo.old && { [ ! -d ~/inferx/repo ] || mv ~/inferx/repo ~/inferx/repo.old; } && mv ~/inferx/repo.new ~/inferx/repo && for f in ~/inferx/repo/scripts/spark/*.sh ~/inferx/repo/scripts/spark/*.py; do cp \"\$f\" ~/inferx/scripts/.new && chmod +x ~/inferx/scripts/.new && mv ~/inferx/scripts/.new ~/inferx/scripts/\$(basename \"\$f\"); done && cat ~/inferx/repo/.commit"
# Scripts are replaced by rename, never overwritten in place: a running bash job keeps reading its old copy.
