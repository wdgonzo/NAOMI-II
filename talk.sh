#!/bin/bash
# Talk to NAOMI. The first time it sets everything up (some minutes, about 1.5 GB); after that it just starts.
#   ./talk.sh            needs Python 3.10 or newer, and naomi_words.npz (or mind_space.npz) in this folder
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
if [ ! -f .talk/ready ]; then
  echo "Setting up, only this once ..."
  "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))' || { echo "This needs Python 3.10 or newer (python.org)."; exit 1; }
  rm -rf .talk && "$PY" -m venv .talk
  if [ "$(uname)" = Darwin ]; then .talk/bin/pip install -q torch; else .talk/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu; fi
  .talk/bin/pip install -q -r talk-needs.txt
  .talk/bin/python -c 'import nltk; assert all([nltk.download(x, quiet=True) for x in ("wordnet", "omw-1.4", "omw-2.0")])'
  touch .talk/ready
fi
exec .talk/bin/python consciousness_transformer/scripts/talk.py "$@"
